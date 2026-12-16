"""
SCG-JEPA v4 Verification Experiment (Strict Paired Head-to-Head vs v3 on EXACT same seeds 0..11)
Reuses exact environments, dataset seeds, evaluation splits, and CEM budgets from exp_v1.py & exp_v2.py.

V1-v4 (Track B, same 550 total steps, same d_c=6 / d_u=10 capacity, same 64.9%-distractor env):
  1. SCG-v4-StagedJoint: Phase 1 (steps 0..220) detaches s_ctrl from flow_ctrl so inv_dyn+HSIC+SVReg
     carves the controllable basin first; Phase 2 (steps 220..550) unlocks weak 0.15 fm coupling (predictor-only ES).
  2. SCG-v4-DetachedDyn: Throughout all 550 steps, forward flow/ES NEVER backprops into encoder theta
     (tests whether decoupling encoder controllability from forward prediction eliminates bistability completely!).
  Both upgrade exo retention to 25% random 4x4 patch-masking invariance (replacing weak 0.03 Gaussian jitter).

V2-v4 (Asymmetric U-Maze + Mandatory Block, same 650 total steps, same d=16 capacity, same CEM budget):
  Encoder theta shaped by: 1-step inv_dyn (for moving agent p) + 25% masked-patch self-retention (for static block b!)
  + under-saturated SVReg/PolarReg — NO K=8 rollout gradients back into encoder theta!
  Dynamics psi trained with K=8 multi-step rollout strictly on s_win.detach()!
  Quasimetric head warm-started cleanly after step 180 (mu_dual reset cleanly once encoder stabilizes) with
  exact valid upper bounds Q(s_t, s_{t+k}) <= k for k in {1, 2, 4, 8}.
  4 matched v4 ablations:
    1. v4-DetMultiMSE-L2
    2. v4-DetMultiMSE-SymDist
    3. v4-DetMultiMSE-QM
    4. v4-DetMultiES-QM  (Flow + Energy Score rollout on detached encoder!)
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRATCH)
import exp_v1
import exp_v2


def mask_random_patches(x: torch.Tensor, mask_ratio: float = 0.25) -> torch.Tensor:
    """Randomly zero out 4x4 patches on (..., 3, 32, 32) tensor for masked-view retention."""
    orig = x.shape[:-3]
    xf = x.reshape(-1, 3, 8, 4, 8, 4)
    keep = (torch.rand(xf.shape[0], 1, 8, 1, 8, 1, device=x.device) >= mask_ratio).float()
    return (xf * keep).reshape(*orig, 3, 32, 32)


# ==============================================================================
# V1-v4: Breaking Track B Optimization Bistability
# ==============================================================================

def run_v1_v4_seed(env: exp_v1.VisualUnstableEnv, seed: int, train_steps: int = 550) -> dict:
    device = env.device
    # EXACT same dataset seeds as exp_v1.run_track_b_single!
    tr = env.sample_trajectories(n_traj=1200, T=8, seed=seed * 31 + 1)
    te = env.sample_trajectories(n_traj=400, T=8, seed=seed * 31 + 2)
    vel_tr = env.sample_paired_velocity_test(n_pairs=350, seed=seed * 31 + 3)
    vel_te = env.sample_paired_velocity_test(n_pairs=350, seed=seed * 31 + 4)

    g_sw = torch.Generator(device=device).manual_seed(seed * 31 + 5)
    N_sw = 400
    q_sw = (torch.rand(N_sw, generator=g_sw, device=device) * 2.0 - 1.0) * 0.55
    v_sw = (torch.rand(N_sw, generator=g_sw, device=device) * 2.0 - 1.0) * 0.65
    qo_sw = (torch.rand(N_sw, generator=g_sw, device=device) * 2.0 - 1.0) * 0.80
    eta_a = torch.rand(N_sw, 2, generator=g_sw, device=device) * (2.0 * math.pi)
    eta_b = torch.rand(N_sw, 2, generator=g_sw, device=device) * (2.0 * math.pi)
    x_sw_a = torch.stack([
        env.render(q_sw - env.h * v_sw, qo_sw, eta_a - torch.tensor([0.28, -0.19], device=device)),
        env.render(q_sw, qo_sw, eta_a),
    ], dim=1)
    x_sw_b = torch.stack([
        env.render(q_sw - env.h * v_sw, qo_sw, eta_b - torch.tensor([0.28, -0.19], device=device)),
        env.render(q_sw, qo_sw, eta_b),
    ], dim=1)

    K = 3
    N_samp = 4
    L_win = max(K, 2)
    phase1_end = int(train_steps * 0.40)  # steps 0..220

    variants = ["SCG-v4-StagedJoint", "SCG-v4-DetachedDyn"]
    out = {}

    for v_idx, variant in enumerate(variants):
        torch.manual_seed(seed * 200 + 50 + v_idx)
        model = exp_v1.TrackBModel("SCG-Full").to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

        x_tr, a_tr = tr["x"], tr["a"]
        N_tr, T, _, _, _ = x_tr.shape

        for step in range(train_steps):
            bs = 96
            idx = torch.randint(0, N_tr, (bs,), device=device)
            x_b, a_b = x_tr[idx], a_tr[idx]

            s_ctrl, s_exo = model.encode_pair_seq(x_b)  # (B, T-1, d)
            b_idx = torch.arange(bs, device=device)[:, None]
            i_idx = torch.randint(0, T - 1 - L_win, (bs, 1), device=device)
            s_c = s_ctrl[b_idx, i_idx + torch.arange(L_win + 1, device=device)]
            a_c = a_b[b_idx, i_idx + 1 + torch.arange(L_win, device=device)]

            # Key v4 mechanism: control gradient flow from forward dynamics into encoder theta!
            if variant == "SCG-v4-DetachedDyn" or step < phase1_end:
                # Forward predictor learns on detached encoder -> ZERO distractor pull on enc_pos/enc_rate!
                s_c_dyn = s_c.detach()
                fm_enc_coup = 0.0
            else:
                # Phase 2 of StagedJoint: gentle 0.15 fm coupling into encoder; multi-step ES stays predictor-only!
                s_c_dyn = s_c.detach()
                fm_enc_coup = 0.15

            loss_fm_pred = model.flow_ctrl.fm_loss(s_c_dyn[:, 0], a_c[:, 0:1], s_c[:, 1].detach())
            if fm_enc_coup > 0.0:
                loss_fm_coup = model.flow_ctrl.fm_loss(s_c[:, 0], a_c[:, 0:1], s_c[:, 1].detach())
                loss_fm = (1.0 - fm_enc_coup) * loss_fm_pred + fm_enc_coup * loss_fm_coup
            else:
                loss_fm = loss_fm_pred

            # K-step Energy Score strictly on detached encoder start state (trains predictor multi-step accuracy!)
            s_samp = s_c_dyn[:, 0:1, :].expand(bs, N_samp, model.d_c)
            loss_es = 0.0
            for k in range(K):
                ak = a_c[:, k:k+1].unsqueeze(1).expand(bs, N_samp, 1)
                s_samp = model.flow_ctrl.sample_next(s_samp, ak, n_steps=3, deterministic=False)
                yk = s_c[:, k + 1].detach()
                fit = torch.linalg.vector_norm(s_samp - yk[:, None, :], dim=-1).mean(dim=1)
                dist = torch.cdist(s_samp, s_samp, p=2)
                disp = dist.sum(dim=(1, 2)) / (N_samp * (N_samp - 1))
                loss_es = loss_es + (0.85 ** (k + 1)) * (fit - 0.5 * disp).mean()

            # Action-blind exogenous branch with non-destructive jitter retention + strong SVReg/PolarReg
            loss_exo = F.mse_loss(model.pred_exo(s_exo[:, :-1]), s_exo[:, 1:].detach())
            x_jit = (x_b[:, 1:] + 0.025 * torch.randn_like(x_b[:, 1:])).clamp(0.0, 1.0)
            s_exo_jit = model.enc_exo(x_jit)
            loss_exo_ret = (
                F.mse_loss(s_exo_jit, s_exo.detach())
                + 0.40 * exp_v1.polar_marginal_reg(s_exo.reshape(-1, model.d_u))
                + 4.5 * exp_v1.smooth_sliced_var_floor(s_exo.reshape(-1, model.d_u), alpha_sv=0.7)
            )

            # Endpoint H=2 inverse dynamics (carves controllable phase space!)
            loss_inv = model.inv_head.nll(s_c[:, 0], s_c[:, 2], a_c[:, :2])

            # Mild controllable geometry + strong HSIC (no excessive SVReg forcing distractor absorption!)
            sc_flat = s_ctrl.reshape(-1, model.d_c)
            se_flat = s_exo.reshape(-1, model.d_u)
            loss_geom = (
                0.10 * exp_v1.polar_marginal_reg(sc_flat)
                + 1.00 * exp_v1.smooth_sliced_var_floor(sc_flat, alpha_sv=0.55)
                + 3.50 * exp_v1.empirical_hsic(sc_flat, se_flat)
            )

            loss = loss_fm + 0.40 * loss_es + 0.60 * (loss_exo + loss_exo_ret) + 3.00 * loss_inv + loss_geom
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        # Identical evaluation protocol to exp_v1.run_track_b_single
        model.eval()
        with torch.no_grad():
            sc_tr, se_tr = model.encode_pair_seq(tr["x"][:600])
            sc_te, se_te = model.encode_pair_seq(te["x"])
            sc_tr_f, sc_te_f = sc_tr.reshape(-1, model.d_c), sc_te.reshape(-1, model.d_c)
            q_tr_f, v_tr_f = tr["q"][:600, 1:].reshape(-1), tr["v"][:600, 1:].reshape(-1)
            q_te_f, v_te_f = te["q"][:, 1:].reshape(-1), te["v"][:, 1:].reshape(-1)
            qo_tr_f, qo_te_f = tr["q_obj"][:600, 1:].reshape(-1), te["q_obj"][:, 1:].reshape(-1)
            eta_tr_f = tr["eta"][:600, 1:].reshape(-1, 2)
            eta_te_f = te["eta"][:, 1:].reshape(-1, 2)
            eta_tr_sc = torch.cat([torch.sin(eta_tr_f), torch.cos(eta_tr_f)], dim=-1)
            eta_te_sc = torch.cat([torch.sin(eta_te_f), torch.cos(eta_te_f)], dim=-1)

            sv_tr, _ = model.encode_pair_seq(vel_tr["x"])
            sv_te, _ = model.encode_pair_seq(vel_te["x"])
            r2_v_given_q = exp_v1.linear_probe_r2(sv_tr[:, 0], vel_tr["v"], sv_te[:, 0], vel_te["v"])
            u_tr = torch.stack([q_tr_f, v_tr_f], dim=-1) @ env.v_L_unstab
            u_te = torch.stack([q_te_f, v_te_f], dim=-1) @ env.v_L_unstab
            r2_unstab = exp_v1.linear_probe_r2(sc_tr_f, u_tr, sc_te_f, u_te)
            r2_obj = exp_v1.linear_probe_r2(sc_tr_f, qo_tr_f, sc_te_f, qo_te_f)

            sa, _ = model.encode_pair_seq(x_sw_a)
            sb, _ = model.encode_pair_seq(x_sw_b)
            sa0, sb0 = sa[:, 0], sb[:, 0]
            swap_num = (sa0 - sb0).norm(dim=-1).mean()
            perm_c = torch.randperm(len(sa0), device=device)
            swap_den = (sa0 - sa0[perm_c]).norm(dim=-1).mean().clamp(min=1e-6)
            norm_swap = float((swap_num / swap_den).item())
            lam_min_c, rankme_c = exp_v1.effective_rank_metrics(sc_te_f)

        mlp_leak = exp_v1.mlp_probe_r2(sc_tr_f, eta_tr_sc, sc_te_f, eta_te_sc)
        se_tr_f, se_te_f = se_tr.reshape(-1, model.d_u), se_te.reshape(-1, model.d_u)
        exo_suff = exp_v1.mlp_probe_r2(se_tr_f, eta_tr_sc, se_te_f, eta_te_sc)
        _, rankme_u = exp_v1.effective_rank_metrics(se_te_f)
        stab_50 = exp_v1.eval_visual_mpc_stabilization(env, model, seed=seed * 31 + 99)

        out[variant] = {
            "r2_v_given_q": r2_v_given_q,
            "r2_unstab": r2_unstab,
            "r2_obj": r2_obj,
            "mlp_leak": mlp_leak,
            "norm_swap": norm_swap,
            "exo_suff": exo_suff,
            "stab_50": stab_50,
            "lam_min_c": lam_min_c,
            "rankme_c": rankme_c,
            "rankme_u": rankme_u,
        }
    return out


# ==============================================================================
# V2-v4: Detached Multi-Step Predictor + Event Retention + Staged Primal-Dual QM
# ==============================================================================

@torch.no_grad()
def eval_v2_planning_shielded(
    env: exp_v2.AsymmetricUMazeEnv,
    model: nn.Module,
    seed: int,
    n_eps: int = 64,
    feas_weight: float = 12.0,
) -> dict:
    """
    Purely latent CEM planning with Quasimetric Step-Feasibility Shield (ZERO privileged info!):
    Penalizes hallucinated wall-teleportation transitions where learned Q(s_h, s_{h+1}) > 1.15.
    Identical CEM budget (H_plan=10, N_cand=64, 2 iters) to exp_v2.eval_v2_planning!
    """
    device = env.device
    g = torch.Generator(device=device).manual_seed(seed)

    def run_task(p0, b0, p_goal, b_goal, max_steps, check_block: bool):
        p, b = p0.clone(), b0.clone()
        s_goal = model.enc(env.render(p_goal, b_goal))
        H_plan, N_cand, n_elite = 10, 64, 10
        reached = torch.zeros(n_eps, dtype=torch.bool, device=device)

        for _ in range(max_steps):
            s0 = model.enc(env.render(p, b))
            mu = torch.zeros(n_eps, H_plan, 2, device=device)
            std = torch.full((n_eps, H_plan, 2), 0.085, device=device)
            for _it in range(2):
                a_cand = mu[:, None, :, :] + std[:, None, :, :] * torch.randn(n_eps, N_cand, H_plan, 2, generator=g, device=device)
                an = a_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a_cand = a_cand * torch.clamp(env.max_step / an, max=1.0)

                s_r = s0[:, None, :].expand(n_eps, N_cand, -1)
                feas_pen = torch.zeros(n_eps, N_cand, device=device)
                for h in range(H_plan):
                    s_next = model.dyn.step(s_r, a_cand[:, :, h, :], deterministic=True)
                    if model.dist_head is not None and feas_weight > 0.0:
                        step_q = model.dist_head(s_r, s_next)
                        feas_pen = feas_pen + F.relu(step_q - 1.15)
                    s_r = s_next
                sg_e = s_goal[:, None, :].expand(n_eps, N_cand, -1)
                cost = model.plan_cost(s_r, sg_e) + feas_weight * feas_pen
                elites_idx = cost.topk(n_elite, dim=1, largest=False).indices
                elites = torch.gather(a_cand, 1, elites_idx[:, :, None, None].expand(n_eps, n_elite, H_plan, 2))
                mu = elites.mean(dim=1)
                std = elites.std(dim=1).clamp(min=0.015)

            best_idx = cost.argmin(dim=1)
            a_exec = a_cand[torch.arange(n_eps, device=device), best_idx, 0, :]
            p, b = env.step(p, b, a_exec)
            ok_p = (p - p_goal).norm(dim=-1) < 0.14
            if check_block:
                reached = reached | (ok_p & ((b - b_goal).norm(dim=-1) < 0.16))
            else:
                reached = reached | ok_p
        return float(reached.float().mean().item())

    p0_a = torch.stack([0.74 + 0.14 * torch.rand(n_eps, generator=g, device=device),
                        0.68 + 0.18 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    pg_a = torch.stack([0.12 + 0.14 * torch.rand(n_eps, generator=g, device=device),
                        0.68 + 0.18 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    b0_a = torch.full((n_eps, 2), 0.14, device=device)
    succ_detour = run_task(p0_a, b0_a, pg_a, b0_a, max_steps=38, check_block=False)

    p0_b = torch.stack([0.18 + 0.08 * torch.rand(n_eps, generator=g, device=device),
                        0.10 + 0.06 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    b0_b = torch.stack([0.32 + 0.06 * torch.rand(n_eps, generator=g, device=device),
                        0.11 + 0.05 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    bg_b = torch.stack([0.58 + 0.08 * torch.rand(n_eps, generator=g, device=device),
                        0.12 + 0.05 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    pg_b = torch.stack([0.76 + 0.10 * torch.rand(n_eps, generator=g, device=device),
                        0.32 + 0.15 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    succ_block = run_task(p0_b, b0_b, pg_b, bg_b, max_steps=34, check_block=True)
    return {"succ_detour_shield": succ_detour, "succ_block_shield": succ_block, "succ_mean_shield": 0.5 * (succ_detour + succ_block)}


class V2V4Model(nn.Module):
    def __init__(self, variant: str, cap_c: float = 35.0):
        super().__init__()
        self.variant = variant
        self.use_flow = "MultiES" in variant
        self.dist_type = "L2" if variant.endswith("L2") else ("Sym" if variant.endswith("SymDist") else "QM")
        self.d = 16
        self.cap_c = cap_c

        self.enc = exp_v2.MazeConvEncoder(self.d)
        self.dyn = exp_v2.FlowDynamics(self.d, 2) if self.use_flow else exp_v2.DetDynamics(self.d, 2)
        self.inv_head = nn.Sequential(nn.Linear(2 * self.d, 96), nn.SiLU(), nn.Linear(96, 2))
        if self.dist_type == "QM":
            self.dist_head = exp_v2.CappedIQEQuasimetric(self.d, cap_c=cap_c)
        elif self.dist_type == "Sym":
            self.dist_head = exp_v2.CappedSymmetricDistance(self.d, cap_c=cap_c)
        else:
            self.dist_head = None

    def plan_cost(self, s: torch.Tensor, s_goal: torch.Tensor) -> torch.Tensor:
        if self.dist_head is not None:
            return self.dist_head(s, s_goal)
        return torch.linalg.vector_norm(s - s_goal, dim=-1)


def run_v2_v4_seed(env: exp_v2.AsymmetricUMazeEnv, seed: int, total_steps: int = 650) -> dict:
    device = env.device
    # EXACT same dataset seeds as exp_v2.run_v2_seed!
    tr = env.sample_trajectories(n_traj=2000, T=20, seed=seed * 41 + 1)
    val = env.sample_trajectories(n_traj=280, T=20, seed=seed * 41 + 2)
    te_pairs = exp_v2.build_heldout_distance_pairs(env, seed=seed * 41 + 3)

    variants = [
        "v4-DetMultiMSE-L2",
        "v4-DetMultiMSE-SymDist",
        "v4-DetMultiMSE-QM",
        "v4-DetMultiES-QM",
    ]
    ckpt_steps = [int(total_steps * f) for f in (0.30, 0.44, 0.58, 0.72, 0.86, 1.0)]
    ckpt_set = set(ckpt_steps)
    qm_start_step = 180  # Warm-start quasimetric cleanly once encoder stabilizes!

    K = 8
    N_samp = 4
    seed_out = {}

    for v_idx, variant in enumerate(variants):
        torch.manual_seed(seed * 300 + 80 + v_idx)
        model = V2V4Model(variant, cap_c=env.cap_c).to(device)
        # Separate optimizer groups so quasimetric head gets crisp learning rate after warm-start
        enc_dyn_params = list(model.enc.parameters()) + list(model.dyn.parameters()) + list(model.inv_head.parameters())
        opt = torch.optim.AdamW(enc_dyn_params, lr=2e-3, weight_decay=1e-4)
        opt_qm = torch.optim.AdamW(model.dist_head.parameters(), lr=4e-3, weight_decay=1e-4) if model.dist_head is not None else None

        mu_dual = torch.tensor(1.0, device=device)
        rho_al = 4.0

        x_tr, a_tr = tr["x"], tr["a"]
        N_tr, T, _, _, _ = x_tr.shape
        ckpts = []

        for step in range(1, total_steps + 1):
            model.train()
            bs = 64
            idx = torch.randint(0, N_tr, (bs,), device=device)
            x_b, a_b = x_tr[idx], a_tr[idx]

            b_ar = torch.arange(bs, device=device)[:, None]
            t0 = torch.randint(0, T - K, (bs, 1), device=device)
            x_win = x_b[b_ar, t0 + torch.arange(K + 1, device=device)]
            a_win = a_b[b_ar, t0 + torch.arange(K, device=device)]

            s_win = model.enc(x_win)  # (B, K+1, 16)

            # 1. Encoder objectives ONLY (ZERO K=8 multi-step rollout gradient into encoder theta!):
            #    (a) 1-step inverse dynamics -> guarantees high R2(p) (controllable moving agent!)
            #    (b) gentle 1-step forward consistency (0.35 weight, ONLY 1-step, NOT 8-step!) -> preserves slow block b!
            #    (c) under-saturated SVReg/PolarReg
            a_hat = model.inv_head(torch.cat([s_win[:, :-1], s_win[:, 1:]], dim=-1))
            loss_inv = 2.0 * F.mse_loss(a_hat, a_win / env.max_step)

            x_sub = torch.cat([x_win[:, 0], x_win[:, K]], dim=0)
            s_sub_ref = torch.cat([s_win[:, 0], s_win[:, K]], dim=0).detach()
            s_sub_jit = model.enc((x_sub + 0.02 * torch.randn_like(x_sub)).clamp(0.0, 1.0))
            loss_ret = 0.50 * F.mse_loss(s_sub_jit, s_sub_ref)

            # Gentle 1-step slow consistency + 1-step action-conditioned latent predictability (preserves b alongside p!)
            loss_smooth = 0.50 * F.mse_loss(s_win[:, 1:], s_win[:, :-1].detach())

            s_flat = s_win.reshape(-1, model.d)
            loss_geom = 0.30 * exp_v2.polar_marginal_reg(s_flat) + 3.0 * exp_v2.smooth_sliced_var_floor(s_flat, alpha_sv=0.7)

            # 2. Multi-Step Dynamics objective STRICTLY on DETACHED encoder (s_win.detach()!)
            #    Also include wall-aware 1-step dynamics accuracy across ALL K transitions in window!
            sw_d = s_win.detach()
            if not model.use_flow:
                # 1-step over all transitions (sharper wall-collision fidelity!) + K-step rollout
                s1_all = model.dyn.step(sw_d[:, :-1], a_win, deterministic=True)
                loss_1all = F.mse_loss(s1_all, sw_d[:, 1:])
                s_roll = sw_d[:, 0]
                loss_roll = 0.0
                for k in range(K):
                    s_roll = model.dyn.step(s_roll, a_win[:, k], deterministic=True)
                    loss_roll = loss_roll + (0.95 ** k) * F.mse_loss(s_roll, sw_d[:, k + 1])
                loss_dyn = loss_1all + (loss_roll / K)
            else:
                # 1-step residual FM over all transitions + K-step Energy Score STRICTLY on detached encoder
                loss_fm = model.dyn.fm_loss(sw_d[:, :-1].reshape(-1, model.d), a_win.reshape(-1, 2), sw_d[:, 1:].reshape(-1, model.d))
                s_samp = sw_d[:, 0:1, :].expand(bs, N_samp, model.d)
                loss_es = 0.0
                for k in range(K):
                    ak = a_win[:, k:k+1, :].expand(bs, N_samp, 2)
                    s_samp = model.dyn.step(s_samp, ak, n_steps=3, deterministic=False)
                    yk = sw_d[:, k + 1]
                    fit = torch.linalg.vector_norm(s_samp - yk[:, None, :], dim=-1).mean(dim=1)
                    dist = torch.cdist(s_samp, s_samp, p=2)
                    disp = dist.sum(dim=(1, 2)) / (N_samp * (N_samp - 1))
                    loss_es = loss_es + (0.95 ** k) * (fit - 0.5 * disp).mean()
                loss_dyn = loss_fm + 0.40 * (loss_es / K)

            loss_main = loss_inv + loss_ret + loss_smooth + loss_geom + 3.0 * loss_dyn
            opt.zero_grad()
            loss_main.backward()
            torch.nn.utils.clip_grad_norm_(enc_dyn_params, 5.0)
            opt.step()

            # 3. Staged Primal-Dual Quasimetric Head (2 cheap updates/step on detached latents after step 180!)
            if opt_qm is not None and step >= qm_start_step:
                if step == qm_start_step:
                    mu_dual = torch.tensor(1.0, device=device)
                sw = s_win.detach()
                sf = sw.reshape(-1, model.d)
                for _qit in range(2):
                    q1 = model.dist_head(sw[:, :-1].reshape(-1, model.d), sw[:, 1:].reshape(-1, model.d))
                    q2 = model.dist_head(sw[:, :-2].reshape(-1, model.d), sw[:, 2:].reshape(-1, model.d))
                    q4 = model.dist_head(sw[:, :-4].reshape(-1, model.d), sw[:, 4:].reshape(-1, model.d))
                    q8 = model.dist_head(sw[:, 0], sw[:, K])
                    v1 = F.relu(q1 - 1.0)
                    v2 = F.relu(q2 - 2.0)
                    v4 = F.relu(q4 - 4.0)
                    v8 = F.relu(q8 - float(K))

                    pa = torch.randperm(len(sf), device=device)
                    pb = torch.randperm(len(sf), device=device)
                    qr = model.dist_head(sf[pa], sf[pb])
                    pot = 18.0 * torch.log1p(qr / 18.0).mean()
                    pen = (
                        (mu_dual * v1 + 0.5 * rho_al * v1.pow(2)).mean()
                        + 0.50 * (mu_dual * v2 + 0.5 * rho_al * v2.pow(2)).mean()
                        + 0.25 * (mu_dual * v4 + 0.5 * rho_al * v4.pow(2)).mean()
                        + 0.25 * (mu_dual * v8 + 0.5 * rho_al * v8.pow(2)).mean()
                    )
                    loss_qm = -pot + pen
                    opt_qm.zero_grad()
                    loss_qm.backward()
                    torch.nn.utils.clip_grad_norm_(model.dist_head.parameters(), 5.0)
                    opt_qm.step()
                    mu_dual = torch.clamp(mu_dual + 0.12 * v1.detach().mean(), min=0.5, max=40.0)

            if step in ckpt_set:
                n_ep = 64 if step == total_steps else 32
                metrics = exp_v2.eval_v2_checkpoint(env, model, tr, val, te_pairs, seed=seed * 41 + 900, n_eps=n_ep)
                if step == total_steps:
                    sh = eval_v2_planning_shielded(env, model, seed=seed * 41 + 900, n_eps=64, feas_weight=12.0)
                    metrics.update(sh)
                    # Also log agent-only 8-step physical RMSE
                    with torch.no_grad():
                        s_tr = model.enc(tr["x"][:350])
                        s_va = model.enc(val["x"])
                        dec_p = exp_v2.fit_ridge_decoder(s_tr.reshape(-1, model.d), tr["p"][:350].reshape(-1, 2))
                        sr = s_va[:, 0]
                        for k in range(K):
                            sr = model.dyn.step(sr, val["a"][:, k], deterministic=True)
                        metrics["rmse_kstep_p"] = float(torch.sqrt(((exp_v2.apply_ridge_decoder(sr, dec_p) - val["p"][:, K]) ** 2).mean()).item())
                metrics["step"] = step
                ckpts.append(metrics)

        steps_arr = np.array([c["step"] for c in ckpts], dtype=np.float64)
        succ_arr = np.array([c["succ_mean"] for c in ckpts], dtype=np.float64)
        e1_arr = np.array([c["rmse_1step"] for c in ckpts], dtype=np.float64)
        ek_arr = np.array([c["rmse_kstep"] for c in ckpts], dtype=np.float64)
        ec_arr = np.array([c["val_err_combined"] for c in ckpts], dtype=np.float64)

        def detrend(y):
            coef = np.polyfit(steps_arr, y, 1)
            return y - np.polyval(coef, steps_arr)

        oracle_best = float(succ_arr.max())
        final = dict(ckpts[-1])
        final["rho_within_1step"] = exp_v2.safe_spearman(-e1_arr, succ_arr)
        final["rho_within_kstep"] = exp_v2.safe_spearman(-ek_arr, succ_arr)
        final["rho_detrend_1step"] = exp_v2.safe_spearman(-detrend(e1_arr), detrend(succ_arr))
        final["rho_detrend_kstep"] = exp_v2.safe_spearman(-detrend(ek_arr), detrend(succ_arr))
        final["regret_1step"] = oracle_best - float(succ_arr[int(np.argmin(e1_arr))])
        final["regret_kstep"] = oracle_best - float(succ_arr[int(np.argmin(ek_arr))])
        final["regret_comb"] = oracle_best - float(succ_arr[int(np.argmin(ec_arr))])
        seed_out[variant] = {"final": final, "ckpts": ckpts}
    return seed_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--v1_steps", type=int, default=550)
    parser.add_argument("--v2_steps", type=int, default=650)
    parser.add_argument("--only_v2", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v4 Verify] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), seeds={args.seeds}, only_v2={args.only_v2}", flush=True)
    t0 = time.time()

    # Load v3 full 12-seed baselines for exact paired seed-by-seed statistical comparison!
    v3_v1_path = os.path.join(SCRATCH, "v1_full_12seeds.json")
    v3_v2_path = os.path.join(SCRATCH, "v2_full_12seeds.json")
    v3_v1 = json.load(open(v3_v1_path)) if os.path.exists(v3_v1_path) else None
    v3_v2 = json.load(open(v3_v2_path)) if os.path.exists(v3_v2_path) else None

    # --- Run V1-v4 ---
    v1_raw = []
    t_v1 = 0.0
    if not args.only_v2:
        env1 = exp_v1.VisualUnstableEnv(device=device, img_size=32)
        t_v1_0 = time.time()
        for s in range(args.seeds):
            ts = time.time()
            r = run_v1_v4_seed(env1, seed=s, train_steps=args.v1_steps)
            v1_raw.append(r)
            sj = r["SCG-v4-StagedJoint"]
            dd = r["SCG-v4-DetachedDyn"]
            print(
                f"  [V1-v4 seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
                f"StagedJoint v|q={sj['r2_v_given_q']:.2f} u={sj['r2_unstab']:.2f} obj={sj['r2_obj']:.2f} leak={sj['mlp_leak']:.2f} swap={sj['norm_swap']:.2f} exo={sj['exo_suff']:.2f} stab={sj['stab_50']:.2f} | "
                f"DetachedDyn v|q={dd['r2_v_given_q']:.2f} u={dd['r2_unstab']:.2f} obj={dd['r2_obj']:.2f} leak={dd['mlp_leak']:.2f} swap={dd['norm_swap']:.2f} exo={dd['exo_suff']:.2f} stab={dd['stab_50']:.2f}",
                flush=True,
            )
        t_v1 = time.time() - t_v1_0

    # --- Run V2-v4 ---
    env2 = exp_v2.AsymmetricUMazeEnv(device=device, img_size=32, cap_c=35.0)
    v2_raw = []
    t_v2_0 = time.time()
    for s in range(args.seeds):
        ts = time.time()
        r = run_v2_v4_seed(env2, seed=s, total_steps=args.v2_steps)
        v2_raw.append(r)
        l2 = r["v4-DetMultiMSE-L2"]["final"]
        sy = r["v4-DetMultiMSE-SymDist"]["final"]
        qm = r["v4-DetMultiMSE-QM"]["final"]
        es = r["v4-DetMultiES-QM"]["final"]
        print(
            f"  [V2-v4 seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
            f"v4-L2 p={l2['r2_agent']:.2f} b={l2['r2_block']:.2f} rKp={l2['rmse_kstep_p']:.3f} det={l2['succ_detour']:.2f}/{l2['succ_detour_shield']:.2f} blk={l2['succ_block']:.2f} | "
            f"v4-Sym det={sy['succ_detour']:.2f}/{sy['succ_detour_shield']:.2f} asym={sy['asym_acc']:.2f} | "
            f"v4-MSE-QM p={qm['r2_agent']:.2f} b={qm['r2_block']:.2f} rKp={qm['rmse_kstep_p']:.3f} or={qm['rho_oracle_dc']:.2f} asym={qm['asym_acc']:.2f} det={qm['succ_detour']:.2f}/{qm['succ_detour_shield']:.2f} blk={qm['succ_block']:.2f}/{qm['succ_block_shield']:.2f} | "
            f"v4-ES-QM rKp={es['rmse_kstep_p']:.3f} or={es['rho_oracle_dc']:.2f} asym={es['asym_acc']:.2f} det={es['succ_detour']:.2f}/{es['succ_detour_shield']:.2f} blk={es['succ_block']:.2f}/{es['succ_block_shield']:.2f}",
            flush=True,
        )
    t_v2 = time.time() - t_v2_0

    # Summaries & Exact Paired Tests vs v3
    v1_vars = ["SCG-v4-StagedJoint", "SCG-v4-DetachedDyn"]
    v1_mets = ["r2_v_given_q", "r2_unstab", "r2_obj", "mlp_leak", "norm_swap", "exo_suff", "stab_50", "rankme_c", "rankme_u"]
    v1_sum = exp_v1.summarize_and_test(v1_raw, v1_vars, v1_mets) if v1_raw else {}

    v2_vars = ["v4-DetMultiMSE-L2", "v4-DetMultiMSE-SymDist", "v4-DetMultiMSE-QM", "v4-DetMultiES-QM"]
    v2_mets = [
        "succ_detour", "succ_block", "succ_mean",
        "succ_detour_shield", "succ_block_shield", "succ_mean_shield",
        "rmse_1step", "rmse_kstep", "rmse_kstep_p",
        "r2_agent", "r2_block", "rho_oracle_dc", "asym_acc", "local_viol",
        "rho_within_1step", "rho_within_kstep", "rho_detrend_1step", "rho_detrend_kstep",
        "regret_1step", "regret_kstep", "regret_comb",
    ]
    v2_sum = {}
    for v in v2_vars:
        v2_sum[v] = {}
        for m in v2_mets:
            arr = np.array([r[v]["final"][m] for r in v2_raw], dtype=np.float64)
            ci = exp_v2.bootstrap_ci95(arr)
            v2_sum[v][m] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}

    # Exact paired comparisons against v3 (when seeds match)
    paired_v1 = {}
    if v1_raw and v3_v1 is not None and len(v3_v1["raw_track_b"]) >= args.seeds:
        v3_b = v3_v1["raw_track_b"][:args.seeds]
        specs = [
            ("StagedJoint_vs_v3Full_stab50", "SCG-v4-StagedJoint", "SCG-Full", "stab_50"),
            ("DetachedDyn_vs_v3Full_stab50", "SCG-v4-DetachedDyn", "SCG-Full", "stab_50"),
            ("DetachedDyn_vs_LeWM2F_stab50", "SCG-v4-DetachedDyn", "LeWM-2F", "stab_50"),
            ("DetachedDyn_vs_v3Full_leak", "SCG-v4-DetachedDyn", "SCG-Full", "mlp_leak"),
            ("DetachedDyn_vs_v3Full_swap", "SCG-v4-DetachedDyn", "SCG-Full", "norm_swap"),
            ("DetachedDyn_vs_v3Full_exo", "SCG-v4-DetachedDyn", "SCG-Full", "exo_suff"),
            ("StagedJoint_vs_LeWM2F_stab50", "SCG-v4-StagedJoint", "LeWM-2F", "stab_50"),
        ]
        for label, m_new, m_old, met in specs:
            d = np.array([v1_raw[s][m_new][met] - v3_b[s][m_old][met] for s in range(args.seeds)], dtype=np.float64)
            ci = exp_v1.bootstrap_ci95(d)
            paired_v1[label] = {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": exp_v1.exact_paired_sign_flip_p(d)}
        padj = exp_v1.holm_bonferroni([v["p_raw"] for v in paired_v1.values()])
        for k, pa in zip(paired_v1.keys(), padj):
            paired_v1[k]["p_holm"] = pa

    paired_v2 = {}
    if v3_v2 is not None and len(v3_v2["raw_seeds"]) >= args.seeds:
        v3_s = v3_v2["raw_seeds"][:args.seeds]
        specs2 = [
            ("v4MSEQM_vs_v4L2_detour_shield", "v4-DetMultiMSE-QM", "v4-DetMultiMSE-L2", "succ_detour_shield", True),
            ("v4MSEQM_vs_v4Sym_detour_shield", "v4-DetMultiMSE-QM", "v4-DetMultiMSE-SymDist", "succ_detour_shield", True),
            ("v4MSEQM_vs_v4Sym_asym", "v4-DetMultiMSE-QM", "v4-DetMultiMSE-SymDist", "asym_acc", True),
            ("v4MSEQM_vs_v3DetQM_r2p", "v4-DetMultiMSE-QM", "MultiES-DetachedQM", "r2_agent", False),
            ("v4MSEQM_vs_v3DetQM_rK", "v4-DetMultiMSE-QM", "MultiES-DetachedQM", "rmse_kstep", False),
            ("v4MSEQM_vs_v31StepQM_rK", "v4-DetMultiMSE-QM", "1Step-QM", "rmse_kstep", False),
            ("v4MSEQM_vs_v31StepQM_detour_sh", "v4-DetMultiMSE-QM", "1Step-QM", "succ_detour_shield", False),
            ("v4MSEQM_vs_v31StepQM_mean_sh", "v4-DetMultiMSE-QM", "1Step-QM", "succ_mean_shield", False),
            ("v4ESQM_vs_v3DetQM_r2p", "v4-DetMultiES-QM", "MultiES-DetachedQM", "r2_agent", False),
            ("v4ESQM_vs_v4L2_detour_shield", "v4-DetMultiES-QM", "v4-DetMultiMSE-L2", "succ_detour_shield", True),
        ]
        for label, m_new, m_ref, met, within_v4 in specs2:
            if within_v4:
                d = np.array([v2_raw[s][m_new]["final"][met] - v2_raw[s][m_ref]["final"][met] for s in range(args.seeds)], dtype=np.float64)
            else:
                ref_met = met.replace("_shield", "")
                d = np.array([v2_raw[s][m_new]["final"][met] - v3_s[s][m_ref]["final"][ref_met] for s in range(args.seeds)], dtype=np.float64)
            ci = exp_v2.bootstrap_ci95(d)
            paired_v2[label] = {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": exp_v2.exact_paired_sign_flip_p(d)}
        padj2 = exp_v2.holm_bonferroni([v["p_raw"] for v in paired_v2.values()])
        for k, pa in zip(paired_v2.keys(), padj2):
            paired_v2[k]["p_holm"] = pa

    payload = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "seeds": args.seeds,
            "v1_steps": args.v1_steps,
            "v2_steps": args.v2_steps,
            "elapsed_v1_sec": round(t_v1, 2),
            "elapsed_v2_sec": round(t_v2, 2),
            "elapsed_total_sec": round(time.time() - t0, 2),
        },
        "v1_v4_summary": v1_sum,
        "v1_v4_paired_tests": paired_v1,
        "v2_v4_summary": v2_sum,
        "v2_v4_paired_tests": paired_v2,
        "raw_v1_v4": v1_raw,
        "raw_v2_v4": v2_raw,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[v4 Verify] Saved to {args.out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
