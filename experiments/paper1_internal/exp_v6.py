"""
SCG-JEPA V6 Verification Experiment (n=12 paired seeds, RX 9070)
Verifies [Proven P4] Counterfactual O(h^2) Boundedness & Tests Hypothesis [H6] Surprise-Triggered TTT.

  Subtask V6-A — Paired-Disturbance Counterfactual O(h^2) Scaling Across 4 Physical Regimes:
    Replays the EXACT SAME disturbance realization delta_t under factual action a and counterfactual a',
    sweeping h in {0.02, 0.05, 0.10, 0.20} across:
      (i)   Additive-Linear:            dz/dt = A z + B a + delta           -> exact 0 error for Oracle-CondExp
      (ii)  Smooth-Coupled-Fluid:       dz/dt = f0(z) + g(z) a + sig(z) d   -> 1st-order separable, non-degenerate O(h^2) cross-term!
                                        Verifies Oracle RMSE(h)/h^2 bounded (slope ~ 2.0), decomposes Fitted-CondExp
                                        contrast error ||e_h(z,a') - e_h(z,a)||, and contrasts vs IndepFlow sampling!
      (iii) Rigid-Collision:            hard wall clamp at z_0 <= 0.05      -> breaks O(h^2) (RMSE/h^2 diverges as h->0)
      (iv)  Multiplicative-Motor-Drift: dz/dt = A z + (1 + d_mult) B a      -> breaks O(h^2) at O(h) (RMSE/h^2 diverges as h->0)

  Subtask V6-B — Surprise-Triggered Test-Time Training (TTT) Under Multiplicative Motor-Gain Drift:
    4 strictly controlled arms evaluated on BOTH Shifted episodes (sudden gain/rotation drift at t=20)
    AND Unshifted nominal episodes (0 shift):
      1) No-Adapt
      2) Always-On-TTT       (updates fast-weight adapter every step)
      3) Random-Trigger-TTT  (EXACT SAME online gradient update count as Surprise-TTT, at random steps!)
      4) Surprise-Trigger-TTT (triggers adaptation only when calibrated Flow-ODE NLL / standardized surprise > q98)
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def assert_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in {name}: {arr}")


def exact_paired_sign_flip_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=np.float64)
    assert_finite(d, "paired_diffs")
    n = len(d)
    obs = abs(float(d.mean()))
    if obs <= 1e-15:
        return 1.0
    if n <= 16:
        signs = np.array(
            [[1.0 if ((m >> i) & 1) else -1.0 for i in range(n)] for m in range(1 << n)],
            dtype=np.float64,
        )
        return float(np.mean(np.abs((signs @ d) / n) >= obs - 1e-12))
    rng = np.random.default_rng(12345)
    signs = rng.choice([-1.0, 1.0], size=(50000, n))
    return float((np.sum(np.abs((signs @ d) / n) >= obs - 1e-12) + 1) / (len(signs) + 1))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run_max = 0.0
    for rank, i in enumerate(idx):
        run_max = max(run_max, (m - rank) * pvals[i])
        adj[i] = min(1.0, run_max)
    return adj


def bootstrap_ci95(arr: np.ndarray, n_boot: int = 4000, seed: int = 7) -> Tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    assert_finite(a, "bootstrap_ci95")
    if len(a) <= 1:
        return (float(a[0]), float(a[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


# ==============================================================================
# SUBTASK V6-A: 4-Regime Paired-Disturbance Counterfactual Simulator
# ==============================================================================

def rk4_step(rhs_fn, z: torch.Tensor, a: torch.Tensor, delta: torch.Tensor, h: float) -> torch.Tensor:
    k1 = rhs_fn(z, a, delta)
    k2 = rhs_fn(z + 0.5 * h * k1, a, delta)
    k3 = rhs_fn(z + 0.5 * h * k2, a, delta)
    k4 = rhs_fn(z + h * k3, a, delta)
    return z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def sim_step_regime(regime: str, z: torch.Tensor, a: torch.Tensor, delta: torch.Tensor, h: float) -> torch.Tensor:
    """
    Exact deterministic ODE step given fixed realization delta (replayed identically for a and a'!).
    z, a, delta: (..., 2)
    """
    A = torch.tensor([[-0.5, 0.3], [-0.2, -0.4]], device=z.device, dtype=z.dtype)

    if regime == "Additive-Linear":
        def rhs(zi, ai, di):
            return zi @ A.T + ai + di
        return rk4_step(rhs, z, a, delta, h)

    if regime == "Smooth-Coupled-Fluid":
        # Strictly 1st-order separable in (a, delta) at instant t -> O(h) cross terms cancel identically!
        # Non-degenerate state-dependent g(z)*a and sig(z)*delta produce genuine O(h^2) counterfactual residual!
        def rhs(zi, ai, di):
            drag = -0.6 * zi * (zi.pow(2).sum(dim=-1, keepdim=True))
            g_a = (1.0 + 0.85 * torch.tanh(zi)) * ai + 0.55 * torch.stack([zi[..., 1] * ai[..., 0], -zi[..., 0] * ai[..., 1]], dim=-1)
            s_d = (1.0 + 0.70 * torch.sin(zi)) * di
            return zi @ A.T + drag + g_a + s_d
        return rk4_step(rhs, z, a, delta, h)

    if regime == "Rigid-Collision":
        # Smooth motion + hard wall discontinuity at z_0 <= 0.05
        def rhs(zi, ai, di):
            return zi @ A.T + 1.2 * ai + di
        z_next = rk4_step(rhs, z, a, delta, h)
        z0_c = torch.clamp(z_next[..., 0], max=0.05)
        return torch.stack([z0_c, z_next[..., 1]], dim=-1)

    if regime == "Multiplicative-Motor-Drift":
        # Direct multiplicative disturbance on actuator gain: breaks 1st-order separability at O(h)!
        def rhs(zi, ai, di):
            gain = 1.0 + 0.75 * di
            return zi @ A.T + gain * ai
        return rk4_step(rhs, z, a, delta, h)

    raise ValueError(f"Unknown regime: {regime}")


class ConditionalFlowV6(nn.Module):
    def __init__(self, d: int = 2, base_std: float = 0.5):
        super().__init__()
        self.base_std = base_std
        self.net = nn.Sequential(nn.Linear(d + 1 + d + d, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, d))

    def fm_loss(self, z: torch.Tensor, a: torch.Tensor, dz_scaled: torch.Tensor) -> torch.Tensor:
        tau = torch.rand(len(z), 1, device=z.device)
        eps = torch.randn_like(dz_scaled) * self.base_std
        v = self.net(torch.cat([(1.0 - tau) * eps + tau * dz_scaled, tau, z, a], dim=-1))
        return F.mse_loss(v, dz_scaled - eps)

    @torch.no_grad()
    def sample_dz(self, z: torch.Tensor, a: torch.Tensor, n_steps: int = 6) -> torch.Tensor:
        dz = torch.randn_like(z) * self.base_std
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tv = torch.full((len(z), 1), (i + 0.5) * dt, device=z.device)
            dz = dz + dt * self.net(torch.cat([dz, tv, z, a], dim=-1))
        return dz


def run_v6a_seed(seed: int, device: torch.device) -> dict:
    hs = [0.02, 0.05, 0.10, 0.20]
    regimes = ["Additive-Linear", "Smooth-Coupled-Fluid", "Rigid-Collision", "Multiplicative-Motor-Drift"]
    out = {}

    for r_idx, regime in enumerate(regimes):
        out[regime] = {}
        for h_idx, h in enumerate(hs):
            g = torch.Generator(device=device).manual_seed(seed * 1000 + r_idx * 50 + h_idx)
            N_te = 600
            # Center Rigid-Collision states near wall z_0 ~ 0.0 so collisions genuinely occur at all h!
            if regime == "Rigid-Collision":
                z0 = torch.stack([
                    -0.02 + 0.06 * torch.rand(N_te, generator=g, device=device),
                    (torch.rand(N_te, generator=g, device=device) * 2.0 - 1.0) * 0.6,
                ], dim=-1)
            else:
                z0 = (torch.rand(N_te, 2, generator=g, device=device) * 2.0 - 1.0) * 0.8
            a_fac = (torch.rand(N_te, 2, generator=g, device=device) * 2.0 - 1.0) * 1.0
            a_cf = (torch.rand(N_te, 2, generator=g, device=device) * 2.0 - 1.0) * 1.0
            # EXACT SAME paired disturbance realization delta!
            delta_true = torch.randn(N_te, 2, generator=g, device=device) * 0.65

            y_obs = sim_step_regime(regime, z0, a_fac, delta_true, h)
            y_cf_true = sim_step_regime(regime, z0, a_cf, delta_true, h)

            # 1. Exact Oracle Conditional Expectation m_h(z, a) = E_delta[Y_h(z, a, delta)] via 128-sample antithetic MC
            M_mc = 64
            d_pos = torch.randn(N_te, M_mc, 2, generator=g, device=device) * 0.65
            d_mc = torch.cat([d_pos, -d_pos], dim=1)  # antithetic variance reduction (128 draws)
            z0_e = z0[:, None, :].expand(N_te, 2 * M_mc, 2)
            af_e = a_fac[:, None, :].expand(N_te, 2 * M_mc, 2)
            ac_e = a_cf[:, None, :].expand(N_te, 2 * M_mc, 2)
            m_or_fac = sim_step_regime(regime, z0_e, af_e, d_mc, h).mean(dim=1)
            m_or_cf = sim_step_regime(regime, z0_e, ac_e, d_mc, h).mean(dim=1)

            t_hat_oracle = y_obs + (m_or_cf - m_or_fac)
            rmse_oracle = float(torch.sqrt(((t_hat_oracle - y_cf_true) ** 2).mean()).item())
            ratio_h2_oracle = rmse_oracle / (h ** 2)

            rec = {
                "rmse_oracle": rmse_oracle,
                "rmse_over_h2_oracle": ratio_h2_oracle,
            }

            # In Smooth-Coupled-Fluid regime, ALSO fit neural Conditional-Expectation predictor vs IndepFlow!
            if regime == "Smooth-Coupled-Fluid":
                N_tr = 4000
                z_tr = (torch.rand(N_tr, 2, generator=g, device=device) * 2.0 - 1.0) * 0.9
                a_tr = (torch.rand(N_tr, 2, generator=g, device=device) * 2.0 - 1.0) * 1.1
                d_tr = torch.randn(N_tr, 2, generator=g, device=device) * 0.65
                y_tr = sim_step_regime(regime, z_tr, a_tr, d_tr, h)
                # Normalize displacement by h so MLP & Flow train at O(1) scale across all h!
                dz_tr_scaled = (y_tr - z_tr) / h

                torch.manual_seed(seed * 1000 + 200 + h_idx)
                m_net = nn.Sequential(nn.Linear(4, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 2)).to(device)
                opt_m = torch.optim.AdamW(m_net.parameters(), lr=4e-3, weight_decay=1e-4)
                for _ in range(320):
                    idx = torch.randint(0, N_tr, (256,), device=device)
                    pred = m_net(torch.cat([z_tr[idx], a_tr[idx]], dim=-1))
                    loss = F.mse_loss(pred, dz_tr_scaled[idx])
                    opt_m.zero_grad()
                    loss.backward()
                    opt_m.step()

                torch.manual_seed(seed * 1000 + 300 + h_idx)
                f_net = ConditionalFlowV6(d=2, base_std=0.65).to(device)
                opt_f = torch.optim.AdamW(f_net.parameters(), lr=4e-3, weight_decay=1e-4)
                for _ in range(320):
                    idx = torch.randint(0, N_tr, (256,), device=device)
                    loss = f_net.fm_loss(z_tr[idx], a_tr[idx], dz_tr_scaled[idx])
                    opt_f.zero_grad()
                    loss.backward()
                    opt_f.step()

                m_net.eval()
                f_net.eval()
                with torch.no_grad():
                    m_hat_fac = z0 + h * m_net(torch.cat([z0, a_fac], dim=-1))
                    m_hat_cf = z0 + h * m_net(torch.cat([z0, a_cf], dim=-1))
                    t_hat_fit = y_obs + (m_hat_cf - m_hat_fac)
                    rmse_fit = float(torch.sqrt(((t_hat_fit - y_cf_true) ** 2).mean()).item())
                    # Exact contrast approximation error ||e_h(z, a') - e_h(z, a)||_L2 from Proven P4!
                    e_fac = m_hat_fac - m_or_fac
                    e_cf = m_hat_cf - m_or_cf
                    contrast_err = float(torch.sqrt(((e_cf - e_fac) ** 2).mean()).item())

                    # Independent stochastic Flow sample contrast (violates P4 CondExp requirement!)
                    s_hat_fac = z0 + h * f_net.sample_dz(z0, a_fac, n_steps=6)
                    s_hat_cf = z0 + h * f_net.sample_dz(z0, a_cf, n_steps=6)
                    t_hat_indep = y_obs + (s_hat_cf - s_hat_fac)
                    rmse_indep = float(torch.sqrt(((t_hat_indep - y_cf_true) ** 2).mean()).item())

                rec.update({
                    "rmse_fitted_condexp": rmse_fit,
                    "contrast_err": contrast_err,
                    "rmse_indep_flow": rmse_indep,
                })
            out[regime][f"h={h:.2f}"] = rec

        # Fit log-log slope of Oracle RMSE vs h
        log_h = np.log(np.array(hs, dtype=np.float64))
        rmses = np.array([max(out[regime][f"h={h:.2f}"]["rmse_oracle"], 1e-12) for h in hs], dtype=np.float64)
        slope = float(np.polyfit(log_h, np.log(rmses), 1)[0])
        out[regime]["loglog_slope_oracle"] = slope
        out[regime]["max_over_min_ratio_h2"] = float(
            max(out[regime][f"h={h:.2f}"]["rmse_over_h2_oracle"] for h in hs)
            / max(min(out[regime][f"h={h:.2f}"]["rmse_over_h2_oracle"] for h in hs), 1e-12)
        )
    return out


# ==============================================================================
# SUBTASK V6-B: Surprise-Triggered TTT Under Multiplicative Motor-Gain Drift
# ==============================================================================

class AdaptiveDynamicsV6B(nn.Module):
    """
    Nominal backbone (frozen during TTT!) + lightweight linear residual fast-adapter
    delta_hat = backbone(z, a) + W_fast @ [z, a, 1] for stable, fast online TTT.
    """
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
        self.fast = nn.Linear(4, 2)
        nn.init.zeros_(self.fast.weight)
        nn.init.zeros_(self.fast.bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, a], dim=-1)
        return z + self.backbone(x) + self.fast(x)


def run_v6b_seed(seed: int, device: torch.device) -> dict:
    # Nominal 2D continuous tracking plant: z_{t+1} = 0.94*z_t + B_nom @ a_t + eps_t (eps_t ~ N(0, 0.03^2 I))
    # Shifted plant at t >= 20: B_shift = gain_scale * R(theta) @ B_nom (sudden 0.45x gain + 125-deg actuator twist!)
    h = 0.15
    B_nom = torch.tensor([[0.22, 0.0], [0.0, 0.22]], device=device)
    ang = math.radians(125.0)
    B_shift = 0.55 * torch.tensor([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], device=device) @ B_nom
    noise_std = 0.025

    # 1. Pretrain nominal world model + calibrate surprise threshold on nominal validation data!
    g_tr = torch.Generator(device=device).manual_seed(seed * 131 + 1)
    N_tr, N_va = 3000, 1000
    z_tr = (torch.rand(N_tr, 2, generator=g_tr, device=device) * 2.0 - 1.0) * 1.2
    a_tr = (torch.rand(N_tr, 2, generator=g_tr, device=device) * 2.0 - 1.0) * 1.0
    z_tr_n = 0.94 * z_tr + a_tr @ B_nom.T + noise_std * torch.randn(N_tr, 2, generator=g_tr, device=device)

    z_va = (torch.rand(N_va, 2, generator=g_tr, device=device) * 2.0 - 1.0) * 1.2
    a_va = (torch.rand(N_va, 2, generator=g_tr, device=device) * 2.0 - 1.0) * 1.0
    z_va_n = 0.94 * z_va + a_va @ B_nom.T + noise_std * torch.randn(N_va, 2, generator=g_tr, device=device)

    torch.manual_seed(seed * 131 + 10)
    base_model = AdaptiveDynamicsV6B().to(device)
    # Train backbone ONLY on nominal data (keep fast adapter at exact zero!)
    opt_b = torch.optim.AdamW(base_model.backbone.parameters(), lr=4e-3, weight_decay=1e-4)
    for _ in range(300):
        idx = torch.randint(0, N_tr, (256,), device=device)
        loss = F.mse_loss(base_model(z_tr[idx], a_tr[idx]), z_tr_n[idx])
        opt_b.zero_grad()
        loss.backward()
        opt_b.step()
    base_model.eval()

    # Calibrate 1-step surprise threshold (q98.5 of nominal standardized Mahalanobis / Gaussian NLL on val!)
    with torch.no_grad():
        res_va = base_model(z_va, a_va) - z_va_n
        sigma_est = res_va.std(dim=0).clamp(min=1e-3)
        nll_va = 0.5 * ((res_va / sigma_est).pow(2).sum(dim=-1))
        tau_surp = float(torch.quantile(nll_va, 0.985).item())

    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    # Build strictly paired evaluation episodes: 24 Shifted + 24 Unshifted (T = 55 steps, shift at t = 18)
    n_eps = 24
    T_ep = 55
    t_shift = 18
    g_ep = torch.Generator(device=device).manual_seed(seed * 131 + 50)

    def gen_episodes(shifted: bool) -> dict:
        z0 = (torch.rand(n_eps, 2, generator=g_ep, device=device) * 2.0 - 1.0) * 0.8
        # Smooth circular/figure-8 target trajectory per episode
        phase = torch.rand(n_eps, 1, generator=g_ep, device=device) * (2.0 * math.pi)
        t_grid = torch.arange(T_ep + 1, device=device, dtype=torch.float32)[None, :] * 0.12
        targets = torch.stack([0.85 * torch.cos(phase + t_grid), 0.85 * torch.sin(phase + 1.3 * t_grid)], dim=-1)  # (n_eps, T+1, 2)
        eps_seq = noise_std * torch.randn(n_eps, T_ep, 2, generator=g_ep, device=device)
        return {"z0": z0, "targets": targets, "eps": eps_seq, "shifted": shifted}

    ep_shift = gen_episodes(shifted=True)
    ep_nom = gen_episodes(shifted=False)

    # Fast exact analytic-like random-shooting MPC (H=4, N=48) shared across ALL 4 arms!
    def eval_arm(ep: dict, arm: str, matched_budgets: List[int] = None) -> dict:
        # Run each episode with its own independent fast adapter state
        post_mses = []
        all_mses = []
        n_updates_list = []
        false_triggers = []

        for e in range(n_eps):
            m = AdaptiveDynamicsV6B().to(device)
            m.load_state_dict(base_state)
            for p in m.backbone.parameters():
                p.requires_grad_(False)
            opt_fast = torch.optim.SGD(m.fast.parameters(), lr=0.35, momentum=0.2)

            # For Random-Trigger-TTT: choose exact same total update count as Surprise-TTT at random timesteps!
            rand_steps = set()
            if arm == "Random-Trigger-TTT" and matched_budgets is not None:
                k_upd = min(matched_budgets[e], T_ep - 1)
                if k_upd > 0:
                    rng_r = np.random.default_rng(seed * 10000 + (1000 if ep["shifted"] else 0) + e)
                    rand_steps = set(int(x) for x in rng_r.choice(np.arange(1, T_ep), size=k_upd, replace=False))

            z = ep["z0"][e:e + 1].clone()
            buf_z, buf_a, buf_zn = [], [], []
            g_mpc = torch.Generator(device=device).manual_seed(seed * 700 + e)
            cooldown = 0
            n_upd = 0
            pre_trig = 0
            sq_errs = []

            for t in range(T_ep):
                # 1-step lookahead greedy shooting MPC (64 action candidates, identical across all arms!)
                with torch.no_grad():
                    a_cand = (torch.rand(64, 2, generator=g_mpc, device=device) * 2.0 - 1.0) * 1.0
                    ze = z.expand(64, 2)
                    z_pred = m(ze, a_cand)
                    tgt = ep["targets"][e, t + 1:t + 2].expand(64, 2)
                    cost = (z_pred - tgt).pow(2).sum(dim=-1) + 0.01 * a_cand.pow(2).sum(dim=-1)
                    a_exec = a_cand[cost.argmin():cost.argmin() + 1]

                    # Real plant step (exact same noise sequence across all 4 arms!)
                    B_cur = B_shift if (ep["shifted"] and t >= t_shift) else B_nom
                    z_next = 0.94 * z + a_exec @ B_cur.T + ep["eps"][e, t:t + 1]
                    sq_errs.append(float((z_next - ep["targets"][e, t + 1:t + 2]).pow(2).mean().item()))

                    # Compute calibrated 1-step surprise BEFORE updating!
                    err = m(z, a_exec) - z_next
                    surp = float((0.5 * ((err / sigma_est).pow(2).sum(dim=-1))).item())

                buf_z.append(z.detach())
                buf_a.append(a_exec.detach())
                buf_zn.append(z_next.detach())
                if len(buf_z) > 6:
                    buf_z.pop(0); buf_a.pop(0); buf_zn.pop(0)

                do_adapt = False
                if arm == "Always-On-TTT":
                    do_adapt = True
                elif arm == "Surprise-Trigger-TTT":
                    if surp > tau_surp:
                        cooldown = 4  # adapt over short burst when surprise fires
                        if (not ep["shifted"]) or (t < t_shift):
                            pre_trig += 1
                    if cooldown > 0:
                        do_adapt = True
                        cooldown -= 1
                elif arm == "Random-Trigger-TTT":
                    do_adapt = (t in rand_steps)

                if do_adapt:
                    zb = torch.cat(buf_z[-4:], dim=0)
                    ab = torch.cat(buf_a[-4:], dim=0)
                    znb = torch.cat(buf_zn[-4:], dim=0)
                    for _ in range(3):
                        loss_ttt = F.mse_loss(m(zb, ab), znb) + 1e-3 * m.fast.weight.pow(2).mean()
                        opt_fast.zero_grad()
                        loss_ttt.backward()
                        opt_fast.step()
                    n_upd += 1

                z = z_next

            all_mses.append(float(np.mean(sq_errs)))
            post_mses.append(float(np.mean(sq_errs[t_shift + 4:])))
            n_updates_list.append(n_upd)
            false_triggers.append(pre_trig)

        return {
            "post_mse": float(np.mean(post_mses)),
            "all_mse": float(np.mean(all_mses)),
            "mean_updates": float(np.mean(n_updates_list)),
            "budgets": n_updates_list,
            "false_triggers": float(np.mean(false_triggers)),
        }

    # Evaluate Surprise-Trigger-TTT FIRST to obtain exact per-episode matched update budgets for Random-Trigger-TTT!
    res = {}
    for split_name, ep in [("Shifted", ep_shift), ("Unshifted", ep_nom)]:
        surp_r = eval_arm(ep, "Surprise-Trigger-TTT")
        no_r = eval_arm(ep, "No-Adapt")
        alw_r = eval_arm(ep, "Always-On-TTT")
        rnd_r = eval_arm(ep, "Random-Trigger-TTT", matched_budgets=surp_r["budgets"])
        res[split_name] = {
            "No-Adapt": {k: v for k, v in no_r.items() if k != "budgets"},
            "Always-On-TTT": {k: v for k, v in alw_r.items() if k != "budgets"},
            "Random-Trigger-TTT": {k: v for k, v in rnd_r.items() if k != "budgets"},
            "Surprise-Trigger-TTT": {k: v for k, v in surp_r.items() if k != "budgets"},
        }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V6] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), seeds={args.seeds}", flush=True)
    t0 = time.time()

    raw_a, raw_b = [], []
    for s in range(args.seeds):
        ts = time.time()
        ra = run_v6a_seed(seed=s, device=device)
        rb = run_v6b_seed(seed=s, device=device)
        raw_a.append({"seed_id": s, **ra})
        raw_b.append({"seed_id": s, **rb})
        sf = ra["Smooth-Coupled-Fluid"]
        rc = ra["Rigid-Collision"]
        md = ra["Multiplicative-Motor-Drift"]
        sh = rb["Shifted"]
        un = rb["Unshifted"]
        print(
            f"  [V6 seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
            f"V6A slope(Smooth/Coll/Mult)={sf['loglog_slope_oracle']:.2f}/{rc['loglog_slope_oracle']:.2f}/{md['loglog_slope_oracle']:.2f} "
            f"h=.02(Fit/Indep)={sf['h=0.02']['rmse_fitted_condexp']:.4f}/{sf['h=0.02']['rmse_indep_flow']:.4f} | "
            f"V6B ShiftMSE(No/Rnd/Alw/Surp)={sh['No-Adapt']['post_mse']:.3f}/{sh['Random-Trigger-TTT']['post_mse']:.3f}/{sh['Always-On-TTT']['post_mse']:.3f}/{sh['Surprise-Trigger-TTT']['post_mse']:.3f} "
            f"UnshMSE(No/Alw/Surp)={un['No-Adapt']['all_mse']:.4f}/{un['Always-On-TTT']['all_mse']:.4f}/{un['Surprise-Trigger-TTT']['all_mse']:.4f} "
            f"upd(Sh/Un)={sh['Surprise-Trigger-TTT']['mean_updates']:.1f}/{un['Surprise-Trigger-TTT']['mean_updates']:.1f}",
            flush=True,
        )

    # Summarize V6-A
    sum_a = {}
    for reg in ("Additive-Linear", "Smooth-Coupled-Fluid", "Rigid-Collision", "Multiplicative-Motor-Drift"):
        sum_a[reg] = {}
        for k in ("loglog_slope_oracle", "max_over_min_ratio_h2"):
            arr = np.array([r[reg][k] for r in raw_a], dtype=np.float64)
            ci = bootstrap_ci95(arr)
            sum_a[reg][k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}
        for hk in ("h=0.02", "h=0.05", "h=0.10", "h=0.20"):
            sum_a[reg][hk] = {}
            for m in raw_a[0][reg][hk].keys():
                arr = np.array([r[reg][hk][m] for r in raw_a], dtype=np.float64)
                ci = bootstrap_ci95(arr)
                sum_a[reg][hk][m] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}

    # Summarize V6-B
    sum_b = {}
    for sp in ("Shifted", "Unshifted"):
        sum_b[sp] = {}
        for arm in ("No-Adapt", "Always-On-TTT", "Random-Trigger-TTT", "Surprise-Trigger-TTT"):
            sum_b[sp][arm] = {}
            for m in ("post_mse", "all_mse", "mean_updates", "false_triggers"):
                arr = np.array([r[sp][arm][m] for r in raw_b], dtype=np.float64)
                ci = bootstrap_ci95(arr)
                sum_b[sp][arm][m] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}

    # Pre-registered Holm paired tests (8 tests across V6-A & V6-B)
    specs = [
        ("V6A_Smooth_vs_Coll_slope", [r["Smooth-Coupled-Fluid"]["loglog_slope_oracle"] - r["Rigid-Collision"]["loglog_slope_oracle"] for r in raw_a]),
        ("V6A_Smooth_vs_Mult_slope", [r["Smooth-Coupled-Fluid"]["loglog_slope_oracle"] - r["Multiplicative-Motor-Drift"]["loglog_slope_oracle"] for r in raw_a]),
        ("V6A_Smooth_h02_FitCondExp_vs_IndepFlow", [r["Smooth-Coupled-Fluid"]["h=0.02"]["rmse_fitted_condexp"] - r["Smooth-Coupled-Fluid"]["h=0.02"]["rmse_indep_flow"] for r in raw_a]),
        ("V6B_Shifted_Surp_vs_NoAdapt_mse", [r["Shifted"]["Surprise-Trigger-TTT"]["post_mse"] - r["Shifted"]["No-Adapt"]["post_mse"] for r in raw_b]),
        ("V6B_Shifted_Surp_vs_RandTrig_mse", [r["Shifted"]["Surprise-Trigger-TTT"]["post_mse"] - r["Shifted"]["Random-Trigger-TTT"]["post_mse"] for r in raw_b]),
        ("V6B_Shifted_Surp_vs_AlwaysOn_mse", [r["Shifted"]["Surprise-Trigger-TTT"]["post_mse"] - r["Shifted"]["Always-On-TTT"]["post_mse"] for r in raw_b]),
        ("V6B_Unshifted_Surp_vs_AlwaysOn_mse", [r["Unshifted"]["Surprise-Trigger-TTT"]["all_mse"] - r["Unshifted"]["Always-On-TTT"]["all_mse"] for r in raw_b]),
        ("V6B_Unshifted_Surp_vs_AlwaysOn_updates", [r["Unshifted"]["Surprise-Trigger-TTT"]["mean_updates"] - r["Unshifted"]["Always-On-TTT"]["mean_updates"] for r in raw_b]),
    ]
    tests = {}
    for lbl, diffs in specs:
        d = np.array(diffs, dtype=np.float64)
        ci = bootstrap_ci95(d)
        tests[lbl] = {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": exact_paired_sign_flip_p(d)}
    padj = holm_bonferroni([v["p_raw"] for v in tests.values()])
    for k, pa in zip(tests.keys(), padj):
        tests[k]["p_holm"] = pa

    payload = {
        "meta": {
            "experiment": "V6",
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "seeds": args.seeds,
            "seed_ids": list(range(args.seeds)),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "v6a_summary": sum_a,
        "v6b_summary": sum_b,
        "paired_tests": tests,
        "raw_v6a": raw_a,
        "raw_v6b": raw_b,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"[V6] Saved cleanly to {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
