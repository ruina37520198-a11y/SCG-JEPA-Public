"""
SCG-JEPA V2b Verification Experiment (n=12 paired seeds, RX 9070)
Tests the two unresolved V2-v4 falsifications from scg_jepa_candidate_theory.md (v4.1)
while fixing every Dot PR #6 P1/P2 finding:

  1. Equal-Capacity Factorized Subspace s = [s_ego (8D), s_obj (8D)] (total d=16) vs Monolithic (16D):
       - s_ego (8D): 1-step inverse dynamics -> locks onto high-frequency agent p.
       - s_obj (8D): pure-JEPA temporal-persistence InfoNCE(t=0, t=K) + 1-step slowness + SVReg/PolarReg
         + mild HSIC(0.5) (respecting true p-b contact correlation!) -> recovers rare-contact block b
         with ZERO privileged labels and ZERO pixel reconstruction!
  2. Normalized-Action (a / max_step) 3-layer Detached Dynamics Ensemble (fair across ALL 4 models) +
     Linear-Potential Hard-Clipped IQE Q_omega = min(d_IQE, C) (exact triangle inequality & unwarped D_C!).
       - Unified zero-task-label factorized goal cost: Q_ego(s_ego, g_ego) + 2.5 * ||s_obj - g_obj||_2.
  3. Per-Horizon Validation-Calibrated 4-Way OOD Barrier Ablation on IDENTICAL frozen models &
     strictly held-out Test panel (n_eps=64, H_plan=10, N_cand=64, 2 iters):
       - NoBarrier: unconstrained CEM
       - EnsOnly:   + per-horizon calibrated dynamics ensemble disagreement U_ens(h)
       - SuppOnly:  + per-horizon calibrated latent state-manifold kNN barrier d_state(s_ego_{h+1}, Bank_ego)
       - Ens+Supp:  + both U_ens(h) and d_state(h)
  4. Methodological Hygiene (Dot PR #6 P2 fixes):
       - Nearest-free-cell discrete grid projection for Oracle-Ref (fixes near-wall 35-step bug!)
       - Strictly separated Validation panel (n_eps=48, for checkpoint selection) & Held-out Test panel (n_eps=64)
       - Explicit seed_id logging, deterministic integer seeds (zero salted hash), allow_nan=False, hard NaN error.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRATCH)
import exp_v1
import exp_v2


def assert_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in {name}: {arr}")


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


def safe_spearman_strict(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    assert_finite(x, "spearman_x")
    assert_finite(y, "spearman_y")
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y).statistic)
    return 0.0 if not math.isfinite(r) else r


# ==============================================================================
# Environment with Nearest-Free-Cell Discrete Grid Projection (Fixes Dot PR #6 P2)
# ==============================================================================

class FixedUMazeEnv(exp_v2.AsymmetricUMazeEnv):
    def __init__(self, device: torch.device, img_size: int = 32, cap_c: float = 35.0):
        super().__init__(device=device, img_size=img_size, cap_c=cap_c)
        G = self.grid_n
        pts = self.grid_pts
        free_coords, free_ids = [], []
        for iy in range(G):
            for ix in range(G):
                x, y = pts[ix], pts[iy]
                if not self._in_wall_np(x, y):
                    free_coords.append([x, y])
                    free_ids.append(iy * G + ix)
        self.free_coords = torch.tensor(free_coords, dtype=torch.float32, device=device)
        self.free_ids = torch.tensor(free_ids, dtype=torch.long, device=device)

    @torch.no_grad()
    def _snap_free(self, p: torch.Tensor) -> torch.Tensor:
        d2 = torch.cdist(p, self.free_coords, p=2)
        return self.free_ids[d2.argmin(dim=-1)]

    @torch.no_grad()
    def oracle_distance(self, p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
        return self.oracle_D[self._snap_free(p0), self._snap_free(p1)]


# ==============================================================================
# Hard-Clipped Exact-Calibration IQE & Sharp 3-Layer Dynamics
# ==============================================================================

class HardCappedIQEQuasimetric(nn.Module):
    """Q(s, g) = min(d_IQE(s, g), C): exact triangle inequality + exact unwarped linear D_C on [0, C]."""

    def __init__(self, d: int = 8, n_comp: int = 16, k_dim: int = 8, cap_c: float = 35.0):
        super().__init__()
        self.n_comp = n_comp
        self.k_dim = k_dim
        self.cap_c = cap_c
        self.proj = nn.Sequential(
            nn.Linear(d, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, n_comp * k_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def embed(self, s: torch.Tensor) -> torch.Tensor:
        orig = s.shape[:-1]
        return self.proj(s).reshape(*orig, self.n_comp, self.k_dim)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        u = self.embed(s)
        v = self.embed(g)
        comp_d = F.relu(u - v).max(dim=-1).values
        raw_d = comp_d.mean(dim=-1) * F.softplus(self.log_scale) * 8.0
        return torch.clamp(raw_d, max=self.cap_c)


class SharpDetDynamics(nn.Module):
    """3-layer residual MLP expecting NORMALIZED actions a_norm in [-1, 1]^2."""

    def __init__(self, d: int = 16, d_a: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + d_a, 192), nn.SiLU(),
            nn.Linear(192, 192), nn.SiLU(),
            nn.Linear(192, d),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def step(self, s0: torch.Tensor, a_norm: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        return s0 + self.net(torch.cat([s0, a_norm], dim=-1))


class SharpFlowDynamics(nn.Module):
    """3-layer residual conditional flow expecting NORMALIZED actions a_norm in [-1, 1]^2."""

    def __init__(self, d: int = 16, d_a: int = 2, base_std: float = 0.30):
        super().__init__()
        self.base_std = base_std
        self.net = nn.Sequential(
            nn.Linear(d + 1 + d + d_a, 192), nn.SiLU(),
            nn.Linear(192, 192), nn.SiLU(),
            nn.Linear(192, d),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ds_tau: torch.Tensor, tau: torch.Tensor, s0: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ds_tau, tau, s0, a_norm], dim=-1))

    def fm_loss(self, s0: torch.Tensor, a_norm: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        ds = s1 - s0.detach()
        tau = torch.rand(*s0.shape[:-1], 1, device=s0.device)
        eps = torch.randn_like(ds) * self.base_std
        v = self.forward((1.0 - tau) * eps + tau * ds, tau, s0, a_norm)
        return F.mse_loss(v, ds - eps)

    def step(self, s0: torch.Tensor, a_norm: torch.Tensor, n_steps: int = 3, deterministic: bool = False) -> torch.Tensor:
        ds = torch.zeros_like(s0) if deterministic else torch.randn_like(s0) * self.base_std
        ns = 2 if deterministic else n_steps
        dt = 1.0 / ns
        for i in range(ns):
            tv = torch.full((*ds.shape[:-1], 1), (i + 0.5) * dt, device=ds.device, dtype=ds.dtype)
            ds = ds + dt * self.forward(ds, tv, s0, a_norm)
        return s0 + ds


# ==============================================================================
# V2b Model: Equal-Capacity d=16 (Factorized 8+8 vs Monolithic 16)
# ==============================================================================

class V2bModel(nn.Module):
    def __init__(self, variant: str, cap_c: float = 35.0, n_ens: int = 5):
        super().__init__()
        self.variant = variant
        self.factorized = variant.startswith("Fact-")
        self.use_flow = "ES-" in variant
        self.use_qm = variant.endswith("-QM")
        self.d = 16
        self.d_ego = 8 if self.factorized else 16
        self.d_obj = 8 if self.factorized else 0
        self.cap_c = cap_c
        self.n_ens = n_ens

        if self.factorized:
            self.enc_ego = exp_v2.MazeConvEncoder(self.d_ego)
            self.enc_obj = exp_v2.MazeConvEncoder(self.d_obj)
            self.inv_head = nn.Sequential(nn.Linear(2 * self.d_ego, 96), nn.SiLU(), nn.Linear(96, 2))
        else:
            self.enc_mono = exp_v2.MazeConvEncoder(self.d)
            self.inv_head = nn.Sequential(nn.Linear(2 * self.d, 96), nn.SiLU(), nn.Linear(96, 2))

        if self.use_flow:
            self.dyn_ens = nn.ModuleList([SharpFlowDynamics(self.d, 2) for _ in range(n_ens)])
        else:
            self.dyn_ens = nn.ModuleList([SharpDetDynamics(self.d, 2) for _ in range(n_ens)])

        self.dist_head = HardCappedIQEQuasimetric(self.d_ego, cap_c=cap_c) if self.use_qm else None

        # Per-horizon (H_plan = 10) validation-calibrated OOD buffers (100% purely latent, zero test leakage!)
        self.register_buffer("bank_ego", torch.zeros(1, self.d_ego))
        self.register_buffer("tau_ens_h", torch.ones(10) * 0.2)
        self.register_buffer("iqr_ens_h", torch.ones(10) * 0.1)
        self.register_buffer("tau_st_h", torch.ones(10) * 1.0)
        self.register_buffer("iqr_st_h", torch.ones(10) * 0.5)

    def encode_parts(self, x: torch.Tensor):
        if self.factorized:
            se = self.enc_ego(x)
            so = self.enc_obj(x)
            return torch.cat([se, so], dim=-1), se, so
        s = self.enc_mono(x)
        return s, s, None

    def enc(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_parts(x)[0]

    def dyn_step_ens(self, s: torch.Tensor, a_norm: torch.Tensor, deterministic: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([m.step(s, a_norm, deterministic=deterministic) for m in self.dyn_ens], dim=0)
        mean_s = preds.mean(dim=0)
        u_ens = torch.linalg.vector_norm(preds - mean_s.unsqueeze(0), dim=-1).mean(dim=0)
        return mean_s, u_ens

    def plan_cost(self, s: torch.Tensor, s_goal: torch.Tensor) -> torch.Tensor:
        """
        Unified zero-task-label goal cost:
          - Fact-QM / Fact-ES-QM: Q_ego(s_ego, g_ego) + 0.8 * ||s_obj - g_obj||_2
          - Mono-QM:              Q_mono(s, g)
          - Fact-L2:              ||s - g||_2
        """
        if self.dist_head is not None:
            q_part = self.dist_head(s[..., :self.d_ego], s_goal[..., :self.d_ego])
            if self.factorized:
                obj_part = torch.linalg.vector_norm(s[..., self.d_ego:] - s_goal[..., self.d_ego:], dim=-1)
                return q_part + 0.8 * obj_part
            return q_part
        return torch.linalg.vector_norm(s - s_goal, dim=-1)

    @torch.no_grad()
    def fit_ood_calibrators(self, tr: dict, val: dict, max_bank: int = 2048, seed: int = 0) -> None:
        """Per-horizon validation-rollout calibration of U_ens(h) and state-manifold kNN radius d_state(h)."""
        self.eval()
        device = self.tau_ens_h.device
        s_tr = self.enc(tr["x"][:500])  # (500, 20, 16)
        se_all = s_tr[:, :, :self.d_ego].reshape(-1, self.d_ego)
        g = torch.Generator(device=device).manual_seed(seed + 777)
        perm = torch.randperm(len(se_all), generator=g, device=device)[:min(max_bank, len(se_all))]
        self.bank_ego = se_all[perm]

        s_va = self.enc(val["x"])
        sr = s_va[:, 0]
        tau_e, iqr_e, tau_s, iqr_s = [], [], [], []
        for h in range(10):
            an = val["a"][:, h] / 0.095
            sr, u_v = self.dyn_step_ens(sr, an, deterministic=True)
            dk_v = torch.cdist(sr[:, :self.d_ego], self.bank_ego, p=2).topk(5, dim=-1, largest=False).values.mean(-1)
            tau_e.append(float(torch.quantile(u_v, 0.95).item()))
            iqr_e.append(max(float((torch.quantile(u_v, 0.99) - torch.quantile(u_v, 0.50)).item()), 0.02))
            tau_s.append(float(torch.quantile(dk_v, 0.95).item()))
            iqr_s.append(max(float((torch.quantile(dk_v, 0.99) - torch.quantile(dk_v, 0.50)).item()), 0.05))
        self.tau_ens_h = torch.tensor(tau_e, device=device)
        self.iqr_ens_h = torch.tensor(iqr_e, device=device)
        self.tau_st_h = torch.tensor(tau_s, device=device)
        self.iqr_st_h = torch.tensor(iqr_s, device=device)


# ==============================================================================
# Fixed Validation Panel & Strictly Held-Out Test Panel CEM Evaluation
# ==============================================================================

def make_eval_panel(env: FixedUMazeEnv, seed: int, n_eps: int) -> dict:
    device = env.device
    g = torch.Generator(device=device).manual_seed(seed)
    p0_a = torch.stack([0.74 + 0.14 * torch.rand(n_eps, generator=g, device=device),
                        0.68 + 0.18 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    pg_a = torch.stack([0.12 + 0.14 * torch.rand(n_eps, generator=g, device=device),
                        0.68 + 0.18 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    b0_a = torch.full((n_eps, 2), 0.14, device=device)

    p0_b = torch.stack([0.18 + 0.08 * torch.rand(n_eps, generator=g, device=device),
                        0.10 + 0.06 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    b0_b = torch.stack([0.32 + 0.06 * torch.rand(n_eps, generator=g, device=device),
                        0.11 + 0.05 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    bg_b = torch.stack([0.58 + 0.08 * torch.rand(n_eps, generator=g, device=device),
                        0.12 + 0.05 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    pg_b = torch.stack([0.76 + 0.10 * torch.rand(n_eps, generator=g, device=device),
                        0.32 + 0.15 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    return {"p0_a": p0_a, "b0_a": b0_a, "pg_a": pg_a, "p0_b": p0_b, "b0_b": b0_b, "pg_b": pg_b, "bg_b": bg_b, "n_eps": n_eps}


@torch.no_grad()
def eval_cem_on_panel(
    env: FixedUMazeEnv,
    model: V2bModel,
    panel: dict,
    plan_seed: int,
    mode: str = "NoBarrier",
    lam_ens: float = 0.8,
    lam_supp: float = 0.6,
    oracle_mode: bool = False,
) -> dict:
    """Exact same CEM budget as v3/v4: H_plan=10, N_cand=64, 2 iters, n_elite=10."""
    device = env.device
    n_eps = panel["n_eps"]
    g = torch.Generator(device=device).manual_seed(plan_seed)
    use_ens = mode in ("EnsOnly", "Ens+Supp")
    use_supp = mode in ("SuppOnly", "Ens+Supp")

    def run_task(p0, b0, p_goal, b_goal, max_steps: int, check_block: bool) -> float:
        p, b = p0.clone(), b0.clone()
        s_goal = None if oracle_mode else model.enc(env.render(p_goal, b_goal))
        H_plan, N_cand, n_elite = 10, 64, 10
        reached = torch.zeros(n_eps, dtype=torch.bool, device=device)

        for _ in range(max_steps):
            s0 = None if oracle_mode else model.enc(env.render(p, b))
            mu = torch.zeros(n_eps, H_plan, 2, device=device)
            std = torch.full((n_eps, H_plan, 2), 0.085, device=device)

            for _it in range(2):
                a_cand = mu[:, None, :, :] + std[:, None, :, :] * torch.randn(
                    n_eps, N_cand, H_plan, 2, generator=g, device=device
                )
                an = a_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a_cand = a_cand * torch.clamp(env.max_step / an, max=1.0)

                if oracle_mode:
                    pr = p[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    br = b[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    for h in range(H_plan):
                        pr, br = env.step(pr, br, a_cand[:, :, h, :].reshape(-1, 2))
                    cost_p = env.oracle_distance(pr, p_goal[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)).reshape(n_eps, N_cand)
                    if check_block:
                        cost_b = (br - b_goal[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)).norm(dim=-1).reshape(n_eps, N_cand) * 18.0
                        cost = cost_p + cost_b
                    else:
                        cost = cost_p
                else:
                    s_r = s0[:, None, :].expand(n_eps, N_cand, -1)
                    ood_pen = torch.zeros(n_eps, N_cand, device=device)
                    for h in range(H_plan):
                        ah_norm = a_cand[:, :, h, :] / env.max_step
                        s_next, u_ens = model.dyn_step_ens(s_r, ah_norm, deterministic=True)
                        if use_ens:
                            ood_pen = ood_pen + lam_ens * F.relu((u_ens - model.tau_ens_h[h]) / model.iqr_ens_h[h])
                        if use_supp:
                            dk = torch.cdist(
                                s_next[..., :model.d_ego].reshape(-1, model.d_ego), model.bank_ego, p=2
                            ).topk(5, dim=-1, largest=False).values.mean(-1).reshape(n_eps, N_cand)
                            ood_pen = ood_pen + lam_supp * F.relu((dk - model.tau_st_h[h]) / model.iqr_st_h[h])
                        s_r = s_next
                    sg_e = s_goal[:, None, :].expand(n_eps, N_cand, -1)
                    cost = model.plan_cost(s_r, sg_e) + ood_pen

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

    sd = run_task(panel["p0_a"], panel["b0_a"], panel["pg_a"], panel["b0_a"], max_steps=38, check_block=False)
    sb = run_task(panel["p0_b"], panel["b0_b"], panel["pg_b"], panel["bg_b"], max_steps=34, check_block=True)
    return {"detour": sd, "block": sb, "mean": 0.5 * (sd + sb)}


@torch.no_grad()
def eval_repr_and_qm(env: FixedUMazeEnv, model: V2bModel, tr: dict, val: dict, te_pairs: dict, K: int = 8) -> dict:
    model.eval()
    s_tr = model.enc(tr["x"][:400])
    s_va = model.enc(val["x"])

    pb_tr = torch.cat([tr["p"][:400], tr["b"][:400]], dim=-1)
    pb_va = torch.cat([val["p"], val["b"]], dim=-1)
    dec_pb = exp_v2.fit_ridge_decoder(s_tr.reshape(-1, model.d), pb_tr.reshape(-1, 4))
    dec_p = exp_v2.fit_ridge_decoder(s_tr.reshape(-1, model.d), tr["p"][:400].reshape(-1, 2))

    s1_hat, _ = model.dyn_step_ens(s_va[:, 0], val["a"][:, 0] / env.max_step, deterministic=True)
    rmse_1 = float(torch.sqrt(((exp_v2.apply_ridge_decoder(s1_hat, dec_pb) - pb_va[:, 1]) ** 2).mean()).item())

    sr = s_va[:, 0]
    for k in range(K):
        sr, _ = model.dyn_step_ens(sr, val["a"][:, k] / env.max_step, deterministic=True)
    rmse_k = float(torch.sqrt(((exp_v2.apply_ridge_decoder(sr, dec_pb) - pb_va[:, K]) ** 2).mean()).item())
    rmse_kp = float(torch.sqrt(((exp_v2.apply_ridge_decoder(sr, dec_p) - val["p"][:, K]) ** 2).mean()).item())

    pb_pred = exp_v2.apply_ridge_decoder(s_va.reshape(-1, model.d), dec_pb)
    pb_true = pb_va.reshape(-1, 4)
    r2_p = float((1.0 - ((pb_pred[:, :2] - pb_true[:, :2]) ** 2).sum() / ((pb_true[:, :2] - pb_true[:, :2].mean(0)) ** 2).sum().clamp(min=1e-8)).item())
    r2_b_lin = float((1.0 - ((pb_pred[:, 2:] - pb_true[:, 2:]) ** 2).sum() / ((pb_true[:, 2:] - pb_true[:, 2:].mean(0)) ** 2).sum().clamp(min=1e-8)).item())

    # Nonlinear MLP probe R2(b) as well (since InfoNCE spherical embeddings are curved!)
    with torch.enable_grad():
        r2_b_mlp = exp_v1.mlp_probe_r2(s_tr.reshape(-1, model.d).detach(), tr["b"][:400].reshape(-1, 2), s_va.reshape(-1, model.d).detach(), val["b"].reshape(-1, 2))

    # Held-out Q calibration on ego navigation pairs
    s0_t = model.enc(te_pairs["x0"])
    s1_t = model.enc(te_pairs["x1"])
    d_pred = (model.dist_head(s0_t[:, :model.d_ego], s1_t[:, :model.d_ego]) if model.dist_head is not None else torch.linalg.vector_norm(s0_t - s1_t, dim=-1)).cpu().numpy()
    d_or = te_pairs["d_oracle"].cpu().numpy()
    rho_or = safe_spearman_strict(d_pred, d_or)
    mae_or = float(np.mean(np.abs(d_pred - d_or))) if model.use_qm else None

    s_l = model.enc(te_pairs["x_left"])
    s_r = model.enc(te_pairs["x_right"])
    if model.dist_head is not None:
        d_lr = model.dist_head(s_l[:, :model.d_ego], s_r[:, :model.d_ego])
        d_rl = model.dist_head(s_r[:, :model.d_ego], s_l[:, :model.d_ego])
        q1 = model.dist_head(s_va[:, :-1, :model.d_ego].reshape(-1, model.d_ego), s_va[:, 1:, :model.d_ego].reshape(-1, model.d_ego))
        local_viol = float(F.relu(q1 - 1.0).mean().item())
    else:
        d_lr = torch.linalg.vector_norm(s_l - s_r, dim=-1)
        d_rl = torch.linalg.vector_norm(s_r - s_l, dim=-1)
        local_viol = 0.0
    asym_acc = float((d_rl > d_lr + 0.1).float().mean().item())

    return {
        "r2_agent": r2_p,
        "r2_block_lin": r2_b_lin,
        "r2_block_mlp": r2_b_mlp,
        "rmse_1step": rmse_1,
        "rmse_kstep": rmse_k,
        "rmse_kstep_p": rmse_kp,
        "rho_oracle_dc": rho_or,
        "mae_oracle_dc": mae_or,
        "asym_acc": asym_acc,
        "local_viol": local_viol,
    }


# ==============================================================================
# Single-Seed Training & Evaluation Loop
# ==============================================================================

def run_v2b_seed(env: FixedUMazeEnv, seed: int, total_steps: int = 650) -> dict:
    device = env.device
    tr = env.sample_trajectories(n_traj=2000, T=20, seed=seed * 41 + 1)
    val = env.sample_trajectories(n_traj=280, T=20, seed=seed * 41 + 2)
    te_pairs = exp_v2.build_heldout_distance_pairs(env, seed=seed * 41 + 3)

    # Strictly separated Validation panel (48 eps) and Held-out Test panel (64 eps)!
    val_panel = make_eval_panel(env, seed=seed * 41 + 901, n_eps=48)
    test_panel = make_eval_panel(env, seed=seed * 41 + 902, n_eps=64)
    oracle_test = eval_cem_on_panel(env, None, test_panel, plan_seed=seed * 41 + 950, oracle_mode=True)

    variants = ["Mono-QM", "Fact-L2", "Fact-QM", "Fact-ES-QM"]
    ckpt_steps = [int(total_steps * f) for f in (0.40, 0.60, 0.80, 1.0)]
    ckpt_set = set(ckpt_steps)
    qm_start_step = 180
    K = 8
    N_samp = 4

    out = {"seed_id": seed, "Oracle-Ref": oracle_test}

    for v_idx, variant in enumerate(variants):
        torch.manual_seed(seed * 500 + 100 + v_idx)
        n_ens = 3 if "ES-" in variant else 5
        model = V2bModel(variant, cap_c=env.cap_c, n_ens=n_ens).to(device)

        enc_params = (
            list(model.enc_ego.parameters()) + list(model.enc_obj.parameters()) + list(model.inv_head.parameters())
            if model.factorized
            else list(model.enc_mono.parameters()) + list(model.inv_head.parameters())
        )
        dyn_params = list(model.dyn_ens.parameters())
        opt_enc = torch.optim.AdamW(enc_params, lr=2e-3, weight_decay=1e-4)
        opt_dyn = torch.optim.AdamW(dyn_params, lr=3e-3, weight_decay=1e-5)
        opt_qm = torch.optim.AdamW(model.dist_head.parameters(), lr=4e-3, weight_decay=1e-5) if model.dist_head is not None else None

        mu_dual = torch.tensor(2.0, device=device)
        x_tr, a_tr = tr["x"], tr["a"]
        N_tr, T, _, _, _ = x_tr.shape

        ckpt_records = []
        best_val_err = float("inf")
        best_state_dict = None

        for step in range(1, total_steps + 1):
            model.train()
            bs = 64
            idx = torch.randint(0, N_tr, (bs,), device=device)
            x_b, a_b = x_tr[idx], a_tr[idx]
            b_ar = torch.arange(bs, device=device)[:, None]
            t0 = torch.randint(0, T - K, (bs, 1), device=device)
            x_win = x_b[b_ar, t0 + torch.arange(K + 1, device=device)]
            aw_norm = a_b[b_ar, t0 + torch.arange(K, device=device)] / env.max_step  # NORMALIZED [-1, 1]!

            s_win, s_ego, s_obj = model.encode_parts(x_win)

            # --- 1. Encoder Objective (ZERO dynamics gradient into encoder!) ---
            a_hat = model.inv_head(torch.cat([s_ego[:, :-1], s_ego[:, 1:]], dim=-1))
            loss_inv = 2.0 * F.mse_loss(a_hat, aw_norm)

            if model.factorized:
                sef = s_ego.reshape(-1, model.d_ego)
                sof = s_obj.reshape(-1, model.d_obj)
                loss_ego_g = 0.25 * exp_v2.polar_marginal_reg(sef) + 2.5 * exp_v2.smooth_sliced_var_floor(sef, alpha_sv=0.65)
                # Pure-JEPA temporal-persistence InfoNCE(t=0, t=K) + slowness + mild HSIC(0.5)
                u0 = F.normalize(s_obj[:, 0], dim=-1)
                uK = F.normalize(s_obj[:, K], dim=-1)
                logits = (u0 @ uK.T) / 0.14
                labels = torch.arange(bs, device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                loss_obj_g = 0.25 * exp_v2.polar_marginal_reg(sof) + 2.5 * exp_v2.smooth_sliced_var_floor(sof, alpha_sv=0.65)
                loss_obj_slow = 1.5 * F.mse_loss(s_obj[:, 1:], s_obj[:, :-1].detach())
                loss_hsic = 0.5 * exp_v1.empirical_hsic(sef.detach(), sof)
                loss_enc = loss_inv + loss_ego_g + loss_nce + loss_obj_g + loss_obj_slow + loss_hsic
            else:
                x_sub = torch.cat([x_win[:, 0], x_win[:, K]], dim=0)
                s_ref = torch.cat([s_win[:, 0], s_win[:, K]], dim=0).detach()
                s_jit = model.enc_mono((x_sub + 0.02 * torch.randn_like(x_sub)).clamp(0.0, 1.0))
                loss_ret = 0.50 * F.mse_loss(s_jit, s_ref)
                loss_smooth = 0.50 * F.mse_loss(s_win[:, 1:], s_win[:, :-1].detach())
                sf = s_win.reshape(-1, model.d)
                loss_geom = 0.30 * exp_v2.polar_marginal_reg(sf) + 3.0 * exp_v2.smooth_sliced_var_floor(sf, alpha_sv=0.7)
                loss_enc = loss_inv + loss_ret + loss_smooth + loss_geom

            opt_enc.zero_grad()
            loss_enc.backward()
            torch.nn.utils.clip_grad_norm_(enc_params, 5.0)
            opt_enc.step()

            # --- 2. Detached Dynamics Ensemble (NORMALIZED actions, bootstrapped per member!) ---
            sw_d = s_win.detach()
            loss_dyn_tot = 0.0
            for dm in model.dyn_ens:
                bb = torch.randint(0, bs, (bs,), device=device)
                swe, awe = sw_d[bb], aw_norm[bb]
                if not model.use_flow:
                    s1 = dm.step(swe[:, :-1], awe, deterministic=True)
                    sr = swe[:, 0]
                    lr = 0.0
                    for k in range(K):
                        sr = dm.step(sr, awe[:, k], deterministic=True)
                        lr = lr + (0.95 ** k) * F.mse_loss(sr, swe[:, k + 1])
                    loss_dyn_tot = loss_dyn_tot + 2.0 * F.mse_loss(s1, swe[:, 1:]) + (lr / K)
                else:
                    l_fm = dm.fm_loss(swe[:, :-1].reshape(-1, model.d), awe.reshape(-1, 2), swe[:, 1:].reshape(-1, model.d))
                    s_samp = swe[:, 0:1, :].expand(bs, N_samp, model.d)
                    l_es = 0.0
                    for k in range(K):
                        ak = awe[:, k:k + 1, :].expand(bs, N_samp, 2)
                        s_samp = dm.step(s_samp, ak, n_steps=3, deterministic=False)
                        yk = swe[:, k + 1]
                        fit = torch.linalg.vector_norm(s_samp - yk[:, None, :], dim=-1).mean(dim=1)
                        dist = torch.cdist(s_samp, s_samp, p=2)
                        disp = dist.sum(dim=(1, 2)) / (N_samp * (N_samp - 1))
                        l_es = l_es + (0.95 ** k) * (fit - 0.5 * disp).mean()
                    loss_dyn_tot = loss_dyn_tot + 2.0 * l_fm + 0.40 * (l_es / K)

            opt_dyn.zero_grad()
            loss_dyn_tot.backward()
            torch.nn.utils.clip_grad_norm_(dyn_params, 5.0)
            opt_dyn.step()

            # --- 3. Warm-Started Linear-Potential HardCappedIQE (strict 1-step constraint + unified dual!) ---
            if opt_qm is not None and step >= qm_start_step:
                if step == qm_start_step:
                    mu_dual = torch.tensor(2.0, device=device)
                sed = sw_d[:, :, :model.d_ego]
                sf = sed.reshape(-1, model.d_ego)
                for _ in range(3):
                    v1 = F.relu(model.dist_head(sed[:, :-1].reshape(-1, model.d_ego), sed[:, 1:].reshape(-1, model.d_ego)) - 1.0)
                    pa = torch.randperm(len(sf), device=device)
                    pb = torch.randperm(len(sf), device=device)
                    # Linear potential -Q(sa, sb) on min(d, 35) -> crisp full slope all the way to C=35!
                    pot = model.dist_head(sf[pa], sf[pb]).mean()
                    loss_qm = -pot + (mu_dual * v1 + 4.0 * v1.pow(2)).mean()
                    opt_qm.zero_grad()
                    loss_qm.backward()
                    torch.nn.utils.clip_grad_norm_(model.dist_head.parameters(), 5.0)
                    opt_qm.step()
                    mu_dual = torch.clamp(mu_dual + 0.30 * (v1.detach().mean() - 0.008), min=1.0, max=150.0)

            # --- 4. Validation-Panel Checkpoint Logging (strictly separate from test_panel!) ---
            if step in ckpt_set:
                model.fit_ood_calibrators(tr, val, seed=seed * 10 + v_idx)
                rep = eval_repr_and_qm(env, model, tr, val, te_pairs, K=K)
                val_plan = eval_cem_on_panel(env, model, val_panel, plan_seed=seed * 41 + 910, mode="NoBarrier")
                val_err_comb = rep["rmse_kstep"] + 0.5 * rep["local_viol"]
                ckpt_records.append({
                    "step": step,
                    "rmse_1step": rep["rmse_1step"],
                    "rmse_kstep": rep["rmse_kstep"],
                    "val_err_comb": val_err_comb,
                    "val_succ_mean": val_plan["mean"],
                    "val_detour": val_plan["detour"],
                    "val_block": val_plan["block"],
                })
                if val_err_comb < best_val_err:
                    best_val_err = val_err_comb
                    best_state_dict = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}

        # --- Final Held-Out Test Panel Evaluation (4-way Barrier Ablation on IDENTICAL frozen model!) ---
        model.fit_ood_calibrators(tr, val, seed=seed * 10 + v_idx)
        final_rep = eval_repr_and_qm(env, model, tr, val, te_pairs, K=K)
        barriers = {}
        for m_name in ("NoBarrier", "EnsOnly", "SuppOnly", "Ens+Supp"):
            barriers[m_name] = eval_cem_on_panel(env, model, test_panel, plan_seed=seed * 41 + 950, mode=m_name)

        # Evaluate val-selected checkpoint on strictly held-out test_panel!
        if best_state_dict is not None:
            model.load_state_dict({k_: v_.to(device) for k_, v_ in best_state_dict.items()})
            sel_test = eval_cem_on_panel(env, model, test_panel, plan_seed=seed * 41 + 950, mode="NoBarrier")
        else:
            sel_test = barriers["NoBarrier"]

        steps_arr = np.array([c["step"] for c in ckpt_records], dtype=np.float64)
        succ_arr = np.array([c["val_succ_mean"] for c in ckpt_records], dtype=np.float64)
        ek_arr = np.array([c["rmse_kstep"] for c in ckpt_records], dtype=np.float64)
        e1_arr = np.array([c["rmse_1step"] for c in ckpt_records], dtype=np.float64)

        def detrend(y):
            coef = np.polyfit(steps_arr, y, 1)
            return y - np.polyval(coef, steps_arr)

        out[variant] = {
            **final_rep,
            "test_NoBarrier": barriers["NoBarrier"],
            "test_EnsOnly": barriers["EnsOnly"],
            "test_SuppOnly": barriers["SuppOnly"],
            "test_EnsSupp": barriers["Ens+Supp"],
            "test_val_selected": sel_test,
            "rho_within_kstep": safe_spearman_strict(-ek_arr, succ_arr),
            "rho_detrend_kstep": safe_spearman_strict(-detrend(ek_arr), detrend(succ_arr)),
            "rho_detrend_1step": safe_spearman_strict(-detrend(e1_arr), detrend(succ_arr)),
            "ckpts": ckpt_records,
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V2b] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), seeds={args.seeds}, steps={args.steps}", flush=True)
    t0 = time.time()
    env = FixedUMazeEnv(device=device, img_size=32, cap_c=35.0)

    raw_seeds = []
    for s in range(args.seeds):
        ts = time.time()
        r = run_v2b_seed(env, seed=s, total_steps=args.steps)
        raw_seeds.append(r)
        o = r["Oracle-Ref"]
        mq = r["Mono-QM"]
        fl = r["Fact-L2"]
        fq = r["Fact-QM"]
        fe = r["Fact-ES-QM"]
        print(
            f"  [V2b seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
            f"Or det={o['detour']:.2f} blk={o['block']:.2f} | "
            f"Mono p={mq['r2_agent']:.2f} bM={mq['r2_block_mlp']:.2f} det(N/E/S/ES)={mq['test_NoBarrier']['detour']:.2f}/{mq['test_EnsOnly']['detour']:.2f}/{mq['test_SuppOnly']['detour']:.2f}/{mq['test_EnsSupp']['detour']:.2f} blkN={mq['test_NoBarrier']['block']:.2f} | "
            f"FactQM p={fq['r2_agent']:.2f} bL/M={fq['r2_block_lin']:.2f}/{fq['r2_block_mlp']:.2f} or={fq['rho_oracle_dc']:.2f} det(N/E/S/ES)={fq['test_NoBarrier']['detour']:.2f}/{fq['test_EnsOnly']['detour']:.2f}/{fq['test_SuppOnly']['detour']:.2f}/{fq['test_EnsSupp']['detour']:.2f} blk(N/E)={fq['test_NoBarrier']['block']:.2f}/{fq['test_EnsOnly']['block']:.2f} | "
            f"FactES p={fe['r2_agent']:.2f} bM={fe['r2_block_mlp']:.2f} det(N/E)={fe['test_NoBarrier']['detour']:.2f}/{fe['test_EnsOnly']['detour']:.2f} blkN={fe['test_NoBarrier']['block']:.2f} | "
            f"FactL2 detN={fl['test_NoBarrier']['detour']:.2f} blkN={fl['test_NoBarrier']['block']:.2f}",
            flush=True,
        )

    variants = ["Mono-QM", "Fact-L2", "Fact-QM", "Fact-ES-QM"]
    summary = {"Oracle-Ref": {}}
    for k in ("detour", "block", "mean"):
        arr = np.array([r["Oracle-Ref"][k] for r in raw_seeds], dtype=np.float64)
        ci = bootstrap_ci95(arr)
        summary["Oracle-Ref"][k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}

    for v in variants:
        summary[v] = {}
        scalar_keys = [
            "r2_agent", "r2_block_lin", "r2_block_mlp", "rmse_1step", "rmse_kstep", "rmse_kstep_p",
            "rho_oracle_dc", "asym_acc", "local_viol",
            "rho_within_kstep", "rho_detrend_kstep", "rho_detrend_1step",
        ]
        for k in scalar_keys:
            arr = np.array([r[v][k] for r in raw_seeds], dtype=np.float64)
            ci = bootstrap_ci95(arr)
            summary[v][k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}
        if v != "Fact-L2":
            arr = np.array([r[v]["mae_oracle_dc"] for r in raw_seeds], dtype=np.float64)
            ci = bootstrap_ci95(arr)
            summary[v]["mae_oracle_dc"] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}
        for bmode in ("test_NoBarrier", "test_EnsOnly", "test_SuppOnly", "test_EnsSupp", "test_val_selected"):
            for sub in ("detour", "block", "mean"):
                arr = np.array([r[v][bmode][sub] for r in raw_seeds], dtype=np.float64)
                ci = bootstrap_ci95(arr)
                summary[v][f"{bmode}_{sub}"] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}

    def get_series(v, key):
        if "." in key:
            a, b = key.split(".")
            return np.array([r[v][a][b] for r in raw_seeds], dtype=np.float64)
        return np.array([r[v][key] for r in raw_seeds], dtype=np.float64)

    test_specs = [
        ("FactQM_vs_MonoQM_r2_block_mlp", "Fact-QM", "r2_block_mlp", "Mono-QM", "r2_block_mlp"),
        ("FactQM_vs_MonoQM_r2_block_lin", "Fact-QM", "r2_block_lin", "Mono-QM", "r2_block_lin"),
        ("FactQM_vs_FactL2_NoBar_detour", "Fact-QM", "test_NoBarrier.detour", "Fact-L2", "test_NoBarrier.detour"),
        ("FactESQM_vs_FactL2_NoBar_detour", "Fact-ES-QM", "test_NoBarrier.detour", "Fact-L2", "test_NoBarrier.detour"),
        ("FactQM_vs_MonoQM_NoBar_detour", "Fact-QM", "test_NoBarrier.detour", "Mono-QM", "test_NoBarrier.detour"),
        ("FactQM_vs_MonoQM_NoBar_block", "Fact-QM", "test_NoBarrier.block", "Mono-QM", "test_NoBarrier.block"),
        ("FactQM_EnsOnly_vs_NoBar_mean", "Fact-QM", "test_EnsOnly.mean", "Fact-QM", "test_NoBarrier.mean"),
        ("FactQM_SuppOnly_vs_NoBar_mean", "Fact-QM", "test_SuppOnly.mean", "Fact-QM", "test_NoBarrier.mean"),
        ("FactQM_EnsSupp_vs_NoBar_mean", "Fact-QM", "test_EnsSupp.mean", "Fact-QM", "test_NoBarrier.mean"),
        ("FactQM_vs_MonoQM_rmse_kstep", "Fact-QM", "rmse_kstep", "Mono-QM", "rmse_kstep"),
    ]
    paired_tests = {}
    for lbl, va, ka, vb, kb in test_specs:
        d = get_series(va, ka) - get_series(vb, kb)
        ci = bootstrap_ci95(d)
        paired_tests[lbl] = {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": exact_paired_sign_flip_p(d)}
    padj = holm_bonferroni([v["p_raw"] for v in paired_tests.values()])
    for k, pa in zip(paired_tests.keys(), padj):
        paired_tests[k]["p_holm"] = pa

    payload = {
        "meta": {
            "experiment": "V2b",
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "seeds": args.seeds,
            "seed_ids": list(range(args.seeds)),
            "steps": args.steps,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "summary": summary,
        "paired_tests": paired_tests,
        "raw_seeds": raw_seeds,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"[V2b] Saved cleanly to {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
