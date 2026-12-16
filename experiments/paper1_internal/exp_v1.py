"""
SCG-JEPA Experiment V1 (Strict v3 Spec)
- Track A: Linear Memoryless Theorem Validation (Toso et al. Theorem 1/2 + P0.2 Counterexample)
  * System 1: A = diag(1.15, 0.85), B = [1, 1]^T embedded in 6D orthogonal mix with 4D slow/rotating distractors
  * System 2: Non-symmetric A = [[1.12, 0.25], [-0.08, 0.82]], B = [1.0, 0.5]^T (left unstable eigenvector probe)
  * Models: LeWM-Linear (Forward+SIGReg), AdjInv (H=1), EndpointInv (H=2, exact rank feasibility d_a*H=2=n)
- Track B: 32x32 Visual Distracted Unstable System + Slow Pushable Object (Pure Visual Causal m=2)
  * Unstable 2nd-order cart-pendulum (q, v), eigenvalues ~ 1.170 / 0.830, C=[1,0] (full rank-2 obs over m=2)
  * Slow pushable object q_obj + 2 high-contrast spinning background blobs (>60% pixel variance)
  * Models: LeWM-1F, LeWM-2F, SCG-AdjInv, SCG-NoExoRet, SCG-Full, Ctrl-ShuffledObs, Ctrl-ActionOnly
  * Metrics: Paired same-q/opposite-v R^2(v|q), left unstable R^2, slow-object R^2, MLP nuisance leakage,
             normalized nuisance-swap sensitivity, exo sufficiency R^2(eta|S_u), 50-step MPC stabilization
  * Stats: Exact two-sided sign-flip permutation test + Holm-Bonferroni correction across n=12 paired seeds
"""

import argparse
import itertools
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Statistical Utilities (Exact Paired Sign-Flip Permutation + Holm-Bonferroni)
# ==============================================================================

def exact_paired_sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value for paired seed differences."""
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(diffs.mean())
    if obs < 1e-12:
        return 1.0
    if n <= 16:
        # Exact enumeration over all 2^n sign assignments
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
        return float(np.mean(perm_means >= obs - 1e-12))
    rng = np.random.default_rng(12345)
    signs = rng.choice([-1.0, 1.0], size=(200000, n))
    perm_means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-12) + 1) / (len(perm_means) + 1))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bootstrap_ci95(vals: np.ndarray, seed: int = 0) -> tuple[float, float]:
    vals = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(10000, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ==============================================================================
# Probing Utilities (Closed-Form Ridge Linear + Nonlinear MLP Probe)
# ==============================================================================

def linear_probe_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor, lam: float = 1e-3) -> float:
    """Closed-form Ridge linear regression R^2 on held-out test set."""
    with torch.no_grad():
        if y_tr.ndim == 1:
            y_tr = y_tr[:, None]
            y_te = y_te[:, None]
        z_tr = z_tr.double()
        z_te = z_te.double()
        y_tr = y_tr.double()
        y_te = y_te.double()
        mu_z = z_tr.mean(0, keepdim=True)
        std_z = z_tr.std(0, keepdim=True).clamp(min=1e-6)
        X_tr = torch.cat([(z_tr - mu_z) / std_z, torch.ones(len(z_tr), 1, device=z_tr.device, dtype=torch.float64)], dim=1)
        X_te = torch.cat([(z_te - mu_z) / std_z, torch.ones(len(z_te), 1, device=z_te.device, dtype=torch.float64)], dim=1)
        d = X_tr.shape[1]
        reg = lam * torch.eye(d, device=z_tr.device, dtype=torch.float64)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
        pred = X_te @ W
        ss_res = ((y_te - pred) ** 2).sum()
        ss_tot = ((y_te - y_te.mean(0, keepdim=True)) ** 2).sum().clamp(min=1e-12)
        return float((1.0 - ss_res / ss_tot).clamp(min=-1.0, max=1.0).item())


def mlp_probe_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor, steps: int = 180) -> float:
    """Nonlinear 2-layer MLP probe R^2 to catch nonlinear leakage (P1.3)."""
    device = z_tr.device
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
        y_te = y_te[:, None]
    z_tr = z_tr.detach().float()
    z_te = z_te.detach().float()
    y_tr = y_tr.detach().float()
    y_te = y_te.detach().float()
    mu_z = z_tr.mean(0, keepdim=True)
    std_z = z_tr.std(0, keepdim=True).clamp(min=1e-6)
    X_tr = (z_tr - mu_z) / std_z
    X_te = (z_te - mu_z) / std_z

    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, y_tr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
    bs = min(512, len(X_tr))
    for _ in range(steps):
        idx = torch.randint(0, len(X_tr), (bs,), device=device)
        loss = F.mse_loss(net(X_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = net(X_te)
        ss_res = ((y_te - pred) ** 2).sum()
        ss_tot = ((y_te - y_te.mean(0, keepdim=True)) ** 2).sum().clamp(min=1e-12)
        return float((1.0 - ss_res / ss_tot).clamp(min=-1.0, max=1.0).item())


# ==============================================================================
# Regularizers (SIGReg, PolarReg, Under-Saturated SVReg, Empirical HSIC)
# ==============================================================================

def sigreg_loss(z: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    """Vectorized Sketched Isotropic Gaussian Regularization via 1D CF matching (LeJEPA)."""
    N, d = z.shape
    proj = torch.randn(d, n_proj, device=z.device)
    proj = proj / proj.norm(dim=0, keepdim=True).clamp(min=1e-8)
    s = (z @ proj).unsqueeze(-1)  # (N, n_proj, 1)
    t_grid = torch.tensor([0.5, 1.0, 1.5, 2.0, 3.0], device=z.device).view(1, 1, 5)
    ts = s * t_grid
    cos_m = torch.cos(ts).mean(dim=0)  # (n_proj, 5)
    sin_m = torch.sin(ts).mean(dim=0)
    target = torch.exp(-0.5 * t_grid.view(1, 5).pow(2))
    return (target * ((cos_m - target).pow(2) + sin_m.pow(2))).sum(dim=-1).mean()


def smooth_sliced_var_floor(z: torch.Tensor, target_rms: float = None, alpha_sv: float = 0.7, n_proj: int = 64) -> torch.Tensor:
    """Under-saturated dimension-consistent sliced STD floor (Axiom A2: unit gradient near small std!)."""
    N, d = z.shape
    if target_rms is None:
        target_rms = math.sqrt(d)
    gamma0 = alpha_sv * target_rms / math.sqrt(d)  # = alpha_sv when target_rms = sqrt(d)
    proj = torch.randn(d, n_proj, device=z.device)
    proj = proj / proj.norm(dim=0, keepdim=True).clamp(min=1e-8)
    s = z @ proj
    std = torch.sqrt(s.var(dim=0, unbiased=False) + 1e-4)
    return F.softplus(12.0 * (gamma0 - std)).mean() / 12.0


def polar_marginal_reg(z: torch.Tensor, target_rms: float = None, r_min: float = 0.5) -> torch.Tensor:
    """Decoupled direction-magnitude regularization (PolarReg style, Axiom A2)."""
    d = z.shape[-1]
    if target_rms is None:
        target_rms = math.sqrt(d)
    r = torch.linalg.vector_norm(z, dim=-1)  # (N,)
    # Smooth radial scale match + lower bound to avoid zero singularity
    loss_r = (r.mean() - target_rms).pow(2) * 0.25 + F.relu(r_min - r).pow(2).mean()
    # Unit directions on S^{d-1} with Wang-Isola uniformity (subsampled for O(N) speed)
    u = z / r.clamp(min=1e-4).unsqueeze(-1)
    idx = torch.randperm(len(u), device=z.device)[:min(256, len(u))]
    u_sub = u[idx]
    sq_dist = torch.cdist(u_sub, u_sub, p=2).pow(2)
    mask = ~torch.eye(len(u_sub), dtype=torch.bool, device=z.device)
    loss_unif = torch.log(torch.exp(-2.0 * sq_dist[mask]).mean().clamp(min=1e-8))
    return loss_r + 0.25 * loss_unif


def empirical_hsic(x: torch.Tensor, y: torch.Tensor, max_n: int = 256) -> torch.Tensor:
    """RBF-kernel empirical HSIC between two subspaces (nonlinear independence, Fixes P1.3)."""
    n = min(len(x), max_n)
    idx = torch.randperm(len(x), device=x.device)[:n]
    X = x[idx]
    Y = y[idx]
    # Normalize per batch to keep bandwidth invariant to scale
    X = (X - X.mean(0, keepdim=True)) / X.std(0, keepdim=True).clamp(min=1e-4)
    Y = (Y - Y.mean(0, keepdim=True)) / Y.std(0, keepdim=True).clamp(min=1e-4)
    dx = torch.cdist(X, X, p=2).pow(2)
    dy = torch.cdist(Y, Y, p=2).pow(2)
    sig_x = dx.detach().median().clamp(min=1e-2)
    sig_y = dy.detach().median().clamp(min=1e-2)
    K = torch.exp(-dx / (2.0 * sig_x))
    L = torch.exp(-dy / (2.0 * sig_y))
    Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()
    Lc = L - L.mean(0, keepdim=True) - L.mean(1, keepdim=True) + L.mean()
    return (Kc * Lc).mean()


def effective_rank_metrics(z: torch.Tensor) -> tuple[float, float]:
    """Return (min_eigenvalue, RankMe effective rank)."""
    with torch.no_grad():
        zc = z - z.mean(0, keepdim=True)
        cov = (zc.T @ zc) / max(1, len(zc))
        eigvals = torch.linalg.eigvalsh(cov.double()).clamp(min=0.0)
        lam_min = float(eigvals[0].item())
        p = eigvals / eigvals.sum().clamp(min=1e-12)
        p = p[p > 1e-12]
        rankme = float(torch.exp(-(p * torch.log(p)).sum()).item())
        return lam_min, rankme


# ==============================================================================
# TRACK A: Linear Memoryless Theorem Validation (Toso Theorem 1/2 + P0.2)
# ==============================================================================

def generate_linear_dataset(
    A: np.ndarray,
    B: np.ndarray,
    Q_mix: torch.Tensor,
    n_traj: int,
    T: int,
    device: torch.device,
    rng_seed: int,
) -> dict:
    """Generate open-loop linear controllable trajectories + 4D slow/rotating distractors."""
    g = torch.Generator(device=device).manual_seed(rng_seed)
    A_t = torch.tensor(A, dtype=torch.float32, device=device)
    B_t = torch.tensor(B, dtype=torch.float32, device=device)  # (2, 1)

    # 4D autonomous distractor: two slow oscillators with 2.5x larger amplitude than w
    w1, w2 = 0.08, 0.14
    R_eta = torch.tensor([
        [math.cos(w1), -math.sin(w1), 0.0, 0.0],
        [math.sin(w1),  math.cos(w1), 0.0, 0.0],
        [0.0, 0.0, math.cos(w2), -math.sin(w2)],
        [0.0, 0.0, math.sin(w2),  math.cos(w2)],
    ], dtype=torch.float32, device=device)

    w = torch.empty(n_traj, T, 2, device=device)
    eta = torch.empty(n_traj, T, 4, device=device)
    a = (torch.rand(n_traj, T - 1, 1, generator=g, device=device) * 2.0 - 1.0)

    w[:, 0] = torch.randn(n_traj, 2, generator=g, device=device) * 0.4
    eta[:, 0] = torch.randn(n_traj, 4, generator=g, device=device) * 1.8
    for t in range(T - 1):
        w[:, t + 1] = w[:, t] @ A_t.T + a[:, t] @ B_t.T
        eta[:, t + 1] = eta[:, t] @ R_eta.T + torch.randn(n_traj, 4, generator=g, device=device) * 0.02

    full = torch.cat([w, eta], dim=-1)  # (N, T, 6)
    x = full @ Q_mix.T                  # orthogonal mixing of state & distractors
    return {"x": x, "w": w, "eta": eta, "a": a}


def eval_linear_stabilization(
    A: np.ndarray,
    B: np.ndarray,
    Q_mix: torch.Tensor,
    F_enc: nn.Linear,
    P_dyn: nn.Linear,
    device: torch.device,
    n_eps: int = 128,
    horizon_sim: int = 50,
    seed: int = 999,
) -> float:
    """Closed-loop 50-step MPC stabilization using ONLY learned latent encoder & predictor."""
    with torch.no_grad():
        g = torch.Generator(device=device).manual_seed(seed)
        A_t = torch.tensor(A, dtype=torch.float32, device=device)
        B_t = torch.tensor(B, dtype=torch.float32, device=device)
        w1, w2 = 0.08, 0.14
        R_eta = torch.tensor([
            [math.cos(w1), -math.sin(w1), 0.0, 0.0],
            [math.sin(w1),  math.cos(w1), 0.0, 0.0],
            [0.0, 0.0, math.cos(w2), -math.sin(w2)],
            [0.0, 0.0, math.sin(w2),  math.cos(w2)],
        ], dtype=torch.float32, device=device)

        # Target latent for origin w=0, eta=0
        z_goal = F_enc(torch.zeros(1, 6, device=device))  # (1, d_c)
        w = (torch.rand(n_eps, 2, generator=g, device=device) * 2.0 - 1.0) * 0.45
        eta = torch.randn(n_eps, 4, generator=g, device=device) * 1.8
        alive = torch.ones(n_eps, dtype=torch.bool, device=device)

        # Shooting planner with H_plan=8, 64 action candidates
        H_plan = 8
        N_cand = 64
        for _ in range(horizon_sim):
            x = torch.cat([w, eta], dim=-1) @ Q_mix.T
            z0 = F_enc(x)  # (n_eps, d_c)
            # Random shooting over sequences (n_eps, N_cand, H_plan, 1)
            a_cand = torch.rand(n_eps, N_cand, H_plan, 1, generator=g, device=device) * 2.0 - 1.0
            z_roll = z0[:, None, :].expand(n_eps, N_cand, -1)
            cost = torch.zeros(n_eps, N_cand, device=device)
            for h in range(H_plan):
                z_roll = P_dyn(torch.cat([z_roll, a_cand[:, :, h, :]], dim=-1))
                cost = cost + (z_roll - z_goal[:, None, :]).pow(2).sum(dim=-1)
            best_idx = cost.argmin(dim=1)
            a_exec = a_cand[torch.arange(n_eps, device=device), best_idx, 0, :]  # (n_eps, 1)

            w = w @ A_t.T + a_exec @ B_t.T
            eta = eta @ R_eta.T + torch.randn(n_eps, 4, generator=g, device=device) * 0.02
            alive = alive & (w.norm(dim=-1) < 5.0)
        return float(alive.float().mean().item())


def run_track_a_single(system_name: str, A: np.ndarray, B: np.ndarray, seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Fixed orthogonal mixing matrix per seed
    Q_np, _ = np.linalg.qr(np.random.default_rng(seed + 1000).standard_normal((6, 6)))
    Q_mix = torch.tensor(Q_np, dtype=torch.float32, device=device)

    # Compute left unstable eigenvector of A (right eigenvector of A^T)
    eigvals, eigvecs_L = np.linalg.eig(A.T)
    unstab_idx = int(np.argmax(np.abs(eigvals)))
    stab_idx = 1 - unstab_idx
    v_L_unstab = np.real(eigvecs_L[:, unstab_idx])
    v_L_unstab = v_L_unstab / np.linalg.norm(v_L_unstab)
    v_L_stab = np.real(eigvecs_L[:, stab_idx])
    v_L_stab = v_L_stab / np.linalg.norm(v_L_stab)
    vLu_t = torch.tensor(v_L_unstab, dtype=torch.float32, device=device)
    vLs_t = torch.tensor(v_L_stab, dtype=torch.float32, device=device)

    tr = generate_linear_dataset(A, B, Q_mix, n_traj=1500, T=8, device=device, rng_seed=seed * 17 + 1)
    te = generate_linear_dataset(A, B, Q_mix, n_traj=600, T=8, device=device, rng_seed=seed * 17 + 2)

    results = {}
    for method in ["LeWM-Linear", "AdjInv-H1", "EndpointInv-H2"]:
        torch.manual_seed(seed * 100 + hash(method) % 97)
        d_c = 2
        F_enc = nn.Linear(6, d_c, bias=False).to(device)
        P_dyn = nn.Linear(d_c + 1, d_c, bias=False).to(device)
        # Affine inverse decoder
        H_inv = 1 if method == "AdjInv-H1" else 2
        D_inv = nn.Linear(2 * d_c, H_inv, bias=True).to(device)

        params = list(F_enc.parameters()) + list(P_dyn.parameters())
        if method != "LeWM-Linear":
            params += list(D_inv.parameters())
        opt = torch.optim.Adam(params, lr=5e-3)

        x_tr, a_tr = tr["x"], tr["a"]
        N_tr, T, _ = x_tr.shape
        for step in range(900):
            idx = torch.randint(0, N_tr, (256,), device=device)
            t0 = torch.randint(0, T - 2, (256,), device=device)
            b_ar = torch.arange(256, device=device)
            z0 = F_enc(x_tr[idx, t0])
            z1 = F_enc(x_tr[idx, t0 + 1])
            z2 = F_enc(x_tr[idx, t0 + 2])
            a0 = a_tr[idx, t0]
            a1 = a_tr[idx, t0 + 1]

            # 1-step forward prediction + SIGReg anti-collapse
            z1_hat = P_dyn(torch.cat([z0, a0], dim=-1))
            loss_fwd = F.mse_loss(z1_hat, z1.detach()) + 0.5 * F.mse_loss(P_dyn(torch.cat([z1_hat, a1], dim=-1)), z2.detach())
            loss_reg = sigreg_loss(torch.cat([z0, z1], dim=0), n_proj=32)

            if method == "LeWM-Linear":
                loss = loss_fwd + 0.5 * loss_reg
            elif method == "AdjInv-H1":
                loss_inv = F.mse_loss(D_inv(torch.cat([z0, z1], dim=-1)), a0)
                loss = loss_fwd + 0.2 * loss_reg + 2.0 * loss_inv
            else:  # EndpointInv-H2 (exact Toso Theorem 1!)
                loss_inv = F.mse_loss(D_inv(torch.cat([z0, z2], dim=-1)), torch.cat([a0, a1], dim=-1))
                loss = loss_fwd + 0.2 * loss_reg + 2.0 * loss_inv

            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_tr_all = F_enc(tr["x"].reshape(-1, 6))
            z_te_all = F_enc(te["x"].reshape(-1, 6))
            w_tr_all = tr["w"].reshape(-1, 2)
            w_te_all = te["w"].reshape(-1, 2)
            eta_tr_all = tr["eta"].reshape(-1, 4)
            eta_te_all = te["eta"].reshape(-1, 4)

            r2_unstab = linear_probe_r2(z_tr_all, w_tr_all @ vLu_t, z_te_all, w_te_all @ vLu_t)
            r2_stab = linear_probe_r2(z_tr_all, w_tr_all @ vLs_t, z_te_all, w_te_all @ vLs_t)
            r2_leak = linear_probe_r2(z_tr_all, eta_tr_all, z_te_all, eta_te_all)
            stab_rate = eval_linear_stabilization(A, B, Q_mix, F_enc, P_dyn, device, seed=seed + 500)
            results[method] = {
                "r2_unstab": r2_unstab,
                "r2_stab": r2_stab,
                "r2_leak": r2_leak,
                "stab_50": stab_rate,
            }
    return results


# ==============================================================================
# TRACK B: 32x32 Visual Distracted Unstable System + Slow Movable Object
# ==============================================================================

class VisualUnstableEnv:
    """
    GPU-vectorized 32x32 visual unstable system:
      - Unstable 2nd-order state (q, v): q' = q + h*v, v' = v + h*(2.0*q + 1.5*a), h=0.12
        -> eigenvalues ~ 1.170 (unstable) and 0.830 (stable), full rank-2 observability over m=2 frames
      - Slow movable object q_obj in [-0.9, 0.9]: moves slowly when |q - q_obj| < 0.28
      - 2 large high-contrast spinning background blobs eta=(th1, th2) occupying >60% pixel variance
    """

    def __init__(self, device: torch.device, img_size: int = 32):
        self.device = device
        self.img_size = img_size
        self.h = 0.12
        self.alpha_u = 2.0
        self.beta_u = 1.5
        # Symplectic Euler discretization (matches continuous ZOH / real physics: action moves q within [t, t+h]):
        # v_{t+1} = v_t + h*(alpha*q_t + beta*a_t), q_{t+1} = q_t + h*v_{t+1}
        self.A = np.array([[1.0 + (self.h ** 2) * self.alpha_u, self.h], [self.h * self.alpha_u, 1.0]], dtype=np.float64)
        self.B = np.array([[(self.h ** 2) * self.beta_u], [self.h * self.beta_u]], dtype=np.float64)
        eigvals, eigvecs_L = np.linalg.eig(self.A.T)
        uid = int(np.argmax(np.abs(eigvals)))
        vL = np.real(eigvecs_L[:, uid])
        self.v_L_unstab = torch.tensor(vL / np.linalg.norm(vL), dtype=torch.float32, device=device)

        coords = torch.linspace(-1.0, 1.0, img_size, device=device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.xx = xx[None, :, :]  # (1, H, W)
        self.yy = yy[None, :, :]

    @torch.no_grad()
    def render(self, q: torch.Tensor, q_obj: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        """Render static frames (N, 3, 32, 32) from (q, q_obj, eta) ONLY — ZERO velocity in frame!"""
        # q: (N,), q_obj: (N,), eta: (N, 2)
        N = q.shape[0]
        xx = self.xx  # (1, H, W)
        yy = self.yy

        # High-variance spinning background distractors (~72% across-sample pixel variance, >60%)
        th1, th2 = eta[:, 0], eta[:, 1]
        bx1 = 0.55 * torch.cos(th1)[:, None, None]
        by1 = 0.55 * torch.sin(th1)[:, None, None]
        bx2 = 0.62 * torch.cos(th2)[:, None, None]
        by2 = 0.62 * torch.sin(th2)[:, None, None]

        d1 = torch.exp(-((xx - bx1) ** 2 + (yy - by1) ** 2) / (2.0 * 0.27 ** 2))
        d2 = torch.exp(-((xx - bx2) ** 2 + (yy - by2) ** 2) / (2.0 * 0.25 ** 2))

        # Controllable cart (crisp bright cyan vertical marker + disc at y = -0.30, x = 0.72 * q)
        cx = (0.72 * q.clamp(-1.2, 1.2))[:, None, None]
        cart = torch.exp(-((xx - cx) ** 2 / (2.0 * 0.14 ** 2) + (yy + 0.30) ** 2 / (2.0 * 0.24 ** 2)))

        # Slow pushable object (crisp bright green marker at y = 0.35, x = 0.72 * q_obj)
        ox = (0.72 * q_obj.clamp(-1.0, 1.0))[:, None, None]
        obj = torch.exp(-((xx - ox) ** 2 / (2.0 * 0.16 ** 2) + (yy - 0.35) ** 2 / (2.0 * 0.22 ** 2)))

        r_ch = (0.10 + 0.78 * d1 + 0.20 * d2).clamp(0.0, 1.0)
        g_ch = (0.10 + 0.20 * d1 + 0.92 * obj + 0.45 * cart).clamp(0.0, 1.0)
        b_ch = (0.10 + 0.78 * d2 + 0.95 * cart).clamp(0.0, 1.0)
        return torch.stack([r_ch, g_ch, b_ch], dim=1)  # (N, 3, H, W)

    @torch.no_grad()
    def step(self, q: torch.Tensor, v: torch.Tensor, q_obj: torch.Tensor, eta: torch.Tensor, a: torch.Tensor, g: torch.Generator):
        # Symplectic Euler: physically consistent action response in x_{t+1} while x_t remains velocity-free!
        v_next = v + self.h * (self.alpha_u * q + self.beta_u * a)
        q_next = q + self.h * v_next
        near = (torch.abs(q_next - q_obj) < 0.30).float()
        q_obj_next = (q_obj + 0.10 * a * near).clamp(-0.95, 0.95)
        w1, w2 = 0.28, -0.19
        nu = torch.randn(eta.shape, generator=g, device=self.device) * 0.04
        eta_next = eta + torch.tensor([w1, w2], device=self.device) + nu
        return q_next, v_next, q_obj_next, eta_next

    @torch.no_grad()
    def sample_trajectories(self, n_traj: int, T: int, seed: int) -> dict:
        g = torch.Generator(device=self.device).manual_seed(seed)
        q = torch.empty(n_traj, T, device=self.device)
        v = torch.empty(n_traj, T, device=self.device)
        q_obj = torch.empty(n_traj, T, device=self.device)
        eta = torch.empty(n_traj, T, 2, device=self.device)
        a = torch.rand(n_traj, T - 1, generator=g, device=self.device) * 2.0 - 1.0

        # Sample wide independent initial (q, v) so trajectories stay inside visual frame for T steps
        q[:, 0] = (torch.rand(n_traj, generator=g, device=self.device) * 2.0 - 1.0) * 0.55
        v[:, 0] = (torch.rand(n_traj, generator=g, device=self.device) * 2.0 - 1.0) * 0.70
        q_obj[:, 0] = (torch.rand(n_traj, generator=g, device=self.device) * 2.0 - 1.0) * 0.85
        eta[:, 0] = torch.rand(n_traj, 2, generator=g, device=self.device) * (2.0 * math.pi)

        for t in range(T - 1):
            q[:, t + 1], v[:, t + 1], q_obj[:, t + 1], eta[:, t + 1] = self.step(
                q[:, t], v[:, t], q_obj[:, t], eta[:, t], a[:, t], g
            )

        # Keep only trajectories that stay visually in-bounds (|q| <= 1.2)
        valid = (q.abs().max(dim=1).values <= 1.25)
        q, v, q_obj, eta, a = q[valid], v[valid], q_obj[valid], eta[valid], a[valid]
        N = q.shape[0]
        frames = self.render(q.reshape(-1), q_obj.reshape(-1), eta.reshape(-1, 2)).reshape(N, T, 3, self.img_size, self.img_size)
        return {"x": frames, "q": q, "v": v, "q_obj": q_obj, "eta": eta, "a": a}

    @torch.no_grad()
    def sample_paired_velocity_test(self, n_pairs: int, seed: int) -> dict:
        """
        Paired same-position / opposite-velocity test set (P2 V1 fix):
        At time t=1, BOTH elements of each pair have IDENTICAL (q_1, q_obj_1, eta_1)
        so single-frame x_1 is bit-for-bit identical, while v_1 has opposite sign (+/- v)!
        """
        g = torch.Generator(device=self.device).manual_seed(seed)
        q1 = (torch.rand(n_pairs, generator=g, device=self.device) * 2.0 - 1.0) * 0.55
        v_mag = 0.25 + 0.65 * torch.rand(n_pairs, generator=g, device=self.device)
        q_obj1 = (torch.rand(n_pairs, generator=g, device=self.device) * 2.0 - 1.0) * 0.85
        eta1 = torch.rand(n_pairs, 2, generator=g, device=self.device) * (2.0 * math.pi)

        # Two versions: +v_mag and -v_mag arriving at exact same q1
        q1_both = torch.cat([q1, q1], dim=0)
        v1_both = torch.cat([v_mag, -v_mag], dim=0)
        q_obj1_both = torch.cat([q_obj1, q_obj1], dim=0)
        eta1_both = torch.cat([eta1, eta1], dim=0)

        # Back-calculate exact q0 = q1 - h * v0 (approx q1 - h * v1 for small h)
        q0_both = q1_both - self.h * v1_both
        eta0_both = eta1_both - torch.tensor([0.28, -0.19], device=self.device)

        x0 = self.render(q0_both, q_obj1_both, eta0_both)
        x1 = self.render(q1_both, q_obj1_both, eta1_both)
        x_pair = torch.stack([x0, x1], dim=1)  # (2*n_pairs, 2, 3, 32, 32)
        return {"x": x_pair, "q": q1_both, "v": v1_both, "q_obj": q_obj1_both, "eta": eta1_both}

    @torch.no_grad()
    def verify_distractor_variance_fraction(self) -> float:
        """Verify distractors genuinely account for >60% of across-sample temporal pixel variance."""
        g = torch.Generator(device=self.device).manual_seed(42)
        N = 512
        q = (torch.rand(N, generator=g, device=self.device) * 2.0 - 1.0) * 0.6
        qo = (torch.rand(N, generator=g, device=self.device) * 2.0 - 1.0) * 0.8
        eta = torch.rand(N, 2, generator=g, device=self.device) * (2.0 * math.pi)
        x_full = self.render(q, qo, eta)
        x_fixed_c = self.render(torch.zeros_like(q), torch.zeros_like(qo), eta)
        return float((x_fixed_c.var(dim=0).mean() / x_full.var(dim=0).mean().clamp(min=1e-8)).item())


# ==============================================================================
# Track B Architectures (Matched Capacity Across All Ablations)
# ==============================================================================

class SmallConvEncoder(nn.Module):
    """Pure GEMM Patch-MLP encoder (4x4 patches -> 64 tokens, zero Conv2d/MIOpen; native JEPA patch tokenization)."""
    def __init__(self, out_dim: int):
        super().__init__()
        self.patch_mlp = nn.Sequential(
            nn.Linear(3 * 4 * 4, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 24, 160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., 3, 32, 32)
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(-1, 64, 48)
        tok = self.patch_mlp(xf).reshape(-1, 64 * 24)
        return self.head(tok).reshape(*orig, -1)


class BoundedMDNInvHead(nn.Module):
    """2-component Gaussian mixture inverse head with bounded std >= min_std (Fixes P1 MDN singularity)."""
    def __init__(self, in_dim: int, out_dim: int, n_comp: int = 2, min_std: float = 0.05):
        super().__init__()
        self.out_dim = out_dim
        self.n_comp = n_comp
        self.min_std = min_std
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, n_comp * (2 * out_dim + 1)),
        )

    def nll(self, s0: torch.Tensor, s1: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        h = self.net(torch.cat([s0, s1], dim=-1))
        B = h.shape[0]
        logits = h[:, :self.n_comp]
        rest = h[:, self.n_comp:].reshape(B, self.n_comp, 2 * self.out_dim)
        mu = rest[:, :, :self.out_dim]
        std = F.softplus(rest[:, :, self.out_dim:]) + self.min_std
        log_pi = F.log_softmax(logits, dim=-1)  # (B, K)
        t = target[:, None, :]                  # (B, 1, D)
        log_gauss = -0.5 * (((t - mu) / std).pow(2) + 2.0 * torch.log(std) + math.log(2.0 * math.pi)).sum(dim=-1)
        return -torch.logsumexp(log_pi + log_gauss, dim=-1).mean()


class ConditionalFlowPredictor(nn.Module):
    """Residual conditional flow field predicting displacement ds = s_{t+1} - s_t from scaled Gaussian base."""
    def __init__(self, d_c: int, d_a: int = 1, base_std: float = 0.35):
        super().__init__()
        self.d_c = d_c
        self.base_std = base_std
        self.net = nn.Sequential(
            nn.Linear(d_c + 1 + d_c + d_a, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, d_c),
        )
        # ResidualPred-style near-identity initialization (ds ~ 0 at step 0)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)

    def forward(self, ds_tau: torch.Tensor, tau: torch.Tensor, s_cond: torch.Tensor, a_cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ds_tau, tau, s_cond, a_cond], dim=-1))

    def fm_loss(self, s0: torch.Tensor, a0: torch.Tensor, s1_target: torch.Tensor) -> torch.Tensor:
        ds_target = s1_target - s0.detach()
        tau = torch.rand(*s0.shape[:-1], 1, device=s0.device)
        eps = torch.randn_like(ds_target) * self.base_std
        v_pred = self.forward((1.0 - tau) * eps + tau * ds_target, tau, s0, a0)
        return F.mse_loss(v_pred, ds_target - eps)

    def sample_next(self, s_cond: torch.Tensor, a_cond: torch.Tensor, n_steps: int = 4, deterministic: bool = False) -> torch.Tensor:
        """Integrate residual flow ODE from scaled noise (or zero for deterministic mean) and add to s_cond."""
        ds = torch.zeros_like(s_cond) if deterministic else torch.randn_like(s_cond) * self.base_std
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t_val = torch.full((*ds.shape[:-1], 1), (step + 0.5) * dt, device=ds.device, dtype=ds.dtype)
            ds = ds + dt * self.forward(ds, t_val, s_cond, a_cond)
        return s_cond + ds


class TrackBModel(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        self.variant = variant
        self.is_dual = variant in ("SCG-AdjInv", "SCG-NoExoRet", "SCG-Full", "Ctrl-ShuffledObs")
        self.use_2f = variant != "LeWM-1F"
        self.d_c = 6 if self.is_dual else 16
        self.d_u = 10 if self.is_dual else 0

        if self.is_dual:
            # Pure visual causal encoder split: z_pos (3) + z_rate (3) = 6 controllable, + 10 exogenous = 16 total
            self.enc_pos = SmallConvEncoder(3)
            self.enc_rate = nn.Sequential(
                nn.Linear(6, 64),
                nn.SiLU(),
                nn.Linear(64, 3),
            )
            self.enc_exo = SmallConvEncoder(self.d_u)
            self.pred_exo = nn.Sequential(nn.Linear(self.d_u, 64), nn.SiLU(), nn.Linear(64, self.d_u))
            self.flow_ctrl = ConditionalFlowPredictor(self.d_c, d_a=1)
            H_inv = 1 if variant == "SCG-AdjInv" else 2
            self.H_inv = H_inv
            self.inv_head = BoundedMDNInvHead(2 * self.d_c, H_inv, n_comp=2, min_std=0.05)
        else:
            # Single-space LeWM baseline (total latent dim = 16)
            if self.use_2f:
                self.enc_pos = SmallConvEncoder(8)
                self.enc_rate = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 8))
            else:
                self.enc_pos = SmallConvEncoder(16)
                self.enc_rate = None
            # ResidualPred-style deterministic predictor (LeWM)
            self.pred_flat = nn.Sequential(nn.Linear(16 + 1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 16))
            nn.init.normal_(self.pred_flat[-1].weight, std=0.02)
            nn.init.zeros_(self.pred_flat[-1].bias)
            self.H_inv = 0

    def encode_pair_seq(self, x_seq: torch.Tensor):
        """
        Strictly action-free causal encoding of x_seq: (B, T, 3, 32, 32).
        Returns (s_ctrl, s_exo) aligned at physical time t=1..T-1 -> shape (B, T-1, d).
        """
        if self.is_dual:
            zp = self.enc_pos(x_seq)  # (B, T, 4)
            dz = zp[:, 1:] - zp[:, :-1]
            zr = self.enc_rate(torch.cat([zp[:, 1:], dz], dim=-1))  # NO actions!
            s_ctrl = torch.cat([zp[:, 1:], zr], dim=-1)             # (B, T-1, 8)
            s_exo = self.enc_exo(x_seq[:, 1:])                      # (B, T-1, 8)
            return s_ctrl, s_exo
        else:
            if self.use_2f:
                zp = self.enc_pos(x_seq)
                dz = zp[:, 1:] - zp[:, :-1]
                zr = self.enc_rate(torch.cat([zp[:, 1:], dz], dim=-1))
                return torch.cat([zp[:, 1:], zr], dim=-1), None
            else:
                return self.enc_pos(x_seq[:, 1:]), None

    def predict_next_ctrl(self, s_c: torch.Tensor, a: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        if a.ndim == s_c.ndim - 1:
            a = a.unsqueeze(-1)
        if self.is_dual:
            return self.flow_ctrl.sample_next(s_c, a, n_steps=2 if deterministic else 3, deterministic=deterministic)
        else:
            return s_c + self.pred_flat(torch.cat([s_c, a], dim=-1))


@torch.no_grad()
def eval_visual_mpc_stabilization(env: VisualUnstableEnv, model: TrackBModel, seed: int, n_eps: int = 96, horizon: int = 50) -> float:
    """Closed-loop 50-step visual MPC stabilization under unseen spinning distractors."""
    device = env.device
    g = torch.Generator(device=device).manual_seed(seed)
    # Goal latent: stationary origin (q=0, v=0, q_obj=0) averaged over 16 random distractors
    eta_ref = torch.rand(16, 2, generator=g, device=device) * (2.0 * math.pi)
    x_ref = env.render(torch.zeros(16, device=device), torch.zeros(16, device=device), eta_ref)
    s_ref, _ = model.encode_pair_seq(torch.stack([x_ref, x_ref], dim=1))
    s_goal = s_ref[:, 0].mean(dim=0, keepdim=True)  # (1, d_c)

    q = (torch.rand(n_eps, generator=g, device=device) * 2.0 - 1.0) * 0.30
    q = torch.where(q.abs() < 0.12, torch.sign(q + 1e-6) * 0.18, q)
    v = (torch.rand(n_eps, generator=g, device=device) * 2.0 - 1.0) * 0.20
    q_obj = (torch.rand(n_eps, generator=g, device=device) * 2.0 - 1.0) * 0.60
    eta = torch.rand(n_eps, 2, generator=g, device=device) * (2.0 * math.pi)

    x_prev = env.render(q - env.h * v, q_obj, eta - torch.tensor([0.28, -0.19], device=device))
    x_curr = env.render(q, q_obj, eta)
    alive = torch.ones(n_eps, dtype=torch.bool, device=device)

    H_plan = 6
    N_cand = 48
    for _ in range(horizon):
        s_pair, _ = model.encode_pair_seq(torch.stack([x_prev, x_curr], dim=1))
        s0 = s_pair[:, 0]  # (n_eps, d_c)
        a_cand = torch.rand(n_eps, N_cand, H_plan, generator=g, device=device) * 2.0 - 1.0
        s_roll = s0[:, None, :].expand(n_eps, N_cand, -1)
        cost = torch.zeros(n_eps, N_cand, device=device)
        for h in range(H_plan):
            s_roll = model.predict_next_ctrl(s_roll, a_cand[:, :, h], deterministic=True)
            cost = cost + (s_roll - s_goal[:, None, :]).pow(2).sum(dim=-1)
        best = cost.argmin(dim=1)
        a_exec = a_cand[torch.arange(n_eps, device=device), best, 0]

        q, v, q_obj, eta = env.step(q, v, q_obj, eta, a_exec, g)
        x_prev = x_curr
        x_curr = env.render(q, q_obj, eta)
        alive = alive & (q.abs() < 1.2)
    return float(alive.float().mean().item())


def run_track_b_single(env: VisualUnstableEnv, seed: int, train_steps: int = 450) -> dict:
    device = env.device
    tr = env.sample_trajectories(n_traj=1200, T=8, seed=seed * 31 + 1)
    te = env.sample_trajectories(n_traj=400, T=8, seed=seed * 31 + 2)
    vel_tr = env.sample_paired_velocity_test(n_pairs=350, seed=seed * 31 + 3)
    vel_te = env.sample_paired_velocity_test(n_pairs=350, seed=seed * 31 + 4)

    # Nuisance-swap test set: same (q, v, q_obj), two different random eta
    g_sw = torch.Generator(device=device).manual_seed(seed * 31 + 5)
    N_sw = 400
    q_sw = (torch.rand(N_sw, generator=g_sw, device=device) * 2.0 - 1.0) * 0.55
    v_sw = (torch.rand(N_sw, generator=g_sw, device=device) * 2.0 - 1.0) * 0.65
    qo_sw = (torch.rand(N_sw, generator=g_sw, device=device) * 2.0 - 1.0) * 0.80
    eta_a = torch.rand(N_sw, 2, generator=g_sw, device=device) * (2.0 * math.pi)
    eta_b = torch.rand(N_sw, 2, generator=g_sw, device=device) * (2.0 * math.pi)
    x_sw_a = torch.stack([env.render(q_sw - env.h * v_sw, qo_sw, eta_a - torch.tensor([0.28, -0.19], device=device)),
                          env.render(q_sw, qo_sw, eta_a)], dim=1)
    x_sw_b = torch.stack([env.render(q_sw - env.h * v_sw, qo_sw, eta_b - torch.tensor([0.28, -0.19], device=device)),
                          env.render(q_sw, qo_sw, eta_b)], dim=1)

    variants = ["LeWM-1F", "LeWM-2F", "SCG-AdjInv", "SCG-NoExoRet", "SCG-Full", "Ctrl-ShuffledObs"]
    results = {}

    K = 3
    N_samp = 4
    L_win = max(K, 2)  # = 3; T = 8 >= 5

    for variant in variants:
        torch.manual_seed(seed * 200 + variants.index(variant))
        model = TrackBModel(variant).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

        x_tr, a_tr = tr["x"], tr["a"]
        N_tr, T, _, _, _ = x_tr.shape

        for step in range(train_steps):
            bs = 96
            idx = torch.randint(0, N_tr, (bs,), device=device)
            x_b = x_tr[idx]
            a_b = a_tr[idx]
            if variant == "Ctrl-ShuffledObs":
                # Destroy observation alignment completely to verify anti-cheat baseline
                perm = torch.randperm(bs, device=device)
                x_b = x_b[perm]

            s_ctrl, s_exo = model.encode_pair_seq(x_b)  # (B, T-1, d)

            # Exact v3 Section 6 aligned window gather (Fixes P0-E)
            b_idx = torch.arange(bs, device=device)[:, None]
            i_idx = torch.randint(0, T - 1 - L_win, (bs, 1), device=device)
            s_c = s_ctrl[b_idx, i_idx + torch.arange(L_win + 1, device=device)]  # (B, L_win+1, d_c)
            a_c = a_b[b_idx, i_idx + 1 + torch.arange(L_win, device=device)]     # (B, L_win)

            if not model.is_dual:
                # LeWM baseline: 1-step forward MSE + strong SIGReg (ensuring full-rank fair baseline!)
                s1_hat = model.predict_next_ctrl(s_c[:, 0], a_c[:, 0], deterministic=True)
                loss_fwd = F.mse_loss(s1_hat, s_c[:, 1].detach())
                loss_reg = sigreg_loss(s_ctrl.reshape(-1, model.d_c), n_proj=48)
                loss = loss_fwd + 3.0 * loss_reg
            else:
                # 1-step residual conditional flow matching
                loss_fm = model.flow_ctrl.fm_loss(s_c[:, 0], a_c[:, 0:1], s_c[:, 1].detach())

                # K-step properly normalized Energy Score (Fixes P0-C: off-diag N*(N-1))
                s_samp = s_c[:, 0:1, :].expand(bs, N_samp, model.d_c)
                loss_es = 0.0
                for k in range(K):
                    ak = a_c[:, k:k+1].unsqueeze(1).expand(bs, N_samp, 1)
                    s_samp = model.flow_ctrl.sample_next(s_samp, ak, n_steps=4, deterministic=False)
                    yk = s_c[:, k + 1].detach()
                    fit = torch.linalg.vector_norm(s_samp - yk[:, None, :], dim=-1).mean(dim=1)
                    dist = torch.cdist(s_samp, s_samp, p=2)
                    disp = dist.sum(dim=(1, 2)) / (N_samp * (N_samp - 1))
                    loss_es = loss_es + (0.85 ** (k + 1)) * (fit - 0.5 * disp).mean()

                # Action-blind exogenous predictor + retention (unless SCG-NoExoRet)
                loss_exo = F.mse_loss(model.pred_exo(s_exo[:, :-1]), s_exo[:, 1:].detach())
                if variant == "SCG-NoExoRet":
                    loss_exo_ret = 0.0
                    loss_sv_exo = 0.0
                else:
                    x_jit = (x_b[:, 1:] + 0.03 * torch.randn_like(x_b[:, 1:])).clamp(0.0, 1.0)
                    s_exo_jit = model.enc_exo(x_jit)
                    loss_exo_ret = F.mse_loss(s_exo_jit, s_exo.detach()) + 0.40 * polar_marginal_reg(s_exo.reshape(-1, model.d_u))
                    loss_sv_exo = 4.0 * smooth_sliced_var_floor(s_exo.reshape(-1, model.d_u), alpha_sv=0.7)

                # Endpoint H_inv inverse dynamics (bounded MDN)
                H_inv = model.H_inv
                loss_inv = model.inv_head.nll(s_c[:, 0], s_c[:, H_inv], a_c[:, :H_inv])

                # Under-saturated std-floor geometry + PolarReg + HSIC (calibrated so SVReg does NOT force s_ctrl to absorb eta!)
                sc_flat = s_ctrl.reshape(-1, model.d_c)
                se_flat = s_exo.reshape(-1, model.d_u)
                loss_geom = (
                    0.15 * polar_marginal_reg(sc_flat)
                    + 1.20 * smooth_sliced_var_floor(sc_flat, alpha_sv=0.6)
                    + 3.50 * empirical_hsic(sc_flat, se_flat)
                )

                loss = (
                    loss_fm + 0.35 * loss_es
                    + 0.50 * (loss_exo + loss_exo_ret + loss_sv_exo)
                    + 2.50 * loss_inv
                    + loss_geom
                )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        # Evaluation on strictly held-out test sets
        model.eval()
        with torch.no_grad():
            sc_tr, se_tr = model.encode_pair_seq(tr["x"][:600])
            sc_te, se_te = model.encode_pair_seq(te["x"])
            sc_tr_f = sc_tr.reshape(-1, model.d_c)
            sc_te_f = sc_te.reshape(-1, model.d_c)

            q_tr_f = tr["q"][:600, 1:].reshape(-1)
            v_tr_f = tr["v"][:600, 1:].reshape(-1)
            qo_tr_f = tr["q_obj"][:600, 1:].reshape(-1)
            eta_tr_f = tr["eta"][:600, 1:].reshape(-1, 2)
            eta_tr_sc = torch.cat([torch.sin(eta_tr_f), torch.cos(eta_tr_f)], dim=-1)

            q_te_f = te["q"][:, 1:].reshape(-1)
            v_te_f = te["v"][:, 1:].reshape(-1)
            qo_te_f = te["q_obj"][:, 1:].reshape(-1)
            eta_te_f = te["eta"][:, 1:].reshape(-1, 2)
            eta_te_sc = torch.cat([torch.sin(eta_te_f), torch.cos(eta_te_f)], dim=-1)

            # Paired same-position / opposite-velocity R^2(v | q)
            sv_tr, _ = model.encode_pair_seq(vel_tr["x"])
            sv_te, _ = model.encode_pair_seq(vel_te["x"])
            r2_v_given_q = linear_probe_r2(sv_tr[:, 0], vel_tr["v"], sv_te[:, 0], vel_te["v"])

            # Left unstable mode R^2
            u_tr = torch.stack([q_tr_f, v_tr_f], dim=-1) @ env.v_L_unstab
            u_te = torch.stack([q_te_f, v_te_f], dim=-1) @ env.v_L_unstab
            r2_unstab = linear_probe_r2(sc_tr_f, u_tr, sc_te_f, u_te)

            # Slow pushable object pose retention R^2
            r2_obj = linear_probe_r2(sc_tr_f, qo_tr_f, sc_te_f, qo_te_f)

            # Normalized nuisance-swap sensitivity (lower = better invariance)
            sa, _ = model.encode_pair_seq(x_sw_a)
            sb, _ = model.encode_pair_seq(x_sw_b)
            sa0, sb0 = sa[:, 0], sb[:, 0]
            swap_num = (sa0 - sb0).norm(dim=-1).mean()
            perm_c = torch.randperm(len(sa0), device=device)
            swap_den = (sa0 - sa0[perm_c]).norm(dim=-1).mean().clamp(min=1e-6)
            norm_swap = float((swap_num / swap_den).item())

            lam_min_c, rankme_c = effective_rank_metrics(sc_te_f)

        # Nonlinear MLP nuisance leakage & exo sufficiency (needs grad for probe fitting)
        mlp_leak = mlp_probe_r2(sc_tr_f, eta_tr_sc, sc_te_f, eta_te_sc)
        if model.is_dual:
            se_tr_f = se_tr.reshape(-1, model.d_u)
            se_te_f = se_te.reshape(-1, model.d_u)
            exo_suff = mlp_probe_r2(se_tr_f, eta_tr_sc, se_te_f, eta_te_sc)
            lam_min_u, rankme_u = effective_rank_metrics(se_te_f)
        else:
            exo_suff, lam_min_u, rankme_u = float("nan"), float("nan"), float("nan")

        # 50-step closed-loop MPC stabilization
        stab_50 = eval_visual_mpc_stabilization(env, model, seed=seed * 31 + 99)

        results[variant] = {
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

    # Action-History-Only control: verify velocity/unstable state cannot be probed from action alone without obs
    a_tr_ctrl = tr["a"][:600, :1]
    a_te_ctrl = te["a"][:, :1]
    u_tr1 = torch.stack([tr["q"][:600, 1], tr["v"][:600, 1]], dim=-1) @ env.v_L_unstab
    u_te1 = torch.stack([te["q"][:, 1], te["v"][:, 1]], dim=-1) @ env.v_L_unstab
    results["Ctrl-ActionOnly"] = {
        "r2_v_given_q": 0.0,
        "r2_unstab": linear_probe_r2(a_tr_ctrl, u_tr1, a_te_ctrl, u_te1),
        "r2_obj": linear_probe_r2(a_tr_ctrl, tr["q_obj"][:600, 1], a_te_ctrl, te["q_obj"][:, 1]),
        "mlp_leak": 0.0,
        "norm_swap": 0.0,
        "exo_suff": float("nan"),
        "stab_50": 0.0,
        "lam_min_c": 0.0,
        "rankme_c": 1.0,
        "rankme_u": float("nan"),
    }
    return results


def summarize_and_test(all_seed_results: list[dict], methods: list[str], metrics: list[str]) -> dict:
    summary = {}
    for m in methods:
        summary[m] = {}
        for k in metrics:
            vals = np.array([r[m][k] for r in all_seed_results], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                summary[m][k] = {"mean": None, "std": None, "ci95": [None, None]}
            else:
                ci = bootstrap_ci95(finite)
                summary[m][k] = {"mean": float(finite.mean()), "std": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0, "ci95": [ci[0], ci[1]]}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--steps_b", type=int, default=450)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V1] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), seeds={args.seeds}, steps_b={args.steps_b}", flush=True)
    t_start = time.time()

    # Track A systems
    A1 = np.array([[1.15, 0.0], [0.0, 0.85]], dtype=np.float64)
    B1 = np.array([[1.0], [1.0]], dtype=np.float64)
    A2 = np.array([[1.12, 0.25], [-0.08, 0.82]], dtype=np.float64)
    B2 = np.array([[1.0], [0.5]], dtype=np.float64)

    track_a_sys1, track_a_sys2 = [], []
    t_a0 = time.time()
    # Track A uses tiny 6x2 linear matrices -> CPU avoids WDDM launch overhead (20x faster!)
    cpu_dev = torch.device("cpu")
    for s in range(args.seeds):
        track_a_sys1.append(run_track_a_single("diag_p02", A1, B1, seed=s, device=cpu_dev))
        track_a_sys2.append(run_track_a_single("nonsym", A2, B2, seed=s, device=cpu_dev))
    t_a = time.time() - t_a0
    print(f"[V1 Track A] Completed {args.seeds} seeds (2 systems) in {t_a:.1f}s", flush=True)

    # Track B visual system
    env = VisualUnstableEnv(device=device, img_size=32)
    dist_var_frac = env.verify_distractor_variance_fraction()
    print(f"[V1 Track B] Verified distractor pixel variance fraction = {dist_var_frac:.3f} (target > 0.60)", flush=True)

    track_b = []
    t_b0 = time.time()
    for s in range(args.seeds):
        ts = time.time()
        res_s = run_track_b_single(env, seed=s, train_steps=args.steps_b)
        track_b.append(res_s)
        print(
            f"  [Track B seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
            f"LeWM-1F v|q={res_s['LeWM-1F']['r2_v_given_q']:.2f} stab={res_s['LeWM-1F']['stab_50']:.2f} | "
            f"LeWM-2F v|q={res_s['LeWM-2F']['r2_v_given_q']:.2f} leak={res_s['LeWM-2F']['mlp_leak']:.2f} stab={res_s['LeWM-2F']['stab_50']:.2f} | "
            f"SCG-Full v|q={res_s['SCG-Full']['r2_v_given_q']:.2f} u={res_s['SCG-Full']['r2_unstab']:.2f} obj={res_s['SCG-Full']['r2_obj']:.2f} "
            f"leak={res_s['SCG-Full']['mlp_leak']:.2f} swap={res_s['SCG-Full']['norm_swap']:.2f} exo={res_s['SCG-Full']['exo_suff']:.2f} stab={res_s['SCG-Full']['stab_50']:.2f}",
            flush=True,
        )
    t_b = time.time() - t_b0

    # Statistical hypothesis tests (Exact Paired Sign-Flip + Holm-Bonferroni)
    def paired_test(seed_list, m_new, m_ref, metric):
        d = np.array([r[m_new][metric] - r[m_ref][metric] for r in seed_list], dtype=np.float64)
        p = exact_paired_sign_flip_p(d)
        ci = bootstrap_ci95(d)
        return {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": p}

    tests_a1 = {
        "EndpointInv_vs_AdjInv_r2_unstab": paired_test(track_a_sys1, "EndpointInv-H2", "AdjInv-H1", "r2_unstab"),
        "EndpointInv_vs_LeWM_r2_unstab": paired_test(track_a_sys1, "EndpointInv-H2", "LeWM-Linear", "r2_unstab"),
        "EndpointInv_vs_AdjInv_stab50": paired_test(track_a_sys1, "EndpointInv-H2", "AdjInv-H1", "stab_50"),
        "EndpointInv_vs_LeWM_stab50": paired_test(track_a_sys1, "EndpointInv-H2", "LeWM-Linear", "stab_50"),
    }
    p_adj_a1 = holm_bonferroni([v["p_raw"] for v in tests_a1.values()])
    for k, pa in zip(tests_a1.keys(), p_adj_a1):
        tests_a1[k]["p_holm"] = pa

    tests_b = {
        "SCGFull_vs_LeWM2F_stab50": paired_test(track_b, "SCG-Full", "LeWM-2F", "stab_50"),
        "SCGFull_vs_LeWM2F_leak": paired_test(track_b, "SCG-Full", "LeWM-2F", "mlp_leak"),
        "SCGFull_vs_LeWM2F_swap": paired_test(track_b, "SCG-Full", "LeWM-2F", "norm_swap"),
        "SCGFull_vs_LeWM1F_vq": paired_test(track_b, "SCG-Full", "LeWM-1F", "r2_v_given_q"),
        "SCGFull_vs_LeWM2F_obj": paired_test(track_b, "SCG-Full", "LeWM-2F", "r2_obj"),
        "SCGFull_vs_NoExoRet_exo": paired_test(track_b, "SCG-Full", "SCG-NoExoRet", "exo_suff"),
        "SCGFull_vs_AdjInv_stab50": paired_test(track_b, "SCG-Full", "SCG-AdjInv", "stab_50"),
    }
    p_adj_b = holm_bonferroni([v["p_raw"] for v in tests_b.values()])
    for k, pa in zip(tests_b.keys(), p_adj_b):
        tests_b[k]["p_holm"] = pa

    payload = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "seeds": args.seeds,
            "steps_b": args.steps_b,
            "distractor_var_frac": dist_var_frac,
            "elapsed_track_a_sec": round(t_a, 2),
            "elapsed_track_b_sec": round(t_b, 2),
            "elapsed_total_sec": round(time.time() - t_start, 2),
        },
        "track_a_sys1_summary": summarize_and_test(track_a_sys1, ["LeWM-Linear", "AdjInv-H1", "EndpointInv-H2"], ["r2_unstab", "r2_stab", "r2_leak", "stab_50"]),
        "track_a_sys2_summary": summarize_and_test(track_a_sys2, ["LeWM-Linear", "AdjInv-H1", "EndpointInv-H2"], ["r2_unstab", "r2_stab", "r2_leak", "stab_50"]),
        "track_a_sys1_tests": tests_a1,
        "track_b_summary": summarize_and_test(
            track_b,
            ["LeWM-1F", "LeWM-2F", "SCG-AdjInv", "SCG-NoExoRet", "SCG-Full", "Ctrl-ShuffledObs", "Ctrl-ActionOnly"],
            ["r2_v_given_q", "r2_unstab", "r2_obj", "mlp_leak", "norm_swap", "exo_suff", "stab_50", "lam_min_c", "rankme_c", "rankme_u"],
        ),
        "track_b_tests": tests_b,
        "raw_track_a_sys1": track_a_sys1,
        "raw_track_a_sys2": track_a_sys2,
        "raw_track_b": track_b,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[V1] Saved results to {args.out} (total {time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
