"""
SCG-JEPA V3 Verification Experiment (n=12 paired seeds, RX 9070)
Manifold Geometry x Nuisance x Soft-vs-ExactOT Regularization Matrix (Tests Axiom A2 vs F3).

Strict equal-capacity protocol:
  - 3 True Worlds (all intrinsic dim d_int = 2, nonlinearly embedded in D_obs = 16):
      1) Gaussian  (R^2, stationary AR(1), Euclidean geodesic)
      2) Sphere    (S^2 subset R^3, geodesic random walk, great-circle geodesic)
      3) Torus     (T^2 = S^1 x S^1 subset R^4, wrapped Brownian drift, flat Clifford geodesic)
  - 4 Equal-Capacity Regularizers (all identical 16->64->64->4 encoder + 4->64->4 predictor):
      1) SIGReg           (isotropic Gaussian Epps-Pulley on R^4)
      2) Spherical-Polar  (unit sphere S^3 uniformity + decoupled radius control)
      3) Joint-Torus      (joint 2D Fourier harmonic uniformity on (S^1)^2, NOT marginal-only!)
      4) UnderSat-SVReg   (under-saturated std-floor sliced variance alpha=0.70)
  - 2 Nuisance Regimes: nuis=0 vs nuis=high (6D slow spinning nuisance = ~65% obs variance)
  - 2 Enforcement Regimes: Soft (lam=0.5) vs ExactOT (strong Sinkhorn-OT matching to target prior)

All metrics computed on strictly held-out test split; exact paired sign-flip + Holm-Bonferroni
with hard NaN/Inf assertions and deterministic integer seeds.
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
from scipy.stats import spearmanr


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
# True Manifold Worlds & Smooth Nonlinear Observation Diffeomorphism
# ==============================================================================

class ManifoldWorld:
    def __init__(self, world_type: str, high_nuis: bool, seed: int, device: torch.device):
        self.world_type = world_type
        self.high_nuis = high_nuis
        self.device = device
        self.d_obs = 16
        self.d_nuis = 6

        g = torch.Generator(device=device).manual_seed(seed * 97 + {"Gaussian": 1, "Sphere": 2, "Torus": 3}[world_type])
        # Build smooth near-orthogonal nonlinear mixing map R^10 -> R^16
        raw_Q = torch.randn(self.d_obs, self.d_obs, generator=g, device=device)
        Q, _ = torch.linalg.qr(raw_Q)
        self.Q = Q  # (16, 16)
        self.W_nl = torch.randn(self.d_obs, self.d_obs, generator=g, device=device) * 0.25

    def _embed_world(self, state: torch.Tensor) -> torch.Tensor:
        if self.world_type == "Gaussian":
            return state  # (N, 2)
        if self.world_type == "Sphere":
            return state  # (N, 3) on S^2
        # Torus: state is (theta1, theta2) -> (cos t1, sin t1, cos t2, sin t2)
        return torch.stack([
            torch.cos(state[..., 0]), torch.sin(state[..., 0]),
            torch.cos(state[..., 1]), torch.sin(state[..., 1]),
        ], dim=-1)

    def _observe(self, state: torch.Tensor, nuis: torch.Tensor) -> torch.Tensor:
        emb = self._embed_world(state)  # (..., d_e) where d_e in {2, 3, 4}
        # Normalize signal variance to unit per axis
        emb = emb / emb.std(dim=0, keepdim=True).clamp(min=0.2)
        pad = torch.zeros(*emb.shape[:-1], 4 - emb.shape[-1], device=self.device)
        sig4 = torch.cat([emb, pad], dim=-1)  # (..., 4)
        # Scale nuisance so it accounts for ~65% of obs variance when high_nuis=True
        if self.high_nuis:
            # 4 signal dims (var ~1 each -> 4) vs 6 nuisance dims (std 1.15 -> var ~7.94 -> ~66% variance)
            nuis_part = nuis * 1.15
        else:
            nuis_part = torch.zeros_like(nuis)
        z_pad = torch.zeros(*emb.shape[:-1], self.d_obs - 4 - self.d_nuis, device=self.device)
        raw = torch.cat([sig4, nuis_part, z_pad], dim=-1)  # (..., 16)
        # Smooth invertible-like nonlinear distortion + orthogonal rotation
        h = raw + 0.30 * torch.tanh(raw @ self.W_nl)
        return h @ self.Q

    @torch.no_grad()
    def sample_pairs(self, n_pairs: int, seed: int) -> dict:
        g = torch.Generator(device=self.device).manual_seed(seed)
        if self.world_type == "Gaussian":
            s0 = torch.randn(n_pairs, 2, generator=g, device=self.device)
            s1 = math.sqrt(1.0 - 0.16) * s0 + 0.40 * torch.randn(n_pairs, 2, generator=g, device=self.device)
        elif self.world_type == "Sphere":
            u0 = torch.randn(n_pairs, 3, generator=g, device=self.device)
            s0 = u0 / u0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            step = torch.randn(n_pairs, 3, generator=g, device=self.device) * 0.35
            # Tangent projection + exponential map (retraction)
            tang = step - (step * s0).sum(dim=-1, keepdim=True) * s0
            s1 = s0 + tang
            s1 = s1 / s1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:  # Torus
            s0 = torch.rand(n_pairs, 2, generator=g, device=self.device) * (2.0 * math.pi)
            dth = torch.randn(n_pairs, 2, generator=g, device=self.device) * 0.35
            s1 = (s0 + dth) % (2.0 * math.pi)

        # Independent slow AR(1) nuisance (high temporal predictability -> classic Anran Xu / F4 trap!)
        n0 = torch.randn(n_pairs, self.d_nuis, generator=g, device=self.device)
        n1 = 0.96 * n0 + math.sqrt(1.0 - 0.96 ** 2) * torch.randn(n_pairs, self.d_nuis, generator=g, device=self.device)

        x0 = self._observe(s0, n0)
        x1 = self._observe(s1, n1)
        return {
            "x0": x0, "x1": x1,
            "s0": s0, "s1": s1,
            "emb0": self._embed_world(s0),
            "n0": n0,
        }

    def true_geodesic(self, s_a: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
        if self.world_type == "Gaussian":
            return torch.linalg.vector_norm(s_a - s_b, dim=-1)
        if self.world_type == "Sphere":
            dot = (s_a * s_b).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            return torch.acos(dot)
        # Torus flat Clifford geodesic
        diff = torch.abs(s_a - s_b)
        d_wrap = torch.minimum(diff, 2.0 * math.pi - diff)
        return torch.linalg.vector_norm(d_wrap, dim=-1)


# ==============================================================================
# Regularizers & Entropic Sinkhorn-OT Distribution Matching
# ==============================================================================

def sigreg_epps_pulley(z: torch.Tensor, n_proj: int = 48) -> torch.Tensor:
    d = z.shape[-1]
    dirs = F.normalize(torch.randn(d, n_proj, device=z.device), dim=0)
    proj = z @ dirs  # (B, M)
    t_grid = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5], device=z.device)
    pt = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cf_re = torch.cos(pt).mean(dim=0)
    cf_im = torch.sin(pt).mean(dim=0)
    target = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    w = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    return (w * ((cf_re - target).pow(2) + cf_im.pow(2))).mean() * 4.0


def spherical_polar_reg(z: torch.Tensor, target_r: float = 2.0) -> torch.Tensor:
    r = torch.linalg.vector_norm(z, dim=-1)
    loss_r = (r - target_r).pow(2).mean() * 0.5 + F.relu(0.5 - r).pow(2).mean()
    u = z / r.clamp(min=1e-4).unsqueeze(-1)
    sq = torch.cdist(u, u, p=2).pow(2)
    mask = ~torch.eye(len(u), dtype=torch.bool, device=z.device)
    loss_unif = torch.log(torch.exp(-2.0 * sq[mask]).mean().clamp(min=1e-8))
    return loss_r + 0.5 * loss_unif


def joint_torus_reg(z: torch.Tensor) -> torch.Tensor:
    r"""
    Joint Clifford Torus (S^1 x S^1) uniformity via 2D joint Fourier harmonics:
      E[exp(i (k1*phi1 + k2*phi2))] = 0 for all (k1, k2) in {-2..2}^2 \ {(0,0)}.
    Enforces JOINT coverage (unlike separate marginal angle uniformity!).
    """
    p1 = z[:, 0:2]
    p2 = z[:, 2:4]
    r1 = torch.linalg.vector_norm(p1, dim=-1)
    r2 = torch.linalg.vector_norm(p2, dim=-1)
    loss_circle = (r1 - 1.0).pow(2).mean() + (r2 - 1.0).pow(2).mean()
    u1 = p1 / r1.clamp(min=1e-4).unsqueeze(-1)
    u2 = p2 / r2.clamp(min=1e-4).unsqueeze(-1)
    phi1 = torch.atan2(u1[:, 1], u1[:, 0])
    phi2 = torch.atan2(u2[:, 1], u2[:, 0])

    # All 24 non-zero joint harmonics (k1, k2) in {-2,-1,0,1,2}^2 \ {(0,0)}
    harm_loss = 0.0
    cnt = 0
    for k1 in (-2, -1, 0, 1, 2):
        for k2 in (-2, -1, 0, 1, 2):
            if k1 == 0 and k2 == 0:
                continue
            ang = k1 * phi1 + k2 * phi2
            harm_loss = harm_loss + torch.cos(ang).mean().pow(2) + torch.sin(ang).mean().pow(2)
            cnt += 1
    return loss_circle + 2.0 * (harm_loss / cnt)


def undersat_svreg(z: torch.Tensor, target_rms: float = 2.0, alpha: float = 0.70, n_proj: int = 48) -> torch.Tensor:
    d = z.shape[-1]
    gamma0 = alpha * target_rms / math.sqrt(d)
    dirs = F.normalize(torch.randn(d, n_proj, device=z.device), dim=0)
    proj = z @ dirs
    std = torch.sqrt(proj.var(dim=0, unbiased=False) + 1e-4)
    floor_loss = (F.softplus(12.0 * (gamma0 - std)) / 12.0).mean()
    rms = torch.sqrt(z.pow(2).sum(dim=-1).mean() + 1e-6)
    rad_loss = (rms - target_rms).pow(2) * 0.25
    return floor_loss + rad_loss


def sinkhorn_ot_loss(z: torch.Tensor, target: torch.Tensor, eps: float = 0.15, n_iters: int = 12) -> torch.Tensor:
    """Differentiable entropic Sinkhorn OT (debiased Sinkhorn divergence S_eps(P, Q))."""
    def ot_cost(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        C = torch.cdist(a, b, p=2).pow(2)  # (N, M)
        K = -C / eps
        n, m = C.shape
        log_u = torch.zeros(n, device=C.device)
        log_v = torch.zeros(m, device=C.device)
        log_a = -math.log(n)
        log_b = -math.log(m)
        for _ in range(n_iters):
            log_u = log_a - torch.logsumexp(K + log_v.unsqueeze(0), dim=1)
            log_v = log_b - torch.logsumexp(K + log_u.unsqueeze(1), dim=0)
        P = torch.exp(K + log_u.unsqueeze(1) + log_v.unsqueeze(0))
        return (P * C).sum()

    # Subsample 128 for fast O(N^2) Sinkhorn on GPU
    n_sub = min(128, len(z), len(target))
    za, tb = z[:n_sub], target[:n_sub]
    return (ot_cost(za, tb) - 0.5 * ot_cost(za, za.detach()) - 0.5 * ot_cost(tb, tb)).clamp(min=0.0)


def sample_prior(reg_name: str, n: int, d: int, device: torch.device) -> torch.Tensor:
    if reg_name == "SIGReg":
        return torch.randn(n, d, device=device)
    if reg_name == "Spherical-Polar":
        u = F.normalize(torch.randn(n, d, device=device), dim=-1)
        return u * 2.0
    if reg_name == "Joint-Torus":
        th = torch.rand(n, 2, device=device) * (2.0 * math.pi)
        return torch.stack([torch.cos(th[:, 0]), torch.sin(th[:, 0]), torch.cos(th[:, 1]), torch.sin(th[:, 1])], dim=-1)
    # UnderSat-SVReg: standard isotropic Gaussian scaled to target_rms=2.0
    return torch.randn(n, d, device=device)


def native_latent_geodesic(reg_name: str, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
    if reg_name == "Spherical-Polar":
        ua = F.normalize(za, dim=-1)
        ub = F.normalize(zb, dim=-1)
        return torch.acos((ua * ub).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    if reg_name == "Joint-Torus":
        p1a = torch.atan2(za[:, 1], za[:, 0])
        p2a = torch.atan2(za[:, 3], za[:, 2])
        p1b = torch.atan2(zb[:, 1], zb[:, 0])
        p2b = torch.atan2(zb[:, 3], zb[:, 2])
        d1 = torch.abs(p1a - p1b)
        d1 = torch.minimum(d1, 2.0 * math.pi - d1)
        d2 = torch.abs(p2a - p2b)
        d2 = torch.minimum(d2, 2.0 * math.pi - d2)
        return torch.sqrt(d1.pow(2) + d2.pow(2) + 1e-8)
    return torch.linalg.vector_norm(za - zb, dim=-1)


# ==============================================================================
# Equal-Capacity Encoder + Predictor & Probes
# ==============================================================================

class V3Model(nn.Module):
    def __init__(self, d_obs: int = 16, d_lat: int = 4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_obs, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, d_lat),
        )
        self.pred = nn.Sequential(
            nn.Linear(d_lat, 64), nn.SiLU(),
            nn.Linear(64, d_lat),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)


def eval_mlp_readout_nll_and_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor, seed: int = 0) -> Tuple[float, float]:
    """Train held-out Gaussian heteroscedastic-floor MLP readout probe on frozen latents."""
    torch.manual_seed(seed)
    d_in, d_out = z_tr.shape[-1], y_tr.shape[-1]
    probe = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, 2 * d_out)).to(z_tr.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(180):
        out = probe(z_tr)
        mu, raw_s = out[:, :d_out], out[:, d_out:]
        std = F.softplus(raw_s) + 0.03
        nll = (0.5 * ((y_tr - mu) / std).pow(2) + torch.log(std) + 0.5 * math.log(2.0 * math.pi)).sum(dim=-1).mean()
        opt.zero_grad()
        nll.backward()
        opt.step()
    with torch.no_grad():
        out = probe(z_te)
        mu, raw_s = out[:, :d_out], out[:, d_out:]
        std = F.softplus(raw_s) + 0.03
        te_nll = float((0.5 * ((y_te - mu) / std).pow(2) + torch.log(std) + 0.5 * math.log(2.0 * math.pi)).sum(dim=-1).mean().item())
        ss_res = ((y_te - mu) ** 2).sum()
        ss_tot = ((y_te - y_te.mean(dim=0)) ** 2).sum().clamp(min=1e-8)
        te_r2 = float((1.0 - ss_res / ss_tot).item())
    return te_nll, te_r2


def ridge_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor) -> float:
    N, D = z_tr.shape
    X = torch.cat([z_tr, torch.ones(N, 1, device=z_tr.device)], dim=-1)
    Xt = torch.cat([z_te, torch.ones(len(z_te), 1, device=z_te.device)], dim=-1)
    reg = 1e-3 * torch.eye(D + 1, device=z_tr.device)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(X.T @ X + reg, X.T @ y_tr)
    pred = Xt @ W
    ss_res = ((y_te - pred) ** 2).sum()
    ss_tot = ((y_te - y_te.mean(dim=0)) ** 2).sum().clamp(min=1e-8)
    return float((1.0 - ss_res / ss_tot).item())


def run_v3_cell(
    world: ManifoldWorld,
    tr: dict,
    te: dict,
    reg_name: str,
    enforcement: str,
    seed: int,
    steps: int = 360,
) -> dict:
    device = world.device
    torch.manual_seed(seed)
    model = V3Model(d_obs=world.d_obs, d_lat=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    x0_tr, x1_tr = tr["x0"], tr["x1"]
    N_tr = len(x0_tr)
    reg_fn = {
        "SIGReg": sigreg_epps_pulley,
        "Spherical-Polar": spherical_polar_reg,
        "Joint-Torus": joint_torus_reg,
        "UnderSat-SVReg": undersat_svreg,
    }[reg_name]

    lam_reg = 0.6 if enforcement == "Soft" else 3.5
    use_ot = (enforcement == "ExactOT") and (reg_name != "UnderSat-SVReg")

    last_reg_res = 0.0
    for _ in range(steps):
        idx = torch.randint(0, N_tr, (256,), device=device)
        z0 = model(x0_tr[idx])
        z1 = model(x1_tr[idx])
        loss_align = F.mse_loss(model.pred(z0), z1.detach())
        l_reg = reg_fn(z0)
        if use_ot:
            prior_samp = sample_prior(reg_name, 128, 4, device)
            l_ot = sinkhorn_ot_loss(z0, prior_samp, eps=0.18, n_iters=10)
            loss_reg_tot = lam_reg * l_reg + 2.5 * l_ot
            last_reg_res = float((l_reg + l_ot).detach().item())
        else:
            loss_reg_tot = lam_reg * l_reg
            last_reg_res = float(l_reg.detach().item())
        loss = loss_align + loss_reg_tot
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        z_tr = model(tr["x0"])
        z_te = model(te["x0"])
        # Geodesic distortion on 2000 held-out random pairs
        g_p = torch.Generator(device=device).manual_seed(seed + 888)
        ia = torch.randint(0, len(z_te), (2000,), generator=g_p, device=device)
        ib = torch.randint(0, len(z_te), (2000,), generator=g_p, device=device)
        d_true = world.true_geodesic(te["s0"][ia], te["s0"][ib])
        d_lat = native_latent_geodesic(reg_name, z_te[ia], z_te[ib])
        d_true_np = d_true.cpu().numpy()
        d_lat_np = d_lat.cpu().numpy()
        rho = float(spearmanr(d_lat_np, d_true_np).statistic)
        if not math.isfinite(rho):
            rho = 0.0
        # Optimal scale-invariant metric stress: min_c ||c*d_lat - d_true||_2 / ||d_true||_2
        c_opt = float(np.dot(d_lat_np, d_true_np) / max(np.dot(d_lat_np, d_lat_np), 1e-8))
        stress = float(np.linalg.norm(c_opt * d_lat_np - d_true_np) / max(np.linalg.norm(d_true_np), 1e-8))
        lin_r2 = ridge_r2(z_tr, tr["emb0"], z_te, te["emb0"])

    te_nll, mlp_r2 = eval_mlp_readout_nll_and_r2(z_tr, tr["emb0"], z_te, te["emb0"], seed=seed + 31)
    nuis_leak = None
    if world.high_nuis:
        _, nuis_leak = eval_mlp_readout_nll_and_r2(z_tr, tr["n0"], z_te, te["n0"], seed=seed + 61)

    return {
        "geod_rho": rho,
        "geod_stress": stress,
        "readout_nll": te_nll,
        "mlp_r2": mlp_r2,
        "linear_r2": lin_r2,
        "nuis_leak": nuis_leak,
        "reg_residual": last_reg_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V3] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), seeds={args.seeds}, steps={args.steps}", flush=True)
    t0 = time.time()

    worlds = ["Gaussian", "Sphere", "Torus"]
    regs = ["SIGReg", "Spherical-Polar", "Joint-Torus", "UnderSat-SVReg"]
    nuis_modes = [False, True]
    enforcements = ["Soft", "ExactOT"]

    raw_seeds = []
    for s in range(args.seeds):
        ts = time.time()
        seed_rec = {"seed_id": s, "cells": {}}
        cell_i = 0
        for w_name in worlds:
            for high_nuis in nuis_modes:
                world = ManifoldWorld(w_name, high_nuis=high_nuis, seed=s, device=device)
                tr = world.sample_pairs(n_pairs=2000, seed=s * 1000 + cell_i * 10 + 1)
                te = world.sample_pairs(n_pairs=800, seed=s * 1000 + cell_i * 10 + 2)
                n_tag = "HighNuis" if high_nuis else "NoNuis"
                for enf in enforcements:
                    for r_name in regs:
                        key = f"{w_name}|{n_tag}|{enf}|{r_name}"
                        seed_rec["cells"][key] = run_v3_cell(
                            world, tr, te, r_name, enf,
                            seed=s * 10000 + cell_i * 50 + regs.index(r_name),
                            steps=args.steps,
                        )
                    cell_i += 1
        raw_seeds.append(seed_rec)
        # Concise per-seed printout on key matched vs mismatched stress (NoNuis, Soft)
        c = seed_rec["cells"]
        print(
            f"  [V3 seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
            f"G(SIG/Sph/Tor)={c['Gaussian|NoNuis|Soft|SIGReg']['geod_stress']:.3f}/{c['Gaussian|NoNuis|Soft|Spherical-Polar']['geod_stress']:.3f}/{c['Gaussian|NoNuis|Soft|Joint-Torus']['geod_stress']:.3f} | "
            f"S(Sph/SIG/Tor)={c['Sphere|NoNuis|Soft|Spherical-Polar']['geod_stress']:.3f}/{c['Sphere|NoNuis|Soft|SIGReg']['geod_stress']:.3f}/{c['Sphere|NoNuis|Soft|Joint-Torus']['geod_stress']:.3f} | "
            f"T(Tor/Sph/SIG)={c['Torus|NoNuis|Soft|Joint-Torus']['geod_stress']:.3f}/{c['Torus|NoNuis|Soft|Spherical-Polar']['geod_stress']:.3f}/{c['Torus|NoNuis|Soft|SIGReg']['geod_stress']:.3f} | "
            f"HighNuis-G-Leak(Soft/OT)={c['Gaussian|HighNuis|Soft|SIGReg']['nuis_leak']:.2f}/{c['Gaussian|HighNuis|ExactOT|SIGReg']['nuis_leak']:.2f}",
            flush=True,
        )

    # Summarize all cells
    all_keys = list(raw_seeds[0]["cells"].keys())
    summary = {}
    for key in all_keys:
        summary[key] = {}
        for m in ("geod_rho", "geod_stress", "readout_nll", "mlp_r2", "linear_r2", "reg_residual"):
            arr = np.array([r["cells"][key][m] for r in raw_seeds], dtype=np.float64)
            ci = bootstrap_ci95(arr)
            summary[key][m] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}
        if raw_seeds[0]["cells"][key]["nuis_leak"] is not None:
            arr = np.array([r["cells"][key]["nuis_leak"] for r in raw_seeds], dtype=np.float64)
            ci = bootstrap_ci95(arr)
            summary[key]["nuis_leak"] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}

    # Pre-registered Holm family: matched native geometry vs mismatched regularizers + Soft vs ExactOT nuisance test
    def gs(key, m):
        return np.array([r["cells"][key][m] for r in raw_seeds], dtype=np.float64)

    test_specs = [
        ("Torus_NoNuis_Soft_JointTorus_vs_SIGReg_stress", "Torus|NoNuis|Soft|Joint-Torus", "Torus|NoNuis|Soft|SIGReg", "geod_stress"),
        ("Torus_NoNuis_Soft_JointTorus_vs_SphPolar_stress", "Torus|NoNuis|Soft|Joint-Torus", "Torus|NoNuis|Soft|Spherical-Polar", "geod_stress"),
        ("Torus_NoNuis_Soft_JointTorus_vs_SIGReg_nll", "Torus|NoNuis|Soft|Joint-Torus", "Torus|NoNuis|Soft|SIGReg", "readout_nll"),
        ("Sphere_NoNuis_Soft_SphPolar_vs_SIGReg_stress", "Sphere|NoNuis|Soft|Spherical-Polar", "Sphere|NoNuis|Soft|SIGReg", "geod_stress"),
        ("Sphere_NoNuis_Soft_SphPolar_vs_JointTorus_stress", "Sphere|NoNuis|Soft|Spherical-Polar", "Sphere|NoNuis|Soft|Joint-Torus", "geod_stress"),
        ("Gaussian_NoNuis_Soft_SIGReg_vs_JointTorus_stress", "Gaussian|NoNuis|Soft|SIGReg", "Gaussian|NoNuis|Soft|Joint-Torus", "geod_stress"),
        ("Gaussian_NoNuis_Soft_SIGReg_vs_SphPolar_stress", "Gaussian|NoNuis|Soft|SIGReg", "Gaussian|NoNuis|Soft|Spherical-Polar", "geod_stress"),
        ("Torus_NoNuis_OT_JointTorus_vs_SIGReg_stress", "Torus|NoNuis|ExactOT|Joint-Torus", "Torus|NoNuis|ExactOT|SIGReg", "geod_stress"),
        ("Sphere_NoNuis_OT_SphPolar_vs_SIGReg_stress", "Sphere|NoNuis|ExactOT|Spherical-Polar", "Sphere|NoNuis|ExactOT|SIGReg", "geod_stress"),
        ("Gaussian_HighNuis_OT_vs_Soft_SIGReg_leak", "Gaussian|HighNuis|ExactOT|SIGReg", "Gaussian|HighNuis|Soft|SIGReg", "nuis_leak"),
    ]
    paired_tests = {}
    for lbl, ka, kb, m in test_specs:
        d = gs(ka, m) - gs(kb, m)
        ci = bootstrap_ci95(d)
        paired_tests[lbl] = {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": exact_paired_sign_flip_p(d)}
    padj = holm_bonferroni([v["p_raw"] for v in paired_tests.values()])
    for k, pa in zip(paired_tests.keys(), padj):
        paired_tests[k]["p_holm"] = pa

    payload = {
        "meta": {
            "experiment": "V3",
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
    print(f"[V3] Saved cleanly to {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
