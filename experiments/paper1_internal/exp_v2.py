"""
SCG-JEPA Experiment V2 (Strict v3 Spec)
- Environment: Continuous 2D Asymmetric Irreversible U-Maze + Mandatory Movable Block (32x32 RGB pixels)
  * Solid central U-barrier blocking direct L2 path (x in [0.36, 0.64], y in [0.24, 0.80])
  * Asymmetric one-way top gate at x=0.50, y in [0.80, 0.95]: allows LEFT->RIGHT only, blocks RIGHT->LEFT!
  * Mandatory movable pushable block b_t (irreversible push dynamics against barriers/corridor)
  * Exact Oracle Capped Directed Shortest-Path Distance D_C (cap C=35) via scipy Dijkstra on 24x24 directed grid
- 7 Matched-Capacity Models (n=12 paired seeds, 8 post-warmup checkpoints per seed):
  1. 1Step-L2
  2. 1Step-SymDist (capped primal-dual symmetric distance)
  3. 1Step-QM (capped primal-dual asymmetric IQE quasimetric)
  4. MultiES-L2 (K=8 multi-step Energy Score + 1-step FM, Euclidean L2 planning)
  5. MultiES-SymDist (K=8 multi-step ES + symmetric capped distance)
  6. MultiES-DetachedQM (K=8 multi-step ES + asymmetric IQE quasimetric, s.detach())
  7. MultiES-CoupledQM (K=8 multi-step ES + asymmetric IQE quasimetric, weak encoder coupling)
  + Oracle-Dynamics + Oracle-ShortestPath upper bound (identical CEM budget)
- Metrics:
  * Asymmetric right->left detour planning success rate & mandatory block-push success rate
  * Signed Spearman rho(-val_err, success) across seeds & detrended post-warmup checkpoints
  * Held-out checkpoint selection regret (1-step MSE vs. K-step/QM validation)
  * Oracle capped directed shortest-path calibration rho(Q_omega, D_C), asymmetry accuracy, constraint violations
  * Block pose linear R^2
"""

import argparse
import itertools
import json
import math
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Statistics & Probing
# ==============================================================================

def exact_paired_sign_flip_p(diffs: np.ndarray) -> float:
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(diffs.mean())
    if obs < 1e-12:
        return 1.0
    if n <= 16:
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


def fit_ridge_decoder(z_tr: torch.Tensor, y_tr: torch.Tensor, lam: float = 1e-2):
    """Fit frozen linear decoder from latent z to physical coordinates y."""
    with torch.no_grad():
        z = z_tr.double()
        y = y_tr.double()
        mu = z.mean(0, keepdim=True)
        sd = z.std(0, keepdim=True).clamp(min=1e-6)
        X = torch.cat([(z - mu) / sd, torch.ones(len(z), 1, device=z.device, dtype=torch.float64)], dim=1)
        reg = lam * torch.eye(X.shape[1], device=z.device, dtype=torch.float64)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(X.T @ X + reg, X.T @ y)
        return mu.float(), sd.float(), W.float()


def apply_ridge_decoder(z: torch.Tensor, dec) -> torch.Tensor:
    mu, sd, W = dec
    orig = z.shape[:-1]
    zf = z.reshape(-1, z.shape[-1])
    X = torch.cat([(zf - mu) / sd, torch.ones(len(zf), 1, device=z.device)], dim=1)
    return (X @ W).reshape(*orig, -1)


def ridge_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor) -> float:
    dec = fit_ridge_decoder(z_tr, y_tr)
    pred = apply_ridge_decoder(z_te, dec)
    ss_res = ((y_te - pred) ** 2).sum()
    ss_tot = ((y_te - y_te.mean(0, keepdim=True)) ** 2).sum().clamp(min=1e-12)
    return float((1.0 - ss_res / ss_tot).clamp(min=-1.0, max=1.0).item())


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return 0.0
    r = spearmanr(x, y).statistic
    return 0.0 if (r is None or np.isnan(r)) else float(r)


# ==============================================================================
# Regularizers
# ==============================================================================

def smooth_sliced_var_floor(z: torch.Tensor, target_rms: float = None, alpha_sv: float = 0.7, n_proj: int = 48) -> torch.Tensor:
    N, d = z.shape
    if target_rms is None:
        target_rms = math.sqrt(d)
    gamma0 = alpha_sv * target_rms / math.sqrt(d)
    proj = torch.randn(d, n_proj, device=z.device)
    proj = proj / proj.norm(dim=0, keepdim=True).clamp(min=1e-8)
    std = torch.sqrt((z @ proj).var(dim=0, unbiased=False) + 1e-4)
    return F.softplus(12.0 * (gamma0 - std)).mean() / 12.0


def polar_marginal_reg(z: torch.Tensor, target_rms: float = None, r_min: float = 0.5) -> torch.Tensor:
    d = z.shape[-1]
    if target_rms is None:
        target_rms = math.sqrt(d)
    r = torch.linalg.vector_norm(z, dim=-1)
    loss_r = (r.mean() - target_rms).pow(2) * 0.25 + F.relu(r_min - r).pow(2).mean()
    u = z / r.clamp(min=1e-4).unsqueeze(-1)
    idx = torch.randperm(len(u), device=z.device)[:min(256, len(u))]
    us = u[idx]
    sq = torch.cdist(us, us, p=2).pow(2)
    mask = ~torch.eye(len(us), dtype=torch.bool, device=z.device)
    return loss_r + 0.25 * torch.log(torch.exp(-2.0 * sq[mask]).mean().clamp(min=1e-8))


# ==============================================================================
# Environment: Continuous 2D Asymmetric Irreversible U-Maze + Movable Block
# ==============================================================================

class AsymmetricUMazeEnv:
    """
    Continuous [0, 1]^2 environment with:
      - Solid central barrier wall: x in [0.36, 0.64], y in [0.24, 0.78]
      - Asymmetric one-way gate: crossing x=0.50 with y >= 0.78 allowed LEFT->RIGHT ONLY, blocked RIGHT->LEFT!
      - Movable block b_t pushed when agent moves within contact radius 0.10 (cannot be pulled!)
      - Max step per action: 0.085 per axis (clipped to L2 norm <= 0.095)
    """

    def __init__(self, device: torch.device, img_size: int = 32, cap_c: float = 35.0):
        self.device = device
        self.img_size = img_size
        self.cap_c = cap_c
        self.max_step = 0.095

        coords = torch.linspace(0.0, 1.0, img_size, device=device)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.xx = xx[None, :, :]
        self.yy = yy[None, :, :]

        # Precompute static wall mask & one-way gate visual marker
        wall = (xx >= 0.36) & (xx <= 0.64) & (yy >= 0.24) & (yy <= 0.78)
        gate = (xx >= 0.48) & (xx <= 0.52) & (yy > 0.78)
        self.wall_img = wall.float()[None, :, :]  # (1, H, W)
        self.gate_img = gate.float()[None, :, :]

        # Build exact Oracle Capped Directed Shortest-Path table on 24x24 grid
        self.grid_n = 24
        self._build_oracle_dijkstra()

    def _in_wall_np(self, x: float, y: float) -> bool:
        return (0.36 <= x <= 0.64) and (0.24 <= y <= 0.78)

    def _valid_move_np(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        if x1 < 0.04 or x1 > 0.96 or y1 < 0.04 or y1 > 0.96:
            return False
        if self._in_wall_np(x1, y1):
            return False
        # Sub-sample segment to avoid tunneling corners
        for s in (0.33, 0.67):
            xm = x0 + s * (x1 - x0)
            ym = y0 + s * (y1 - y0)
            if self._in_wall_np(xm, ym):
                return False
        # Asymmetric one-way gate: blocks crossing x=0.50 from right (>=0.50) to left (<0.50) when y >= 0.78
        if (y0 >= 0.78 or y1 >= 0.78) and (x0 >= 0.50) and (x1 < 0.50):
            return False
        return True

    def _build_oracle_dijkstra(self):
        G = self.grid_n
        pts = np.linspace(0.05, 0.95, G)
        self.grid_pts = pts
        rows, cols, weights = [], [], []
        # Step radius matching max_step=0.095 -> connect grid neighbors within dist <= 0.095
        for iy0 in range(G):
            for ix0 in range(G):
                x0, y0 = pts[ix0], pts[iy0]
                if self._in_wall_np(x0, y0):
                    continue
                u = iy0 * G + ix0
                for diy in range(-2, 3):
                    for dix in range(-2, 3):
                        if dix == 0 and diy == 0:
                            continue
                        ix1, iy1 = ix0 + dix, iy0 + diy
                        if 0 <= ix1 < G and 0 <= iy1 < G:
                            x1, y1 = pts[ix1], pts[iy1]
                            dist = math.hypot(x1 - x0, y1 - y0)
                            if dist <= self.max_step + 1e-6 and self._valid_move_np(x0, y0, x1, y1):
                                v = iy1 * G + ix1
                                rows.append(u)
                                cols.append(v)
                                # Cost in unit steps
                                weights.append(max(1.0, dist / self.max_step))
        adj = csr_matrix((weights, (rows, cols)), shape=(G * G, G * G))
        D = dijkstra(adj, directed=True)
        D = np.minimum(D, self.cap_c)
        self.oracle_D = torch.tensor(D, dtype=torch.float32, device=self.device)  # (G^2, G^2)

    @torch.no_grad()
    def oracle_distance(self, p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
        """Query exact capped directed shortest-path distance D_C(p0, p1) in unit steps."""
        G = self.grid_n
        idx0_x = ((p0[:, 0] - 0.05) / 0.90 * (G - 1)).round().long().clamp(0, G - 1)
        idx0_y = ((p0[:, 1] - 0.05) / 0.90 * (G - 1)).round().long().clamp(0, G - 1)
        idx1_x = ((p1[:, 0] - 0.05) / 0.90 * (G - 1)).round().long().clamp(0, G - 1)
        idx1_y = ((p1[:, 1] - 0.05) / 0.90 * (G - 1)).round().long().clamp(0, G - 1)
        u = idx0_y * G + idx0_x
        v = idx1_y * G + idx1_x
        return self.oracle_D[u, v]

    @torch.no_grad()
    def _in_wall_torch(self, p: torch.Tensor) -> torch.Tensor:
        return (p[:, 0] >= 0.36) & (p[:, 0] <= 0.64) & (p[:, 1] >= 0.24) & (p[:, 1] <= 0.78)

    @torch.no_grad()
    def step(self, p: torch.Tensor, b: torch.Tensor, a: torch.Tensor):
        """Vectorized physics step with wall sliding, one-way gate, and block pushing."""
        # Clip action norm to max_step
        an = a.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        a_clip = a * torch.clamp(self.max_step / an, max=1.0)

        p_try = (p + a_clip).clamp(0.05, 0.95)
        # Check wall collision (midpoint + endpoint) and asymmetric one-way top gate
        p_mid = 0.5 * (p + p_try)
        hit_wall = self._in_wall_torch(p_try) | self._in_wall_torch(p_mid)
        hit_gate = ((p[:, 1] >= 0.78) | (p_try[:, 1] >= 0.78)) & (p[:, 0] >= 0.50) & (p_try[:, 0] < 0.50)
        blocked = hit_wall | hit_gate

        # Try axis-wise sliding if blocked so agent glides along walls naturally
        p_slide_x = torch.stack([p_try[:, 0], p[:, 1]], dim=-1)
        bx = self._in_wall_torch(p_slide_x) | ((p[:, 1] >= 0.78) & (p[:, 0] >= 0.50) & (p_slide_x[:, 0] < 0.50))
        p_slide_y = torch.stack([p[:, 0], p_try[:, 1]], dim=-1)
        by = self._in_wall_torch(p_slide_y)

        p_new = torch.where(blocked[:, None], torch.where((~by)[:, None], p_slide_y, torch.where((~bx)[:, None], p_slide_x, p)), p_try)

        # Block pushing: if agent moves within 0.11 of block, push block forward along movement direction
        diff = b - p_new
        dist = diff.norm(dim=-1, keepdim=True)
        contact = (dist < 0.11).float()
        push_dir = diff / dist.clamp(min=1e-4)
        b_try = (b + contact * 0.08 * push_dir).clamp(0.07, 0.93)
        b_hit = self._in_wall_torch(b_try) | ((b[:, 1] >= 0.78) & (b[:, 0] >= 0.50) & (b_try[:, 0] < 0.50))
        b_new = torch.where(b_hit[:, None], b, b_try)
        return p_new, b_new

    @torch.no_grad()
    def render(self, p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Render crisp 32x32 RGB frames: wall (gray/blue), one-way gate (amber), agent (red), block (green)."""
        xx, yy = self.xx, self.yy
        agent = torch.exp(-((xx - p[:, 0:1, None]) ** 2 + (yy - p[:, 1:2, None]) ** 2) / (2.0 * 0.055 ** 2))
        block = torch.exp(-((xx - b[:, 0:1, None]) ** 2 + (yy - b[:, 1:2, None]) ** 2) / (2.0 * 0.065 ** 2))
        wall = self.wall_img.expand(len(p), -1, -1)
        gate = self.gate_img.expand(len(p), -1, -1)

        r = (0.12 + 0.35 * wall + 0.85 * gate + 0.95 * agent).clamp(0.0, 1.0)
        g = (0.12 + 0.35 * wall + 0.55 * gate + 0.95 * block).clamp(0.0, 1.0)
        bl = (0.15 + 0.55 * wall + 0.10 * gate + 0.20 * agent).clamp(0.0, 1.0)
        return torch.stack([r, g, bl], dim=1)

    @torch.no_grad()
    def sample_valid_points(self, n: int, g: torch.Generator) -> torch.Tensor:
        pts = []
        rem = n
        while rem > 0:
            cand = 0.06 + 0.88 * torch.rand(rem * 2, 2, generator=g, device=self.device)
            ok = ~self._in_wall_torch(cand)
            pts.append(cand[ok][:rem])
            rem -= len(pts[-1])
        return torch.cat(pts, dim=0)

    @torch.no_grad()
    def sample_trajectories(self, n_traj: int, T: int, seed: int) -> dict:
        """Sample reward-free smooth random-walk exploration trajectories covering whole maze + block pushes."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        p = torch.empty(n_traj, T, 2, device=self.device)
        b = torch.empty(n_traj, T, 2, device=self.device)
        a = torch.empty(n_traj, T - 1, 2, device=self.device)

        p[:, 0] = self.sample_valid_points(n_traj, g)
        # Half of trajectories initialize block near agent to ensure rich contact transitions
        b_rand = self.sample_valid_points(n_traj, g)
        b_near = (p[:, 0] + (torch.rand(n_traj, 2, generator=g, device=self.device) * 2.0 - 1.0) * 0.14).clamp(0.08, 0.92)
        b_near = torch.where(self._in_wall_torch(b_near)[:, None], b_rand, b_near)
        half = n_traj // 2
        b[:, 0] = torch.cat([b_rand[:half], b_near[half:]], dim=0)

        # Correlated random walk (momentum 0.55) so trajectories traverse corridors cleanly
        vel = (torch.rand(n_traj, 2, generator=g, device=self.device) * 2.0 - 1.0) * 0.08
        for t in range(T - 1):
            noise = (torch.rand(n_traj, 2, generator=g, device=self.device) * 2.0 - 1.0) * 0.095
            vel = 0.55 * vel + 0.65 * noise
            an = vel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            act = vel * torch.clamp(self.max_step / an, max=1.0)
            a[:, t] = act
            p[:, t + 1], b[:, t + 1] = self.step(p[:, t], b[:, t], act)

        frames = self.render(p.reshape(-1, 2), b.reshape(-1, 2)).reshape(n_traj, T, 3, self.img_size, self.img_size)
        state = torch.cat([p, b], dim=-1)  # (N, T, 4)
        return {"x": frames, "p": p, "b": b, "state": state, "a": a}


# ==============================================================================
# V2 Models: Encoder, Dynamics, Capped Symmetric & Asymmetric IQE Quasimetric
# ==============================================================================

class MazeConvEncoder(nn.Module):
    """Pure GEMM Patch-MLP encoder (4x4 patches -> 64 tokens, zero Conv2d/MIOpen; native JEPA patch tokenization)."""
    def __init__(self, d: int = 16):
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
            nn.Linear(128, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(-1, 64, 48)
        tok = self.patch_mlp(xf).reshape(-1, 64 * 24)
        return self.head(tok).reshape(*orig, -1)


class FlowDynamics(nn.Module):
    """Residual conditional flow field predicting displacement ds = s_{t+1} - s_t."""
    def __init__(self, d: int = 16, d_a: int = 2, base_std: float = 0.30):
        super().__init__()
        self.base_std = base_std
        self.net = nn.Sequential(
            nn.Linear(d + 1 + d + d_a, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, d),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ds_tau: torch.Tensor, tau: torch.Tensor, s0: torch.Tensor, a0: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([ds_tau, tau, s0, a0], dim=-1))

    def fm_loss(self, s0: torch.Tensor, a0: torch.Tensor, s1_target: torch.Tensor) -> torch.Tensor:
        ds_target = s1_target - s0.detach()
        tau = torch.rand(*s0.shape[:-1], 1, device=s0.device)
        eps = torch.randn_like(ds_target) * self.base_std
        v_pred = self.forward((1.0 - tau) * eps + tau * ds_target, tau, s0, a0)
        return F.mse_loss(v_pred, ds_target - eps)

    def step(self, s0: torch.Tensor, a0: torch.Tensor, n_steps: int = 3, deterministic: bool = False) -> torch.Tensor:
        ds = torch.zeros_like(s0) if deterministic else torch.randn_like(s0) * self.base_std
        ns = 2 if deterministic else n_steps
        dt = 1.0 / ns
        for i in range(ns):
            tv = torch.full((*ds.shape[:-1], 1), (i + 0.5) * dt, device=ds.device, dtype=ds.dtype)
            ds = ds + dt * self.forward(ds, tv, s0, a0)
        return s0 + ds


class DetDynamics(nn.Module):
    def __init__(self, d: int = 16, d_a: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + d_a, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, d),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def step(self, s0: torch.Tensor, a0: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        return s0 + self.net(torch.cat([s0, a0], dim=-1))


class CappedIQEQuasimetric(nn.Module):
    """
    Asymmetric Interval Quasimetric Embedding (Wang & Isola 2022) capped strictly to [0, C]:
    Architecturally satisfies:
      1) Q(s, s) == 0 identically,
      2) Q(s, g) >= 0 and Q(s, g) <= C,
      3) Exact triangle inequality Q(a, c) <= Q(a, b) + Q(b, c) (since min(d, C) preserves triangle inequality!),
      4) Asymmetric: Q(s, g) != Q(g, s) via max(u - v, 0) intervals!
    """

    def __init__(self, d: int = 16, n_comp: int = 16, k_dim: int = 8, cap_c: float = 35.0):
        super().__init__()
        self.n_comp = n_comp
        self.k_dim = k_dim
        self.cap_c = cap_c
        self.proj = nn.Sequential(
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, n_comp * k_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def embed(self, s: torch.Tensor) -> torch.Tensor:
        orig = s.shape[:-1]
        return self.proj(s).reshape(*orig, self.n_comp, self.k_dim)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        # Exact IQE max-component + mean-component quasimetric (exact triangle inequality + Q(s,s)=0)
        u = self.embed(s)  # (..., M, K)
        v = self.embed(g)
        # Positive-part asymmetric distance per component: max_k ReLU(u_k - v_k) satisfies triangle inequality!
        pos_diff = F.relu(u - v)                              # (..., M, K)
        comp_d = pos_diff.max(dim=-1).values                  # (..., M), triangle ineq holds component-wise!
        raw_d = comp_d.mean(dim=-1) * F.softplus(self.log_scale) * 8.0
        # Smooth concave cap? Note: hard min(raw_d, C) strictly preserves triangle inequality;
        # use C * tanh(raw_d / C) which ALSO strictly preserves triangle inequality because tanh is concave, subadditive, tanh(0)=0!
        return self.cap_c * torch.tanh(raw_d / self.cap_c)


class CappedSymmetricDistance(nn.Module):
    """Symmetric capped metric head D_sym(s, g) = D_sym(g, s) in [0, C] with exact triangle inequality."""

    def __init__(self, d: int = 16, out_dim: int = 64, cap_c: float = 35.0):
        super().__init__()
        self.cap_c = cap_c
        self.proj = nn.Sequential(
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, out_dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        u = self.proj(s)
        v = self.proj(g)
        raw_d = torch.linalg.vector_norm(u - v, dim=-1) * F.softplus(self.log_scale) * 4.0
        return self.cap_c * torch.tanh(raw_d / self.cap_c)


class V2Model(nn.Module):
    def __init__(self, variant: str, cap_c: float = 35.0):
        super().__init__()
        self.variant = variant
        self.use_inv = variant != "1Step-L2-NoInv"
        self.is_multi_es = variant.startswith("MultiES")
        self.dist_type = "L2" if ("L2" in variant) else ("Sym" if variant.endswith("SymDist") else "QM")
        self.couple_qm = variant == "MultiES-CoupledQM"
        self.d = 16
        self.cap_c = cap_c

        self.enc = MazeConvEncoder(self.d)
        self.dyn = FlowDynamics(self.d, 2) if self.is_multi_es else DetDynamics(self.d, 2)
        self.inv_head = nn.Sequential(nn.Linear(2 * self.d, 96), nn.SiLU(), nn.Linear(96, 2)) if self.use_inv else None
        if self.dist_type == "QM":
            self.dist_head = CappedIQEQuasimetric(self.d, cap_c=cap_c)
        elif self.dist_type == "Sym":
            self.dist_head = CappedSymmetricDistance(self.d, cap_c=cap_c)
        else:
            self.dist_head = None

    def plan_cost(self, s: torch.Tensor, s_goal: torch.Tensor) -> torch.Tensor:
        if self.dist_head is not None:
            return self.dist_head(s, s_goal)
        return torch.linalg.vector_norm(s - s_goal, dim=-1)


# ==============================================================================
# CEM Planning Evaluation (Asymmetric Detour + Mandatory Block-Push)
# ==============================================================================

@torch.no_grad()
def eval_v2_planning(
    env: AsymmetricUMazeEnv,
    model: V2Model,
    seed: int,
    n_eps: int = 48,
    oracle_mode: bool = False,
) -> dict:
    """
    Evaluate two tasks with identical CEM budget (H_plan=10, N_cand=64, 2 CEM iters):
      Task A (Asymmetric Right->Left Detour): start right of wall (x~0.82, y~0.82), goal left of wall (x~0.18, y~0.82).
             Top gate is BLOCKED right->left, so L2 drives agent straight into wall/gate; must detour via bottom corridor!
      Task B (Mandatory Block Push + Reach): start near bottom-left corridor, must push block into right target zone AND reach goal.
    """
    device = env.device
    g = torch.Generator(device=device).manual_seed(seed)

    def run_cem_task(p0, b0, p_goal, b_goal, max_steps, check_block: bool):
        p = p0.clone()
        b = b0.clone()
        if not oracle_mode:
            x_goal = env.render(p_goal, b_goal)
            s_goal = model.enc(x_goal)  # (n_eps, d)

        H_plan = 10
        N_cand = 64
        n_elite = 10
        reached = torch.zeros(n_eps, dtype=torch.bool, device=device)

        for _ in range(max_steps):
            if not oracle_mode:
                s0 = model.enc(env.render(p, b))  # (n_eps, d)
            mu = torch.zeros(n_eps, H_plan, 2, device=device)
            std = torch.full((n_eps, H_plan, 2), 0.085, device=device)

            for _it in range(2):
                a_cand = (mu[:, None, :, :] + std[:, None, :, :] * torch.randn(n_eps, N_cand, H_plan, 2, generator=g, device=device))
                an = a_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a_cand = a_cand * torch.clamp(env.max_step / an, max=1.0)

                if oracle_mode:
                    p_r = p[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    b_r = b[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    for h in range(H_plan):
                        p_r, b_r = env.step(p_r, b_r, a_cand[:, :, h, :].reshape(-1, 2))
                    p_end = p_r.reshape(n_eps, N_cand, 2)
                    b_end = b_r.reshape(n_eps, N_cand, 2)
                    pg_e = p_goal[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    cost = env.oracle_distance(p_end.reshape(-1, 2), pg_e).reshape(n_eps, N_cand)
                    if check_block:
                        cost = cost + 25.0 * (b_end - b_goal[:, None, :]).norm(dim=-1)
                else:
                    s_r = s0[:, None, :].expand(n_eps, N_cand, -1)
                    for h in range(H_plan):
                        s_r = model.dyn.step(s_r, a_cand[:, :, h, :], deterministic=True)
                    sg_e = s_goal[:, None, :].expand(n_eps, N_cand, -1)
                    cost = model.plan_cost(s_r, sg_e)

                elites_idx = cost.topk(n_elite, dim=1, largest=False).indices  # (n_eps, n_elite)
                elites = torch.gather(a_cand, 1, elites_idx[:, :, None, None].expand(n_eps, n_elite, H_plan, 2))
                mu = elites.mean(dim=1)
                std = elites.std(dim=1).clamp(min=0.015)

            best_idx = cost.argmin(dim=1)
            a_exec = a_cand[torch.arange(n_eps, device=device), best_idx, 0, :]
            p, b = env.step(p, b, a_exec)

            ok_p = (p - p_goal).norm(dim=-1) < 0.14
            if check_block:
                ok_b = (b - b_goal).norm(dim=-1) < 0.16
                reached = reached | (ok_p & ok_b)
            else:
                reached = reached | ok_p
        return float(reached.float().mean().item())

    # Task A: Asymmetric Right->Left detour around U-wall (L2 path is blocked!)
    p0_a = torch.stack([0.74 + 0.14 * torch.rand(n_eps, generator=g, device=device),
                        0.68 + 0.18 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    pg_a = torch.stack([0.12 + 0.14 * torch.rand(n_eps, generator=g, device=device),
                        0.68 + 0.18 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    b0_a = torch.full((n_eps, 2), 0.14, device=device)  # fixed neutral block away from corridor
    succ_detour = run_cem_task(p0_a, b0_a, pg_a, b0_a, max_steps=38, check_block=False)

    # Task B: Mandatory Block Push across bottom corridor + agent reaches right side
    p0_b = torch.stack([0.18 + 0.08 * torch.rand(n_eps, generator=g, device=device),
                        0.10 + 0.06 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    b0_b = torch.stack([0.32 + 0.06 * torch.rand(n_eps, generator=g, device=device),
                        0.11 + 0.05 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    bg_b = torch.stack([0.58 + 0.08 * torch.rand(n_eps, generator=g, device=device),
                        0.12 + 0.05 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    pg_b = torch.stack([0.76 + 0.10 * torch.rand(n_eps, generator=g, device=device),
                        0.32 + 0.15 * torch.rand(n_eps, generator=g, device=device)], dim=-1)
    succ_block = run_cem_task(p0_b, b0_b, pg_b, bg_b, max_steps=34, check_block=True)

    return {"succ_detour": succ_detour, "succ_block": succ_block, "succ_mean": 0.5 * (succ_detour + succ_block)}


@torch.no_grad()
def eval_v2_checkpoint(env: AsymmetricUMazeEnv, model: V2Model, tr: dict, val: dict, te_pairs: dict, seed: int, n_eps: int = 32) -> dict:
    """Evaluate fixed-unit physical rollout errors, oracle D_C calibration, agent & block R^2, and planning."""
    model.eval()
    s_tr = model.enc(tr["x"][:350])  # (350, T, d)
    s_va = model.enc(val["x"])       # (N_va, T, d)
    dec = fit_ridge_decoder(s_tr.reshape(-1, model.d), tr["state"][:350].reshape(-1, 4))

    # 1-step & K=8-step physical rollout RMSE on validation set (fixed physical units!)
    K_eval = 8
    s_roll = s_va[:, 0]
    for k in range(K_eval):
        s_roll = model.dyn.step(s_roll, val["a"][:, k], deterministic=True)
        if k == 0:
            pred1 = apply_ridge_decoder(s_roll, dec)
            rmse_1step = float(torch.sqrt(((pred1 - val["state"][:, 1]) ** 2).mean()).item())
    predK = apply_ridge_decoder(s_roll, dec)
    rmse_kstep = float(torch.sqrt(((predK - val["state"][:, K_eval]) ** 2).mean()).item())

    # Agent & Block pose linear R^2
    r2_agent = ridge_r2(s_tr.reshape(-1, model.d), tr["p"][:350].reshape(-1, 2), s_va.reshape(-1, model.d), val["p"].reshape(-1, 2))
    r2_block = ridge_r2(s_tr.reshape(-1, model.d), tr["b"][:350].reshape(-1, 2), s_va.reshape(-1, model.d), val["b"].reshape(-1, 2))

    # Oracle capped directed shortest-path calibration + local constraint violation
    s_p0 = model.enc(te_pairs["x0"])
    s_p1 = model.enc(te_pairs["x1"])
    d_pred = model.plan_cost(s_p0, s_p1).cpu().numpy()
    d_oracle = te_pairs["d_oracle"].cpu().numpy()
    rho_oracle = safe_spearman(d_pred, d_oracle)

    # Asymmetry test on directed pairs (left->right vs right->left across top gate)
    s_l = model.enc(te_pairs["x_left"])
    s_r = model.enc(te_pairs["x_right"])
    d_lr = model.plan_cost(s_l, s_r)
    d_rl = model.plan_cost(s_r, s_l)
    asym_acc = float((d_rl > d_lr + 0.1).float().mean().item())  # true: right->left is much farther than left->right!

    # Local 1-step constraint violation E[relu(Q(s_t, s_{t+1}) - 1.0)]
    q_loc = model.plan_cost(s_va[:, :-1].reshape(-1, model.d), s_va[:, 1:].reshape(-1, model.d))
    local_viol = float(F.relu(q_loc - 1.0).mean().item()) if model.dist_head is not None else 0.0

    # Combined validation error metric for checkpoint selection
    val_err_combined = rmse_kstep + 0.15 * local_viol

    # Planning evaluation (held-out planning seed)
    plan = eval_v2_planning(env, model, seed=seed, n_eps=n_eps, oracle_mode=False)

    return {
        "rmse_1step": rmse_1step,
        "rmse_kstep": rmse_kstep,
        "val_err_combined": val_err_combined,
        "r2_agent": r2_agent,
        "r2_block": r2_block,
        "rho_oracle_dc": rho_oracle,
        "asym_acc": asym_acc,
        "local_viol": local_viol,
        **plan,
    }


def build_heldout_distance_pairs(env: AsymmetricUMazeEnv, seed: int, n_pairs: int = 800) -> dict:
    g = torch.Generator(device=env.device).manual_seed(seed)
    p0 = env.sample_valid_points(n_pairs, g)
    p1 = env.sample_valid_points(n_pairs, g)
    b_fix = torch.full((n_pairs, 2), 0.14, device=env.device)
    d_or = env.oracle_distance(p0, p1)

    # Explicit asymmetric gate pairs (left vs right near y~0.86)
    n_as = 128
    p_l = torch.stack([0.16 + 0.16 * torch.rand(n_as, generator=g, device=env.device),
                       0.80 + 0.12 * torch.rand(n_as, generator=g, device=env.device)], dim=-1)
    p_r = torch.stack([0.68 + 0.16 * torch.rand(n_as, generator=g, device=env.device),
                       0.80 + 0.12 * torch.rand(n_as, generator=g, device=env.device)], dim=-1)
    b_as = torch.full((n_as, 2), 0.14, device=env.device)
    return {
        "x0": env.render(p0, b_fix),
        "x1": env.render(p1, b_fix),
        "d_oracle": d_or,
        "x_left": env.render(p_l, b_as),
        "x_right": env.render(p_r, b_as),
    }


def run_v2_seed(env: AsymmetricUMazeEnv, seed: int, total_steps: int = 800) -> dict:
    device = env.device
    tr = env.sample_trajectories(n_traj=2000, T=20, seed=seed * 41 + 1)
    val = env.sample_trajectories(n_traj=280, T=20, seed=seed * 41 + 2)
    te_pairs = build_heldout_distance_pairs(env, seed=seed * 41 + 3)

    variants = [
        "1Step-L2-NoInv",
        "1Step-L2",
        "1Step-SymDist",
        "1Step-QM",
        "MultiES-L2",
        "MultiES-SymDist",
        "MultiES-DetachedQM",
        "MultiES-CoupledQM",
    ]

    # 6 post-warmup checkpoints per seed for fidelity-planning correlation & selection regret
    ckpt_steps = [int(total_steps * f) for f in (0.30, 0.44, 0.58, 0.72, 0.86, 1.0)]
    ckpt_set = set(ckpt_steps)

    K = 8
    N_samp = 4
    seed_out = {}

    for variant in variants:
        torch.manual_seed(seed * 300 + variants.index(variant))
        model = V2Model(variant, cap_c=env.cap_c).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

        # Primal-dual multiplier for capped QRL constraint Q(s_t, s_{t+1}) <= 1.0 (Fixes P0-D!)
        mu_dual = torch.tensor(1.0, device=device)
        rho_al = 4.0

        x_tr, a_tr = tr["x"], tr["a"]
        N_tr, T, _, _, _ = x_tr.shape
        ckpts = []

        for step in range(1, total_steps + 1):
            model.train()
            bs = 64
            idx = torch.randint(0, N_tr, (bs,), device=device)
            x_b = x_tr[idx]
            a_b = a_tr[idx]

            # Encode full window needed (K+1 frames starting from uniform random t0)
            b_ar = torch.arange(bs, device=device)[:, None]
            t0 = torch.randint(0, T - K, (bs, 1), device=device)
            x_win = x_b[b_ar, t0 + torch.arange(K + 1, device=device)]  # (B, K+1, 3, 32, 32)
            a_win = a_b[b_ar, t0 + torch.arange(K, device=device)]      # (B, K, 2)

            s_win = model.enc(x_win)  # (B, K+1, d)

            # Dynamics objective
            if not model.is_multi_es:
                s1_hat = model.dyn.step(s_win[:, 0], a_win[:, 0], deterministic=True)
                loss_dyn = F.mse_loss(s1_hat, s_win[:, 1].detach())
            else:
                # 1-step residual conditional flow matching
                loss_fm = model.dyn.fm_loss(s_win[:, 0], a_win[:, 0], s_win[:, 1].detach())

                # K=8 multi-step Energy Score (exact N*(N-1) normalization, gradients into encoder s_win[:, 0]!)
                s_samp = s_win[:, 0:1, :].expand(bs, N_samp, model.d)
                loss_es = 0.0
                for k in range(K):
                    ak = a_win[:, k:k+1, :].expand(bs, N_samp, 2)
                    s_samp = model.dyn.step(s_samp, ak, n_steps=3, deterministic=False)
                    yk = s_win[:, k + 1].detach()
                    fit = torch.linalg.vector_norm(s_samp - yk[:, None, :], dim=-1).mean(dim=1)
                    dist = torch.cdist(s_samp, s_samp, p=2)
                    disp = dist.sum(dim=(1, 2)) / (N_samp * (N_samp - 1))
                    loss_es = loss_es + (0.90 ** (k + 1)) * (fit - 0.5 * disp).mean()
                loss_dyn = loss_fm + 0.30 * loss_es

            # Action-awareness inverse dynamics anchor (applied fairly to ALL models except NoInv slow-feature control!)
            if model.inv_head is not None:
                a_hat = model.inv_head(torch.cat([s_win[:, :-1], s_win[:, 1:]], dim=-1))
                loss_inv = 1.5 * F.mse_loss(a_hat, a_win / env.max_step)
            else:
                loss_inv = 0.0

            # Balanced under-saturated std-floor geometry + PolarReg (preserves BOTH moving p AND slow block b!)
            s_flat = s_win.reshape(-1, model.d)
            loss_geom = 0.25 * polar_marginal_reg(s_flat) + 2.5 * smooth_sliced_var_floor(s_flat, alpha_sv=0.7)

            # Capped Primal-Dual Quasimetric / Symmetric Distance objective (Fixes P0-D)
            loss_qm = 0.0
            viol_mean = None
            if model.dist_head is not None:
                def qm_obj(sw):
                    q1 = model.dist_head(sw[:, :-1].reshape(-1, model.d), sw[:, 1:].reshape(-1, model.d))
                    q2 = model.dist_head(sw[:, :-2].reshape(-1, model.d), sw[:, 2:].reshape(-1, model.d))
                    q4 = model.dist_head(sw[:, :-4].reshape(-1, model.d), sw[:, 4:].reshape(-1, model.d))
                    v1 = F.relu(q1 - 1.0)
                    v2 = F.relu(q2 - 2.0)
                    v4 = F.relu(q4 - 4.0)
                    sf = sw.reshape(-1, model.d)
                    pa = torch.randperm(len(sf), device=device)
                    pb = torch.randperm(len(sf), device=device)
                    qr = model.dist_head(sf[pa], sf[pb])
                    pot = 14.0 * torch.log1p(qr / 14.0).mean()
                    pen = (
                        (mu_dual * v1 + 0.5 * rho_al * v1.pow(2)).mean()
                        + 0.5 * (mu_dual * v2 + 0.5 * rho_al * v2.pow(2)).mean()
                        + 0.25 * (mu_dual * v4 + 0.5 * rho_al * v4.pow(2)).mean()
                    )
                    return -pot + pen, v1.detach().mean()

                if model.couple_qm:
                    lq_c, vm = qm_obj(s_win)
                    lq_d, _ = qm_obj(s_win.detach())
                    loss_qm = 0.08 * lq_c + 0.92 * lq_d
                    viol_mean = vm
                else:
                    loss_qm, viol_mean = qm_obj(s_win.detach())

            loss = loss_dyn + loss_inv + loss_geom + (loss_qm if model.dist_head is not None else 0.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            if viol_mean is not None:
                mu_dual = torch.clamp(mu_dual + 0.12 * viol_mean, min=0.5, max=40.0)

            if step in ckpt_set:
                n_ep = 64 if step == total_steps else 32
                metrics = eval_v2_checkpoint(env, model, tr, val, te_pairs, seed=seed * 41 + 900, n_eps=n_ep)
                metrics["step"] = step
                ckpts.append(metrics)

        # Compute within-run detrended signed Spearman correlations & selection regret
        steps_arr = np.array([c["step"] for c in ckpts], dtype=np.float64)
        succ_arr = np.array([c["succ_mean"] for c in ckpts], dtype=np.float64)
        e1_arr = np.array([c["rmse_1step"] for c in ckpts], dtype=np.float64)
        ek_arr = np.array([c["rmse_kstep"] for c in ckpts], dtype=np.float64)
        ec_arr = np.array([c["val_err_combined"] for c in ckpts], dtype=np.float64)

        def detrend(y):
            coef = np.polyfit(steps_arr, y, 1)
            return y - np.polyval(coef, steps_arr)

        oracle_best = float(succ_arr.max())
        regret_1step = oracle_best - float(succ_arr[int(np.argmin(e1_arr))])
        regret_kstep = oracle_best - float(succ_arr[int(np.argmin(ek_arr))])
        regret_comb = oracle_best - float(succ_arr[int(np.argmin(ec_arr))])

        final = dict(ckpts[-1])
        final["rho_within_1step"] = safe_spearman(-e1_arr, succ_arr)
        final["rho_within_kstep"] = safe_spearman(-ek_arr, succ_arr)
        final["rho_within_comb"] = safe_spearman(-ec_arr, succ_arr)
        final["rho_detrend_1step"] = safe_spearman(-detrend(e1_arr), detrend(succ_arr))
        final["rho_detrend_kstep"] = safe_spearman(-detrend(ek_arr), detrend(succ_arr))
        final["regret_1step"] = regret_1step
        final["regret_kstep"] = regret_kstep
        final["regret_comb"] = regret_comb
        seed_out[variant] = {"final": final, "ckpts": ckpts}

    # Oracle upper bound (same planning seed & CEM budget)
    seed_out["Oracle"] = {"final": eval_v2_planning(env, None, seed=seed * 41 + 900, n_eps=64, oracle_mode=True)}
    return seed_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V2] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), seeds={args.seeds}, steps={args.steps}", flush=True)
    t0 = time.time()
    env = AsymmetricUMazeEnv(device=device, img_size=32, cap_c=35.0)

    all_seeds = []
    for s in range(args.seeds):
        ts = time.time()
        res_s = run_v2_seed(env, seed=s, total_steps=args.steps)
        all_seeds.append(res_s)
        f_l2 = res_s["1Step-L2"]["final"]
        f_sym = res_s["MultiES-SymDist"]["final"]
        f_dqm = res_s["MultiES-DetachedQM"]["final"]
        f_cqm = res_s["MultiES-CoupledQM"]["final"]
        f_or = res_s["Oracle"]["final"]
        print(
            f"  [V2 seed {s+1}/{args.seeds}] {time.time()-ts:.1f}s | "
            f"1Step-L2 det={f_l2['succ_detour']:.2f} blk={f_l2['succ_block']:.2f} | "
            f"MultiES-Sym det={f_sym['succ_detour']:.2f} asym={f_sym['asym_acc']:.2f} | "
            f"DetQM det={f_dqm['succ_detour']:.2f} blk={f_dqm['succ_block']:.2f} or_rho={f_dqm['rho_oracle_dc']:.2f} asym={f_dqm['asym_acc']:.2f} | "
            f"CplQM det={f_cqm['succ_detour']:.2f} blk={f_cqm['succ_block']:.2f} or_rho={f_cqm['rho_oracle_dc']:.2f} | "
            f"Oracle det={f_or['succ_detour']:.2f} blk={f_or['succ_block']:.2f}",
            flush=True,
        )

    variants = ["1Step-L2-NoInv", "1Step-L2", "1Step-SymDist", "1Step-QM", "MultiES-L2", "MultiES-SymDist", "MultiES-DetachedQM", "MultiES-CoupledQM"]
    metrics = [
        "succ_detour", "succ_block", "succ_mean", "rmse_1step", "rmse_kstep",
        "r2_agent", "r2_block", "rho_oracle_dc", "asym_acc", "local_viol",
        "rho_within_1step", "rho_within_kstep", "rho_detrend_1step", "rho_detrend_kstep",
        "regret_1step", "regret_kstep", "regret_comb",
    ]
    summary = {}
    for v in variants:
        summary[v] = {}
        for m in metrics:
            arr = np.array([r[v]["final"][m] for r in all_seeds], dtype=np.float64)
            ci = bootstrap_ci95(arr)
            summary[v][m] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "ci95": [ci[0], ci[1]]}
    summary["Oracle"] = {
        m: {"mean": float(np.mean([r["Oracle"]["final"][m] for r in all_seeds]))}
        for m in ("succ_detour", "succ_block", "succ_mean")
    }

    # Cross-seed signed Spearman correlation across ALL 7 variants x seeds (final checkpoints)
    all_e1 = np.array([r[v]["final"]["rmse_1step"] for r in all_seeds for v in variants])
    all_ek = np.array([r[v]["final"]["rmse_kstep"] for r in all_seeds for v in variants])
    all_ec = np.array([r[v]["final"]["val_err_combined"] for r in all_seeds for v in variants])
    all_or = np.array([r[v]["final"]["rho_oracle_dc"] for r in all_seeds for v in variants])
    all_su = np.array([r[v]["final"]["succ_mean"] for r in all_seeds for v in variants])
    cross_corr = {
        "signed_rho_neg_1step_vs_succ": safe_spearman(-all_e1, all_su),
        "signed_rho_neg_kstep_vs_succ": safe_spearman(-all_ek, all_su),
        "signed_rho_neg_comb_vs_succ": safe_spearman(-all_ec, all_su),
        "signed_rho_oracle_dc_vs_succ": safe_spearman(all_or, all_su),
    }

    # Paired exact sign-flip tests + Holm-Bonferroni
    def ptest(m_new, m_ref, metric):
        d = np.array([r[m_new]["final"][metric] - r[m_ref]["final"][metric] for r in all_seeds], dtype=np.float64)
        ci = bootstrap_ci95(d)
        return {"mean_diff": float(d.mean()), "ci95": [ci[0], ci[1]], "p_raw": exact_paired_sign_flip_p(d)}

    tests = {
        "DetQM_vs_1StepL2_detour": ptest("MultiES-DetachedQM", "1Step-L2", "succ_detour"),
        "CplQM_vs_1StepL2_detour": ptest("MultiES-CoupledQM", "1Step-L2", "succ_detour"),
        "DetQM_vs_MultiESSym_detour": ptest("MultiES-DetachedQM", "MultiES-SymDist", "succ_detour"),
        "CplQM_vs_MultiESSym_detour": ptest("MultiES-CoupledQM", "MultiES-SymDist", "succ_detour"),
        "DetQM_vs_1StepQM_detour": ptest("MultiES-DetachedQM", "1Step-QM", "succ_detour"),
        "CplQM_vs_DetQM_mean": ptest("MultiES-CoupledQM", "MultiES-DetachedQM", "succ_mean"),
        "DetQM_vs_1StepL2_mean": ptest("MultiES-DetachedQM", "1Step-L2", "succ_mean"),
        "DetQM_vs_MultiESSym_asym": ptest("MultiES-DetachedQM", "MultiES-SymDist", "asym_acc"),
    }
    p_adj = holm_bonferroni([v["p_raw"] for v in tests.values()])
    for k, pa in zip(tests.keys(), p_adj):
        tests[k]["p_holm"] = pa

    payload = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "seeds": args.seeds,
            "steps": args.steps,
            "elapsed_total_sec": round(time.time() - t0, 2),
        },
        "summary": summary,
        "cross_model_corr": cross_corr,
        "tests": tests,
        "raw_seeds": all_seeds,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[V2] Saved results to {args.out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
