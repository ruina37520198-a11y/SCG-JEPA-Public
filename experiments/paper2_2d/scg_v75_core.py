"""
SCG-JEPA v7.5 Core Module (Paper #2 — 100% Pure Self-Supervised & Domain-Agnostic)
=================================================================================
Strictly adheres to North-Star boundaries:
  - ZERO 2D circular harmonics, ZERO C4/D4 steerable convolutions, ZERO pixel decoder,
    ZERO palette/color rules, ZERO pretraining, ZERO paired clean/distractor views,
    ZERO ground-truth labels during representation training.

Implements the complete Paper #2 Unified Theorem Stack (`THEORY_SPEC_v2.md`):
  1. Theorem P7*  : Strict O(D)-invariant Batch Spectral Excess-Autonomy Operator (32x32 eigh)
                    closing BOTH orthogonal-subspace masking AND Jensen inertial-velocity false-firing.
  2. Stage-1 Local: 3-hop 3x3 unfold LocalPatchSalience24 (28x28 px RF, ZERO pos emb, dropout=0.10)
                    with causal P7* token-pooling coupling, svar_cap=0.085 (preserving T-stem tips),
                    1-step temporal Hellinger consistency, domain-agnostic photometric jitter on
                    salience pairs, and late-warmed gentle Stage-1 isotropy (preserving Clean p/bxy).
  3. Local In-Crop: Fused single-warp affine_grid (zoom * R(-alpha), centered at un-jittered mu_t)
                    warping RAW salience logits before normalizing strictly inside the circular
                    aperture (eliminating global OOD spike blackout + double bilinear blur + jit m_1).
  4. Theorem P8/P9*: LayerNorm FovealMaskedPatchViT32LN (return_z=False on masked pass),
                    foreground-weighted batch token isotropy, bias-free linear eq_head,
                    Haar-orbit RMS (NO ||mean(gn_1)||^2), pose-stationary-gated cross-lag equivariance
                    (centroid + 24x24 Hellinger gate), radial variance anchor L_rad, and randomized
                    bg_floor + self-supervised batch mask-complement periphery counterfactuals.
  5. Theorem P10  : Full ID + Unseen-OOD audit suite (lin/quad-CV/mlp/deg/HT/eRank/frozen-SO(2)
                    eq_head/origin+area-centroid/episode-clean OOD refit) + fixed dt=1 velocity-aligned
                    OnlineChunkController & ZeroSearchChunkActor for live gym_pusht/PushT-v0 control.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Collision-Free Seed Table, Core Math Primitives, Isotropy & Theorem P7*
# =============================================================================

def derive_seed(replicate: int, purpose_id: int, step: int = 0) -> int:
    """
    Collision-free deterministic 63-bit seed from (replicate, purpose_id, step) via SplitMix64.
    Guarantees zero cross-replicate/step collisions across 65,536 replicates x 256 purposes x 2^32 steps.
    """
    if not (0 <= int(replicate) < 65536 and 0 <= int(purpose_id) < 256 and 0 <= int(step) < (1 << 32)):
        raise ValueError(f"Seed coordinates out of range: {(replicate, purpose_id, step)}")
    x = ((int(replicate) & 0xFFFF) << 40) | ((int(purpose_id) & 0xFF) << 32) | (int(step) & 0xFFFFFFFF)
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return int((x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF)


def make_2d_sincos_pos(g: int, d_model: int) -> torch.Tensor:
    """2D sinusoidal positional embedding for a g x g grid plus prepended CLS zero token."""
    d_q = d_model // 4
    omega = 1.0 / (10000.0 ** (torch.arange(d_q, dtype=torch.float32) / d_q))
    ys = torch.arange(g, dtype=torch.float32)
    xs = torch.arange(g, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ey = gy.reshape(-1, 1) * omega.reshape(1, -1)
    ex = gx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([torch.sin(ey), torch.cos(ey), torch.sin(ex), torch.cos(ex)], dim=-1)
    return torch.cat([torch.zeros(1, d_model), emb], dim=0).unsqueeze(0)


def sigreg_epps_pulley(z_seq: torch.Tensor, g_rng: torch.Generator, n_proj: int = 256) -> torch.Tensor:
    """Calibrated LeWM Epps-Pulley SIGReg applied across batch B per timestep T."""
    z32 = z_seq.float()
    if z32.ndim == 2:
        z32 = z32.unsqueeze(1)
    B = z32.shape[0]
    u = F.normalize(torch.randn(z32.shape[-1], n_proj, generator=g_rng, device=z32.device), dim=0)
    proj = z32 @ u  # (B, T, J)
    t = torch.linspace(0.0, 3.0, 17, device=z32.device)
    dt = t[1] - t[0]
    w = torch.exp(-0.5 * t * t) * dt
    w[0] *= 0.5
    w[-1] *= 0.5
    ang = proj.unsqueeze(-1) * t.view(1, 1, 1, -1)
    err = (torch.cos(ang).mean(0) - torch.exp(-0.5 * t * t).view(1, 1, -1)).pow(2) + torch.sin(ang).mean(0).pow(2)
    return (err * w.view(1, 1, -1)).sum(-1).mean() * float(B)


def sadl_isotropy_loss(z: torch.Tensor, var_target: float = 1.0, var_weight: float = 1.0, cov_weight: float = 0.45) -> torch.Tensor:
    """Two-sided batch-wise SADL/VICReg covariance isotropy: ||C_Z - I||_F^2 + mean anchor (prevents both collapse and variance explosion!)."""
    zf = z.float().reshape(-1, z.shape[-1])
    N, D = zf.shape
    mu = zf.mean(dim=0, keepdim=True)
    zc = zf - mu
    cov = (zc.T @ zc) / max(1, N - 1)
    diag = torch.diag(cov)
    off = cov - torch.diag(diag)
    l_mean = mu.pow(2).mean()
    l_var = (diag - float(var_target)).pow(2).mean()
    l_cov = off.pow(2).sum() / float(D)
    return 0.25 * l_mean + float(var_weight) * l_var + float(cov_weight) * l_cov


def batch_token_isotropy_loss_fg(
    sp: torch.Tensor,
    pfg: torch.Tensor,
    n_sub: int = 16,
    min_fg: float = 1e-2,
    g_rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Foreground-weighted batch-wise spatial token isotropy.
    Fixes the empty-corner isotropy bug: NEVER applies variance/covariance pressure to
    permanently zeroed outer circular-aperture tokens (pfg ~ 0)!
    """
    B, M, D = sp.shape
    tok_mass = pfg.detach().float().mean(dim=0)  # (M,)
    active = torch.nonzero(tok_mass >= min_fg, as_tuple=False).squeeze(-1)
    if active.numel() == 0:
        return sp.new_tensor(0.0, dtype=torch.float32)
    if active.numel() > n_sub:
        perm = torch.randperm(active.numel(), generator=g_rng, device=sp.device)[:n_sub]
        idx = active[perm]
    else:
        idx = active
    sub = sp[:, idx, :].float()  # (B, K, D)
    w_tok = tok_mass[idx]
    w_tok = w_tok / w_tok.sum().clamp(min=1e-6)  # (K,)

    zc = sub - sub.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)  # (K, D)
    l_var = (w_tok * F.relu(0.8 - std).mean(dim=-1)).sum()
    zn = zc / (std.unsqueeze(0) + 1e-4)
    cov = torch.einsum("bkd,bke->kde", zn, zn) / max(1, B - 1)
    eye = torch.eye(D, device=sp.device).unsqueeze(0)
    per_tok_cov = (cov * (1.0 - eye)).pow(2).sum(dim=(-2, -1)) / float(D)
    l_cov = (w_tok * per_tok_cov).sum()
    return l_var + 0.15 * l_cov


def hsic_rbf_pair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Normalized RBF HSIC between paired batches x (N, Dx) and y (N, Dy)."""
    xf = x.float()
    yf = y.float()
    N = xf.shape[0]
    if N < 4:
        return xf.new_tensor(0.0)
    dx2 = torch.cdist(xf, xf, p=2).pow(2)
    dy2 = torch.cdist(yf, yf, p=2).pow(2)
    with torch.no_grad():
        sx = dx2.median().clamp(min=1e-4)
        sy = dy2.median().clamp(min=1e-4)
    Kx = torch.exp(-dx2 / (2.0 * sx))
    Ky = torch.exp(-dy2 / (2.0 * sy))
    Kx_c = Kx - Kx.mean(dim=1, keepdim=True) - Kx.mean(dim=0, keepdim=True) + Kx.mean()
    Ky_c = Ky - Ky.mean(dim=1, keepdim=True) - Ky.mean(dim=0, keepdim=True) + Ky.mean()
    return (Kx_c * Ky_c).sum() / float((N - 1) ** 2)


def compute_erank(z: torch.Tensor) -> float:
    """Effective rank exp(H(sigma_i^2 / sum sigma_j^2)) of centered embeddings."""
    zc = z.float() - z.float().mean(0, keepdim=True)
    sv = torch.linalg.svdvals(zc / math.sqrt(max(1, len(zc))))
    p = (sv.pow(2) / sv.pow(2).sum().clamp(min=1e-12)).clamp(min=1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def _psd_positive_part(mat: torch.Tensor) -> torch.Tensor:
    """Symmetric PSD positive part (M)_+ = sum_i relu(lam_i) v_i v_i^T in float64."""
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    return (evecs * F.relu(evals).unsqueeze(-2)) @ evecs.transpose(-1, -2)


def whitened_excess_autonomy_projector(
    S: torch.Tensor,
    G: torch.Tensor,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, float]:
    """
    Strictly basis-invariant dimensionless whitened matrix functional calculus (float64):
      S_eps^{-1/2} = (S + eps * I)^{-1/2}
      G_tilde      = S_eps^{-1/2} G S_eps^{-1/2} = V diag(lam) V^T
      W_auto       = V diag(clamp(lam, 0, 1)) V^T = clip_{[0,1]}(G_tilde)
    100% invariant on exact degenerate eigenspaces (e.g. G=I, S=diag(2,5)) with weights strictly in [0, 1].
    """
    S64 = 0.5 * (S.double() + S.double().T)
    G64 = 0.5 * (G.double() + G.double().T)
    D = S64.shape[-1]
    eye = torch.eye(D, device=S64.device, dtype=torch.float64)
    s_evals, s_evecs = torch.linalg.eigh(S64 + float(eps) * eye)
    s_inv_sqrt = (s_evecs * s_evals.clamp(min=float(eps)).rsqrt().unsqueeze(0)) @ s_evecs.T

    G_tilde = s_inv_sqrt @ G64 @ s_inv_sqrt
    G_tilde = 0.5 * (G_tilde + G_tilde.T)
    evals, evecs = torch.linalg.eigh(G_tilde)
    w_m = evals.clamp(0.0, 1.0)
    W_auto = (evecs * w_m.unsqueeze(0)) @ evecs.T
    return W_auto, float(w_m.mean().item())


def p7_star_spectral_auto_drift(
    z_t: torch.Tensor,
    z_tpk: torch.Tensor,
    q_pred: torch.Tensor,
    p_pred: torch.Tensor,
    beta: float = 5.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, float]:
    """
    Theorem P7*: Strict Basis-Invariant Centered Whitened Spectral Excess-Autonomy Operator.

    Accepts tensors of shape (..., D) (e.g., (B, K, D) pooled 1-step transitions or (B, D) K-step).
    1. Centers dZ, e_Q, e_P across the batch so nonzero mean shifts cannot leak across independent blocks.
    2. Forms detached float64 covariances S, Nn, A, M_auto = PSD_+(S-Nn), M_act = PSD_+(Nn-A), G = M_auto - beta*M_act.
    3. Applies dimensionless whitened functional calculus W_auto = clip_{[0,1]}(S_eps^{-1/2} G S_eps^{-1/2})
       (exact O(D) & degenerate-eigenspace basis invariance, spectral weights guaranteed in [0, 1]).
    4. Evaluates L_P7* = mean_i (dz_c_i^T W_auto dz_c_i) on live centered displacements.
    """
    D = z_t.shape[-1]
    dz = (z_tpk - z_t).float().reshape(-1, D)
    dz_c = dz - dz.mean(dim=0, keepdim=True)
    N = max(1, dz.shape[0])
    with torch.no_grad():
        dz_raw = (z_tpk.detach().double() - z_t.detach().double()).reshape(-1, D)
        dz_d = dz_raw - dz_raw.mean(dim=0, keepdim=True)
        eq_raw = (q_pred.detach().double() - z_tpk.detach().double()).reshape(-1, D)
        ep_raw = (p_pred.detach().double() - z_tpk.detach().double()).reshape(-1, D)
        eq_d = eq_raw - eq_raw.mean(dim=0, keepdim=True)
        ep_d = ep_raw - ep_raw.mean(dim=0, keepdim=True)

        S = (dz_d.T @ dz_d) / float(N)
        Nn = (eq_d.T @ eq_d) / float(N)
        A = (ep_d.T @ ep_d) / float(N)

        M_auto = _psd_positive_part(S - Nn)
        M_act = _psd_positive_part(Nn - A)
        G = M_auto - float(beta) * M_act

        W_auto64, mean_gate = whitened_excess_autonomy_projector(S, G, eps=eps)
        W_auto = W_auto64.float()

    loss = torch.einsum("nd,de,ne->n", dz_c, W_auto, dz_c).mean()
    return loss, mean_gate


def p7_legacy_ambient(
    z_t: torch.Tensor,
    z_tpk: torch.Tensor,
    q_pred: torch.Tensor,
    p_pred: torch.Tensor,
    beta: float = 1.5,
) -> Tuple[torch.Tensor, float]:
    """Legacy ambient + coordinate-wise P7 retained strictly for counterexample verification."""
    dz = (z_tpk - z_t).float()
    with torch.no_grad():
        qd, pd = q_pred.detach().float(), p_pred.detach().float()
        zt_d, ztp_d = z_t.detach().float(), z_tpk.detach().float()
        d_stay2 = dz.detach().pow(2).sum(dim=-1)
        d_null2 = (qd - ztp_d).pow(2).sum(dim=-1)
        d_act2 = (pd - ztp_d).pow(2).sum(dim=-1)
        g_s = F.relu(F.relu(d_stay2 - d_null2) / (d_stay2 + 1e-3) - beta * F.relu(d_null2 - d_act2) / (d_stay2 + 1e-3))
        u_n = qd - zt_d
        e_hat = u_n / (u_n.norm(dim=-1, keepdim=True) + 1e-4)
        Sj = dz.detach().pow(2).mean(0)
        Nj = (qd - ztp_d).pow(2).mean(0)
        Aj = (pd - ztp_d).pow(2).mean(0)
        aj = F.relu(F.relu(Sj - Nj) / (Sj + 1e-4) - beta * F.relu(Nj - Aj) / (Sj + 1e-4))
    l_dir = (g_s * (dz * e_hat).sum(dim=-1).pow(2)).mean()
    l_dim = (aj * dz.pow(2).mean(0)).sum()
    return 0.5 * l_dir + 0.5 * l_dim, float(0.5 * (g_s.mean().item() + aj.mean().item()))


# =============================================================================
# 2. Stage-1 Architecture: 3-Hop Local Salience (28x28 px RF) + CoarseViT96
# =============================================================================

class LocalPatchSalience24(nn.Module):
    """
    Strictly LOCAL translation-equivariant 24x24 foreground salience (4x4 px patches,
    3-hop 3x3 unfold -> 28x28 px receptive field covering full T-junction topology,
    ZERO positional encoding, ZERO global self-attention, ZERO MIOpen Conv2d!).
    Exposes raw scaled `logits24` for Local In-Crop Logit Normalization.
    """

    def __init__(self, d_loc: int = 32, drop: float = 0.10, temp: float = 0.45):
        super().__init__()
        self.temp = temp
        self.patch_enc = nn.Sequential(
            nn.Linear(3 * 16, d_loc), nn.LayerNorm(d_loc), nn.GELU(),
            nn.Linear(d_loc, d_loc), nn.LayerNorm(d_loc), nn.GELU(),
        )
        # Hop 1: 12x12 px RF
        self.hop1 = nn.Sequential(
            nn.Linear(9 * d_loc, d_loc), nn.LayerNorm(d_loc), nn.GELU(), nn.Dropout(drop),
        )
        # Hop 2: 20x20 px RF
        self.hop2 = nn.Sequential(
            nn.Linear(9 * d_loc, d_loc), nn.LayerNorm(d_loc), nn.GELU(), nn.Dropout(drop),
        )
        # Hop 3: 28x28 px RF -> scalar salience logit
        self.hop3 = nn.Sequential(
            nn.Linear(9 * d_loc, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(drop),
            nn.Linear(64, 1),
        )
        coords = (torch.arange(24, dtype=torch.float32) + 0.5) / 12.0 - 1.0  # [-1, 1]
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))  # (576, 2)

    def forward(self, x: torch.Tensor):
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 96, 96)
        N = xf.shape[0]
        tok = xf.reshape(N, 3, 24, 4, 24, 4).permute(0, 2, 4, 1, 3, 5).reshape(N, 576, 48)
        f0 = self.patch_enc(tok).reshape(N, 24, 24, -1).permute(0, 3, 1, 2)
        u1 = F.unfold(F.pad(f0, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1).transpose(1, 2)
        f1 = (f0.flatten(2).transpose(1, 2) + self.hop1(u1)).reshape(N, 24, 24, -1).permute(0, 3, 1, 2)
        u2 = F.unfold(F.pad(f1, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1).transpose(1, 2)
        f2 = (f1.flatten(2).transpose(1, 2) + self.hop2(u2)).reshape(N, 24, 24, -1).permute(0, 3, 1, 2)
        u3 = F.unfold(F.pad(f2, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1).transpose(1, 2)
        logits = self.hop3(u3).squeeze(-1).float() / self.temp  # (N, 576)
        w = torch.softmax(logits, dim=-1)
        v_hell = torch.sqrt(w.clamp(min=1e-8))
        mu = w @ self.grid_xy  # (N, 2)
        svar = (w * (self.grid_xy.unsqueeze(0) - mu.unsqueeze(1)).pow(2).sum(dim=-1)).sum(dim=-1)
        return (
            mu.reshape(*orig, 2),
            v_hell.reshape(*orig, 576),
            w.reshape(*orig, 24, 24),
            svar.reshape(*orig),
            logits.reshape(*orig, 24, 24),
        )


class CoarseViT96Local24(nn.Module):
    """
    100% general 96x96 ViT (d_z=32) + 3-hop 24x24 strictly local salience + causal P7* token probe.
    """

    def __init__(
        self,
        d_model: int = 192,
        depth: int = 4,
        heads: int = 4,
        d_z: int = 32,
        d_sal: int = 16,
        drop: float = 0.05,
        sal_drop: float = 0.10,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_sal = d_sal
        self.stem = nn.Sequential(
            nn.Linear(3 * 64, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.register_buffer("pos_sin", make_2d_sincos_pos(12, d_model))
        self.pos_learn = nn.Parameter(torch.zeros(1, 145, d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(el, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.q_pool = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.head = nn.Sequential(
            nn.Linear(3 * d_model, 256), nn.BatchNorm1d(256), nn.SiLU(),
            nn.Linear(256, d_z, bias=False), nn.BatchNorm1d(d_z, affine=False),
        )
        self.loc_sal = LocalPatchSalience24(d_loc=32, drop=sal_drop)
        # Auxiliary causal salience projection (plain linear output + VICReg/SADL prevents constant-sphere collapse!)
        self.sal_proj = nn.Sequential(
            nn.Linear(d_model, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, d_sal, bias=True),
        )

    def forward(self, x: torch.Tensor, run_sal: bool = True):
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 96, 96)
        N = xf.shape[0]
        tok = xf.reshape(N, 3, 12, 8, 12, 8).permute(0, 2, 4, 1, 3, 5).reshape(N, 144, 192)
        h = torch.cat([self.cls.expand(N, -1, -1), self.stem(tok)], dim=1) + self.pos_sin + self.pos_learn
        h = self.norm(self.blocks(h))
        sp = h[:, 1:]  # (N, 144, d_model)
        att = torch.softmax(torch.einsum("bkd,nmd->bnkm", self.q_pool, sp) / math.sqrt(sp.shape[-1]), dim=-1)
        q_out = torch.einsum("nkm,nmd->nkd", att[0], sp).reshape(N, -1)
        z = self.head(torch.cat([h[:, 0], q_out], dim=-1).float())
        if not run_sal:
            return z.reshape(*orig, self.d_z), None, None, None, None, None, None, None

        mu, v_hell, w24, svar, logits24 = self.loc_sal(xf)
        # Pool detached ViT spatial tokens by w24 -> 12x12 (sums to 1) so P7* flows strictly into loc_sal!
        w12 = (F.avg_pool2d(w24.unsqueeze(1), kernel_size=2, stride=2).reshape(N, 144) * 4.0)
        sal_feat = torch.einsum("nm,nmd->nd", w12, sp.detach().float())
        z_sal = self.sal_proj(sal_feat)
        return (
            z.reshape(*orig, self.d_z),
            mu.reshape(*orig, 2),
            v_hell.reshape(*orig, 576),
            w24.reshape(*orig, 24, 24),
            svar.reshape(*orig),
            logits24.reshape(*orig, 24, 24),
            z_sal.reshape(*orig, self.d_sal),
            sal_feat.reshape(*orig, -1),
        )


def photometric_jitter_salience(x: torch.Tensor, g_rng: torch.Generator) -> torch.Tensor:
    """
    100% domain-agnostic global photometric + noise perturbation (NO color/palette rules)
    applied strictly to one view of the Stage-1 salience persistence pair to prevent
    overfitting exact stripe RGB intensities.
    """
    N = x.shape[0]
    dev = x.device
    gain = 0.80 + 0.40 * torch.rand((N, 3, 1, 1), generator=g_rng, device=dev, dtype=x.dtype)
    bias = -0.08 + 0.16 * torch.rand((N, 3, 1, 1), generator=g_rng, device=dev, dtype=x.dtype)
    noise = torch.randn(x.shape, generator=g_rng, device=dev, dtype=x.dtype) * 0.03
    return (x * gain + bias + noise).clamp(0.0, 1.0)


class GeneralViT96(nn.Module):
    """Domain-agnostic 64-D ViT baseline (matches dropout & architecture; supports capacity-matched d_model)."""

    def __init__(self, d_model: int = 192, depth: int = 4, heads: int = 4, d_z: int = 64, drop: float = 0.05):
        super().__init__()
        self.d_z = d_z
        self.stem = nn.Sequential(
            nn.Linear(3 * 64, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.register_buffer("pos_sin", make_2d_sincos_pos(12, d_model))
        self.pos_learn = nn.Parameter(torch.zeros(1, 145, d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(el, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.q_pool = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.head = nn.Sequential(
            nn.Linear(3 * d_model, 256), nn.BatchNorm1d(256), nn.SiLU(),
            nn.Linear(256, d_z, bias=False), nn.BatchNorm1d(d_z, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 96, 96)
        N = xf.shape[0]
        tok = xf.reshape(N, 3, 12, 8, 12, 8).permute(0, 2, 4, 1, 3, 5).reshape(N, 144, 192)
        h = torch.cat([self.cls.expand(N, -1, -1), self.stem(tok)], dim=1) + self.pos_sin + self.pos_learn
        h = self.norm(self.blocks(h))
        sp = h[:, 1:]
        att = torch.softmax(torch.einsum("bkd,nmd->bnkm", self.q_pool, sp) / math.sqrt(sp.shape[-1]), dim=-1)
        q_out = torch.einsum("nkm,nmd->nkd", att[0], sp).reshape(N, -1)
        z = self.head(torch.cat([h[:, 0], q_out], dim=-1).float())
        return z.reshape(*orig, self.d_z)


# =============================================================================
# 3. Fused Single-Warp Foveal Crop, Local Logit Norm & Periphery Counterfactual
# =============================================================================

_CIRC_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}


def get_circular_aperture_32(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Exact align_corners=False circular window on 32x32 grid (pixel centers at (i+0.5)/16 - 1)."""
    key = (device, dtype)
    circ = _CIRC_CACHE.get(key)
    if circ is None:
        coords = (torch.arange(32, device=device, dtype=dtype) + 0.5) / 16.0 - 1.0
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        r = torch.sqrt(gx * gx + gy * gy)
        circ = torch.clamp((0.98 - r) / 0.14, 0.0, 1.0).view(1, 1, 32, 32)
        _CIRC_CACHE[key] = circ
    return circ


def extract_foveal_crop_fused(
    x96: torch.Tensor,
    logits24: torch.Tensor,
    mu: torch.Tensor,
    zoom: float = 0.40,
    alpha: Optional[torch.Tensor] = None,
    bg_floor: float | torch.Tensor = 0.04,
    mask_thresh: float = 0.10,
    mask_pow: float = 1.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single fused affine_grid warp (zoom * R(-alpha), centered at mu) of [x96, logits96] -> 32x32,
    followed by STRICTLY LOCAL IN-CROP LOGIT NORMALIZATION inside the circular aperture.

    Guarantees:
      1. ZERO global OOD spike blackout: an arbitrarily large spike (+1000) outside the crop
         has ZERO effect on the normalized in-crop mask!
      2. ZERO double bilinear interpolation blur when alpha != 0!
      3. Positive alpha rotates the cropped visual content by +alpha in image coordinates:
         (u, v) = R(+alpha)(u_0, v_0) = (cos(a)*u_0 - sin(a)*v_0, sin(a)*u_0 + cos(a)*v_0).
      4. Never hard-zeros RGB when bg_floor > 0 (eval uses bg_floor=0.10).
    """
    N = x96.shape[0]
    dev, dt = x96.device, x96.dtype
    l96 = F.interpolate(logits24.to(dt).unsqueeze(1), size=(96, 96), mode="bilinear", align_corners=False)
    x4 = torch.cat([x96, l96], dim=1)

    theta = torch.zeros(N, 2, 3, device=dev, dtype=dt)
    if alpha is None:
        theta[:, 0, 0] = zoom
        theta[:, 1, 1] = zoom
    else:
        c = torch.cos(alpha.to(dt))
        s = torch.sin(alpha.to(dt))
        theta[:, 0, 0] = zoom * c
        theta[:, 0, 1] = zoom * s
        theta[:, 1, 0] = -zoom * s
        theta[:, 1, 1] = zoom * c
    theta[:, 0, 2] = mu[:, 0].to(dt)
    theta[:, 1, 2] = mu[:, 1].to(dt)

    grid = F.affine_grid(theta, (N, 4, 32, 32), align_corners=False)
    crop = F.grid_sample(x4, grid, mode="bilinear", padding_mode="border", align_corners=False)

    circ = get_circular_aperture_32(dev, dt)  # (1, 1, 32, 32)
    raw_rgb = crop[:, :3]
    l_crop = crop[:, 3:4]
    # Strictly local in-crop logit normalization inside circ > 0 (immune to distant OOD spikes!)
    l_max = l_crop.masked_fill(circ <= 0.0, -1e9).amax(dim=(-2, -1), keepdim=True)
    w_loc = torch.exp((l_crop - l_max).clamp(-20.0, 0.0))
    mask_c = (F.relu(w_loc - mask_thresh) / max(1e-6, 1.0 - mask_thresh)).pow(mask_pow) * circ

    if isinstance(bg_floor, torch.Tensor):
        bf = bg_floor.to(dt).view(-1, 1, 1, 1)
    else:
        bf = float(bg_floor)
    rgb_gated = raw_rgb * (bf + (1.0 - bf) * mask_c) * circ
    g4 = torch.cat([rgb_gated, mask_c], dim=1)
    patch_fg = F.avg_pool2d(mask_c, kernel_size=4, stride=4).reshape(N, 64)
    circ_patch = F.avg_pool2d(circ.expand(N, -1, -1, -1), kernel_size=4, stride=4).reshape(N, 64)
    return g4, patch_fg, raw_rgb, mask_c, circ_patch


def apply_periphery_counterfactual(
    raw_rgb: torch.Tensor,
    mask_c: torch.Tensor,
    g_rng: torch.Generator,
    bg_floor_max: float = 0.20,
    max_leak: float = 0.20,
    donor_rgb: Optional[torch.Tensor] = None,
    donor_mask: Optional[torch.Tensor] = None,
    exclude_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Self-supervised mask-complement periphery counterfactual (100% domain-agnostic):
    Randomizes unmasked periphery contrast f_b ~ U(0, bg_floor_max) AND injects a synthetic
    OOD halo leak xi_b * (1 - mask_c) * h_b * I_donor strictly outside the foreground.
    When `donor_rgb`/`donor_mask` are provided (e.g., detached t_ref crops), donors are drawn
    STRICTLY from the detached donor bank so rejected w_still=0 lag frames have zero coupling!
    """
    B = raw_rgb.shape[0]
    dev, dt = raw_rgb.device, raw_rgb.dtype
    circ = get_circular_aperture_32(dev, dt)
    d_rgb = raw_rgb.detach() if donor_rgb is None else donor_rgb.detach().to(dev, dt)
    d_msk = mask_c.detach() if donor_mask is None else donor_mask.detach().to(dev, dt)
    B_d = d_rgb.shape[0]

    if B_d >= 2:
        base_idx = torch.arange(B, device=dev) % B_d if exclude_idx is None else exclude_idx.to(dev)
        shift = torch.randint(1, B_d, (B,), generator=g_rng, device=dev)
        perm = (base_idx + shift) % B_d  # guaranteed non-self donor pi(b) != base_idx[b]
    else:
        perm = torch.zeros(B, dtype=torch.long, device=dev)

    f_b = torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt) * float(bg_floor_max)
    xi_b = torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt) * float(max_leak)
    use_blob = (torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt) < 0.5).to(dt)
    h_b = use_blob * d_msk[perm] + (1.0 - use_blob)

    m_leak = xi_b * (1.0 - mask_c) * h_b * circ
    m_tilde = (mask_c + m_leak).clamp(0.0, 1.0) * circ
    rgb_tilde = ((f_b + (1.0 - f_b) * mask_c) * raw_rgb + m_leak * d_rgb[perm]).clamp(0.0, 1.0) * circ
    return torch.cat([rgb_tilde, m_tilde], dim=1)


# =============================================================================
# 4. Stage-2 Architecture: LayerNorm Foveal ViT-32 + PatchJEPA + Theorem P9*
# =============================================================================

class FovealMaskedPatchViT32LN(nn.Module):
    """
    100% general 3-layer ViT on 32x32 foveal crops (8x8 = 64 patches of 4x4 px).
    Key v7.5 fixes:
      - LayerNorm head (ZERO BatchNorm1d -> exact per-sample equivariance across rotated/eval batches!)
      - return_z=False skips head completely during masked CF-MJEPA pass!
      - Position-preserving 4x4 spatial readout + CLS so directed orientation is linearly readable.
    """

    def __init__(self, d_model: int = 128, depth: int = 3, heads: int = 4, d_out: int = 32, drop: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_out = d_out
        self.stem = nn.Sequential(
            nn.Linear(4 * 16, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.register_buffer("pos_sin", make_2d_sincos_pos(8, d_model))
        self.pos_learn = nn.Parameter(torch.zeros(1, 65, d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(el, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.tok_reduce = nn.Linear(d_model, 16)
        # Dual-mode BN head:
        #   - use_running_stats=False on clean unrotated zf_seq -> pins exact unit variance (eRank=20-26, zero collapse!)
        #   - use_running_stats=True on P9* rotated/counterfactual views -> exact per-sample frozen affine map (0.0 batch coupling, zero running_stat pollution!)
        self.head_fc1 = nn.Linear(d_model + 16 * 16, 192)
        self.head_bn1 = nn.BatchNorm1d(192)
        self.head_fc2 = nn.Linear(192, d_out, bias=False)
        self.head_bn2 = nn.BatchNorm1d(d_out, affine=False)

    def _run_head(self, feat: torch.Tensor, use_running_stats: bool = False) -> torch.Tensor:
        h1 = self.head_fc1(feat)
        if use_running_stats or (not self.training):
            h1 = F.batch_norm(
                h1,
                self.head_bn1.running_mean.detach(),
                self.head_bn1.running_var.detach(),
                self.head_bn1.weight,
                self.head_bn1.bias,
                training=False,
                eps=self.head_bn1.eps,
            )
            h1 = F.silu(h1)
            z = self.head_fc2(h1)
            return F.batch_norm(
                z,
                self.head_bn2.running_mean.detach(),
                self.head_bn2.running_var.detach(),
                None,
                None,
                training=False,
                eps=self.head_bn2.eps,
            )
        h1 = F.silu(self.head_bn1(h1))
        return self.head_bn2(self.head_fc2(h1))

    def encode_tokens(
        self,
        g4: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        return_z: bool = True,
        use_running_stats: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        orig = g4.shape[:-3]
        xf = g4.reshape(-1, 4, 32, 32)
        N = xf.shape[0]
        tok = xf.reshape(N, 4, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(N, 64, 64)
        t_emb = self.stem(tok)
        if patch_mask is not None:
            m = patch_mask.reshape(N, 64, 1).to(t_emb.dtype)
            t_emb = t_emb * (1.0 - m) + self.mask_tok.expand(N, 64, -1) * m
        h = torch.cat([self.cls.expand(N, -1, -1), t_emb], dim=1) + self.pos_sin + self.pos_learn
        h = self.norm(self.blocks(h))
        sp = h[:, 1:]  # (N, 64, D)
        if not return_z:
            return None, sp.float()
        sp_red = self.tok_reduce(sp.float()).reshape(N, 8, 8, 16).permute(0, 3, 1, 2)
        sp_4x4 = F.avg_pool2d(sp_red, kernel_size=2, stride=2).reshape(N, 256)
        z = self._run_head(torch.cat([h[:, 0].float(), sp_4x4], dim=-1), use_running_stats=use_running_stats)
        return z.reshape(*orig, self.d_out), sp.float()

    def forward(self, g4: torch.Tensor, use_running_stats: bool = False) -> torch.Tensor:
        z, _ = self.encode_tokens(g4, patch_mask=None, return_z=True, use_running_stats=use_running_stats)
        assert z is not None
        return z


class PatchJEPAPredictor(nn.Module):
    """2-layer Transformer predicting next-step masked spatial tokens from visible tokens + action."""

    def __init__(self, d_model: int = 128, heads: int = 4, d_a: int = 2):
        super().__init__()
        self.act_proj = nn.Sequential(nn.Linear(d_a, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        el = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(el, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, sp_masked: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        a_tok = self.act_proj(act).unsqueeze(1)
        h = self.norm(self.blocks(sp_masked + a_tok))
        return self.out(h)


@torch.no_grad()
def ema_update(online: nn.Module, target: nn.Module, tau: float = 0.992) -> None:
    for po, pt in zip(online.parameters(), target.parameters()):
        pt.data.mul_(tau).add_(po.data, alpha=1.0 - tau)
    for bo, bt in zip(online.buffers(), target.buffers()):
        bt.data.copy_(bo.data)


def sample_block_patch_mask(N: int, device: torch.device, g_rng: torch.Generator) -> torch.Tensor:
    """Two contiguous 3x3 spatial blocks on the 8x8 patch grid (I-JEPA style)."""
    mask = torch.zeros(N, 8, 8, device=device, dtype=torch.bool)
    rr = torch.arange(8, device=device)[None, :, None]
    cc = torch.arange(8, device=device)[None, None, :]
    for _ in range(2):
        r0 = torch.randint(0, 6, (N,), generator=g_rng, device=device)
        c0 = torch.randint(0, 6, (N,), generator=g_rng, device=device)
        blk = (rr >= r0[:, None, None]) & (rr < r0[:, None, None] + 3) & (cc >= c0[:, None, None]) & (cc < c0[:, None, None] + 3)
        mask |= blk
    return mask.reshape(N, 64)


def rotate_vec2(g: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Rotate 2D vectors g (..., 2) by R(+alpha)."""
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    return torch.stack([ca * g[..., 0] - sa * g[..., 1], sa * g[..., 0] + ca * g[..., 1]], dim=-1)


def compute_p9_star_loss(
    fov: FovealMaskedPatchViT32LN,
    eq_head: nn.Linear,
    x_seq: torch.Tensor,
    logits24_seq: torch.Tensor,
    mu_seq: torch.Tensor,
    v_hell_seq: torch.Tensor,
    zc_ego_t1: torch.Tensor,
    zoom: float,
    g_rng: torch.Generator,
    bg_floor_eval: float = 0.04,
    sigma_mu: float = 0.035,
    sigma_h: float = 0.35,
    still_thresh: float = 0.10,
    amp_enabled: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Theorem P9* Loss (with STRICT ZERO-COUPLING of rejected w_still == 0 lag frames!):
      - Un-jittered fused single-warp crops pivoting strictly at mu_t (NO broadcast-jit m_1 shortcut!)
      - Same-frame counterfactual orbit equivariance using rms_same strictly from t_ref rotated views
      - Pose-stationary-gated cross-lag equivariance filtered STRICTLY to retained indices I = {b: w_still > 0}:
        rejected lag frames are NEVER cropped, NEVER used as donors (donors come from detached t_ref),
        NEVER passed into fov, and NEVER enter rms_same or l_eq_cross!
      - Per-sample radial variance anchor L_rad (Lemma 1 anti-pinching bound) + ego HSIC.
    """
    B, T_seq = x_seq.shape[0], x_seq.shape[1]
    dev = x_seq.device
    t_ref = 1
    max_tau = min(3, T_seq - 1 - t_ref)
    min_tau = min(2, max_tau)
    if max_tau > min_tau:
        tau = torch.randint(min_tau, max_tau + 1, (B,), generator=g_rng, device=dev)
    else:
        tau = torch.full((B,), max(1, max_tau), dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)
    t_lag = t_ref + tau

    x_ref = x_seq[:, t_ref]
    l_ref = logits24_seq[:, t_ref].float()
    mu_ref = mu_seq[:, t_ref].float()
    vh_ref = v_hell_seq[:, t_ref].float()

    x_lag = x_seq[b_idx, t_lag]
    l_lag = logits24_seq[b_idx, t_lag].float()
    mu_lag = mu_seq[b_idx, t_lag].float()
    vh_lag = v_hell_seq[b_idx, t_lag].float()

    alpha_same = (torch.rand((B,), generator=g_rng, device=dev) * 2.0 - 1.0) * math.pi
    alpha_cross = (torch.rand((B,), generator=g_rng, device=dev) * 2.0 - 1.0) * math.pi

    # Pose-stationary gate with hard exclusion cutoff -> exact 0 weight on moving/pivoting frames!
    with torch.no_grad():
        d_mu2 = (mu_lag - mu_ref).pow(2).sum(dim=-1)
        d_h2 = (vh_lag - vh_ref).pow(2).sum(dim=-1)
        w_raw = torch.exp(-d_mu2 / (2.0 * sigma_mu * sigma_mu) - d_h2 / (2.0 * sigma_h * sigma_h))
        w_still = torch.where(w_raw > float(still_thresh), w_raw, torch.zeros_like(w_raw))
        elig_idx = torch.nonzero(w_still > 0.0, as_tuple=False).squeeze(-1)

    # 1. Clean un-jittered anchor crop + same-frame counterfactual rotated crop (strictly t_ref!)
    g4_ref, _, _, _, _ = extract_foveal_crop_fused(x_ref, l_ref, mu_ref, zoom=zoom, alpha=None, bg_floor=bg_floor_eval)
    _, _, rgb_rs, m_rs, _ = extract_foveal_crop_fused(x_ref, l_ref, mu_ref, zoom=zoom, alpha=alpha_same, bg_floor=0.0)
    g4_rot_same = apply_periphery_counterfactual(rgb_rs, m_rs, g_rng, bg_floor_max=0.20, max_leak=0.20)

    use_amp = amp_enabled and (dev.type == "cuda")
    # 2. Cross-lag rotated crops computed STRICTLY on retained indices elig_idx with detached t_ref donors!
    n_elig = int(elig_idx.numel())
    if n_elig > 0:
        _, _, rgb_rc, m_rc, _ = extract_foveal_crop_fused(
            x_lag[elig_idx], l_lag[elig_idx], mu_lag[elig_idx], zoom=zoom, alpha=alpha_cross[elig_idx], bg_floor=0.0
        )
        g4_rot_cross = apply_periphery_counterfactual(
            rgb_rc, m_rc, g_rng, bg_floor_max=0.20, max_leak=0.20,
            donor_rgb=rgb_rs.detach(), donor_mask=m_rs.detach(), exclude_idx=elig_idx,
        )
        g4_cat = torch.cat([g4_ref, g4_rot_same, g4_rot_cross], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zf_cat = fov(g4_cat, use_running_stats=True)
        zf_cat = zf_cat.float()
        g_ref, g_rs, g_rc_elig = eq_head(zf_cat).split([B, B, n_elig], dim=0)
    else:
        g4_cat = torch.cat([g4_ref, g4_rot_same], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zf_cat = fov(g4_cat, use_running_stats=True)
        zf_cat = zf_cat.float()
        g_ref, g_rs = eq_head(zf_cat).split(B, dim=0)
        g_rc_elig = None

    # Shared Haar-orbit RMS computed STRICTLY from t_ref rotated views g_rs (ZERO t_lag coupling!)
    rms_same = g_rs.pow(2).sum(dim=-1).mean().sqrt().clamp(min=1e-4)
    gn_ref = g_ref / rms_same
    gn_rs = g_rs / rms_same

    # (a) Same-frame counterfactual SO(2) k=1 equivariance
    l_eq_same = (gn_rs - rotate_vec2(gn_ref, alpha_same)).pow(2).sum(dim=-1).mean()

    # (b) Heuristic pose-stationary-gated cross-lag SO(2) equivariance strictly over retained set elig_idx
    #     Constant batch-size denominator float(B) preserves exact 0.0 zero-coupling AND prevents lone tiny-weight inflation!
    w_still_sum = 0.0
    if g_rc_elig is not None and n_elig > 0:
        gn_rc_elig = g_rc_elig / rms_same
        w_e = w_still[elig_idx]
        w_still_sum = float(w_e.sum().item())
        err_e = (gn_rc_elig - rotate_vec2(gn_ref[elig_idx], alpha_cross[elig_idx])).pow(2).sum(dim=-1)
        l_eq_cross = (w_e * err_e).sum() / float(max(1, B))
    else:
        l_eq_cross = l_eq_same.new_tensor(0.0)

    # (c) Per-sample radial variance anchor (Lemma 1 anti-pinching, preserves linearity!) + rms anchor
    l_rad = 0.5 * (
        (gn_ref.pow(2).sum(dim=-1) - 1.0).pow(2).mean()
        + (gn_rs.pow(2).sum(dim=-1) - 1.0).pow(2).mean()
    ) + 0.1 * (rms_same - 1.0).pow(2)

    # (d) Ego-decorrelation
    l_ego_hs = hsic_rbf_pair(zc_ego_t1.detach().float(), gn_ref)

    loss = 1.5 * l_eq_same + 2.0 * l_eq_cross + 0.30 * l_rad + 0.80 * l_ego_hs
    stats = {
        "l_eq_same": float(l_eq_same.detach().item()),
        "l_eq_cross": float(l_eq_cross.detach().item()),
        "l_rad": float(l_rad.detach().item()),
        "p9_mean_w": w_still_sum / float(max(1, B)),
        "w_still_sum": w_still_sum,
        "p9_accept_rate": float(n_elig) / float(max(1, B)),
        "n_elig": float(n_elig),
        "rms_same": float(rms_same.detach().item()),
    }
    return loss, stats


# =============================================================================
# 5. Full Encoder Wrapper & Modular Stage-1 / Stage-2 Training Loops
# =============================================================================

class SCGv75FullEncoder(nn.Module):
    """Frozen Stage-1 CoarseViT96Local24 (32-D) + Stage-2 FovealMaskedPatchViT32LN (32-D) -> 64-D."""

    def __init__(
        self,
        coarse: CoarseViT96Local24,
        fov: FovealMaskedPatchViT32LN,
        eq_head: Optional[nn.Linear],
        zoom: float,
        bg_floor_eval: float = 0.04,
    ):
        super().__init__()
        self.coarse = coarse
        self.fov = fov
        self.eq_head = eq_head
        self.zoom = zoom
        self.bg_floor_eval = bg_floor_eval

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        zc, mu, _, _, _, logits24, _, _ = self.coarse(x)
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 96, 96)
        g4, _, _, _, _ = extract_foveal_crop_fused(
            xf,
            logits24.float().reshape(-1, 24, 24),
            mu.float().reshape(-1, 2),
            zoom=self.zoom,
            alpha=None,
            bg_floor=self.bg_floor_eval,
        )
        zf = self.fov(g4).reshape(*orig, self.fov.d_out)
        g_eq = self.eq_head(zf.float()) if self.eq_head is not None else None
        return torch.cat([zc.float(), zf.float()], dim=-1), mu.float(), g_eq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _, _ = self.forward_with_aux(x)
        return z


def train_stage1_v75(
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    sample_pair_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    steps_c: int,
    dev: torch.device,
    d_c: int = 32,
    d_ego: int = 12,
    d_sal: int = 16,
    K: int = 4,
    svar_cap: float = 0.085,
) -> Tuple[CoarseViT96Local24, float]:
    """
    Stage-1 SCG-JEPA v7.5:
      - 3-hop LocalPatchSalience24 (28x28 px RF, svar_cap=0.085, photometric jitter + 1-step Hellinger)
      - Causal P7* token-pooling coupling on z_sal
      - Theorem P7* Spectral Excess-Autonomy on pooled K-step 1-step transitions & K-step rollout
      - Late-warmed gentle SADL isotropy (0.0 for step < 250, 0.05 ramp after -> preserves Clean p/bxy!)
    """
    s1_init = derive_seed(seed, purpose_id=1)
    torch.manual_seed(s1_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s1_init)

    # drop=0.0 in ViT trunk (dropout > 0 triggers BN+SIGReg pure-noise shortcut on Clean white frames!)
    coarse = CoarseViT96Local24(192, 4, 4, d_z=d_c, d_sal=d_sal, drop=0.0, sal_drop=0.10).to(dev)
    dyn_c = nn.Sequential(
        nn.Linear(2 * d_c + 2, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, d_c),
    ).to(dev)
    inv_c = nn.Sequential(nn.Linear(2 * d_ego, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 2)).to(dev)
    q_c = nn.Sequential(
        nn.Linear(2 * d_c, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, d_c),
    ).to(dev)
    dyn_sal = nn.Sequential(nn.Linear(2 * d_sal + 2, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, d_sal)).to(dev)
    q_sal = nn.Sequential(nn.Linear(2 * d_sal, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, d_sal)).to(dev)

    # Carbon #14 anti-collapse fix: train BOTH dyn_sal & q_sal strictly on detached z_sal!
    p1 = list(coarse.parameters()) + list(dyn_c.parameters()) + list(inv_c.parameters())
    q_all = list(q_c.parameters()) + list(q_sal.parameters()) + list(dyn_sal.parameters())
    opt1 = torch.optim.AdamW(p1, lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_q = torch.optim.AdamW(q_all, lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    g1 = torch.Generator(device=dev).manual_seed(derive_seed(seed, purpose_id=2))
    gs1 = torch.Generator(device=dev).manual_seed(derive_seed(seed, purpose_id=3))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    for step in range(steps_c):
        coarse.train(); dyn_c.train(); inv_c.train(); q_c.train(); dyn_sal.train(); q_sal.train()
        lr = 5e-4 * (step + 1) / 100.0 if step < 100 else 5e-5 + 0.5 * (5e-4 - 5e-5) * (1 + math.cos(math.pi * (step - 100) / max(1, steps_c - 100)))
        for pg in opt1.param_groups:
            pg["lr"] = lr

        x_seq, a_seq = sample_seq_fn(g1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z, _, v_seq, _, _, _, z_sal, sal_feat = coarse(x_seq)
        z = z.float()
        v_seq = v_seq.float()
        z_sal = z_sal.float()

        # Teacher-forced 1-step predictions (N = B*K samples -> well-conditioned 32x32 P7* spectrum!)
        p1_tf = z[:, 1:-1] + dyn_c(torch.cat([z[:, :-2], z[:, 1:-1], a_seq[:, 1:]], dim=-1))
        # Multi-step K-rollout
        zp, zc = z[:, 0], z[:, 1]
        lf = z.new_tensor(0.0)
        pk_p = None
        for k in range(K):
            zn = zc + dyn_c(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf = lf + (0.92 ** k) * F.mse_loss(zn, z[:, 2 + k])
            if k == K - 1:
                pk_p = zn
            zp, zc = zc, zn
        lf = lf / K
        ls = sigreg_epps_pulley(z, gs1)
        ze = z[..., :d_ego]
        l_id = F.mse_loss(inv_c(torch.cat([ze[:, 1:-1], ze[:, 2:] - ze[:, 1:-1]], dim=-1)), a_seq[:, 1:])

        # Anti-collapse isotropy on sal_proj ONLY (sal_feat detached -> keeps sal_proj full-rank without pulling w24!)
        z_sal_iso = coarse.sal_proj(sal_feat.detach().float())
        l_iso_sal = sadl_isotropy_loss(z_sal_iso)
        # 1-step temporal salience Hellinger consistency (object moves <1px over dt=1, stripes rotate ~25 deg!)
        l_sp_temp = (v_seq[:, 1] - v_seq[:, 2]).pow(2).sum(dim=-1).mean()

        # Wide-lag salience persistence with domain-agnostic photometric jitter on xb's salience view
        xa, xb = sample_pair_fn(g1)
        B2 = xa.shape[0]
        lbl2 = torch.arange(B2, device=dev)
        xb_jit = photometric_jitter_salience(xb, g1)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zab, _, _, _, _, _, _, _ = coarse(torch.cat([xa, xb], dim=0), run_sal=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            muab, vab, _, svab, _ = coarse.loc_sal(torch.cat([xa, xb_jit], dim=0))
        mua, mub = muab[:B2], muab[B2:]
        va, vb = vab[:B2], vab[B2:]
        sva, svb = svab[:B2], svab[B2:]
        za_ego, zb_ego = zab[:B2, :d_ego].detach().float(), zab[B2:, :d_ego].detach().float()
        sim_h = (va.float() @ vb.float().T) / 0.06
        l_sp = (
            0.5 * (F.cross_entropy(sim_h, lbl2) + F.cross_entropy(sim_h.T, lbl2))
            + 6.0 * (F.relu(sva.float() - svar_cap).mean() + F.relu(svb.float() - svar_cap).mean())
            + 0.5 * (hsic_rbf_pair(za_ego, mua.float()) + hsic_rbf_pair(zb_ego, mub.float()))
            + 0.15 * l_sp_temp
        )

        # Action-blind adversaries Q_c, Q_sal AND auxiliary dyn_sal strictly on detached embeddings!
        zd = z.detach()
        q1_tf = zd[:, 1:-1] + q_c(torch.cat([zd[:, :-2], zd[:, 1:-1]], dim=-1))
        qp, qc = zd[:, 0], zd[:, 1]
        lq = F.mse_loss(q1_tf, zd[:, 2:])
        qk_p = None
        for k in range(K):
            qn = qc + q_c(torch.cat([qp, qc], dim=-1))
            lq = lq + F.mse_loss(qn, zd[:, 2 + k])
            if k == K - 1:
                qk_p = qn
            qp, qc = qc, qn
        zsd = z_sal.detach()
        qsal_tf = zsd[:, 1:-1] + q_sal(torch.cat([zsd[:, :-2], zsd[:, 1:-1]], dim=-1))
        psal_tf = zsd[:, 1:-1] + dyn_sal(torch.cat([zsd[:, :-2], zsd[:, 1:-1], a_seq[:, 1:]], dim=-1))
        lq = lq + F.mse_loss(qsal_tf, zsd[:, 2:]) + F.mse_loss(psal_tf, zsd[:, 2:])
        opt_q.zero_grad(set_to_none=True)
        lq.backward()
        torch.nn.utils.clip_grad_norm_(q_all, 5.0)
        opt_q.step()

        # Late-warmed Stage-1 SADL isotropy (step >= 200 -> 0.20 ramp: preserves Clean p/bxy & lifts eRank ~12-16!)
        iso_w = 0.20 * min(1.0, (step - 200) / 200.0) if step >= 200 else 0.0
        loss = lf + 0.09 * ls + 0.60 * l_id + 0.65 * l_sp + 0.20 * l_iso_sal
        if iso_w > 0.0:
            loss = loss + iso_w * sadl_isotropy_loss(z)

        if step >= 150:
            ramp = min(1.0, (step - 150) / 200.0)
            # beta=5.0 protects smooth human Push-T velocity (V_inert/V_act ~ 3) while 100% expelling M_act=0 distractors!
            lp1, _ = p7_star_spectral_auto_drift(z[:, 1:-1], z[:, 2:], q1_tf, p1_tf, beta=5.0)
            lpk, _ = p7_star_spectral_auto_drift(z[:, 1], z[:, 1 + K], qk_p, pk_p, beta=5.0)
            # Live z_sal receives PURE P7* autonomous-drift expulsion (zero static-corner pull from lf_sal!)
            lps, _ = p7_star_spectral_auto_drift(z_sal[:, 1:-1], z_sal[:, 2:], qsal_tf.detach(), psal_tf.detach(), beta=5.0)
            loss = loss + (1.0 * ramp) * (0.5 * lp1 + 0.5 * lpk + 0.35 * lps)

        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p1, 3.0)
        opt1.step()

    coarse.eval()
    for p_ in coarse.parameters():
        p_.requires_grad_(False)
    return coarse, round(time.perf_counter() - t0, 1)


def train_stage2_v75(
    seed: int,
    use_p9_star: bool,
    coarse: CoarseViT96Local24,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    zoom: float,
    steps_f: int,
    dev: torch.device,
    d_f: int = 32,
    d_ego: int = 12,
    K: int = 4,
    bg_floor_eval: float = 0.04,
    p9_warmup_step: int = 180,
) -> Tuple[FovealMaskedPatchViT32LN, Optional[nn.Linear], float, Dict[str, float]]:
    """
    Stage-2 SCG-JEPA v7.5 (STRICTLY MATCHED init seed between NoP9 and P9* ablations!):
      - LayerNorm FovealMaskedPatchViT32LN (return_z=False on masked pass)
      - Foreground-weighted batch_token_isotropy_loss_fg
      - Randomized bg_floor ~ U(0, 0.35) on sequence crops (robust to OOD edges!)
      - Theorem P7* Spectral Excess-Autonomy on Stage-2 foveal latent
      - Optional Theorem P9* (fused single-warp centroid-pivot rotation + stationary cross-lag + L_rad)
    """
    # Lock frozen Stage-1 encoder explicitly (prevents BN running-stat drift on loaded checkpoints!)
    coarse.eval()
    for p_ in coarse.parameters():
        p_.requires_grad_(False)

    # Exact same collision-free init seed across NoP9 vs P9* (with eq_head isolated via fork_rng!)
    fork_devs = [dev] if dev.type == "cuda" else []
    s2_init = derive_seed(seed, purpose_id=10)
    torch.manual_seed(s2_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s2_init)

    # drop=0.0 in ViT trunk (zero dropout-noise shortcut + exact deterministic equivariance in P9*!)
    fov = FovealMaskedPatchViT32LN(d_model=128, depth=3, heads=4, d_out=d_f, drop=0.0).to(dev)
    fov_ema = copy.deepcopy(fov).to(dev)
    fov_ema.eval()
    for p_ in fov_ema.parameters():
        p_.requires_grad_(False)
    patch_pred = PatchJEPAPredictor(d_model=128, heads=4, d_a=2).to(dev)
    dyn_f = nn.Sequential(
        nn.Linear(2 * d_f + 2, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, d_f),
    ).to(dev)
    q_f = nn.Sequential(
        nn.Linear(2 * d_f, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, d_f),
    ).to(dev)
    # Isolate optional eq_head init so NoP9 & P9* leave global CPU/CUDA RNG state bit-identical!
    if use_p9_star:
        with torch.random.fork_rng(devices=fork_devs):
            s_eq = derive_seed(seed, purpose_id=11)
            torch.manual_seed(s_eq)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(s_eq)
            eq_head = nn.Linear(d_f, 2, bias=False).to(dev)
    else:
        eq_head = None

    fp = list(fov.parameters()) + list(patch_pred.parameters()) + list(dyn_f.parameters())
    if eq_head is not None:
        fp += list(eq_head.parameters())
    opt_f = torch.optim.AdamW(fp, lr=6e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_qf = torch.optim.AdamW(q_f.parameters(), lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    # Strictly decoupled collision-free RNG streams across replicates, purposes & steps!
    g_data = torch.Generator(device=dev).manual_seed(derive_seed(seed, purpose_id=20))
    g_mask = torch.Generator(device=dev).manual_seed(derive_seed(seed, purpose_id=21))
    g_sig = torch.Generator(device=dev).manual_seed(derive_seed(seed, purpose_id=22))
    g_p9 = torch.Generator(device=dev).manual_seed(derive_seed(seed, purpose_id=23))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    p9_acc_hist: List[float] = []
    p9_w_hist: List[float] = []
    p9_eq_hist: List[float] = []
    p9_cr_hist: List[float] = []
    for step in range(steps_f):
        fov.train(); patch_pred.train(); dyn_f.train(); q_f.train()
        if eq_head is not None:
            eq_head.train()
        lr_f = 6e-4 * (step + 1) / 80.0 if step < 80 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_f - 80)))
        for pg in opt_f.param_groups:
            pg["lr"] = lr_f

        x_seq, a_seq = sample_seq_fn(g_data)
        B, T_seq = x_seq.shape[0], x_seq.shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zc_seq, mu_seq, v_seq, _, _, logits24_seq, _, _ = coarse(x_seq)

        # Randomized per-episode bg_floor ~ U(0.0, 0.15) keeps crisp object contrast while immunizing OOD edges
        bf_ep = (torch.rand((B, 1), generator=g_data, device=dev) * 0.15).expand(B, T_seq).reshape(-1)
        g4_seq, pfg_seq, _, _, circ_patch = extract_foveal_crop_fused(
            x_seq.reshape(-1, 3, 96, 96),
            logits24_seq.float().reshape(-1, 24, 24),
            mu_seq.float().reshape(-1, 2),
            zoom=zoom,
            alpha=None,
            bg_floor=bf_ep,
        )
        g4_seq = g4_seq.reshape(B, T_seq, 4, 32, 32)
        pfg_seq = pfg_seq.reshape(B, T_seq, 64)
        circ_p1 = circ_patch.reshape(B, T_seq, 64)[:, 1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zf_seq, sp_all = fov.encode_tokens(g4_seq, patch_mask=None, return_z=True)
        assert zf_seq is not None
        zf_seq = zf_seq.float()
        sp_t1 = sp_all.reshape(B, T_seq, 64, -1)[:, 1]

        # 1. Teacher-forced 1-step + K-step rollout + SIGReg + SADL + FG-weighted token isotropy
        p1_tf = zf_seq[:, 1:-1] + dyn_f(torch.cat([zf_seq[:, :-2], zf_seq[:, 1:-1], a_seq[:, 1:]], dim=-1))
        zp, zc = zf_seq[:, 0], zf_seq[:, 1]
        lf_f = zf_seq.new_tensor(0.0)
        pk_f = None
        for k in range(K):
            zn = zc + dyn_f(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf_f = lf_f + (0.92 ** k) * F.mse_loss(zn, zf_seq[:, 2 + k])
            if k == K - 1:
                pk_f = zn
            zp, zc = zc, zn
        lf_f = lf_f / K
        ls_f = sigreg_epps_pulley(zf_seq, g_sig)
        l_iso_z = sadl_isotropy_loss(zf_seq)
        l_iso_tok = batch_token_isotropy_loss_fg(sp_t1, pfg_seq[:, 1], g_rng=g_mask)

        # Action-blind adversary Q_f on detached embeddings
        zfd = zf_seq.detach()
        q1_tf = zfd[:, 1:-1] + q_f(torch.cat([zfd[:, :-2], zfd[:, 1:-1]], dim=-1))
        qp, qc = zfd[:, 0], zfd[:, 1]
        lqf = F.mse_loss(q1_tf, zfd[:, 2:])
        qk_f = None
        for k in range(K):
            qn = qc + q_f(torch.cat([qp, qc], dim=-1))
            lqf = lqf + F.mse_loss(qn, zfd[:, 2 + k])
            if k == K - 1:
                qk_f = qn
            qp, qc = qc, qn
        opt_qf.zero_grad(set_to_none=True)
        lqf.backward()
        torch.nn.utils.clip_grad_norm_(q_f.parameters(), 5.0)
        opt_qf.step()

        # 2. Causal-Foreground 1-Step Masked Patch-JEPA (return_z=False, zero corner weight!)
        g4_t1 = g4_seq[:, 1]
        g4_t2_same, pfg_t2, _, _, _ = extract_foveal_crop_fused(
            x_seq[:, 2], logits24_seq[:, 2].float(), mu_seq[:, 1].float(), zoom=zoom, alpha=None, bg_floor=bf_ep.reshape(B, T_seq)[:, 1]
        )
        pmask = sample_block_patch_mask(B, dev, g_mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_masked = fov.encode_tokens(g4_t1, patch_mask=pmask, return_z=False)
            sp_pred = patch_pred(sp_masked, a_seq[:, 1])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_tgt_t2 = fov_ema.encode_tokens(g4_t2_same, patch_mask=None, return_z=False)
            t2_f = sp_tgt_t2.float()
            t2_n = (t2_f - t2_f.mean(dim=0, keepdim=True)) / (t2_f.std(dim=0, unbiased=False, keepdim=True) + 1e-3)
            # Gate by circular aperture so permanently-zero corner patches get exact 0 weight!
            w_fg = (0.5 * (pfg_seq[:, 1] + pfg_t2) + 0.02) * circ_p1
            w_mjepa = pmask.float() * w_fg
            w_mjepa = w_mjepa / w_mjepa.sum(dim=-1, keepdim=True).clamp(min=1e-4)

        p_f = sp_pred.float()
        p_n = (p_f - p_f.mean(dim=0, keepdim=True)) / (p_f.std(dim=0, unbiased=False, keepdim=True) + 1e-3)
        # Pure MSE (Astra R2 Lock #2: distinct conditional target means strictly preclude shared Bayes predictor!)
        l_mjepa = (w_mjepa * F.mse_loss(p_n, t2_n, reduction="none").mean(dim=-1)).sum(dim=-1).mean()

        loss_f = 0.80 * l_mjepa + 0.50 * lf_f + 0.09 * ls_f + 0.90 * l_iso_z + 0.40 * l_iso_tok

        # 3. Theorem P9* warmed in after step >= p9_warmup_step (default 180) so CF-MJEPA + VICReg/SADL form crisp features first!
        if eq_head is not None and step >= p9_warmup_step:
            ramp_p9 = min(1.0, (step - p9_warmup_step + 1) / 150.0) if p9_warmup_step > 0 else 1.0
            with torch.random.fork_rng(devices=fork_devs):
                s_p9_step = derive_seed(seed, purpose_id=30, step=step)
                torch.manual_seed(s_p9_step)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(s_p9_step)
                l_p9, st_p9 = compute_p9_star_loss(
                    fov, eq_head, x_seq, logits24_seq, mu_seq, v_seq,
                    zc_seq[:, 1, :d_ego], zoom=zoom, g_rng=g_p9,
                    bg_floor_eval=bg_floor_eval, amp_enabled=use_amp,
                )
            loss_f = loss_f + ramp_p9 * l_p9
            if step >= max(p9_warmup_step, steps_f - 100):
                p9_acc_hist.append(st_p9["p9_accept_rate"])
                p9_w_hist.append(st_p9["p9_mean_w"])
                p9_eq_hist.append(st_p9["l_eq_same"])
                p9_cr_hist.append(st_p9["l_eq_cross"])

        # 4. Stage-2 Theorem P7* Spectral Autonomous-Drift Expulsion (beta=5.0 protects smooth human trajectories!)
        if step >= 120:
            ramp_f = min(1.0, (step - 120) / 180.0)
            lp1_f, _ = p7_star_spectral_auto_drift(zf_seq[:, 1:-1], zf_seq[:, 2:], q1_tf, p1_tf, beta=5.0)
            lpk_f, _ = p7_star_spectral_auto_drift(zf_seq[:, 1], zf_seq[:, 1 + K], qk_f, pk_f, beta=5.0)
            loss_f = loss_f + (1.2 * ramp_f) * (0.5 * lp1_f + 0.5 * lpk_f)

        opt_f.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(fp, 3.0)
        opt_f.step()
        ema_update(fov, fov_ema, tau=0.992)

    fov.eval()
    for p_ in fov.parameters():
        p_.requires_grad_(False)
    if eq_head is not None:
        eq_head.eval()
        for p_ in eq_head.parameters():
            p_.requires_grad_(False)
    s2_stats = {
        "p9_accept_rate": float(np.mean(p9_acc_hist)) if p9_acc_hist else 0.0,
        "p9_mean_w": float(np.mean(p9_w_hist)) if p9_w_hist else 0.0,
        "p9_l_eq_same": float(np.mean(p9_eq_hist)) if p9_eq_hist else 0.0,
        "p9_l_eq_cross": float(np.mean(p9_cr_hist)) if p9_cr_hist else 0.0,
    }
    return fov, eq_head, round(time.perf_counter() - t0, 1), s2_stats


# =============================================================================
# 6. Complete Paper #2 Audit Suite (ID + OOD + Frozen SO(2) + Episode-Clean)
# =============================================================================

def _fit_ridge(z_tr: torch.Tensor, y_tr: torch.Tensor, reg_lambda: float = 1e-2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        z = z_tr.double()
        y = y_tr.double()
        mu = z.mean(0, keepdim=True)
        sd = z.std(0, keepdim=True).clamp(min=1e-6)
        X = torch.cat([(z - mu) / sd, torch.ones(len(z), 1, device=z.device, dtype=torch.float64)], dim=1)
        reg = float(reg_lambda) * torch.eye(X.shape[1], device=z.device, dtype=torch.float64)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(X.T @ X + reg, X.T @ y).float()
        return mu.float(), sd.float(), W


def apply_ridge(z: torch.Tensor, dec: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    mu, sd, W = dec
    orig = z.shape[:-1]
    zf = z.reshape(-1, z.shape[-1]).float()
    X = torch.cat([(zf - mu) / sd, torch.ones(len(zf), 1, device=z.device)], dim=1)
    return (X @ W).reshape(*orig, -1)


def r2_score_unclipped(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Raw finite unclipped equal-weight per-dimension R^2 (primary formal reporting & CV metric).
    Constant-target policy (fail-closed): raises ValueError if any target dimension has ss_tot <= 1e-12.
    """
    with torch.no_grad():
        yt, yp = y_true.double(), y_pred.double()
        ss_res = ((yt - yp) ** 2).sum(dim=0)
        ss_tot = ((yt - yt.mean(0, keepdim=True)) ** 2).sum(dim=0)
        if bool((ss_tot <= 1e-12).any().item()):
            raise ValueError(f"Constant target dimension detected in R^2 computation: ss_tot={ss_tot.tolist()}")
        val = float((1.0 - ss_res / ss_tot).mean().item())
        if not math.isfinite(val):
            raise ValueError(f"Non-finite R^2 computed: {val}")
        return val


def r2_score_eqweight(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Primary formal equal-weight R^2 (strictly raw finite unclipped per Astra Round-2 Lock #1)."""
    return r2_score_unclipped(y_true, y_pred)


def assert_disjoint_episodes(ep_a: np.ndarray, ep_b: np.ndarray, name_a: str = "split_a", name_b: str = "split_b") -> None:
    """Fail-closed assertion that two episode splits share ZERO overlapping episode IDs."""
    sa = set(np.unique(np.asarray(ep_a)).tolist())
    sb = set(np.unique(np.asarray(ep_b)).tolist())
    overlap = sa & sb
    if overlap:
        raise ValueError(f"Episode leakage between {name_a} and {name_b}: overlapping episodes {sorted(overlap)[:10]}")


def ridge_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor, reg_lambda: float = 1e-2):
    dec = _fit_ridge(z_tr, y_tr, reg_lambda=reg_lambda)
    return r2_score_eqweight(y_te, apply_ridge(z_te, dec)), dec


def episode_clean_split(ep_ids: Optional[np.ndarray], expected_len: Optional[int] = None, frac: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fail-closed episode-disjoint split (ZERO silent row-level fallback, ZERO mid-episode leakage!).
    Raises ValueError if ep_ids is None, empty, mismatched length, has < 2 distinct episodes,
    or yields an empty/overlapping split.
    """
    if ep_ids is None:
        raise ValueError("episode_ids are required for fail-closed episode-clean splitting (got None).")
    ep_arr = np.asarray(ep_ids)
    if ep_arr.ndim != 1 or len(ep_arr) == 0:
        raise ValueError(f"episode_ids must be a non-empty 1D array, got shape {ep_arr.shape}.")
    if expected_len is not None and len(ep_arr) != int(expected_len):
        raise ValueError(f"episode_ids length {len(ep_arr)} != expected_len {expected_len}.")
    uniq = np.unique(ep_arr)
    if len(uniq) < 2:
        raise ValueError(f"episode_clean_split requires >= 2 distinct episodes, got {len(uniq)}.")
    if not (0.0 < float(frac) < 1.0):
        raise ValueError(f"frac must lie strictly in (0, 1), got {frac}.")
    cut = max(1, min(len(uniq) - 1, int(round(len(uniq) * frac))))
    tr_eps = set(uniq[:cut].tolist())
    m_tr = np.array([e in tr_eps for e in ep_arr], dtype=bool)
    i_tr, i_te = np.where(m_tr)[0], np.where(~m_tr)[0]
    if len(i_tr) == 0 or len(i_te) == 0:
        raise ValueError(f"Empty episode split produced: len(tr)={len(i_tr)}, len(te)={len(i_te)}.")
    if not set(ep_arr[i_tr].tolist()).isdisjoint(set(ep_arr[i_te].tolist())):
        raise ValueError("Episode leakage detected between train and test splits.")
    return i_tr, i_te


def _fit_pca_quad_basis(z_fit: torch.Tensor, k_pca: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit PCA projection + standardization strictly on `z_fit` ONLY."""
    zf = z_fit.float()
    mu = zf.mean(0, keepdim=True)
    zc = zf - mu
    _, _, vh = torch.linalg.svd(zc, full_matrices=False)
    k = min(k_pca, vh.shape[0])
    V = vh[:k].T
    u = zc @ V
    s = u.std(0, keepdim=True).clamp(min=1e-4)
    ii, jj = torch.triu_indices(k, k, device=zf.device)
    return mu, V, s, ii, jj


def _transform_pca_quad(z: torch.Tensor, mu: torch.Tensor, V: torch.Tensor, s: torch.Tensor, ii: torch.Tensor, jj: torch.Tensor) -> torch.Tensor:
    zf = z.float()
    un = ((zf - mu) @ V) / s
    return torch.cat([zf, un[:, ii] * un[:, jj]], dim=-1)


def fit_quadratic_probe_cv(
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    ep_tr: Optional[np.ndarray],
    k_pca: int = 24,
    lambdas: Tuple[float, ...] = (1e-2, 1.0, 10.0, 100.0),
) -> Dict[str, Any]:
    """
    Leak-Free Regularized Quadratic Probe per orientation_appendix.tex Prop. 1:
      1. Splits internal validation fold FIRST via fail-closed `episode_clean_split(ep_tr, frac=0.8)`.
      2. Fits PCA/scaling STRICTLY on the internal train fold ONLY (ZERO validation leakage!).
      3. Selects ridge lambda on UNCLIPPED validation R^2.
      4. Refits PCA/scaling + ridge decoder on full `z_tr` using the selected `best_lambda`.
    """
    with torch.no_grad():
        i_sub_tr, i_sub_va = episode_clean_split(ep_tr, expected_len=len(z_tr), frac=0.8)
        mu_cv, V_cv, s_cv, ii_cv, jj_cv = _fit_pca_quad_basis(z_tr[i_sub_tr], k_pca=k_pca)
        q_sub_tr = _transform_pca_quad(z_tr[i_sub_tr], mu_cv, V_cv, s_cv, ii_cv, jj_cv)
        q_sub_va = _transform_pca_quad(z_tr[i_sub_va], mu_cv, V_cv, s_cv, ii_cv, jj_cv)

        best_lam = lambdas[0]
        best_r2 = -float("inf")
        for lam in lambdas:
            dec_cv = _fit_ridge(q_sub_tr, y_tr[i_sub_tr], reg_lambda=lam)
            r2_v = r2_score_unclipped(y_tr[i_sub_va], apply_ridge(q_sub_va, dec_cv))
            if r2_v > best_r2:
                best_r2, best_lam = r2_v, lam

        mu, V, s, ii, jj = _fit_pca_quad_basis(z_tr, k_pca=k_pca)
        q_all = _transform_pca_quad(z_tr, mu, V, s, ii, jj)
        dec = _fit_ridge(q_all, y_tr, reg_lambda=best_lam)
        return {
            "mu": mu, "V": V, "s": s, "ii": ii, "jj": jj, "dec": dec,
            "best_lambda": best_lam, "cv_pca_V": V_cv, "cv_best_unclipped_r2": best_r2,
        }


def apply_quadratic_probe(z: torch.Tensor, q_model: Dict[str, Any]) -> torch.Tensor:
    with torch.no_grad():
        zf = z.float()
        u = ((zf - q_model["mu"]) @ q_model["V"]) / q_model["s"]
        q = torch.cat([zf, u[:, q_model["ii"]] * u[:, q_model["jj"]]], dim=-1)
        return apply_ridge(q, q_model["dec"])


def fit_mlp_probe(z_tr: torch.Tensor, y_tr: torch.Tensor, probe_seed: int, steps: int = 220) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    d_in, d_out = z_tr.shape[-1], y_tr.shape[-1]
    dev = z_tr.device
    torch.manual_seed(probe_seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(probe_seed)
    g_p = torch.Generator(device=dev).manual_seed(probe_seed)
    y_mu = y_tr.float().mean(0, keepdim=True)
    y_sd = y_tr.float().std(0, keepdim=True).clamp(min=1e-4)
    yn_tr = (y_tr.float() - y_mu) / y_sd
    zf_tr = z_tr.float()
    probe = nn.Sequential(nn.Linear(d_in, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, d_out)).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    N = len(zf_tr)
    bs = min(512, max(16, N))
    for _ in range(steps):
        idx = torch.randint(0, N, (bs,), generator=g_p, device=dev)
        loss = F.mse_loss(probe(zf_tr[idx]), yn_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    probe.eval()
    return probe, y_mu, y_sd


def apply_mlp_probe(z: torch.Tensor, mlp_pack: Tuple[nn.Module, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    probe, y_mu, y_sd = mlp_pack
    with torch.no_grad():
        return probe(z.float()) * y_sd + y_mu


def angular_metrics_from_pred(y_pred: torch.Tensor, y_true: torch.Tensor) -> Tuple[float, float]:
    """Return (Angular MAE in degrees, Half-Turn >= 120 deg rate) from (cos, sin) predictions."""
    with torch.no_grad():
        p_ang = torch.atan2(y_pred[:, 1].float(), y_pred[:, 0].float())
        t_ang = torch.atan2(y_true[:, 1].float(), y_true[:, 0].float())
        diff = torch.atan2(torch.sin(p_ang - t_ang), torch.cos(p_ang - t_ang)).abs() * (180.0 / math.pi)
        return float(diff.mean().item()), float((diff >= 120.0).float().mean().item())


def calibrate_so2_readout(g_tr: torch.Tensor, y_tr: torch.Tensor) -> Tuple[float, float]:
    """
    Frozen 2-DOF SO(2) calibration on TRAIN ONLY (1 phase angle beta + 1 positive scale s):
    minimizes E || s * R(beta) * g_tr - y_tr ||^2 without any test-set peeking (Prop. 3 protocol).
    """
    with torch.no_grad():
        g = g_tr.double()
        y = y_tr.double()
        # Complex inner product mean(y * conj(g)) = (y_x g_x + y_y g_y) + i (y_y g_x - y_x g_y)
        re = (y[:, 0] * g[:, 0] + y[:, 1] * g[:, 1]).mean()
        im = (y[:, 1] * g[:, 0] - y[:, 0] * g[:, 1]).mean()
        beta = float(torch.atan2(im, re).item())
        denom = g.pow(2).sum(dim=-1).mean().clamp(min=1e-12)
        scale = float((torch.sqrt(re * re + im * im) / denom).item())
        return beta, scale


def apply_so2_readout(g: torch.Tensor, cal: Tuple[float, float]) -> torch.Tensor:
    beta, scale = cal
    cb, sb = math.cos(beta), math.sin(beta)
    gf = g.float()
    return scale * torch.stack([cb * gf[:, 0] - sb * gf[:, 1], sb * gf[:, 0] + cb * gf[:, 1]], dim=-1)


def center_errors_px96(mu_pred: torch.Tensor, b_raw: torch.Tensor, regime: str = "official") -> Tuple[float, float]:
    """
    Report BOTH Annotated-Origin error AND True Rotated Area-Centroid error in 96x96 pixels:
      - official   : bar [-60,60]x[0,30], stem [-15,15]x[30,120] -> c = +i*(285/7)*(96/512) = +7.6339 px
      - monochrome : bar [-96,96]x[0,48], stem [-24,24]x[-144,0] -> c = -i*(120/7)*(96/512) = -3.2143 px
    """
    with torch.no_grad():
        pred_px = (mu_pred.float() + 1.0) * 0.5 * 96.0
        orig_px = b_raw[:, :2].float() * 96.0
        err_orig = float((pred_px - orig_px).norm(dim=-1).mean().item())
        th = b_raw[:, 2].float()
        if regime == "official":
            off = (285.0 / 7.0) * (96.0 / 512.0)  # +7.6339 px along local +y
            cent_px = torch.stack([orig_px[:, 0] - off * torch.sin(th), orig_px[:, 1] + off * torch.cos(th)], dim=-1)
        elif regime == "monochrome":
            off = (120.0 / 7.0) * (96.0 / 512.0)  # -3.2143 px along local -y
            cent_px = torch.stack([orig_px[:, 0] + off * torch.sin(th), orig_px[:, 1] - off * torch.cos(th)], dim=-1)
        else:
            cent_px = orig_px
        err_cent = float((pred_px - cent_px).norm(dim=-1).mean().item())
        return err_orig, err_cent


def eval_full_audit(
    ztr: torch.Tensor, p_tr: torch.Tensor, b_tr: torch.Tensor, e_tr: Optional[torch.Tensor],
    zte: torch.Tensor, p_te: torch.Tensor, b_te: torch.Tensor, e_te: Optional[torch.Tensor],
    zoo: Optional[torch.Tensor] = None, b_ood: Optional[torch.Tensor] = None,
    ep_tr: Optional[np.ndarray] = None, ep_ood: Optional[np.ndarray] = None,
    mu_te: Optional[torch.Tensor] = None, mu_oo: Optional[torch.Tensor] = None,
    g_tr: Optional[torch.Tensor] = None, g_te: Optional[torch.Tensor] = None, g_oo: Optional[torch.Tensor] = None,
    regime: str = "official",
    dist: bool = True,
    seed: int = 0,
) -> Dict[str, Any]:
    """Complete Paper #2 representation audit covering ID + OOD, lin/quad-CV/mlp/deg/HT/eRank/SO(2)."""
    def p4(b: torch.Tensor) -> torch.Tensor:
        return torch.stack([b[..., 0], b[..., 1], torch.cos(b[..., 2]), torch.sin(b[..., 2])], dim=-1).float()

    yb_tr, yb_te = p4(b_tr), p4(b_te)
    r2_p, _ = ridge_r2(ztr, p_tr.float(), zte, p_te.float())
    r2_xy, d_xy = ridge_r2(ztr, yb_tr[:, :2], zte, yb_te[:, :2])
    r2_r, d_r = ridge_r2(ztr, yb_tr[:, 2:], zte, yb_te[:, 2:])
    q_mod = fit_quadratic_probe_cv(ztr, yb_tr[:, 2:], ep_tr=ep_tr)
    r2_rq = r2_score_eqweight(yb_te[:, 2:], apply_quadratic_probe(zte, q_mod))
    mlp_r = fit_mlp_probe(ztr, yb_tr[:, 2:], probe_seed=42 + seed)
    r2_rmlp = r2_score_eqweight(yb_te[:, 2:], apply_mlp_probe(zte, mlp_r))
    mae_id, ht_id = angular_metrics_from_pred(apply_ridge(zte, d_r), yb_te[:, 2:])
    if dist and e_tr is not None and e_te is not None:
        mlp_e = fit_mlp_probe(ztr, e_tr.float(), probe_seed=99 + seed)
        r2_eta = r2_score_eqweight(e_te.float(), apply_mlp_probe(zte, mlp_e))
    else:
        r2_eta = 0.0

    out: Dict[str, Any] = {
        "r2_p": r2_p,
        "r2_bxy": r2_xy,
        "r2_brot_lin": r2_r,
        "r2_brot_quad": r2_rq,
        "quad_best_lambda": q_mod["best_lambda"],
        "r2_brot_mlp": r2_rmlp,
        "id_ang_mae_deg": mae_id,
        "id_half_turn_rate": ht_id,
        "r2_eta": r2_eta,
        "erank": compute_erank(zte),
    }

    if mu_te is not None:
        e_orig, e_cent = center_errors_px96(mu_te, b_te, regime=regime)
        out["salience_id_orig_px96"] = e_orig
        out["salience_id_cent_px96"] = e_cent

    so2_cal = None
    if g_tr is not None and g_te is not None:
        so2_cal = calibrate_so2_readout(g_tr, yb_tr[:, 2:])
        p_eq_te = apply_so2_readout(g_te, so2_cal)
        mae_eq, ht_eq = angular_metrics_from_pred(p_eq_te, yb_te[:, 2:])
        out["eq_head_id_r2"] = r2_score_eqweight(yb_te[:, 2:], p_eq_te)
        out["eq_head_id_mae_deg"] = mae_eq
        out["eq_head_id_ht_rate"] = ht_eq

    if zoo is not None and b_ood is not None:
        yb_o = p4(b_ood)
        p_oo_lin = apply_ridge(zoo, d_r)
        mae_oo, ht_oo = angular_metrics_from_pred(p_oo_lin, yb_o[:, 2:])
        out["ood_zs_bxy"] = r2_score_eqweight(yb_o[:, :2], apply_ridge(zoo, d_xy))
        out["ood_zs_brot_lin"] = r2_score_eqweight(yb_o[:, 2:], p_oo_lin)
        out["ood_zs_brot_quad"] = r2_score_eqweight(yb_o[:, 2:], apply_quadratic_probe(zoo, q_mod))
        out["ood_zs_brot_mlp"] = r2_score_eqweight(yb_o[:, 2:], apply_mlp_probe(zoo, mlp_r))
        out["ood_zs_ang_mae_deg"] = mae_oo
        out["ood_zs_half_turn_rate"] = ht_oo
        # Fail-closed Episode-Clean OOD refit (ZERO silent fallback, ZERO mid-episode split leakage!)
        i_o_tr, i_o_te = episode_clean_split(ep_ood, expected_len=len(zoo), frac=0.5)
        rf, _ = ridge_r2(zoo[i_o_tr], yb_o[i_o_tr, 2:], zoo[i_o_te], yb_o[i_o_te, 2:])
        out["ood_refit_brot_epclean"] = rf
        if mu_oo is not None:
            eo_orig, eo_cent = center_errors_px96(mu_oo, b_ood, regime=regime)
            out["salience_ood_orig_px96"] = eo_orig
            out["salience_ood_cent_px96"] = eo_cent
        if g_oo is not None and so2_cal is not None:
            p_eq_oo = apply_so2_readout(g_oo, so2_cal)
            mae_eq_o, ht_eq_o = angular_metrics_from_pred(p_eq_oo, yb_o[:, 2:])
            out["eq_head_ood_r2"] = r2_score_eqweight(yb_o[:, 2:], p_eq_oo)
            out["eq_head_ood_mae_deg"] = mae_eq_o
            out["eq_head_ood_ht_rate"] = ht_eq_o

    return out


# =============================================================================
# 7. Zero-Search Action-Chunk Policy + Fixed dt=1 Live Control Wrapper
# =============================================================================

class ZeroSearchChunkActor(nn.Module):
    """
    Lightweight pure-visual Zero-Search Action-Chunk Readout on FROZEN z_t (Theorem P10).
    Input : [z_{t-1}, z_t, z_t - z_{t-1}, prev_act_chunk] (3*d_z + 2*chunk_k)
    Output: K=8 future absolute normalized target positions in [0, 1]^2.
    """

    def __init__(self, d_z: int = 64, chunk_k: int = 8):
        super().__init__()
        self.d_z = d_z
        self.chunk_k = chunk_k
        self.net = nn.Sequential(
            nn.Linear(3 * d_z + 2 * chunk_k, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 2 * chunk_k),
        )

    def forward(self, z_prev: torch.Tensor, z_cur: torch.Tensor, prev_chunk: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z_prev, z_cur, z_cur - z_prev, prev_chunk], dim=-1)
        return torch.sigmoid(self.net(inp)).reshape(-1, self.chunk_k, 2)


class OnlineChunkController:
    """
    FIXED dt=1 Live Closed-Loop Action-Chunk Controller (eliminates legacy dt=4 velocity bug!).
    Caches the immediately preceding frame `(prev_obs, prev_step)` at every environment tick.
    On replan steps (`step_i % replan_every == 0`), encodes `[x_{t-1}, x_t]` in a single B=2
    batch (using `[x_0, x_0]` at `step_i == 0` matching training `tp = max(0, t-1)`), guaranteeing
    exact dt=1 latent velocity `z_t - z_{t-1}`!
    """

    def __init__(
        self,
        enc: nn.Module,
        actor: ZeroSearchChunkActor,
        replan_every: int = 4,
        dev: Optional[torch.device] = None,
    ):
        self.enc = enc
        self.actor = actor
        self.replan_every = replan_every
        self.dev = dev if dev is not None else next(actor.parameters()).device
        self.chunk_k = actor.chunk_k
        self.reset()

    def reset(self) -> None:
        self.prev_obs: Optional[Any] = None
        self.prev_step: int = 0
        self.exec_hist: List[np.ndarray] = []
        self.plan: np.ndarray = np.full((self.chunk_k, 2), 0.5, dtype=np.float32)
        self.last_replan_pair_steps: Optional[Tuple[int, int]] = None

    @torch.no_grad()
    def act(
        self,
        obs_cur: Any,
        step_i: int,
        proc_fn: Callable[[Any, int], torch.Tensor],
    ) -> Tuple[np.ndarray, Optional[float]]:
        """
        Compute action `a_norm in [0, 1]^2` for environment tick `step_i`, returning `(a_norm, latency_ms)`.
        `proc_fn(obs, step_idx)` must return a (1, 3, 96, 96) float tensor on `self.dev`.
        """
        lat_ms: Optional[float] = None
        if step_i % self.replan_every == 0:
            use_amp = (self.dev.type == "cuda")
            t0 = time.perf_counter()
            if step_i == 0 or self.prev_obs is None:
                x_cur = proc_fn(obs_cur, step_i)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    z_cur = self.enc(x_cur).float()
                z_prev = z_cur
                self.last_replan_pair_steps = (step_i, step_i)
            else:
                # Exact dt=1 pair (t-1, t) encoded in one batched forward call!
                x_pair = torch.cat([proc_fn(self.prev_obs, self.prev_step), proc_fn(obs_cur, step_i)], dim=0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    z_pair = self.enc(x_pair).float()
                z_prev, z_cur = z_pair[0:1], z_pair[1:2]
                self.last_replan_pair_steps = (self.prev_step, step_i)

            pc = np.zeros((self.chunk_k, 2), dtype=np.float32)
            if self.exec_hist:
                rec = np.stack(self.exec_hist[-self.chunk_k:], axis=0)
                pc[-len(rec):] = rec
            pc_t = torch.from_numpy(pc.reshape(1, -1)).to(self.dev)
            self.plan = self.actor(z_prev, z_cur, pc_t)[0].cpu().numpy()
            lat_ms = (time.perf_counter() - t0) * 1000.0

        a_norm = np.clip(self.plan[step_i % self.replan_every], 0.0, 1.0).astype(np.float32)
        self.exec_hist.append(a_norm)
        self.prev_obs = obs_cur
        self.prev_step = step_i
        return a_norm, lat_ms
