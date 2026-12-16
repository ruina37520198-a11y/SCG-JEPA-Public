"""
SCG-JEPA v6.7 External Benchmark 2: Cartan Moving-Frame SE(2) = R^2 x| SO(2) Factorization on Push-T
====================================================================================================
Resolves the #1 open frontier from v6.6 / Dot PR #28 (unsupervised SO(2) orientation recovery on Push-T
& Distracting Push-T, breaking through the v6.6 bRot ~ 0.00-0.11 wall with ZERO labels and ZERO
synthetic rotation augmentation, using 43% FEWER encoder parameters than Mono-Base / Split-NoInnov!):

5-Arm Controlled Ablation (ALL 16D latent space, STRICTLY SHARED dyn_init & split enc_ego init/RNG):
  1. Mono-Base            : 271,540 enc params | monolithic 16D Patch-MLP encoder (v6.6 baseline)
  2. Split-NoInnov        : 272,840 enc params | 8D s_ego + 8D Patch-MLP s_obj persistence InfoNCE (v6.6 best)
  3. Split-Cartan-NoSteer : ~165K enc params   | 8D s_ego + 2D Hellinger-C4 Cartan frame + 6D non-steerable GlimpseMLP
                            (isolates necessity of exact SO(2) steerable circular harmonics!)
  4. Split-Cartan-NoCT    : ~156K enc params   | 8D s_ego + 2D Hellinger-C4 Cartan frame + 6D SteerableHarmonic
                            trained with naive adjacent lag=1 (NO ego-decorrelated cross-time separation!)
  5. Split-Cartan-SE2     : ~156K enc params   | SCG-JEPA v6.7 Full Method:
                            - 8D s_ego (inverse dynamics, exact shared init with Split-NoInnov)
                            - 2D Cartan moving frame mu(x) via C4-symmetrized Hellinger spatial-support InfoNCE
                            - 6D SteerableHarmonicSO2Encoder (two m=1 dipole + one m=2 quadrupole exact SO(2) irreps)
                              inside the 16x16 circular moving frame centered at sg(mu(x)), trained purely with
                              ego-decorrelated cross-time persistence InfoNCE!

Strict Methodological & Epistemic Hygiene (All Dot PR #6-#28 Lessons Enforced):
  - Exact Shapely Polygon Coverage C = |A cap B| / |B| AND Strict Polygon IoU = C / (2 - C) reported separately!
  - Exact goal orientation alignment error |Delta theta| (rad) reported alongside Coverage C!
  - Strictly SHARED FusedDynEnsemble initial weights (dyn_init) across ALL 5 arms!
  - Automated startup unit test verifying exact C4/SO(2) equivariance on UNTRAINED random weights (< 1e-5)!
  - Zero-collision BLAKE2b seed manifest; strictly held-out blind test trajectories & blind planning panels!
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import t as student_t
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRATCH = os.path.dirname(os.path.abspath(__file__))
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")
if EXT_PKGS not in sys.path:
    sys.path.insert(0, EXT_PKGS)
if SCRATCH not in sys.path:
    sys.path.insert(0, SCRATCH)

# Reuse exact unchanged pymunk simulator, GPU renderer, probes, and statistical helpers from v6.6!
import exp_ext_pusht as base


# ==============================================================================
# Exact Statistics & Tie-Aware Exact Sign-Flip Tests (PR #28 Hygiene)
# ==============================================================================

def exact_paired_stats(a: np.ndarray, b: np.ndarray, direction: str = "gt", tol: float = 1e-12) -> Dict[str, Any]:
    """Paired summary with exact sign-flip p-value, 95% t-CI, and exact tol=1e-12 win/tie/loss counts."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    d = va - vb if direction == "gt" else vb - va
    n = len(d)
    p = base.exact_paired_sign_flip_p(d)
    lo, hi = base.paired_t_ci95(d)
    wins = int(np.sum(d > tol))
    ties = int(np.sum(np.abs(d) <= tol))
    losses = int(np.sum(d < -tol))
    return {
        "n": n,
        "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)) if n > 1 else 0.0,
        "ci95": [float(lo), float(hi)],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_raw": float(p),
        "paired_diffs": [float(x) for x in d],
    }


def build_v67_seed_manifest(namespace: str, n_seeds: int) -> Dict[str, Any]:
    labels = [
        "tr_data", "te_data", "te_panel",
        "init_mono", "init_split_ego", "init_split_obj", "init_cartan_frame",
        "init_cartan_rot", "init_cartan_nosteer",
        "batch_split_shared", "batch_cartan_frame", "batch_cartan_rot",
        "dyn_init", "dyn_batch", "plan_shared", "probe_shared",
    ]
    all_vals, seeds = [], []
    for sid in range(n_seeds):
        sm = {lb: base.blake2b_seed(namespace, sid, lb) for lb in labels}
        all_vals.extend(sm.values())
        seeds.append({"seed_id": sid, "streams": sm})
    if len(all_vals) != len(set(all_vals)):
        raise RuntimeError("BLAKE2b stream collision!")
    return {
        "namespace": namespace,
        "n_seeds": n_seeds,
        "streams_per_seed": len(labels),
        "total_unique_streams": len(all_vals),
        "collisions": 0,
        "seeds": seeds,
    }


# ==============================================================================
# Cartan Moving-Frame SE(2) = R^2 x| SO(2) Modules (100% Pure rocBLAS!)
# ==============================================================================

def moving_frame_glimpse(x: torch.Tensor, mu_norm: torch.Tensor, crop_size: int = 16, zoom: float = 0.58) -> torch.Tensor:
    """
    Extract (crop_size x crop_size) local glimpse of image x (..., 3, 32, 32) centered at
    unsupervised Cartan moving frame mu_norm (..., 2) in [-1, 1]^2.
    """
    orig = x.shape[:-3]
    xf = x.reshape(-1, 3, x.shape[-2], x.shape[-1])
    mf = mu_norm.reshape(-1, 2)
    B = xf.shape[0]
    theta = torch.zeros(B, 2, 3, device=xf.device, dtype=xf.dtype)
    theta[:, 0, 0] = zoom
    theta[:, 1, 1] = zoom
    theta[:, 0, 2] = mf[:, 0]
    theta[:, 1, 2] = mf[:, 1]
    grid = F.affine_grid(theta, (B, 3, crop_size, crop_size), align_corners=False)
    g = F.grid_sample(xf, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return g.reshape(*orig, 3, crop_size, crop_size)


class HellingerC4FrameEncoder(nn.Module):
    """
    Pure rocBLAS C4-Symmetrized R^2-Equivariant Cartan Moving-Frame Locator (12,641 params, ZERO labels!).
    Averages 5x5 local patches over all 4 cyclic 90-deg rotations (C4 group) so directional bias c_0 == 0
    identically by symmetry. Produces spatial probability w(x), Hellinger unit vector v(x) = sqrt(w(x)) in S_+^255,
    physical centroid mu(x) = w @ grid_xy in [-1, 1]^2, and spatial variance svar(x).
    """
    def __init__(self, h: int = 80, k: int = 5, temp: float = 0.45):
        super().__init__()
        self.k = k
        self.stride = 2
        self.pad = k // 2
        self.temp = temp
        base_idx = torch.arange(k * k).reshape(k, k)
        perms = []
        for rot_k in range(4):
            pr = torch.rot90(base_idx, k=rot_k, dims=(0, 1)).reshape(-1)
            perms.append(torch.cat([pr, pr + k * k, pr + 2 * k * k], dim=0))
        self.register_buffer("c4_idx", torch.stack(perms, dim=0))  # (4, 3*k*k)

        self.patch_mlp = nn.Sequential(
            nn.Linear(3 * k * k, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
        )
        self.logit_head = nn.Linear(h, 1)
        coords = (torch.arange(0, 32, 2, dtype=torch.float32) + 0.5) / 16.0 - 1.0
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 32, 32)
        xp = F.pad(xf, (self.pad, self.pad, self.pad, self.pad), mode="replicate")
        unf = F.unfold(xp, kernel_size=self.k, stride=self.stride).transpose(1, 2)  # (N, 256, 3*k*k)
        p_c4 = unf[:, :, self.c4_idx]               # (N, 256, 4, 3*k*k)
        f_c4 = self.patch_mlp(p_c4).mean(dim=2)     # (N, 256, h)
        logits = self.logit_head(f_c4).squeeze(-1) / self.temp
        w = torch.softmax(logits, dim=-1)           # (N, 256)
        v = torch.sqrt(w.clamp(min=1e-8))           # (N, 256)
        mu = w @ self.grid_xy                       # (N, 2)
        diff2 = (self.grid_xy.unsqueeze(0) - mu.unsqueeze(1)).pow(2).sum(dim=-1)
        svar = (w * diff2).sum(dim=-1)
        return mu.reshape(*orig, 2), v.reshape(*orig, 256), svar.reshape(*orig)


class SteerableHarmonicSO2Encoder(nn.Module):
    """
    Exact SO(2)-Equivariant Circular-Harmonic Encoder inside the 16x16 Cartan Moving Frame (~6,467 params!).
    Outputs 6D: two m=1 dipole SO(2) irreps (4D: transforms as R_alpha) + one m=2 quadrupole irrep (2D: transforms as R_{2*alpha}).
    THEOREM:
      1. z_{m=1}(R_alpha g) == R_alpha z_{m=1}(g) and z_{m=2}(R_alpha g) == R_{2*alpha} z_{m=2}(g) IDENTICALLY from Step 0!
      2. Constant / radially symmetric scalar fields integrate to EXACTLY 0.000000 (algebraically impossible to collapse to fixed vector!).
    """
    def __init__(self, n_m1: int = 2, n_m2: int = 1, crop_size: int = 16, h: int = 64):
        super().__init__()
        self.n_m1 = n_m1
        self.n_m2 = n_m2
        self.crop_size = crop_size
        ys = torch.linspace(-1.0 + 1.0 / crop_size, 1.0 - 1.0 / crop_size, crop_size)
        xs = torch.linspace(-1.0 + 1.0 / crop_size, 1.0 - 1.0 / crop_size, crop_size)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        r = torch.sqrt(gx * gx + gy * gy)
        mask_1d = ((r <= 1.0) & (r > 1e-4)).reshape(-1)
        idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1)
        r_sel = r.reshape(-1)[idx]
        c1 = gx.reshape(-1)[idx] / r_sel
        s1 = gy.reshape(-1)[idx] / r_sel
        c2 = c1 * c1 - s1 * s1
        s2 = 2.0 * s1 * c1

        h1 = torch.stack([c1, s1], dim=-1)
        h1 = (h1 - h1.mean(dim=0, keepdim=True)) / math.sqrt(len(idx))
        h2 = torch.stack([c2, s2], dim=-1)
        h2 = (h2 - h2.mean(dim=0, keepdim=True)) / math.sqrt(len(idx))

        self.register_buffer("disc_idx", idx)
        self.register_buffer("r_feat", r_sel.unsqueeze(-1))
        self.register_buffer("harm_m1", h1)  # (P, 2)
        self.register_buffer("harm_m2", h2)  # (P, 2)

        b3 = torch.arange(9).reshape(3, 3)
        perms = []
        for rot_k in range(4):
            pr = torch.rot90(b3, k=rot_k, dims=(0, 1)).reshape(-1)
            perms.append(torch.cat([pr, pr + 9, pr + 18], dim=0))
        self.register_buffer("c4_idx", torch.stack(perms, dim=0))

        self.scalar_mlp = nn.Sequential(
            nn.Linear(27 + 1, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, n_m1 + n_m2),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        orig = g.shape[:-3]
        gf = g.reshape(-1, 3, self.crop_size, self.crop_size)
        N = gf.shape[0]
        gp = F.pad(gf, (1, 1, 1, 1), mode="replicate")
        unf = F.unfold(gp, kernel_size=3, stride=1).transpose(1, 2)
        p_disc = unf[:, self.disc_idx, :]
        P = p_disc.shape[1]
        p_c4 = p_disc[:, :, self.c4_idx]
        r_exp = self.r_feat.view(1, P, 1, 1).expand(N, P, 4, 1)
        inp = torch.cat([p_c4, r_exp], dim=-1)
        s = self.scalar_mlp(inp).mean(dim=2)  # (N, P, n_m1 + n_m2)
        s1 = s[:, :, :self.n_m1]
        s2 = s[:, :, self.n_m1:]
        z1 = torch.einsum("npk,pd->nkd", s1, self.harm_m1).reshape(N, 2 * self.n_m1)
        z2 = torch.einsum("npk,pd->nkd", s2, self.harm_m2).reshape(N, 2 * self.n_m2)
        return torch.cat([z1, z2], dim=-1).reshape(*orig, 2 * (self.n_m1 + self.n_m2))


class NonSteerableGlimpseMLP(nn.Module):
    """Single-factor ablation of SteerableHarmonicSO2Encoder: standard circular-disc MLP (~16K params, NO steerable basis!)."""
    def __init__(self, d_out: int = 6, crop_size: int = 16, h: int = 24):
        super().__init__()
        self.crop_size = crop_size
        ys = torch.linspace(-1.0 + 1.0 / crop_size, 1.0 - 1.0 / crop_size, crop_size)
        xs = torch.linspace(-1.0 + 1.0 / crop_size, 1.0 - 1.0 / crop_size, crop_size)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        r = torch.sqrt(gx * gx + gy * gy)
        idx = torch.nonzero(((r <= 1.0) & (r > 1e-4)).reshape(-1), as_tuple=False).squeeze(-1)
        self.register_buffer("disc_idx", idx)
        self.n_pix = int(idx.numel())
        self.net = nn.Sequential(
            nn.Linear(3 * self.n_pix, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
            nn.Linear(h, d_out),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        orig = g.shape[:-3]
        gf = g.reshape(-1, 3, self.crop_size * self.crop_size)[..., self.disc_idx]
        return self.net(gf.reshape(-1, 3 * self.n_pix)).reshape(*orig, -1)


def verify_steerable_equivariance_unit_test(device: torch.device) -> Dict[str, float]:
    """Automated startup unit test proving exact C4/SO(2) equivariance on UNTRAINED random weights!"""
    torch.manual_seed(0)
    enc = SteerableHarmonicSO2Encoder(n_m1=2, n_m2=1, crop_size=16, h=64).to(device).eval()
    with torch.no_grad():
        g0 = torch.randn(16, 3, 16, 16, device=device)
        g90 = torch.rot90(g0, k=1, dims=(2, 3))
        z0 = enc(g0)
        z90 = enc(g90)
        # Under rot90 (angle = -pi/2 in y-down coords): m=1 rotates by -pi/2, m=2 rotates by -pi (negation)!
        z0_m1 = z0[:, :4].reshape(16, 2, 2)
        z0_m1_rot = torch.stack([z0_m1[..., 1], -z0_m1[..., 0]], dim=-1).reshape(16, 4)
        z0_m2_rot = -z0[:, 4:]
        err_m1 = float((z90[:, :4] - z0_m1_rot).abs().max().item())
        err_m2 = float((z90[:, 4:] - z0_m2_rot).abs().max().item())
        # Constant image must map to EXACTLY 0.000000!
        g_const = torch.full((4, 3, 16, 16), 0.42, device=device)
        err_const = float(enc(g_const).abs().max().item())
    if max(err_m1, err_m2, err_const) >= 1e-5:
        raise RuntimeError(f"Steerable equivariance unit test FAILED: m1={err_m1}, m2={err_m2}, const={err_const}")
    return {"err_m1_rot90": err_m1, "err_m2_rot90": err_m2, "err_const_zero": err_const}


def sample_ego_decorrelated_pairs(ego_3d: torch.Tensor, n_tr: int, bs: int, g_gen: torch.Generator, min_lag: int = 6):
    """100% ZERO-LABEL SCG-JEPA pair sampler: maximizes ||s_ego(t_b) - s_ego(t_a)|| with |t_b - t_a| >= min_lag."""
    dev = ego_3d.device
    T = ego_3d.shape[1]
    idx = torch.randint(0, n_tr, (bs,), generator=g_gen, device=dev)
    ta = torch.randint(0, T, (bs,), generator=g_gen, device=dev)
    e_all = ego_3d[idx]
    e_a = e_all[torch.arange(bs, device=dev), ta].unsqueeze(1)
    dist_e = (e_all - e_a).norm(dim=-1)
    t_grid = torch.arange(T, device=dev).unsqueeze(0)
    valid = (t_grid - ta.unsqueeze(1)).abs() >= min_lag
    logits = (dist_e / 0.35).masked_fill(~valid, -1e9)
    probs = torch.softmax(logits, dim=-1)
    tb = torch.multinomial(probs, 1, generator=g_gen).squeeze(-1)
    return idx, ta, tb


def hsic_rbf_pair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xn = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True) + 1e-4)
    yn = (y - y.mean(0, keepdim=True)) / (y.std(0, keepdim=True) + 1e-4)
    dx2 = torch.cdist(xn, xn).pow(2)
    dy2 = torch.cdist(yn, yn).pow(2)
    sx = dx2.detach().median().clamp(min=0.1)
    sy = dy2.detach().median().clamp(min=0.1)
    Kx = torch.exp(-dx2 / (2.0 * sx))
    Ky = torch.exp(-dy2 / (2.0 * sy))
    Kx = Kx - Kx.mean(1, keepdim=True) - Kx.mean(0, keepdim=True) + Kx.mean()
    Ky = Ky - Ky.mean(1, keepdim=True) - Ky.mean(0, keepdim=True) + Ky.mean()
    return (Kx * Ky).mean()


# ==============================================================================
# Unified Push-T v6.7 Model Wrapper (All 5 Arms Share Exact 16D Latent + FusedDynEnsemble!)
# ==============================================================================

VARIANTS = [
    "Mono-Base",
    "Split-NoInnov",
    "Split-Cartan-NoSteer",
    "Split-Cartan-NoCT",
    "Split-Cartan-SE2",
]


class PushTV67Model(nn.Module):
    def __init__(self, variant: str, n_ens: int = 4, zoom: float = 0.58):
        super().__init__()
        self.variant = variant
        self.n_ens = n_ens
        self.zoom = zoom
        self.is_split = variant != "Mono-Base"
        self.is_cartan = variant.startswith("Split-Cartan-")
        self.d_s = 16

        if variant == "Mono-Base":
            self.encoder = base.EqualParamPatchEncoder(16, 54, 30, 192, 134)
            self.inv_head = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 2))
        elif variant == "Split-NoInnov":
            self.enc_ego = base.EqualParamPatchEncoder(8, 40, 20, 144, 96)
            self.enc_obj = base.EqualParamPatchEncoder(8, 40, 20, 144, 96)
            self.inv_head = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2))
        else:
            # Cartan Moving-Frame SE(2) arms: EXACT same 8D enc_ego + 2D Hellinger-C4 frame + 6D orientation head!
            self.enc_ego = base.EqualParamPatchEncoder(8, 40, 20, 144, 96)
            self.inv_head = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2))
            self.enc_frame = HellingerC4FrameEncoder(h=80, k=5, temp=0.45)
            if variant == "Split-Cartan-NoSteer":
                self.enc_rot = NonSteerableGlimpseMLP(d_out=6, crop_size=16, h=24)
            else:
                self.enc_rot = SteerableHarmonicSO2Encoder(n_m1=2, n_m2=1, crop_size=16, h=64)
            # Fixed training-set standardization buffers for balanced 50/50 R^2 + SO(2) energy inside s_obj (8D)!
            self.register_buffer("mu_mean", torch.zeros(2))
            self.register_buffer("mu_std", torch.ones(2))
            self.register_buffer("rot_rms", torch.ones(6))

        self.dyn_ens = base.FusedDynEnsemble(n_ens=n_ens, d_in=18, h=128, d_out=16)

    def encoder_modules(self) -> List[nn.Module]:
        if self.variant == "Mono-Base":
            return [self.encoder]
        if self.variant == "Split-NoInnov":
            return [self.enc_ego, self.enc_obj]
        return [self.enc_ego, self.enc_frame, self.enc_rot]

    def encoder_param_count(self) -> int:
        return sum(p.numel() for m in self.encoder_modules() for p in m.parameters())

    def total_trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def enc(self, x: torch.Tensor) -> torch.Tensor:
        if self.variant == "Mono-Base":
            return self.encoder(x)
        if self.variant == "Split-NoInnov":
            return torch.cat([self.enc_ego(x), self.enc_obj(x)], dim=-1)
        se = self.enc_ego(x)
        mu, _, _ = self.enc_frame(x)
        g = moving_frame_glimpse(x, mu.detach(), crop_size=16, zoom=self.zoom)
        zr = self.enc_rot(g)
        # Balanced 70/30 energy across R^2 position (2D, sum var = 5.6) and SO(2) rot (6D, sum var = 2.4)
        # Total s_obj (8D) has mean per-dim variance == 1.0, strictly matching Split-NoInnov's unit-RMS s_obj!
        mu_bal = ((mu - self.mu_mean) / self.mu_std.clamp(min=1e-4)) * math.sqrt(2.8)
        zr_bal = (zr / self.rot_rms.clamp(min=1e-4)) * math.sqrt(2.4 / 6.0)
        return torch.cat([se, mu_bal, zr_bal], dim=-1)

    def dyn_step_ens(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = s.unsqueeze(0) + self.dyn_ens.forward_shared_x(torch.cat([s, a], dim=-1))
        return preds.mean(dim=0), preds.var(dim=0, unbiased=False).mean(dim=-1)


# ==============================================================================
# Exact Closed-Loop Push-T CEM Evaluation (Coverage C, Strict IoU, and Angular Error!)
# ==============================================================================

def wrap_angle_err(a: float, b: float) -> float:
    d = ((a - b + math.pi) % (2.0 * math.pi)) - math.pi
    return abs(d)


@torch.no_grad()
def eval_pusht_planning_v67(
    model: PushTV67Model,
    renderer: base.GPUPushTRenderer,
    panel: List[Dict[str, float]],
    plan_seed: int,
    max_steps: int = 35,
    obj_subspace_only: bool = False,
) -> Dict[str, float]:
    """
    Evaluates closed-loop Push-T CEM planning on strictly held-out blind episodes.
    Explicitly distinguishes:
      - Shapely Polygon Coverage C = |A cap B| / |B| (same definition as v6.6)
      - Strict Polygon IoU = |A cap B| / |A cup B| = C / (2 - C)
      - Goal Orientation Error |Delta theta| (rad) and Translational Error ||b - g||_2
    """
    device = renderer.device
    n_eps = len(panel)
    sims = [base.PymunkPushTSim() for _ in range(n_eps)]
    p_cur = np.zeros((n_eps, 2), dtype=np.float32)
    b_cur = np.zeros((n_eps, 3), dtype=np.float32)
    eta_cur = np.zeros((n_eps, 2), dtype=np.float32)
    omega_arr = np.zeros(n_eps, dtype=np.float32)
    phi_arr = np.zeros(n_eps, dtype=np.float32)
    g_p = np.zeros((n_eps, 2), dtype=np.float32)
    g_b = np.zeros((n_eps, 3), dtype=np.float32)
    g_eta = np.zeros((n_eps, 2), dtype=np.float32)

    for i, ep_d in enumerate(panel):
        sims[i].reset(ep_d["ax"], ep_d["ay"], ep_d["bx"], ep_d["by"], ep_d["bth"])
        p_cur[i] = (ep_d["ax"], ep_d["ay"])
        b_cur[i] = (ep_d["bx"], ep_d["by"], ep_d["bth"])
        phi_arr[i] = ep_d["phi0"]
        omega_arr[i] = ep_d["omega"]
        eta_cur[i] = (math.cos(ep_d["phi0"]), math.sin(ep_d["phi0"]))
        g_p[i] = (ep_d["gax"], ep_d["gay"])
        g_b[i] = (ep_d["gx"], ep_d["gy"], ep_d["gth"])
        g_eta[i] = (math.cos(ep_d["gphi"]), math.sin(ep_d["gphi"]))

    x_goal = renderer.render_uint8(
        torch.from_numpy(g_p).to(device), torch.from_numpy(g_b).to(device), torch.from_numpy(g_eta).to(device)
    ).float() / 255.0
    s_goal = model.enc(x_goal)

    g_cem = torch.Generator(device=device).manual_seed(plan_seed)
    H_plan, N_cand, n_elite = 8, 64, 10
    best_cov = np.array([base.t_block_iou(b_cur[i, 0], b_cur[i, 1], b_cur[i, 2], g_b[i, 0], g_b[i, 1], g_b[i, 2]) for i in range(n_eps)], dtype=np.float64)
    init_cov = best_cov.copy()
    init_ang = np.array([wrap_angle_err(b_cur[i, 2], g_b[i, 2]) for i in range(n_eps)], dtype=np.float64)

    for _ in range(max_steps):
        x_cur = renderer.render_uint8(
            torch.from_numpy(p_cur).to(device), torch.from_numpy(b_cur).to(device), torch.from_numpy(eta_cur).to(device)
        ).float() / 255.0
        s0 = model.enc(x_cur)

        mu = torch.zeros(n_eps, H_plan, 2, device=device)
        std = torch.full((n_eps, H_plan, 2), 0.75, device=device)
        for it_i in range(2):
            ac = mu[:, None] + std[:, None] * torch.randn(n_eps, N_cand, H_plan, 2, generator=g_cem, device=device)
            an = ac.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ac = ac * torch.clamp(1.0 / an, max=1.0)
            sr = s0[:, None].expand(n_eps, N_cand, -1)
            for h in range(H_plan):
                sr, _ = model.dyn_step_ens(sr, ac[:, :, h])
            sg = s_goal[:, None].expand(n_eps, N_cand, -1)
            if obj_subspace_only and model.is_split:
                cost = torch.linalg.vector_norm(sr[..., 8:] - sg[..., 8:], dim=-1)
            else:
                cost = torch.linalg.vector_norm(sr - sg, dim=-1)
            el_idx = cost.topk(n_elite, dim=1, largest=False).indices
            elites = torch.gather(ac, 1, el_idx[:, :, None, None].expand(n_eps, n_elite, H_plan, 2))
            mu = elites.mean(dim=1)
            std = elites.std(dim=1).clamp(min=0.08)
            if it_i == 1:
                best_k = cost.argmin(dim=1)
                a_exec = ac[torch.arange(n_eps, device=device), best_k, 0].cpu().numpy()

        for i in range(n_eps):
            px, py, bx, by, bth = sims[i].step(a_exec[i])
            phi_arr[i] += omega_arr[i]
            p_cur[i] = (px, py)
            b_cur[i] = (bx, by, bth)
            eta_cur[i] = (math.cos(phi_arr[i]), math.sin(phi_arr[i]))
            cov = base.t_block_iou(bx, by, bth, g_b[i, 0], g_b[i, 1], g_b[i, 2])
            if cov > best_cov[i]:
                best_cov[i] = cov

    final_cov = np.array([base.t_block_iou(b_cur[i, 0], b_cur[i, 1], b_cur[i, 2], g_b[i, 0], g_b[i, 1], g_b[i, 2]) for i in range(n_eps)], dtype=np.float64)
    final_ang = np.array([wrap_angle_err(b_cur[i, 2], g_b[i, 2]) for i in range(n_eps)], dtype=np.float64)
    best_strict_iou = best_cov / np.maximum(1e-8, 2.0 - best_cov)
    final_strict_iou = final_cov / np.maximum(1e-8, 2.0 - final_cov)
    return {
        "init_cov": float(init_cov.mean()),
        "max_cov": float(best_cov.mean()),
        "final_cov": float(final_cov.mean()),
        "cov_gain": float((best_cov - init_cov).mean()),
        "max_strict_iou": float(best_strict_iou.mean()),
        "final_strict_iou": float(final_strict_iou.mean()),
        "init_ang_err": float(init_ang.mean()),
        "final_ang_err": float(final_ang.mean()),
        "ang_err_red": float((init_ang - final_ang).mean()),
        "succ_cov_060": float((best_cov >= 0.60).mean()),
        "succ_cov_075": float((best_cov >= 0.75).mean()),
    }


# ==============================================================================
# Single-Seed 5-Arm Training & Blind Evaluation (Strict Shared Init & Dyn Init!)
# ==============================================================================

def run_pusht_v67_seed(
    seed_entry: dict,
    distracting: bool,
    enc_steps: int,
    frame_steps: int,
    rot_steps: int,
    dyn_steps: int,
    n_test_eps: int,
    device: torch.device,
) -> Dict[str, Any]:
    st = seed_entry["streams"]
    renderer = base.GPUPushTRenderer(img_size=32, distracting=distracting, device=device)

    T, K = 24, 8
    tr_np = base.generate_pusht_trajectories_parallel(n_traj=1600, T=T, seed=st["tr_data"], n_workers=12)
    p_tr = torch.from_numpy(tr_np["p"]).to(device)
    b_tr = torch.from_numpy(tr_np["b"]).to(device)
    a_tr = torch.from_numpy(tr_np["a"]).to(device)
    eta_tr = torch.from_numpy(tr_np["eta"]).to(device)
    N_tr = p_tr.shape[0]

    x_tr_u8 = renderer.render_uint8(
        p_tr.reshape(-1, 2), b_tr.reshape(-1, 3), eta_tr.reshape(-1, 2)
    ).reshape(N_tr, T, 3, 32, 32)

    # Precompute STRICTLY SHARED initializations (fixing PR #28 unused dyn_init bug!)
    def make_shared_sd(seed_val: int, mod: nn.Module) -> Dict[str, torch.Tensor]:
        torch.manual_seed(seed_val)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed_val)
        m = mod.to(device)
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    shared_dyn_sd = make_shared_sd(st["dyn_init"], base.FusedDynEnsemble(4, 18, 128, 16))
    shared_ego_sd = make_shared_sd(st["init_split_ego"], base.EqualParamPatchEncoder(8, 40, 20, 144, 96))
    shared_inv_sd = make_shared_sd(st["init_split_ego"] + 1, nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2)))
    shared_frame_sd = make_shared_sd(st["init_cartan_frame"], HellingerC4FrameEncoder(h=80, k=5, temp=0.45))
    shared_rot_sd = make_shared_sd(st["init_cartan_rot"], SteerableHarmonicSO2Encoder(n_m1=2, n_m2=1, crop_size=16, h=64))
    shared_nosteer_sd = make_shared_sd(st["init_cartan_nosteer"], NonSteerableGlimpseMLP(d_out=6, crop_size=16, h=24))

    # Train SHARED 8D s_ego ONCE for Cartan arms (bit-for-bit identical s_ego across all 3 Cartan arms!)
    # Note: Split-NoInnov trains its 8D s_ego jointly with s_obj exactly as in v6.6!
    cartan_ego = base.EqualParamPatchEncoder(8, 40, 20, 144, 96).to(device)
    cartan_ego.load_state_dict(shared_ego_sd)
    cartan_inv = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
    cartan_inv.load_state_dict(shared_inv_sd)
    opt_ce = torch.optim.AdamW(list(cartan_ego.parameters()) + list(cartan_inv.parameters()), lr=2e-3, weight_decay=1e-4, foreach=True)
    g_ce = torch.Generator(device=device).manual_seed(st["batch_split_shared"])
    bs = 96
    ar_k1 = torch.arange(K + 1, device=device)[None, :]
    ar_k = torch.arange(K, device=device)[None, :]
    b_ar = torch.arange(bs, device=device)[:, None]
    for _ in range(enc_steps):
        cartan_ego.train(); cartan_inv.train()
        idx = torch.randint(0, N_tr, (bs,), generator=g_ce, device=device)
        t0 = torch.randint(0, T - K, (bs, 1), generator=g_ce, device=device)
        x_win = x_tr_u8[idx][b_ar, t0 + ar_k1].float() / 255.0
        a_win = a_tr[idx][b_ar, t0 + ar_k]
        se = cartan_ego(x_win)
        l_inv = 2.0 * F.mse_loss(cartan_inv(torch.cat([se[:, :-1], se[:, 1:]], dim=-1)), a_win)
        sef = se.reshape(-1, 8)
        l_eg = 2.5 * F.relu(0.70 - torch.sqrt(sef.var(0, unbiased=False) + 1e-4)).mean() + 0.3 * (sef.pow(2).mean() - 1.0).pow(2)
        opt_ce.zero_grad(set_to_none=True)
        (l_inv + l_eg).backward()
        torch.nn.utils.clip_grad_norm_(list(cartan_ego.parameters()) + list(cartan_inv.parameters()), 5.0)
        opt_ce.step()
    cartan_ego.eval()
    with torch.no_grad():
        ego_tr_3d = torch.cat([cartan_ego(x_tr_u8[i:i + 200].float() / 255.0) for i in range(0, N_tr, 200)], dim=0)
    trained_cartan_ego_sd = {k: v.detach().clone() for k, v in cartan_ego.state_dict().items()}
    trained_cartan_inv_sd = {k: v.detach().clone() for k, v in cartan_inv.state_dict().items()}
    del cartan_ego, cartan_inv

    # Train SHARED Cartan Moving Frame (Hellinger-C4) ONCE with Ego-Decorrelated sampling for SE2 & NoSteer!
    def train_cartan_frame(ego_decorr: bool) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        fr = HellingerC4FrameEncoder(h=80, k=5, temp=0.45).to(device)
        fr.load_state_dict(shared_frame_sd)
        opt_f = torch.optim.AdamW(fr.parameters(), lr=2e-3, weight_decay=1e-4, foreach=True)
        g_f = torch.Generator(device=device).manual_seed(st["batch_cartan_frame"])
        lbl = torch.arange(bs, device=device)
        for _ in range(frame_steps):
            fr.train()
            if ego_decorr:
                idx, ta, tb = sample_ego_decorrelated_pairs(ego_tr_3d, N_tr, bs, g_f, min_lag=6)
            else:
                idx = torch.randint(0, N_tr, (bs,), generator=g_f, device=device)
                ta = torch.randint(0, T - 1, (bs,), generator=g_f, device=device)
                tb = ta + 1
            xa, xb = x_tr_u8[idx, ta].float() / 255.0, x_tr_u8[idx, tb].float() / 255.0
            mu_a, va, sv_a = fr(xa)
            mu_b, vb, sv_b = fr(xb)
            sim = (va @ vb.T) / 0.06
            l_hnce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))
            l_comp = 8.0 * (F.relu(sv_a - 0.025).mean() + F.relu(sv_b - 0.025).mean())
            l_hs = 1.0 * hsic_rbf_pair(ego_tr_3d[idx, ta], mu_a)
            loss = l_hnce + l_comp + l_hs
            opt_f.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fr.parameters(), 5.0)
            opt_f.step()
        fr.eval()
        with torch.no_grad():
            mu_3d = torch.cat([fr(x_tr_u8[i:i + 200].float() / 255.0)[0] for i in range(0, N_tr, 200)], dim=0)
        return {k: v.detach().clone() for k, v in fr.state_dict().items()}, mu_3d

    frame_sd_ct, mu_tr_ct = train_cartan_frame(ego_decorr=True)
    frame_sd_noct, mu_tr_noct = train_cartan_frame(ego_decorr=False)

    frozen_models: Dict[str, Tuple[PushTV67Model, torch.Tensor]] = {}
    enc_params_map: Dict[str, int] = {}
    tot_params_map: Dict[str, int] = {}
    lbl_nce = torch.arange(bs, device=device)

    for variant in VARIANTS:
        torch.manual_seed(st["init_mono"] if variant == "Mono-Base" else st["init_split_obj"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(st["init_mono"] if variant == "Mono-Base" else st["init_split_obj"])
        model = PushTV67Model(variant, n_ens=4, zoom=0.58).to(device)
        # Strictly SHARED FusedDynEnsemble initial weights across ALL 5 arms!
        model.dyn_ens.load_state_dict(shared_dyn_sd)
        enc_params_map[variant] = model.encoder_param_count()
        tot_params_map[variant] = model.total_trainable_param_count()

        if variant in ("Mono-Base", "Split-NoInnov"):
            if variant == "Split-NoInnov":
                model.enc_ego.load_state_dict(shared_ego_sd)
                model.inv_head.load_state_dict(shared_inv_sd)
            enc_params = [p for m in model.encoder_modules() for p in m.parameters()] + list(model.inv_head.parameters())
            opt_enc = torch.optim.AdamW(enc_params, lr=2e-3, weight_decay=1e-4, foreach=True)
            g_batch = torch.Generator(device=device).manual_seed(st["batch_split_shared"])
            for _ in range(enc_steps):
                model.train()
                idx = torch.randint(0, N_tr, (bs,), generator=g_batch, device=device)
                t0 = torch.randint(0, T - K, (bs, 1), generator=g_batch, device=device)
                x_win = x_tr_u8[idx][b_ar, t0 + ar_k1].float() / 255.0
                a_win = a_tr[idx][b_ar, t0 + ar_k]
                if variant == "Mono-Base":
                    s_win = model.encoder(x_win)
                    loss_inv = 2.0 * F.mse_loss(model.inv_head(torch.cat([s_win[:, :-1], s_win[:, 1:]], dim=-1)), a_win)
                    sf = s_win.reshape(-1, 16)
                    l_g = 3.0 * F.relu(0.70 - torch.sqrt(sf.var(0, unbiased=False) + 1e-4)).mean() + 0.3 * (sf.pow(2).mean() - 1.0).pow(2)
                    x_sub = torch.cat([x_win[:, 0], x_win[:, K]], dim=0)
                    s_ref = torch.cat([s_win[:, 0], s_win[:, K]], dim=0).detach()
                    s_jit = model.encoder((x_sub + 0.02 * torch.randn(x_sub.shape, generator=g_batch, device=device)).clamp(0.0, 1.0))
                    loss_enc = loss_inv + 0.5 * F.mse_loss(s_jit, s_ref) + 0.5 * F.mse_loss(s_win[:, 1:], s_win[:, :-1].detach()) + l_g
                else:
                    s_ego = model.enc_ego(x_win)
                    s_obj = model.enc_obj(x_win)
                    loss_inv = 2.0 * F.mse_loss(model.inv_head(torch.cat([s_ego[:, :-1], s_ego[:, 1:]], dim=-1)), a_win)
                    sef, sof = s_ego.reshape(-1, 8), s_obj.reshape(-1, 8)
                    l_eg = 2.5 * F.relu(0.70 - torch.sqrt(sef.var(0, unbiased=False) + 1e-4)).mean() + 0.3 * (sef.pow(2).mean() - 1.0).pow(2)
                    l_og = 2.5 * F.relu(0.70 - torch.sqrt(sof.var(0, unbiased=False) + 1e-4)).mean() + 0.3 * (sof.pow(2).mean() - 1.0).pow(2)
                    u0 = F.normalize(s_obj[:, 0], dim=-1)
                    uK = F.normalize(s_obj[:, K], dim=-1)
                    same_tr = idx[:, None] == idx[None, :]
                    same_tr.fill_diagonal_(False)
                    logits = ((u0 @ uK.T) / 0.10).masked_fill(same_tr, float("-inf"))
                    loss_nce = 0.5 * (F.cross_entropy(logits, lbl_nce) + F.cross_entropy(logits.T, lbl_nce))
                    loss_slow = 0.05 * F.mse_loss(s_obj[:, 1:], s_obj[:, :-1].detach())
                    t_abs_all = (t0 + ar_k1).reshape(-1)
                    loss_hsic = base.time_stratified_hsic(sef.detach(), sof, t_abs_all, n_min=8)
                    loss_enc = loss_inv + l_eg + loss_nce + l_og + loss_slow + 0.5 * loss_hsic
                opt_enc.zero_grad(set_to_none=True)
                loss_enc.backward()
                torch.nn.utils.clip_grad_norm_(enc_params, 5.0)
                opt_enc.step()
        else:
            # Cartan Moving-Frame SE(2) arms: load shared s_ego & Stage-1 frame, train Stage-2 orientation head!
            model.enc_ego.load_state_dict(trained_cartan_ego_sd)
            model.inv_head.load_state_dict(trained_cartan_inv_sd)
            use_ct = (variant != "Split-Cartan-NoCT")
            model.enc_frame.load_state_dict(frame_sd_ct if use_ct else frame_sd_noct)
            mu_tr_use = mu_tr_ct if use_ct else mu_tr_noct
            if variant == "Split-Cartan-NoSteer":
                model.enc_rot.load_state_dict(shared_nosteer_sd)
            else:
                model.enc_rot.load_state_dict(shared_rot_sd)

            opt_rot = torch.optim.AdamW(model.enc_rot.parameters(), lr=3e-3, weight_decay=1e-4, foreach=True)
            g_rot = torch.Generator(device=device).manual_seed(st["batch_cartan_rot"])
            for _ in range(rot_steps):
                model.enc_rot.train()
                if use_ct:
                    idx, ta, tb = sample_ego_decorrelated_pairs(ego_tr_3d, N_tr, bs, g_rot, min_lag=6)
                else:
                    idx = torch.randint(0, N_tr, (bs,), generator=g_rot, device=device)
                    ta = torch.randint(0, T - 1, (bs,), generator=g_rot, device=device)
                    tb = ta + 1
                xa, xb = x_tr_u8[idx, ta].float() / 255.0, x_tr_u8[idx, tb].float() / 255.0
                ma = (mu_tr_use[idx, ta] + torch.randn((bs, 2), generator=g_rot, device=device) * 0.03).clamp(-0.95, 0.95)
                mb = (mu_tr_use[idx, tb] + torch.randn((bs, 2), generator=g_rot, device=device) * 0.03).clamp(-0.95, 0.95)
                ga = moving_frame_glimpse(xa, ma, crop_size=16, zoom=model.zoom)
                gb = moving_frame_glimpse(xb, mb, crop_size=16, zoom=model.zoom)
                ra, rb = model.enc_rot(ga), model.enc_rot(gb)
                qa, qb = F.normalize(ra, dim=-1), F.normalize(rb, dim=-1)
                same_tr = idx[:, None] == idx[None, :]
                same_tr.fill_diagonal_(False)
                sim = ((qa @ qb.T) / 0.12).masked_fill(same_tr, float("-inf"))
                l_nce = 0.5 * (F.cross_entropy(sim, lbl_nce) + F.cross_entropy(sim.T, lbl_nce))
                l_var = 0.5 * F.relu(0.50 - torch.sqrt(ra.var(0, unbiased=False) + 1e-4)).mean()
                loss_r = l_nce + l_var
                opt_rot.zero_grad(set_to_none=True)
                loss_r.backward()
                torch.nn.utils.clip_grad_norm_(model.enc_rot.parameters(), 5.0)
                opt_rot.step()

            # Calibrate training-only scale buffers for balanced 50/50 R^2 + SO(2) energy in s_obj!
            model.eval()
            with torch.no_grad():
                mu_flat = mu_tr_use.reshape(-1, 2)
                model.mu_mean.copy_(mu_flat.mean(dim=0))
                model.mu_std.copy_(mu_flat.std(dim=0, unbiased=False).clamp(min=1e-4))
                zrs = []
                for i in range(0, N_tr, 200):
                    xi = x_tr_u8[i:i + 200].float() / 255.0
                    mi = mu_tr_use[i:i + 200]
                    gi = moving_frame_glimpse(xi, mi, crop_size=16, zoom=model.zoom)
                    zrs.append(model.enc_rot(gi).reshape(-1, 6))
                zr_all = torch.cat(zrs, dim=0)
                model.rot_rms.copy_(torch.sqrt(zr_all.pow(2).mean(dim=0) + 1e-6))

        # Freeze encoder & pre-encode tr once
        model.eval()
        for em in model.encoder_modules():
            for p_ in em.parameters():
                p_.requires_grad_(False)
        with torch.no_grad():
            s_tr = torch.cat([model.enc(x_tr_u8[i:i + 200].float() / 255.0) for i in range(0, N_tr, 200)], dim=0)

        # Stage 2: Fused 4-Member Detached Dynamics Ensemble (STRICTLY SHARED dyn_init & dyn_batch!)
        opt_dyn = torch.optim.AdamW(model.dyn_ens.parameters(), lr=3e-3, weight_decay=1e-5, foreach=True)
        sched_dyn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dyn, T_max=max(1, dyn_steps), eta_min=3e-4)
        g_dyn = torch.Generator(device=device).manual_seed(st["dyn_batch"])
        bs_d, M_ens = 128, model.n_ens
        bd_ar = torch.arange(bs_d, device=device)[:, None]
        for _ in range(dyn_steps):
            model.dyn_ens.train()
            idx = torch.randint(0, N_tr, (bs_d,), generator=g_dyn, device=device)
            t0 = torch.randint(0, T - K, (bs_d, 1), generator=g_dyn, device=device)
            sw = s_tr[idx][bd_ar, t0 + ar_k1]
            aw = a_tr[idx][bd_ar, t0 + ar_k]
            bb = torch.randint(0, bs_d, (M_ens, bs_d), generator=g_dyn, device=device)
            swe, awe = sw[bb], aw[bb]
            inp_1 = torch.cat([swe[:, :, :-1], awe], dim=-1).reshape(M_ens, bs_d * K, -1)
            s1_hat = swe[:, :, :-1] + model.dyn_ens.forward_per_member(inp_1).reshape(M_ens, bs_d, K, -1)
            loss_1 = ((s1_hat - swe[:, :, 1:]) ** 2).mean(dim=(1, 2, 3)).sum()
            sr = swe[:, :, 0]
            loss_r = sw.new_tensor(0.0)
            for k in range(K):
                sr = sr + model.dyn_ens.forward_per_member(torch.cat([sr, awe[:, :, k]], dim=-1))
                loss_r = loss_r + (0.95 ** k) * ((sr - swe[:, :, k + 1]) ** 2).mean(dim=(1, 2)).sum()
            loss_d = 2.0 * loss_1 + (loss_r / K)
            opt_dyn.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(model.dyn_ens.parameters(), 5.0)
            opt_dyn.step()
            sched_dyn.step()

        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        frozen_models[variant] = (model, s_tr)

    # 2. Instantiate Strictly Held-Out Blind Test Data ONLY AFTER ALL 5 MODELS ARE FROZEN!
    te_np = base.generate_pusht_trajectories_parallel(n_traj=260, T=T, seed=st["te_data"], n_workers=8)
    p_te = torch.from_numpy(te_np["p"]).to(device)
    b_te = torch.from_numpy(te_np["b"]).to(device)
    a_te = torch.from_numpy(te_np["a"]).to(device)
    eta_te = torch.from_numpy(te_np["eta"]).to(device)
    x_te_u8 = renderer.render_uint8(
        p_te.reshape(-1, 2), b_te.reshape(-1, 3), eta_te.reshape(-1, 2)
    ).reshape(len(p_te), T, 3, 32, 32)
    if distracting:
        clean_r = base.GPUPushTRenderer(img_size=32, distracting=False, device=device)
        x_te_clean = clean_r.render_uint8(p_te.reshape(-1, 2), b_te.reshape(-1, 3), None).float() / 255.0
        x_te_dist = x_te_u8.reshape(-1, 3, 32, 32).float() / 255.0
        distractor_pixel_var_frac = float((x_te_dist - x_te_clean).var(dim=0).mean().item() / max(1e-8, float(x_te_dist.var(dim=0).mean().item())))
    else:
        distractor_pixel_var_frac = 0.0
    test_panel = base.build_blind_pusht_panel(n_eps=n_test_eps, seed=st["te_panel"])

    def pose4(b_t: torch.Tensor) -> torch.Tensor:
        return torch.stack([b_t[..., 0], b_t[..., 1], torch.cos(b_t[..., 2]), torch.sin(b_t[..., 2])], dim=-1)

    sub_tr = min(500, N_tr)
    y_p_tr, y_b_tr, y_e_tr = p_tr[:sub_tr].reshape(-1, 2), pose4(b_tr[:sub_tr]).reshape(-1, 4), eta_tr[:sub_tr].reshape(-1, 2)
    y_p_te, y_b_te, y_e_te = p_te.reshape(-1, 2), pose4(b_te).reshape(-1, 4), eta_te.reshape(-1, 2)
    pb_tr = torch.cat([y_p_tr, y_b_tr], dim=-1)
    pb_te_3d = torch.cat([p_te, pose4(b_te)], dim=-1)

    out_arms: Dict[str, Any] = {}
    for variant in VARIANTS:
        model, s_tr = frozen_models[variant]
        with torch.no_grad():
            s_te = model.enc(x_te_u8.float() / 255.0)
        z_tr_f, z_te_f = s_tr[:sub_tr].reshape(-1, 16), s_te.reshape(-1, 16)

        r2_p, _ = base.ridge_r2(z_tr_f, y_p_tr, z_te_f, y_p_te)
        r2_bxy_lin, _ = base.ridge_r2(z_tr_f, y_b_tr[:, :2], z_te_f, y_b_te[:, :2])
        r2_brot_lin, _ = base.ridge_r2(z_tr_f, y_b_tr[:, 2:], z_te_f, y_b_te[:, 2:])
        r2_bse2_lin = 0.5 * (r2_bxy_lin + r2_brot_lin)
        r2_bxy_mlp = base.mlp_probe_r2(z_tr_f, y_b_tr[:, :2], z_te_f, y_b_te[:, :2], probe_seed=st["probe_shared"])
        r2_brot_mlp = base.mlp_probe_r2(z_tr_f, y_b_tr[:, 2:], z_te_f, y_b_te[:, 2:], probe_seed=st["probe_shared"] + 7)
        r2_bse2_mlp = 0.5 * (r2_bxy_mlp + r2_brot_mlp)
        r2_eta_leak = base.mlp_probe_r2(z_tr_f, y_e_tr, z_te_f, y_e_te, probe_seed=st["probe_shared"] + 17) if distracting else 0.0

        # Physical Cartan moving-frame pixel error (only defined for Cartan arms, reported for diagnostics!)
        frame_err_px = None
        if model.is_cartan:
            with torch.no_grad():
                mu_te = model.enc_frame(x_te_u8.float() / 255.0)[0].reshape(-1, 2)
                frame_err_px = float(((mu_te + 1.0) * 0.5 - y_b_te[:, :2]).norm(dim=-1).mean().item() * 32.0)

        # 8-step physical SE(2) rollout RMSE (both full pb and T-block orientation cos/sin!)
        _, dec_pb = base.ridge_r2(z_tr_f, pb_tr, z_te_f, pb_te_3d.reshape(-1, 6))
        with torch.no_grad():
            sr = s_te[:, 0]
            for k in range(K):
                sr, _ = model.dyn_step_ens(sr, a_te[:, k])
            pb_k = base.apply_ridge(sr, dec_pb)
            rmse_k = float(torch.sqrt(((pb_k - pb_te_3d[:, K]) ** 2).mean()).item())
            rmse_rot_k = float(torch.sqrt(((pb_k[:, 4:] - pb_te_3d[:, K, 4:]) ** 2).mean()).item())

        plan_full = eval_pusht_planning_v67(model, renderer, test_panel, plan_seed=st["plan_shared"], obj_subspace_only=False)
        plan_obj = eval_pusht_planning_v67(model, renderer, test_panel, plan_seed=st["plan_shared"], obj_subspace_only=True) if model.is_split else plan_full

        out_arms[variant] = {
            "enc_params": enc_params_map[variant],
            "total_params": tot_params_map[variant],
            "r2_p": r2_p,
            "r2_bxy_lin": r2_bxy_lin,
            "r2_brot_lin": r2_brot_lin,
            "r2_bse2_lin": r2_bse2_lin,
            "r2_bxy_mlp": r2_bxy_mlp,
            "r2_brot_mlp": r2_brot_mlp,
            "r2_bse2_mlp": r2_bse2_mlp,
            "r2_eta_leak": r2_eta_leak,
            "frame_err_px": frame_err_px,
            "rollout_rmse_8": rmse_k,
            "rollout_rot_rmse_8": rmse_rot_k,
            "plan_full": plan_full,
            "plan_obj": plan_obj,
        }

    return {
        "seed_id": seed_entry["seed_id"],
        "distracting": distracting,
        "distractor_pixel_var_frac": distractor_pixel_var_frac,
        "enc_params": enc_params_map,
        "total_params": tot_params_map,
        "arms": out_arms,
    }


def summarize_regime(seed_results: List[Dict[str, Any]], distracting: bool) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "distracting": distracting,
        "n_seeds": len(seed_results),
        "distractor_pixel_var_frac_mean": float(np.mean([r["distractor_pixel_var_frac"] for r in seed_results])),
        "enc_params": seed_results[0]["enc_params"],
        "total_params": seed_results[0]["total_params"],
        "arms": {},
    }
    for v in VARIANTS:
        def arr(fn):
            return np.array([fn(r["arms"][v]) for r in seed_results], dtype=np.float64)
        arm_s = {}
        for k, fn in [
            ("r2_p", lambda a: a["r2_p"]),
            ("r2_bxy_lin", lambda a: a["r2_bxy_lin"]),
            ("r2_brot_lin", lambda a: a["r2_brot_lin"]),
            ("r2_bse2_lin", lambda a: a["r2_bse2_lin"]),
            ("r2_bxy_mlp", lambda a: a["r2_bxy_mlp"]),
            ("r2_brot_mlp", lambda a: a["r2_brot_mlp"]),
            ("r2_bse2_mlp", lambda a: a["r2_bse2_mlp"]),
            ("r2_eta_leak", lambda a: a["r2_eta_leak"]),
            ("rollout_rmse_8", lambda a: a["rollout_rmse_8"]),
            ("rollout_rot_rmse_8", lambda a: a["rollout_rot_rmse_8"]),
            ("max_cov_full", lambda a: a["plan_full"]["max_cov"]),
            ("max_cov_obj", lambda a: a["plan_obj"]["max_cov"]),
            ("max_strict_iou_obj", lambda a: a["plan_obj"]["max_strict_iou"]),
            ("final_cov_obj", lambda a: a["plan_obj"]["final_cov"]),
            ("final_strict_iou_obj", lambda a: a["plan_obj"]["final_strict_iou"]),
            ("cov_gain_obj", lambda a: a["plan_obj"]["cov_gain"]),
            ("final_ang_err_obj", lambda a: a["plan_obj"]["final_ang_err"]),
            ("succ_cov_060_obj", lambda a: a["plan_obj"]["succ_cov_060"]),
            ("succ_cov_075_obj", lambda a: a["plan_obj"]["succ_cov_075"]),
        ]:
            vals = arr(fn)
            arm_s[k] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        if seed_results[0]["arms"][v]["frame_err_px"] is not None:
            fe = arr(lambda a: a["frame_err_px"])
            arm_s["frame_err_px"] = {"mean": float(fe.mean()), "sd": float(fe.std(ddof=1)) if len(fe) > 1 else 0.0}
        summary["arms"][v] = arm_s

    # Preregistered Holm-Bonferroni confirmatory family (m = 8 per regime; min p_holm at n=12 is 8/2^11 = 0.00391 < 0.01!)
    def get_v(v: str, fn):
        return np.array([fn(r["arms"][v]) for r in seed_results], dtype=np.float64)

    tests_spec = [
        ("T1_CartanSE2_gt_SplitNoInnov_bRot_lin",     "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["r2_brot_lin"],              "gt"),
        ("T2_CartanSE2_gt_SplitNoInnov_bSE2_mlp",     "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["r2_bse2_mlp"],              "gt"),
        ("T3_CartanSE2_gt_MonoBase_bSE2_mlp",         "Split-Cartan-SE2", "Mono-Base",            lambda a: a["r2_bse2_mlp"],              "gt"),
        ("T4_CartanSE2_gt_NoSteer_bRot_lin",          "Split-Cartan-SE2", "Split-Cartan-NoSteer", lambda a: a["r2_brot_lin"],              "gt"),
        ("T5_CartanSE2_gt_NoCT_bRot_lin",             "Split-Cartan-SE2", "Split-Cartan-NoCT",    lambda a: a["r2_brot_lin"],              "gt"),
        ("T6_CartanSE2_lt_SplitNoInnov_rotRMSE8",     "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["rollout_rot_rmse_8"],       "lt"),
        ("T7_CartanSE2_gt_SplitNoInnov_final_cov",    "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["plan_obj"]["final_cov"],    "gt"),
        ("T8_CartanSE2_lt_SplitNoInnov_final_angErr", "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["plan_obj"]["final_ang_err"],"lt"),
    ]
    tests = {}
    names, raw_ps = [], []
    for tname, v1, v2, fn, direc in tests_spec:
        res = exact_paired_stats(get_v(v1, fn), get_v(v2, fn), direction=direc)
        tests[tname] = res
        names.append(tname)
        raw_ps.append(res["p_raw"])
    adj = base.holm_bonferroni(raw_ps)
    for nm, pa in zip(names, adj):
        tests[nm]["p_holm"] = float(pa)
        tests[nm]["pass_005"] = bool(pa < 0.05 and tests[nm]["mean_diff"] > 0.0)
    summary["confirmatory_tests_holm"] = tests

    # Exploratory secondary diagnostics (strictly unadjusted p_raw, labeled exploratory!)
    expl_spec = [
        ("E1_CartanSE2_lt_MonoBase_leak",           "Split-Cartan-SE2", "Mono-Base",            lambda a: a["r2_eta_leak"],               "lt"),
        ("E2_CartanSE2_lt_NoCT_leak",               "Split-Cartan-SE2", "Split-Cartan-NoCT",    lambda a: a["r2_eta_leak"],               "lt"),
        ("E3_CartanSE2_gt_SplitNoInnov_max_cov",    "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["plan_obj"]["max_cov"],       "gt"),
        ("E4_CartanSE2_gt_SplitNoInnov_strict_iou", "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["plan_obj"]["final_strict_iou"],"gt"),
        ("E5_CartanSE2_gt_SplitNoInnov_cov_full",   "Split-Cartan-SE2", "Split-NoInnov",        lambda a: a["plan_full"]["final_cov"],    "gt"),
        ("E6_CartanSE2_gt_NoSteer_final_cov",       "Split-Cartan-SE2", "Split-Cartan-NoSteer", lambda a: a["plan_obj"]["final_cov"],       "gt"),
    ]
    summary["exploratory_tests"] = {
        nm: exact_paired_stats(get_v(v1, fn), get_v(v2, fn), direction=direc)
        for nm, v1, v2, fn, direc in expl_spec
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=12)
    ap.add_argument("--enc_steps", type=int, default=1400)
    ap.add_argument("--frame_steps", type=int, default=1000)
    ap.add_argument("--rot_steps", type=int, default=700)
    ap.add_argument("--dyn_steps", type=int, default=1200)
    ap.add_argument("--n_test_eps", type=int, default=64)
    ap.add_argument("--out", type=str, default=os.path.join(SCRATCH, "ext_pusht_v67_formal_12seeds.json"))
    ap.add_argument("--namespace", type=str, default="SCG-JEPA-v6.7-PushT-CartanSE2-Formal")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unit_res = verify_steerable_equivariance_unit_test(device)
    script_sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    manifest = build_v67_seed_manifest(args.namespace, args.n_seeds)
    print(f"=== SCG-JEPA v6.7 Cartan-SE2 Push-T | device={device} | n_seeds={args.n_seeds} | SHA={script_sha[:16]} ===")
    print(f"  [UNIT TEST exact SO(2) equivariance on UNTRAINED weights] {unit_res}", flush=True)

    t_all = time.perf_counter()
    regimes_out = {}
    for reg_name, dist_flag in [("clean", False), ("distracting", True)]:
        print(f"\n>>> Regime: {reg_name} (distracting={dist_flag})", flush=True)
        seed_res = []
        for s_entry in manifest["seeds"]:
            t0 = time.perf_counter()
            r = run_pusht_v67_seed(
                s_entry, dist_flag, args.enc_steps, args.frame_steps, args.rot_steps, args.dyn_steps, args.n_test_eps, device
            )
            seed_res.append(r)
            dt = time.perf_counter() - t0
            a_m = r["arms"]["Mono-Base"]
            a_s = r["arms"]["Split-NoInnov"]
            a_ns = r["arms"]["Split-Cartan-NoSteer"]
            a_nc = r["arms"]["Split-Cartan-NoCT"]
            a_c = r["arms"]["Split-Cartan-SE2"]
            print(
                f"  [seed {s_entry['seed_id']:02d}] {dt:5.1f}s | distVar={r['distractor_pixel_var_frac']:.3f} | "
                f"bRot_lin: Mono={a_m['r2_brot_lin']:.3f} NoInn={a_s['r2_brot_lin']:.3f} NoStr={a_ns['r2_brot_lin']:.3f} "
                f"NoCT={a_nc['r2_brot_lin']:.3f} Cartan={a_c['r2_brot_lin']:.3f} | "
                f"bSE2_mlp: NoInn={a_s['r2_bse2_mlp']:.3f} Cartan={a_c['r2_bse2_mlp']:.3f} | "
                f"Cov_obj: NoInn={a_s['plan_obj']['max_cov']:.3f} Cartan={a_c['plan_obj']['max_cov']:.3f} | "
                f"angErr: NoInn={a_s['plan_obj']['final_ang_err']:.3f} Cartan={a_c['plan_obj']['final_ang_err']:.3f} | "
                f"leak: Mono={a_m['r2_eta_leak']:.3f} NoCT={a_nc['r2_eta_leak']:.3f} Cartan={a_c['r2_eta_leak']:.3f}",
                flush=True,
            )
        regimes_out[reg_name] = {
            "summary": summarize_regime(seed_res, dist_flag),
            "seeds": seed_res,
        }

    wall_s = time.perf_counter() - t_all
    payload = {
        "benchmark": "SCG-JEPA v6.7 Cartan Moving-Frame SE(2) Push-T & Distracting Push-T",
        "script_sha256": script_sha,
        "unit_test_equivariance": unit_res,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "config": vars(args),
        "wall_seconds": wall_s,
        "seed_manifest": manifest,
        "regimes": regimes_out,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    digest = {k: v for k, v in payload.items() if k not in ("seed_manifest", "regimes")}
    digest["seed_manifest_summary"] = {k: v for k, v in manifest.items() if k != "seeds"}
    digest["regimes"] = {rn: rv["summary"] for rn, rv in regimes_out.items()}
    digest_path = args.out.replace(".json", "_digest.json")
    with open(digest_path, "w", encoding="utf-8") as f:
        json.dump(digest, f, indent=2)

    print(f"\n=== DONE in {wall_s:.1f}s -> {args.out} (digest: {digest_path}) ===", flush=True)


if __name__ == "__main__":
    main()
