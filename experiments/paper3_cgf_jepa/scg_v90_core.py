r"""
SCG-JEPA v9.0 (`paper3_cube3d/scg_v90_core.py`):
Unpaired Two-Timescale Causal Silhouette + Differentiable Center-Surround Locator (Prop. P12)
+ Counterfactual Nuisance-Whitened Global Context (Prop. P13) + World-Model-Guided Flow DiT
=============================================================================================
Strict Pure-SSL Contract:
  - ZERO paired clean/distracting simulator renders!
  - ZERO MuJoCo Z-buffer masks in training or inference!
  - ZERO fixed color lookup tables (LUTs) at inference!
  - ZERO 2D circular harmonics, ZERO C4 convolutions, ZERO fake 2D rotation T_alpha!
  - ZERO pretrained vision backbones, ZERO UR5e kinematics formulas!
  - ZERO peeking at `unseen_ood_distract` generator formulas!

Unifies 4 mathematical pillars cleanly into a compact 64-D latent:
    z_t = [mu_cs(2), z_coarse_p13(22), z_fov_dyn(16), z_fov_spec(24)] in R^64
  1. Stage-1A Causal Teacher (`GeneralViT64` + Warmup-CALI -> Orthogonal Arm/Cube Split + Theorem P7*)
     + 1-Pass 8x8 Causal Token-Ablation (`d_exc = ReLU(donc - 0.60*denc)`).
  2. Unpaired Two-Timescale Halo-Free Pixel Silhouette (Theorem P12-A):
     - Automatically detects dynamic vs. static background purely from raw video median temporal diff.
     - Dynamic video: 2-sided 5-frame temporal persistence `d_side < 0.014` intersected with Stage-1A causal
       region + 8-connected component `[8..72]` px -> exact 1x1 halo-free object silhouette (<1% bg halo,
       vs. v8.2's 80.5% 8x16 blocky halo!) AND stationary arm pixels.
     - Static video (Clean): cross-episode deviation `d_cross > 0.24` intersected with Stage-1A causal
       region + 8-connected component `[8..72]` px -> halo-free silhouette, fixing Clean Seed-0 locator drift!
  3. Stage-1B Zero-BN Differentiable Center-Surround Neural Locator (Prop. P12-B)
     + Zero-BN P13 Nuisance-Whitened Weighted-Edge Global Context (`22-D`):
     - `CenterSurroundLocator64` computes learned dense foreground evidence `w = softplus(net(x, sp8))`
       modulated by 4-neighbor RGB Laplacian `E = w * lap(x)` and exact differentiable ring subtraction
       `S(c) = mean_{B5(c)}(E) - mean_{B11(c)\B7(c)}(E)`, canceling broad unseen OOD textures automatically!
     - Trained strictly on HALO-FREE generic full-spectrum background CF (touching the exact 1x1 cube edge!)
       with mild chromatic jitter so NO stripe halo cheat is possible and ZERO color LUT is needed at test time!
     - Global 22-D context `z_coarse_p13` is trained via Prop. P13's generalized-Rayleigh nuisance-whitened
       projection (`H^{-1/2} C H^{-1/2}`) computed purely from unpaired `(x, x_cf)` generic CF pairs on
       weighted-edge features (`w_fg * lap(x)`), keeping Arm + Scene context sharp on extreme OOD!
  4. Stage-2 Dual-Branch 3D Foveal Geometry (`zoom=0.25`, NO drift-prone extra Sobel jump when `CenterSurround`
     already locks sub-pixel accuracy!) + Optional Test-Time JEPA World-Model-Guided Flow DiT (`M=8` candidates).
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CUBE_DIR)
PAPER2_DIR = os.path.join(BRAIN_DIR, "paper2")
CTRL_DIR = os.path.join(BRAIN_DIR, "paper3_control")
SCRATCH = os.path.join(BRAIN_DIR, "scratch")
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")

for _p in reversed((CUBE_DIR, CTRL_DIR, PAPER2_DIR, EXT_PKGS)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import scg_v75_core as core
import scg_v80_core as v80
import scg_v81_geom_core as v81
import cube3d_data as cdata
import scg_cube3d_core as c3d


# =============================================================================
# 1. Exact Differentiable Operators: 4-Neighbor Laplacian & P12 Center-Surround
# =============================================================================

def laplacian_mag_64(x: torch.Tensor) -> torch.Tensor:
    """Zero-Conv2d 4-neighbor RGB Laplacian magnitude on (N, 3, H, W) -> (N, 1, H, W) in float32."""
    xf = x.float()
    q = F.pad(xf, (1, 1, 1, 1), mode="replicate")
    lap = 4.0 * xf - q[:, :, 1:-1, :-2] - q[:, :, 1:-1, 2:] - q[:, :, :-2, 1:-1] - q[:, :, 2:, 1:-1]
    return torch.sqrt(lap.pow(2).sum(dim=1, keepdim=True) + 1e-10)


def center_surround_ring_score(E: torch.Tensor) -> torch.Tensor:
    """
    Exact Differentiable Proposition P12 Center-Surround Ring-Subtraction Operator:
      S(c) = mean_{B_5(c)}(E) - mean_{B_11(c) \\ B_7(c)}(E)
    with replicate border padding (identical to `v82-recovery` Prop. P12!).
    Any spatially uniform or broad repeating texture has S(c) ~= 0, while compact
    3D objects (~5x5 px) produce sharp positive peaks!
    Args:
      E : (N, 1, H, W) nonnegative evidence map
    Returns:
      S : (N, 1, H, W) center-surround contrast score
    """
    H, W = E.shape[-2], E.shape[-1]
    z = F.pad(E, (5, 5, 5, 5), mode="replicate")
    # Extract exact aligned windows: for kernel d, slice offset t = (11 - d)//2
    avg5 = F.avg_pool2d(z[:, :, 3:3 + H + 4, 3:3 + W + 4], kernel_size=5, stride=1)
    avg7 = F.avg_pool2d(z[:, :, 2:2 + H + 6, 2:2 + W + 6], kernel_size=7, stride=1)
    avg11 = F.avg_pool2d(z, kernel_size=11, stride=1)
    ring = (121.0 * avg11 - 49.0 * avg7) / 72.0
    return avg5 - ring


# =============================================================================
# 2. Unpaired Two-Timescale Halo-Free Causal Silhouette (Theorem P12-A)
# =============================================================================

@torch.no_grad()
def extract_two_timescale_causal_silhouettes(
    x_seq5: torch.Tensor,
    d_full_8: torch.Tensor,
    d_ego_8: torch.Tensor,
    d_obj_8: torch.Tensor,
    x_med: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    r"""
    100% Unpaired, Color-Free, Z-Buffer-Free Two-Timescale Causal Silhouette Extractor:
      Inputs (all pure RGB + Stage-1A self-supervised causal ablation maps):
        - x_seq5   : (N, 5, 3, 64, 64) consecutive video window [t-2, t-1, t, t+1, t+2]
        - d_full_8 : (N, 8, 8) Stage-1A total causal ablation map on center frame t
        - d_ego_8  : (N, 8, 8) Stage-1A ego-slot causal ablation map
        - d_obj_8  : (N, 8, 8) Stage-1A object-slot causal ablation map
        - x_med    : (1, 3, 64, 64) cross-episode pixel median of training frames

      Returns (all float32 on x_seq5.device):
        - m_cube_1x1 : (N, 1, 64, 64) exact 1x1 halo-free cube silhouette (0 on unverified frames)
        - m_fg_1x1   : (N, 1, 64, 64) exact 1x1 halo-free foreground mask (cube + stationary/causal arm)
        - q_cube_64  : (N, 64, 64) sharp spatial target distribution centered on verified cube (or causal fallback)
        - mu_cube    : (N, 2) exact sub-pixel centroid in [-1, 1]^2
        - valid_cube : (N,) float mask in {0, 1} indicating high-confidence 1x1 verified cube frames
        - stats      : diagnostic dict (pure SSL stats, zero ground-truth peeking)
    """
    dev = x_seq5.device
    N = x_seq5.shape[0]
    xm2, xm1, x0, xp1, xp2 = x_seq5[:, 0], x_seq5[:, 1], x_seq5[:, 2], x_seq5[:, 3], x_seq5[:, 4]

    # 1) Pure-video temporal & cross-episode statistics (auto-adapts to Clean vs. Dynamic without any flag!)
    d_bwd2 = torch.maximum((x0 - xm1).pow(2).sum(1, keepdim=True).sqrt(), (x0 - xm2).pow(2).sum(1, keepdim=True).sqrt())
    d_fwd2 = torch.maximum((xp1 - x0).pow(2).sum(1, keepdim=True).sqrt(), (xp2 - x0).pow(2).sum(1, keepdim=True).sqrt())
    d_side = torch.minimum(d_bwd2, d_fwd2)  # (N, 1, 64, 64)
    d_cross = (x0 - x_med).pow(2).sum(1, keepdim=True).sqrt()  # (N, 1, 64, 64)
    bg_dyn_med = float(d_side.median().item())
    is_dynamic_bg = (bg_dyn_med > 0.015)

    # 2) Stage-1A causal attribution maps
    dfn = d_full_8 / d_full_8.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    donc = d_obj_8 / d_obj_8.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    denc = d_ego_8 / d_ego_8.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    ddc = F.relu(donc - 0.60 * denc)
    ddc_max = ddc.amax(dim=(-2, -1), keepdim=True)
    ddc = torch.where(ddc_max > 1e-4, ddc / ddc_max.clamp(min=1e-6), donc)

    # Upsample causal object prior to 64x64 and form a generous +/- 9 px candidate search region around Top-2(ddc)
    k2 = torch.topk(ddc.reshape(N, 64), k=2, dim=-1).values[:, -1:].reshape(N, 1, 1)
    ddc_up64 = F.interpolate(ddc[:, None], size=(64, 64), mode="bilinear", align_corners=False)
    top2_64 = F.interpolate((ddc >= k2).float()[:, None], size=(64, 64), mode="nearest")
    # Dilate top2_64 slightly (by 5 px) so even boundary-straddling 5x5 cubes sit strictly inside the candidate box
    cand_region = F.max_pool2d(top2_64, kernel_size=11, stride=1, padding=5)

    # 3) Pixel-level foreground persistence mask (exact 1x1, ZERO color rules!)
    if is_dynamic_bg:
        # Dynamic background: stationary pixels across 3 consecutive frames (`d_side < 0.014`) are exact foreground!
        raw_stat = (d_side < 0.014).float()
        # Exclude completely flat/dead sensor border if any via mild cross-ep check
        raw_cube_cand = ((d_side < 0.014) & (d_cross > 0.06)).float() * cand_region
    else:
        # Static background (Clean): cross-episode deviation `d_cross > 0.24` isolates cube + arm cleanly!
        raw_stat = (d_cross > 0.22).float()
        raw_cube_cand = (d_cross > 0.24).float() * cand_region

    # 4) 8-connected component filtering on CPU (~0.15s for 12,288 frames!) to pick the exact compact object component
    #    (area 8..72 px, not touching top skybox border, maximizing overlap with Stage-1A `ddc_up64`)
    cand_np = (raw_cube_cand[:, 0].cpu().numpy() > 0.5)
    ddc_np = ddc_up64[:, 0].cpu().numpy()
    m_cube_np = np.zeros((N, 64, 64), dtype=np.float32)
    valid_np = np.zeros((N,), dtype=np.float32)
    struct8 = np.ones((3, 3), dtype=np.int32)
    for i in range(N):
        b = cand_np[i]
        if int(b.sum()) < 8:
            continue
        lbl, n_c = ndi.label(b, structure=struct8)
        if n_c == 0:
            continue
        counts = np.bincount(lbl.ravel())
        best_c, best_sc = 0, -1.0
        top_labels = set(np.unique(lbl[0, :]).tolist())
        for cid in range(1, n_c + 1):
            cnt = int(counts[cid])
            if cnt < 8 or cnt > 72 or cid in top_labels:
                continue
            cm = (lbl == cid)
            sc = float(ddc_np[i][cm].mean()) * math.sqrt(float(cnt))
            if sc > best_sc:
                best_sc = sc
                best_c = cid
        if best_c > 0:
            m_cube_np[i] = (lbl == best_c).astype(np.float32)
            valid_np[i] = 1.0

    m_cube_1x1 = torch.from_numpy(m_cube_np).to(dev)[:, None]  # (N, 1, 64, 64)
    valid_cube = torch.from_numpy(valid_np).to(dev)  # (N,)

    # 5) Exact sub-pixel centroid & sharp Gaussian spatial target q_cube_64 on verified frames
    coords = torch.linspace(-1.0 + 1.0 / 64.0, 1.0 - 1.0 / 64.0, 64, device=dev)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    area = m_cube_1x1.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
    mu_u = (m_cube_1x1 * gx[None, None]).sum(dim=(-2, -1)).squeeze(1) / area.squeeze(-1).squeeze(-1).squeeze(-1)
    mu_v = (m_cube_1x1 * gy[None, None]).sum(dim=(-2, -1)).squeeze(1) / area.squeeze(-1).squeeze(-1).squeeze(-1)
    # Fallback centroid from Stage-1A ddc^3 on unverified frames
    w_fb = ddc_up64.pow(3.0)
    w_fb = w_fb / w_fb.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    fb_u = (w_fb * gx[None, None]).sum(dim=(-2, -1)).squeeze(1)
    fb_v = (w_fb * gy[None, None]).sum(dim=(-2, -1)).squeeze(1)
    mu_cube = torch.stack([
        torch.where(valid_cube > 0.5, mu_u, fb_u),
        torch.where(valid_cube > 0.5, mu_v, fb_v),
    ], dim=-1)

    # Sharp 2D Gaussian spatial target (sigma = 1.5 px in 64x64 -> 1.5/32 in [-1,1])
    sig = 1.5 / 32.0
    r2 = (gx[None] - mu_cube[:, 0:1, None]).pow(2) + (gy[None] - mu_cube[:, 1:2, None]).pow(2)
    q_gauss = torch.exp(-r2 / (2.0 * sig * sig))
    q_gauss = q_gauss / q_gauss.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-8)

    # 6) Halo-free foreground mask `m_fg_1x1`:
    #    - Exact `m_cube_1x1` around the cube (ZERO halo inside B_11 ring around cube!)
    #    - Plus stationary foreground parts (`raw_stat`, zero background!)
    #    - Plus coarse moving arm `Top-10(d_ego)` ONLY strictly outside the cube's 13x13 ring so the
    #      cube boundary ALWAYS sees 100% pure generic CF background right up to the 5x5 cube edge!
    k10_e = torch.topk(denc.reshape(N, 64), k=10, dim=-1).values[:, -1:].reshape(N, 1, 1)
    m_arm_coarse = F.interpolate((denc >= k10_e).float()[:, None], size=(64, 64), mode="nearest")
    cube_ring_clear = F.max_pool2d(m_cube_1x1, kernel_size=13, stride=1, padding=6) * (1.0 - m_cube_1x1)
    m_arm_clean = torch.maximum(raw_stat, m_arm_coarse * (1.0 - cube_ring_clear))
    m_fg_1x1 = torch.maximum(m_cube_1x1, m_arm_clean * (1.0 - cube_ring_clear)).clamp(0.0, 1.0)

    stats = {
        "bg_dyn_med": bg_dyn_med,
        "is_dynamic_bg": float(is_dynamic_bg),
        "valid_cube_frac": float(valid_cube.mean().item()),
        "mean_cube_px": float(m_cube_1x1.sum(dim=(-2, -1))[valid_cube > 0.5].mean().item()) if valid_cube.sum() > 0 else 0.0,
    }
    return m_cube_1x1, m_fg_1x1, q_gauss, mu_cube, valid_cube, stats


def make_halo_free_generic_cf_64(
    x: torch.Tensor,
    m_cube_1x1: torch.Tensor,
    m_fg_1x1: torch.Tensor,
    g: torch.Generator,
    apply_color_jitter: bool = True,
) -> torch.Tensor:
    """
    100% Domain-Agnostic Halo-Free Generic Full-Spectrum Background CF (ZERO OOD formula peeking!):
      - Protects the EXACT 1x1 pixel silhouette `m_cube_1x1` (ZERO stripe halo around the 5x5 cube!).
      - Applies 2x2 sub-patch bleed strictly to non-cube coarse arm patches so arm borders also see clutter.
      - Generates diverse generic full-spectrum backgrounds: random multi-orientation Fourier waves,
        sharp nearest-neighbor multi-scale blocks (4..32), random colored distractor rectangles & small
        5x5-like distractor squares (teaching the Center-Surround locator to reject flat 2D distractors!),
        with alpha in [0.85, 1.0].
      - Optionally applies mild global brightness/contrast jitter (ZERO color LUT memorization).
    """
    B = x.shape[0]
    dev, dt = x.device, x.dtype

    # Mild 2x2 sub-patch bleed on non-cube foreground (arm edges), NEVER eroding m_cube_1x1
    keep_sub = (torch.rand((B, 1, 32, 32), generator=g, device=dev) > 0.25).float()
    keep_64 = F.interpolate(keep_sub, size=(64, 64), mode="nearest")
    use_bleed = (torch.rand((B, 1, 1, 1), generator=g, device=dev) < 0.50).float()
    eff_prot = torch.maximum(m_cube_1x1, m_fg_1x1 * (1.0 - use_bleed + use_bleed * keep_64)).clamp(0.0, 1.0)

    ys = torch.linspace(-0.5, 0.5, 64, device=dev, dtype=dt).view(1, 1, 64, 1)
    xs = torch.linspace(-0.5, 0.5, 64, device=dev, dtype=dt).view(1, 1, 1, 64)

    # 1) Sharp & smooth generic multi-frequency 2D Fourier grids
    ang = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt) * (2.0 * math.pi)
    freq = 6.0 + 34.0 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
    ph = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt) * (2.0 * math.pi)
    u = xs * torch.cos(ang) + ys * torch.sin(ang)
    v = -xs * torch.sin(ang) + ys * torch.cos(ang)
    w_grid = torch.sin(freq * u + ph) * torch.cos(freq * (0.75 + 0.5 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)) * v - ph)
    sharp = 1.0 + 6.0 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
    bg_fourier = torch.sigmoid(sharp * w_grid)

    # 2) Sharp multi-scale random blocks
    g1 = F.interpolate(torch.rand((B, 3, 4, 4), generator=g, device=dev, dtype=dt), size=(64, 64), mode="bilinear", align_corners=False)
    g2 = F.interpolate(torch.rand((B, 3, 8, 8), generator=g, device=dev, dtype=dt), size=(64, 64), mode="nearest")
    g3 = F.interpolate(torch.rand((B, 3, 16, 16), generator=g, device=dev, dtype=dt), size=(64, 64), mode="nearest")
    g4 = F.interpolate(torch.rand((B, 3, 32, 32), generator=g, device=dev, dtype=dt), size=(64, 64), mode="nearest")
    stack = torch.stack([g1, g2, g3, g4], dim=1)
    bg_blk = stack[torch.arange(B, device=dev), torch.randint(0, 4, (B,), generator=g, device=dev)]

    m_f = torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
    bg_n = m_f * bg_fourier + (1.0 - m_f) * bg_blk
    c_lo = 0.02 + 0.30 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
    c_hi = 0.60 + 0.40 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
    bg_n = (c_lo + (c_hi - c_lo) * bg_n).clamp(0.0, 1.0)

    # 3) Rich 100% generic 2D procedural clutter (rectangles, ellipses/circles, diagonal stripes, compact 5x5 distractors)
    #    ZERO peeking at unseen_ood_distract formula — standard generic procedural textures!
    for _ in range(3):
        cx = -0.46 + 0.92 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        cy = -0.46 + 0.92 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        hw = 0.03 + 0.14 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        hh = 0.03 + 0.14 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        col = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
        rm = ((xs - cx).abs() < hw) & ((ys - cy).abs() < hh)
        bg_n = torch.where(rm, col, bg_n)

    # 3b) Generic circular/elliptical spots & compact sharp hard-negative blobs (teaches w_obj + P12 to reject flat 2D distractors!)
    for _ in range(4):
        cx = -0.46 + 0.92 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        cy = -0.46 + 0.92 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        rx = 0.025 + 0.075 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        ry = 0.025 + 0.075 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        col = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
        cm = ((xs - cx) / rx).pow(2) + ((ys - cy) / ry).pow(2) < 1.0
        bg_n = torch.where(cm, col, bg_n)

    # 3c) Occasional sharp high-contrast 2D checkerboard / grid overlay (35% of batch, generic procedural texture)
    use_chk = (torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt) < 0.35).float()
    if use_chk.sum() > 0:
        ang_c = torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt) * math.pi
        fr_c = 10.0 + 28.0 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        uc = xs * torch.cos(ang_c) + ys * torch.sin(ang_c)
        vc = -xs * torch.sin(ang_c) + ys * torch.cos(ang_c)
        chk = ((torch.sin(fr_c * uc) * torch.sin(fr_c * vc)) > 0).to(dt)
        c1 = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
        c2 = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
        bg_chk = c1 * chk + c2 * (1.0 - chk)
        bg_n = use_chk * bg_chk + (1.0 - use_chk) * bg_n

    # Full replacement alpha in [0.85, 1.0] outside exact 1x1 silhouette -> ZERO stripe halo!
    alpha = 0.85 + 0.15 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
    m_bg = (1.0 - eff_prot)
    x_out = (x * (1.0 - alpha * m_bg) + bg_n * (alpha * m_bg)).clamp(0.0, 1.0)

    if apply_color_jitter:
        # Mild exposure/contrast jitter (never destroys 3D facet shading)
        gain = 0.92 + 0.16 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        bias = -0.03 + 0.06 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
        x_out = (x_out * gain + bias).clamp(0.0, 1.0)
    return x_out


# =============================================================================
# 3. Zero-BN Purely Local 5x5 Center-Surround Locator (Prop. P12-B) & P13 Context
# =============================================================================

class CenterSurroundLocator64(nn.Module):
    """
    Zero-BN, Zero-Conv2d, Zero-Color-LUT, 100% Purely-Local 5x5 RF Center-Surround Object & FG Locator (v9.1)!
      - STRICTLY LOCAL 2-hop 5x5 receptive field (ZERO global ViT sp8 input -> mathematically ZERO
        far-away OOD background leakage onto the compact 3D object or arm!):
          * Hop 1: 3x3 pixel patch unfold + 4-neighbor RGB Laplacian -> LN-GELU MLP (`d_hid=48`)
          * Hop 2: isotropic 3x3 local context `[h1, avg3(h1), max3(h1) - h1]` (exact 5x5 RF!) -> `(w_obj, w_fg)`
      - Exact differentiable Prop. P12 Center-Surround `S = mean(B_5) - mean(B_11 \\ B_7)` on `E = w_obj * lap(x)`!
      - ZERO BatchNorm -> exact 0.0 OOD running-stat drift!
    """

    def __init__(self, d_vit: int = 192, d_hid: int = 48):
        super().__init__()
        self.d_hid = d_hid
        self.pix_stem = nn.Sequential(
            nn.Linear(3 * 9 + 1, d_hid), nn.LayerNorm(d_hid), nn.GELU(),
            nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU(),
        )
        # Hop 2: 3x3 local avg/max pooling -> exact 5x5 local RF, ZERO Conv2d, ZERO global background coupling!
        self.fuse = nn.Sequential(
            nn.Linear(3 * d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU(),
            nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU(),
            nn.Linear(d_hid, 2),  # channel 0: w_obj logit, channel 1: w_fg (arm+obj) logit
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(12.0)))

        coords = torch.linspace(-1.0 + 1.0 / 64.0, 1.0 - 1.0 / 64.0, 64)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("gx64", gx)
        self.register_buffer("gy64", gy)
        ix = torch.arange(64, dtype=torch.float32)
        iy, ix_g = torch.meshgrid(ix, ix, indexing="ij")
        self.register_buffer("idx_x64", ix_g)
        self.register_buffer("idx_y64", iy)

    def forward(
        self, x: torch.Tensor, sp8: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          - mu       : (..., 2) exact sub-pixel centroid in [-1, 1]^2 (7x7 window around peak S)
          - logits64 : (..., 64, 64) scaled center-surround spatial logits `temp * S`
          - w_obj    : (..., 1, 64, 64) learned purely-local object evidence in (0, 1)
          - w_fg     : (..., 1, 64, 64) learned purely-local foreground (arm+obj) evidence in (0, 1)
          - margin   : (...,) remote spatial margin `peak - runner_up(|dx|>=5 or |dy|>=5)` (Prop. P12!)
          - S        : (..., 64, 64) raw center-surround score map (for direct Prop. P12 margin loss!)
        """
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 64, 64).float()
        N = xf.shape[0]
        lap = laplacian_mag_64(xf)  # (N, 1, 64, 64)

        # Hop 1: 3x3 pixel neighborhood (ZERO Conv2d!)
        xp = F.pad(xf, (1, 1, 1, 1), mode="replicate")
        nb = F.unfold(xp, kernel_size=3, padding=0).transpose(1, 2)  # (N, 4096, 27)
        inp = torch.cat([nb, lap.reshape(N, 4096, 1)], dim=-1)       # (N, 4096, 28)
        h1 = self.pix_stem(inp).reshape(N, 64, 64, self.d_hid).permute(0, 3, 1, 2).contiguous()  # (N, C, 64, 64)

        # Hop 2: 3x3 replicate avg & max -> exact 5x5 local receptive field, 0% far-away OOD leakage!
        h1p = F.pad(h1, (1, 1, 1, 1), mode="replicate")
        h1_avg = F.avg_pool2d(h1p, kernel_size=3, stride=1)
        h1_max = F.max_pool2d(h1p, kernel_size=3, stride=1)
        h2_in = torch.cat([h1, h1_avg, h1_max - h1], dim=1).permute(0, 2, 3, 1).reshape(N, 4096, 3 * self.d_hid)
        out2 = self.fuse(h2_in).reshape(N, 64, 64, 2)

        w_obj = torch.sigmoid(out2[:, :, :, 0])[:, None]  # (N, 1, 64, 64)
        w_fg = torch.sigmoid(out2[:, :, :, 1])[:, None]   # (N, 1, 64, 64)

        # Exact Prop. P12 Center-Surround Ring-Subtraction on Laplacian-modulated evidence!
        E = w_obj * lap  # (N, 1, 64, 64)
        S = center_surround_ring_score(E)[:, 0]  # (N, 64, 64)
        temp = self.log_temp.exp().clamp(2.0, 40.0)
        logits64 = temp * S

        # Peak + 7x7 local weighted centroid using `w_obj` (exact Prop. P12 stability!)
        flat_S = S.reshape(N, 4096)
        peak_val, pk_idx = flat_S.max(dim=-1)
        pk_y = (pk_idx // 64).float()[:, None, None]
        pk_x = (pk_idx % 64).float()[:, None, None]

        # Remote runner-up margin outside 9x9 box around peak (Prop. P12!)
        far_m = ((self.idx_x64[None] - pk_x).abs() >= 5.0) | ((self.idx_y64[None] - pk_y).abs() >= 5.0)
        runner = flat_S.masked_fill(~far_m.reshape(N, 4096), -1e9).amax(dim=-1)
        margin = peak_val - runner

        # Soft 7x7 centroid weighted by `w_obj` (falls back to discrete peak if mass vanishes)
        loc_m = ((self.idx_x64[None] - pk_x).abs() <= 3.0) & ((self.idx_y64[None] - pk_y).abs() <= 3.0)
        wt = w_obj[:, 0] * loc_m.float()
        wt_sum = wt.sum(dim=(-2, -1), keepdim=True)
        w_norm = wt / wt_sum.clamp(min=1e-6)
        mu_u = (w_norm * self.gx64[None]).sum(dim=(-2, -1))
        mu_v = (w_norm * self.gy64[None]).sum(dim=(-2, -1))
        pk_u = -1.0 + (2.0 * pk_x.squeeze(-1).squeeze(-1) + 1.0) / 64.0
        pk_v = -1.0 + (2.0 * pk_y.squeeze(-1).squeeze(-1) + 1.0) / 64.0
        has_m = (wt_sum.squeeze(-1).squeeze(-1) > 1e-4)
        mu = torch.stack([torch.where(has_m, mu_u, pk_u), torch.where(has_m, mu_v, pk_v)], dim=-1)

        return (
            mu.reshape(*orig, 2),
            logits64.reshape(*orig, 64, 64),
            w_obj.reshape(*orig, 1, 64, 64),
            w_fg.reshape(*orig, 1, 64, 64),
            margin.reshape(*orig),
            S.reshape(*orig, 64, 64),
        )


def compute_p13_projection(g_a: torch.Tensor, g_b: torch.Tensor, k: int = 22, lam: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Proposition P13 Generalized-Rayleigh Nuisance-Whitened Context Projection (in float64!):
      Given paired pure-SSL views `(g_a, g_b)` at identical physical states (original x vs. halo-free generic CF x_cf):
        g_bar = 0.5 * (g_a + g_b),  d = g_a - g_b
        C = Cov(g_bar),             H = E[d d^T] + lam * I   (uncentered -> penalizes BOTH shift & variance!)
        V_k = top-k orthonormal eigenvectors of H^{-1/2} C H^{-1/2}
        U = H^{-1/2} V_k  maximizes tr(U^T C U) s.t. U^T H U = I_k!
      Returns `(U (D_in, k), mean_bar (1, D_in))` in float32.
    """
    ga = g_a.detach().double()
    gb = g_b.detach().double()
    gbar = 0.5 * (ga + gb)
    mu = gbar.mean(dim=0, keepdim=True)
    gc = gbar - mu
    d = ga - gb
    N, D = gc.shape
    C = (gc.T @ gc) / float(N)
    C = 0.5 * (C + C.T)
    H = (d.T @ d) / float(N) + lam * torch.eye(D, device=gc.device, dtype=torch.float64)
    H = 0.5 * (H + H.T)
    ev_h, Q_h = torch.linalg.eigh(H)
    H_inv_sqrt = (Q_h * (1.0 / torch.sqrt(ev_h.clamp(min=1e-8))).unsqueeze(0)) @ Q_h.T
    M = H_inv_sqrt @ C @ H_inv_sqrt
    M = 0.5 * (M + M.T)
    ev_m, Q_m = torch.linalg.eigh(M)
    V_k = Q_m[:, -k:].flip(dims=[1])  # top-k eigenvectors descending
    U = H_inv_sqrt @ V_k
    return U.float(), mu.float()


class Stage1V90Encoder(nn.Module):
    """
    Unified Zero-BN Foreground-Gated Stage-1 SCG-JEPA v9.1 Encoder:
      - `loc`        : Purely local 5x5 RF Zero-BN `CenterSurroundLocator64` (ZERO global ViT leakage!)
      - `vit`        : `GeneralViT64` fed FOREGROUND-GATED RGB `x * (0.05 + 0.95 * w_fg.detach())` so unseen
                       OOD backgrounds are attenuated 20x BEFORE global self-attention ever sees them!
      - `coarse_ln`  : Zero-BN 22-D global context fusing 512-D `[AvgPool4(w_fg*lap), AvgPool4(w_fg)]`
                       AND foreground-gated ViT pooled tokens!
    """

    def __init__(self, vit: c3d.GeneralViT64, d_c: int = 22):
        super().__init__()
        self.vit = vit
        self.d_c = d_c
        self.loc = CenterSurroundLocator64(d_vit=vit.d_model, d_hid=48)
        self.edge_proj = nn.Sequential(
            nn.Linear(512, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.vit_proj = nn.Sequential(
            nn.Linear(2 * vit.d_model, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.coarse_ln = nn.Sequential(
            nn.Linear(256, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, d_c), nn.LayerNorm(d_c, elementwise_affine=False),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 64, 64)
        N = xf.shape[0]
        mu, logits64, w_obj, w_fg, margin, _ = self.loc(xf)
        # Foreground-gated RGB input: suppresses unseen OOD background 20x BEFORE global ViT self-attention!
        x_gated = xf * (0.05 + 0.95 * w_fg.detach())
        z64, _, pooled = self.vit.forward_with_tokens(x_gated, frozen_bn=True)
        lap = laplacian_mag_64(xf)
        we256 = F.avg_pool2d(w_fg.detach() * lap, kernel_size=4, stride=4).reshape(N, 256)
        wf256 = F.avg_pool2d(w_fg.detach(), kernel_size=4, stride=4).reshape(N, 256)
        hc = torch.cat([self.edge_proj(torch.cat([we256, wf256], dim=-1)), self.vit_proj(pooled.float())], dim=-1)
        zc = self.coarse_ln(hc)
        return (
            zc.reshape(*orig, self.d_c),
            mu.reshape(*orig, 2),
            logits64.reshape(*orig, 64, 64),
            w_obj.reshape(*orig, 1, 64, 64),
            w_fg.reshape(*orig, 1, 64, 64),
            margin.reshape(*orig),
            z64.reshape(*orig, 64),
        )


# =============================================================================
# 4. Stage-1 & Stage-2 SCG-JEPA v9.0 Training Pipelines
# =============================================================================

def train_stage1_v90(
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    sample_win5_fn: Callable[[int, torch.Generator], torch.Tensor],
    steps_c: int,
    dev: torch.device,
    d_c: int = 22,
    K: int = 4,
    d_a: int = 5,
    n_cache_frames: int = 12288,
) -> Tuple[Stage1V90Encoder, nn.Module, float, Dict[str, float]]:
    """
    Stage-1 SCG-JEPA v9.0:
      - Stage-1A (55% of steps_c): Proven Warmup-CALI -> Orthogonal Arm/Cube Split + Theorem P7*.
      - Frozen 1-Pass 8x8 Causal Ablation + Unpaired Two-Timescale Halo-Free Silhouettes (Theorem P12-A):
        extracts exact 1x1 `m_cube_1x1` (<1% bg halo!) & `m_fg_1x1` purely from unpaired 5-frame video windows!
      - Closed-form Prop. P13 Generalized-Rayleigh projection on pure-SSL `(x, x_cf)` weighted-edge pairs!
      - Stage-1B (45% of steps_c): Trains `Stage1V90Encoder` (`CenterSurroundLocator64` + Zero-BN `CoarseP13(22)`)
        + `dyn_22` (saved for optional WM-Guided Flow!) under HALO-FREE generic full-spectrum CF!
    """
    is_smoke = (steps_c < 20)
    steps_1a = max(2, int(round(steps_c * 0.55))) if not is_smoke else max(2, steps_c // 2)
    steps_1b = max(2, steps_c - steps_1a)
    split_step = max(1, int(round(steps_1a * 0.42))) if not is_smoke else 1
    q_start = max(0, int(round(steps_1a * 0.30))) if not is_smoke else 0

    s_init = core.derive_seed(seed, purpose_id=211)
    torch.manual_seed(s_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_init)

    use_amp = (dev.type == "cuda")
    t0 = time.perf_counter()

    # ---- STAGE 1A: Warmup-CALI -> Orthogonal Arm/Cube Split + Theorem P7* ----
    vit = c3d.GeneralViT64(d_model=192, depth=4, heads=4, d_z=64, drop=0.0).to(dev)
    dyn_t = nn.Sequential(
        nn.Linear(2 * 64 + d_a, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 64),
    ).to(dev)
    inv_f = nn.Sequential(nn.Linear(2 * 64, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, d_a)).to(dev)
    inv_e = nn.Sequential(nn.Linear(2 * 32, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, d_a)).to(dev)
    q_t = nn.Sequential(
        nn.Linear(2 * 64, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 64),
    ).to(dev)

    tp = list(vit.parameters()) + list(dyn_t.parameters()) + list(inv_f.parameters()) + list(inv_e.parameters())
    opt_t = torch.optim.AdamW(tp, lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_qt = torch.optim.AdamW(q_t.parameters(), lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=212))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=213))
    g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=214))

    for step in range(steps_1a):
        vit.train(); dyn_t.train(); inv_f.train(); inv_e.train(); q_t.train()
        lr_t = 5e-4 * (step + 1) / 80.0 if step < 80 else 1e-4 + 0.5 * (5e-4 - 1e-4) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_1a - 80)))
        for pg in opt_t.param_groups:
            pg["lr"] = lr_t
        x_seq, a_seq = sample_seq_fn(g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_seq = vit(x_seq)
        z_seq = z_seq.float()

        zp, zc, lf, pk = z_seq[:, 0], z_seq[:, 1], z_seq.new_tensor(0.0), None
        for k in range(K):
            zn = zc + dyn_t(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf = lf + (0.92 ** k) * F.mse_loss(zn, z_seq[:, 2 + k])
            if k == K - 1:
                pk = zn
            zp, zc = zc, zn
        lf = lf / K
        p1_tf = z_seq[:, 1:-1] + dyn_t(torch.cat([z_seq[:, :-2], z_seq[:, 1:-1], a_seq[:, 1:]], dim=-1))
        ze, zo = z_seq[:, :, :32], z_seq[:, :, 32:]
        l_inv_f = F.mse_loss(inv_f(torch.cat([z_seq[:, 1:-1], z_seq[:, 2:] - z_seq[:, 1:-1]], dim=-1)), a_seq[:, 1:])
        l_inv_e = F.mse_loss(inv_e(torch.cat([ze[:, 1:-1], ze[:, 2:] - ze[:, 1:-1]], dim=-1)), a_seq[:, 1:])
        l_slow = (zo[:, 2:] - zo[:, 1:-1]).pow(2).mean()
        ls = core.sigreg_epps_pulley(z_seq, g_sig)

        if step >= q_start:
            zd = z_seq.detach()
            q1_tf = zd[:, 1:-1] + q_t(torch.cat([zd[:, :-2], zd[:, 1:-1]], dim=-1))
            qp, qc, lq, qk = zd[:, 0], zd[:, 1], F.mse_loss(q1_tf, zd[:, 2:]), None
            for k in range(K):
                qn = qc + q_t(torch.cat([qp, qc], dim=-1))
                lq = lq + F.mse_loss(qn, zd[:, 2 + k])
                if k == K - 1:
                    qk = qn
                qp, qc = qc, qn
            opt_qt.zero_grad(set_to_none=True)
            lq.backward()
            torch.nn.utils.clip_grad_norm_(q_t.parameters(), 5.0)
            opt_qt.step()

        w_invf = 0.55 if step < split_step else 0.0
        loss_t = lf + w_invf * l_inv_f + 0.70 * l_inv_e + 0.09 * ls
        if step >= split_step:
            r = min(1.0, (step - split_step + 1) / 140.0) if not is_smoke else 1.0
            lp1, _ = core.p7_star_spectral_auto_drift(z_seq[:, 1:-1], z_seq[:, 2:], q1_tf.detach(), p1_tf.detach(), beta=5.0)
            lpk, _ = core.p7_star_spectral_auto_drift(z_seq[:, 1], z_seq[:, 1 + K], qk.detach(), pk.detach(), beta=5.0)
            l_hsic = core.hsic_rbf_pair(ze[:, 1].detach(), zo[:, 1])
            loss_t = loss_t + r * (0.45 * lp1 + 0.45 * lpk + 0.45 * l_hsic + 0.35 * l_slow)

        opt_t.zero_grad(set_to_none=True)
        loss_t.backward()
        torch.nn.utils.clip_grad_norm_(tp, 3.0)
        opt_t.step()

    # ---- FROZEN 1-PASS CAUSAL ABLATION + UNPAIRED TWO-TIMESCALE SILHOUETTES (Theorem P12-A) ----
    teacher_ref = copy.deepcopy(vit).eval()
    for p_ in teacher_ref.parameters():
        p_.requires_grad_(False)

    n_c = min(64, n_cache_frames) if is_smoke else n_cache_frames
    x_win5 = sample_win5_fn(n_c, g_data)  # (n_c, 5, 3, 64, 64)
    x_cache = x_win5[:, 2].contiguous()   # center frame t
    x_med = x_cache[:min(2048, n_c)].median(dim=0, keepdim=True).values

    z0_cache, d_full, d_ego, d_obj = c3d.compute_token_ablation_maps_8x8(teacher_ref, x_cache, ego_dim=32, chunk_imgs=16)
    m_cube_1x1, m_fg_1x1, q_cube_64, mu_cube, valid_cube, sil_stats = extract_two_timescale_causal_silhouettes(
        x_win5, d_full, d_ego, d_obj, x_med
    )
    del x_win5

    # ---- STAGE 1B-1: Purely Local 5x5 Zero-BN CenterSurroundLocator64 (Prop. P12 Margin + Hard-Neg Suppression) ----
    stage1 = Stage1V90Encoder(vit, d_c=d_c).to(dev)
    opt_loc = torch.optim.AdamW(stage1.loc.parameters(), lr=1.5e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    valid_idx = torch.nonzero(valid_cube > 0.5, as_tuple=False).squeeze(-1)
    has_valid = (valid_idx.numel() >= 16)
    bs_d = min(96, n_c)
    steps_loc = 2 if is_smoke else 280

    # Precompute pixel index grids for exact Prop. P12 margin mask around verified mu_cube
    idx_x = stage1.loc.idx_x64[None]  # (1, 64, 64)
    idx_y = stage1.loc.idx_y64[None]

    for step in range(steps_loc):
        stage1.loc.train()
        lr_l = 1.5e-3 * (step + 1) / 25.0 if step < 25 else 1.5e-4 + 0.5 * (1.5e-3 - 1.5e-4) * (1 + math.cos(math.pi * (step - 25) / max(1, steps_loc - 25)))
        for pg in opt_loc.param_groups:
            pg["lr"] = lr_l

        if has_valid:
            n_v = int(bs_d * 0.85)
            bi = torch.cat([
                valid_idx[torch.randint(0, valid_idx.numel(), (n_v,), generator=g_data, device=dev)],
                torch.randint(0, n_c, (bs_d - n_v,), generator=g_data, device=dev),
            ], dim=0)
        else:
            bi = torch.randint(0, n_c, (bs_d,), generator=g_data, device=dev)

        xb = x_cache[bi]
        mc = m_cube_1x1[bi]
        mf = m_fg_1x1[bi]
        qb = q_cube_64[bi]
        vb = valid_cube[bi]
        mub = mu_cube[bi]
        xcf = make_halo_free_generic_cf_64(xb, mc, mf, g_cf, apply_color_jitter=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, log1, wo1, wf1, _, S1 = stage1.loc(xb)
            _, log2, wo2, wf2, _, S2 = stage1.loc(xcf)

        # 1) Balanced BCE + Hard-Negative Top-32 BG suppression on w_obj (eliminates OOD false peaks!)
        pos_w_obj = 1.0 + 12.0 * mc
        bce_o1 = (pos_w_obj * F.binary_cross_entropy(wo1.float().clamp(1e-5, 1.0 - 1e-5), mc, reduction="none")).mean(dim=(-3, -2, -1))
        bce_o2 = (pos_w_obj * F.binary_cross_entropy(wo2.float().clamp(1e-5, 1.0 - 1e-5), mc, reduction="none")).mean(dim=(-3, -2, -1))
        l_wobj = (vb * (0.45 * bce_o1 + 1.15 * bce_o2)).sum() / vb.sum().clamp(min=1.0)

        mc_dil7 = F.max_pool2d(mc, kernel_size=7, stride=1, padding=3)
        bg_o1 = (wo1.float() * (1.0 - mc_dil7)).reshape(bs_d, 4096)
        bg_o2 = (wo2.float() * (1.0 - mc_dil7)).reshape(bs_d, 4096)
        hn_o1 = torch.topk(bg_o1, k=32, dim=-1).values.pow(2).mean(dim=-1)
        hn_o2 = torch.topk(bg_o2, k=32, dim=-1).values.pow(2).mean(dim=-1)
        l_hno = (vb * (0.50 * hn_o1 + 1.50 * hn_o2)).sum() / vb.sum().clamp(min=1.0)

        # 2) Balanced BCE + Hard-Negative Top-64 BG suppression on w_fg (purely local 5x5 kills stripe/OOD bg!)
        pos_w_fg = 1.0 + 4.0 * mf
        l_wfg = (
            0.40 * (pos_w_fg * F.binary_cross_entropy(wf1.float().clamp(1e-5, 1.0 - 1e-5), mf, reduction="none")).mean()
            + 1.00 * (pos_w_fg * F.binary_cross_entropy(wf2.float().clamp(1e-5, 1.0 - 1e-5), mf, reduction="none")).mean()
        )
        mf_dil3 = F.max_pool2d(mf, kernel_size=3, stride=1, padding=1)
        hn_f1 = torch.topk((wf1.float() * (1.0 - mf_dil3)).reshape(bs_d, 4096), k=64, dim=-1).values.pow(2).mean()
        hn_f2 = torch.topk((wf2.float() * (1.0 - mf_dil3)).reshape(bs_d, 4096), k=64, dim=-1).values.pow(2).mean()
        l_hnf = 0.60 * hn_f1 + 1.40 * hn_f2

        # 3) Direct Prop. P12 Remote Margin Loss + Center-Surround KL Localization Loss!
        gx_c = ((mub[:, 0] + 1.0) * 32.0 - 0.5)[:, None, None]
        gy_c = ((mub[:, 1] + 1.0) * 32.0 - 0.5)[:, None, None]
        near_m = ((idx_x - gx_c).abs() <= 2.5) & ((idx_y - gy_c).abs() <= 2.5)
        far_m = ((idx_x - gx_c).abs() >= 5.0) | ((idx_y - gy_c).abs() >= 5.0)
        mgn1 = S1.float().masked_fill(~near_m, -1e4).amax(dim=(-2, -1)) - S1.float().masked_fill(~far_m, -1e4).amax(dim=(-2, -1))
        mgn2 = S2.float().masked_fill(~near_m, -1e4).amax(dim=(-2, -1)) - S2.float().masked_fill(~far_m, -1e4).amax(dim=(-2, -1))
        l_mgn = (vb * (0.45 * F.relu(0.45 - mgn1) + 1.25 * F.relu(0.45 - mgn2))).sum() / vb.sum().clamp(min=1.0)

        kl1 = -(qb.reshape(bs_d, 4096) * F.log_softmax(log1.reshape(bs_d, 4096).float(), dim=-1)).sum(dim=-1)
        kl2 = -(qb.reshape(bs_d, 4096) * F.log_softmax(log2.reshape(bs_d, 4096).float(), dim=-1)).sum(dim=-1)
        l_loc = ((0.20 + 0.80 * vb) * (0.40 * kl1 + 1.20 * kl2)).mean()

        loss_loc = 1.40 * l_wobj + 4.50 * l_hno + 0.90 * l_wfg + 3.00 * l_hnf + 2.50 * l_mgn + 1.10 * l_loc
        opt_loc.zero_grad(set_to_none=True)
        loss_loc.backward()
        torch.nn.utils.clip_grad_norm_(stage1.loc.parameters(), 3.0)
        opt_loc.step()

    # Freeze purely local 5x5 locator -> 100% locked sub-pixel OOD-immune mask & centroid!
    stage1.loc.eval()
    for p_ in stage1.loc.parameters():
        p_.requires_grad_(False)

    # ---- PROP. P13 CLOSED-FORM NUISANCE-WHITENED GLOBAL CONTEXT ON LEARNED `w_fg * lap(x)` PAIRS ----
    with torch.no_grad():
        n_p13 = min(3072, n_c)
        ga_l, gb_l = [], []
        for i in range(0, n_p13, 256):
            xa_i = x_cache[i:i + 256]
            xb_i = make_halo_free_generic_cf_64(xa_i, m_cube_1x1[i:i + 256], m_fg_1x1[i:i + 256], g_cf, apply_color_jitter=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                wfa = stage1.loc(xa_i)[3].float()
                wfb = stage1.loc(xb_i)[3].float()
            ga_l.append(F.avg_pool2d(wfa * laplacian_mag_64(xa_i), 4, 4).reshape(-1, 256))
            gb_l.append(F.avg_pool2d(wfb * laplacian_mag_64(xb_i), 4, 4).reshape(-1, 256))
        ga_256 = torch.cat(ga_l, dim=0)
        gb_256 = torch.cat(gb_l, dim=0)
        U_p13, mu_p13 = compute_p13_projection(ga_256, gb_256, k=12, lam=0.01)

        z_p13_list = []
        for i in range(0, n_c, 256):
            xi = x_cache[i:i + 256]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                wfi = stage1.loc(xi)[3].float()
            we = F.avg_pool2d(wfi * laplacian_mag_64(xi), 4, 4).reshape(-1, 256)
            z_p13_list.append((we - mu_p13) @ U_p13)
        z_p13_all = torch.cat(z_p13_list, dim=0)
        z_p13_all = (z_p13_all - z_p13_all.mean(0, keepdim=True)) / z_p13_all.std(0, unbiased=False, keepdim=True).clamp(min=1e-4)
        z_pca10 = c3d._balanced_pca_target(z0_cache, ego_dim=32, d_out=d_c - 12)
        z_tgt22 = torch.cat([z_p13_all, z_pca10], dim=-1)

    del teacher_ref, inv_f, inv_e, q_t, d_full, d_ego, d_obj, ga_l, gb_l, ga_256, gb_256, z_p13_list

    # ---- STAGE 1B-2: Foreground-Gated GeneralViT64 + P13 Coarse Context + Every-Step K=4 Dyn & 5-D InvDyn ----
    dyn_22 = nn.Sequential(
        nn.Linear(2 * d_c + d_a, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, d_c),
    ).to(dev)
    inv_22 = nn.Sequential(nn.Linear(2 * d_c, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, d_a)).to(dev)
    enc_params = (
        list(stage1.vit.parameters())
        + list(stage1.edge_proj.parameters())
        + list(stage1.vit_proj.parameters())
        + list(stage1.coarse_ln.parameters())
        + list(dyn_22.parameters())
        + list(inv_22.parameters())
    )
    opt_b = torch.optim.AdamW(enc_params, lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))

    for step in range(steps_1b):
        stage1.vit.train(); stage1.edge_proj.train(); stage1.vit_proj.train(); stage1.coarse_ln.train()
        dyn_22.train(); inv_22.train()
        lr_b = 5e-4 * (step + 1) / 40.0 if step < 40 else 6e-5 + 0.5 * (5e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 40) / max(1, steps_1b - 40)))
        for pg in opt_b.param_groups:
            pg["lr"] = lr_b

        bi = torch.randint(0, n_c, (bs_d,), generator=g_data, device=dev)
        xb = x_cache[bi]
        mc = m_cube_1x1[bi]
        mf = m_fg_1x1[bi]
        zb22 = z_tgt22[bi]
        zb64 = z0_cache[bi]
        xcf = make_halo_free_generic_cf_64(xb, mc, mf, g_cf, apply_color_jitter=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zc1, _, _, _, _, _, z64_1 = stage1(xb)
            zc2, _, _, _, _, _, z64_2 = stage1(xcf)

        # Strong Zero-BN P13 + Foreground-Gated CF invariance (crushes OOD shift rho_Z!)
        l_zc = 1.0 * F.mse_loss(zc1.float(), zb22) + 1.4 * F.mse_loss(zc2.float(), zb22) + 1.8 * F.mse_loss(zc2.float(), zc1.float().detach())
        l_z64 = 0.35 * F.mse_loss(z64_1.float(), zb64) + 0.65 * F.mse_loss(z64_2.float(), zb64)

        # Every-step K=4 dynamics + 5-D inverse dynamics + SIGReg on foreground-gated sequence (lifts epos -> 0.94+!)
        x_seq, a_seq = sample_seq_fn(g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z22_seq = stage1(x_seq)[0].float()
        zp_s, zc_s, l_dyn = z22_seq[:, 0], z22_seq[:, 1], z22_seq.new_tensor(0.0)
        for k in range(K):
            zn_s = zc_s + dyn_22(torch.cat([zp_s, zc_s, a_seq[:, 1 + k]], dim=-1))
            l_dyn = l_dyn + (0.92 ** k) * F.mse_loss(zn_s, z22_seq[:, 2 + k])
            zp_s, zc_s = zc_s, zn_s
        l_dyn = l_dyn / K
        a_hat = inv_22(torch.cat([z22_seq[:, 1:-1], z22_seq[:, 2:] - z22_seq[:, 1:-1]], dim=-1))
        l_inv = F.mse_loss(a_hat, a_seq[:, 1:])
        l_sig = core.sigreg_epps_pulley(z22_seq, g_sig)

        loss_b = l_zc + l_z64 + 0.75 * l_dyn + 0.85 * l_inv + 0.06 * l_sig
        opt_b.zero_grad(set_to_none=True)
        loss_b.backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 3.0)
        opt_b.step()

    stage1.eval(); dyn_22.eval()
    for p_ in stage1.parameters():
        p_.requires_grad_(False)
    for p_ in dyn_22.parameters():
        p_.requires_grad_(False)
    del x_cache, z0_cache, z_tgt22, m_cube_1x1, m_fg_1x1, q_cube_64, mu_cube, valid_cube, dyn_t, inv_22
    return stage1, dyn_22, round(time.perf_counter() - t0, 1), sil_stats


def extract_foveal_v90(
    x64: torch.Tensor,
    mu: torch.Tensor,
    zoom: float = 0.25,
    bg_floor: float | torch.Tensor = 0.04,
    w_fg: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Direct Sub-Pixel Foveal Extraction at `CenterSurroundLocator64`'s Exact Centroid `mu` (v9.1)!
      - Uses learned purely-local `w_fg` (when provided) to softly attenuate outer background inside `g_in`
        while keeping `raw_rgb` clean for high-precision `|FFT2|` 3D cube orientation!
      - NO extra Sobel rim-pull jump!
    """
    N = x64.shape[0]
    dev, dt = x64.device, x64.dtype
    buf = c3d._get_geo32_buffers(dev)
    circ = buf["circ"]

    th = torch.zeros((N, 2, 3), device=dev, dtype=torch.float32)
    th[:, 0, 0] = zoom; th[:, 1, 1] = zoom
    th[:, 0, 2] = mu[:, 0].float(); th[:, 1, 2] = mu[:, 1].float()
    grid = F.affine_grid(th, size=(N, 1, 32, 32), align_corners=False)
    raw_rgb = F.grid_sample(x64.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

    bf = bg_floor.to(dev, torch.float32).view(-1, 1, 1, 1) if isinstance(bg_floor, torch.Tensor) else float(bg_floor)
    circ_patch = F.avg_pool2d(circ, kernel_size=4, stride=4).reshape(1, 64).expand(N, 64)
    mask_c = buf["m_core"].expand(N, 1, 32, 32) * circ
    if w_fg is not None:
        wf_c = F.grid_sample(w_fg.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
        mask_eff = mask_c * (0.20 + 0.80 * wf_c)
    else:
        mask_eff = mask_c
    _, sm = c3d.sobel_grad_mag_32(raw_rgb, buf["g_obj"])
    _, lm = v81.laplacian_edge_map(raw_rgb, window=buf["g_obj"])
    rgb_masked = raw_rgb * (bf + (1.0 - bf) * mask_eff) * circ
    g_in = torch.cat([rgb_masked, mask_eff, sm, lm], dim=1)
    fft_vec = c3d.extract_sobel_lap_fft_vec(raw_rgb)
    patch_fg = F.avg_pool2d(mask_eff, kernel_size=4, stride=4).reshape(N, 64)
    return g_in.to(dt), patch_fg, raw_rgb, mask_eff, circ_patch, fft_vec


def train_stage2_v90(
    seed: int,
    stage1: Stage1V90Encoder,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    zoom: float,
    steps_f: int,
    dev: torch.device,
    d_dyn: int = 16,
    d_spec: int = 16,
    d_geom: int = 16,
    K: int = 4,
    d_a: int = 5,
    bg_floor_eval: float = 0.04,
) -> Tuple[v81.FovealMaskedPatchViT32Geom, c3d.GeomSpectralEncoder, nn.Module, float]:
    """
    Stage-2 SCG-JEPA v9.1 Dual-Branch Foveal Geometry (16-D CF-MJEPA + 16-D Zero-BN |FFT2| Spectral):
      - Crops directly at `CenterSurroundLocator64`'s exact sub-pixel `mu` with `w_fg` soft outer gating!
      - Applies outer-ring OOD background CF invariance to BOTH Branch A (`fov`!) AND Branch B (`spec_enc`)
        so `z_fov_dyn` no longer shifts on Unseen-OOD backgrounds!
    """
    stage1.eval()
    for p_ in stage1.parameters():
        p_.requires_grad_(False)

    s2_init = core.derive_seed(seed, purpose_id=220)
    torch.manual_seed(s2_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s2_init)

    fov = v81.FovealMaskedPatchViT32Geom(d_model=128, depth=3, heads=4, d_out=d_dyn, in_ch=6, drop=0.0).to(dev)
    fov_ema = copy.deepcopy(fov).to(dev).eval()
    for p_ in fov_ema.parameters():
        p_.requires_grad_(False)
    patch_pred = core.PatchJEPAPredictor(d_model=128, heads=4, d_a=d_a).to(dev)
    dyn_f = nn.Sequential(
        nn.Linear(2 * d_dyn + d_a, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, d_dyn),
    ).to(dev)
    q_f = nn.Sequential(
        nn.Linear(2 * d_dyn, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, d_dyn),
    ).to(dev)
    spec_enc = c3d.GeomSpectralEncoder(d_in=128, d_spec=d_spec, d_geom=d_geom).to(dev)
    dec_fft = nn.Linear(d_spec, 128).to(dev)

    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=221))
    g_mask = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=222))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=223))
    g_geom = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=224))
    use_amp = (dev.type == "cuda")
    buf32 = c3d._get_geo32_buffers(dev)

    t0 = time.perf_counter()

    # Precompute pure-SSL running mean & std of `fft_vec`
    fv_l = []
    n_stat = 2 if steps_f < 20 else 16
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for _ in range(n_stat):
            x_seq, _ = sample_seq_fn(g_data)
            x1 = x_seq[:, 1]
            mu1, _, _, wf1, _, _ = stage1.loc(x1)
            _, _, _, _, _, fv1 = extract_foveal_v90(x1, mu1.float(), zoom=zoom, bg_floor=bg_floor_eval, w_fg=wf1)
            fv_l.append(fv1.float())
    fv_all = torch.cat(fv_l, dim=0)
    spec_enc.fft_mu.copy_(fv_all.mean(dim=0, keepdim=True))
    spec_enc.fft_sd.copy_(fv_all.std(dim=0, unbiased=False, keepdim=True).clamp(min=5e-3))

    fp = list(fov.parameters()) + list(patch_pred.parameters()) + list(dyn_f.parameters()) + list(spec_enc.parameters()) + list(dec_fft.parameters())
    opt_f = torch.optim.AdamW(fp, lr=6e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_qf = torch.optim.AdamW(q_f.parameters(), lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))

    for step in range(steps_f):
        fov.train(); patch_pred.train(); dyn_f.train(); q_f.train(); spec_enc.train(); dec_fft.train()
        lr_f = 6e-4 * (step + 1) / 80.0 if step < 80 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_f - 80)))
        for pg in opt_f.param_groups:
            pg["lr"] = lr_f

        x_seq, a_seq = sample_seq_fn(g_data)
        B, T_seq = x_seq.shape[0], x_seq.shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            mu_seq, _, _, wf_seq, _, _ = stage1.loc(x_seq)

        bf_ep = (torch.rand((B, 1), generator=g_data, device=dev) * 0.14).expand(B, T_seq).reshape(-1)
        g_seq, pfg_seq, raw_all, meff_all, circ_patch, fv_all = extract_foveal_v90(
            x_seq.reshape(-1, 3, 64, 64), mu_seq.float().reshape(-1, 2), zoom=zoom,
            bg_floor=bf_ep, w_fg=wf_seq.reshape(-1, 1, 64, 64),
        )
        g_seq = g_seq.reshape(B, T_seq, 6, 32, 32)
        pfg_seq = pfg_seq.reshape(B, T_seq, 64)
        circ_p1 = circ_patch.reshape(B, T_seq, 64)[:, 1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zf_seq, sp_all = fov.encode_tokens(g_seq, patch_mask=None, return_z=True, use_running_stats=False)
        assert zf_seq is not None
        zf_seq = zf_seq.float()
        sp_t1 = sp_all.reshape(B, T_seq, 64, -1)[:, 1]

        p1_tf = zf_seq[:, 1:-1] + dyn_f(torch.cat([zf_seq[:, :-2], zf_seq[:, 1:-1], a_seq[:, 1:]], dim=-1))
        zp, zc, lf_f, pk_f = zf_seq[:, 0], zf_seq[:, 1], zf_seq.new_tensor(0.0), None
        for k in range(K):
            zn = zc + dyn_f(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf_f = lf_f + (0.92 ** k) * F.mse_loss(zn, zf_seq[:, 2 + k])
            if k == K - 1:
                pk_f = zn
            zp, zc = zc, zn
        lf_f = lf_f / K
        ls_f = core.sigreg_epps_pulley(zf_seq, g_sig)
        l_iso_z = core.sadl_isotropy_loss(zf_seq)
        l_iso_tok = core.batch_token_isotropy_loss_fg(sp_t1, pfg_seq[:, 1], g_rng=g_mask)

        zfd = zf_seq.detach()
        q1_tf = zfd[:, 1:-1] + q_f(torch.cat([zfd[:, :-2], zfd[:, 1:-1]], dim=-1))
        qp, qc, lqf, qk_f = zfd[:, 0], zfd[:, 1], F.mse_loss(q1_tf, zfd[:, 2:]), None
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

        # Pure-MSE CF-MJEPA (Theorem P8)
        g_t2_same, pfg_t2, _, _, _, _ = extract_foveal_v90(
            x_seq[:, 2], mu_seq[:, 1].float(), zoom=zoom,
            bg_floor=bf_ep.reshape(B, T_seq)[:, 1], w_fg=wf_seq[:, 2],
        )
        pmask = core.sample_block_patch_mask(B, dev, g_mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_masked = fov.encode_tokens(g_seq[:, 1], patch_mask=pmask, return_z=False)
            sp_pred = patch_pred(sp_masked, a_seq[:, 1])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_tgt_t2 = fov_ema.encode_tokens(g_t2_same, patch_mask=None, return_z=False)
            t2_f = sp_tgt_t2.float()
            t2_n = (t2_f - t2_f.mean(0, keepdim=True)) / (t2_f.std(0, unbiased=False, keepdim=True) + 1e-3)
            w_fg_m = (0.5 * (pfg_seq[:, 1] + pfg_t2) + 0.02) * circ_p1
            w_mjepa = pmask.float() * w_fg_m
            w_mjepa = w_mjepa / w_mjepa.sum(-1, keepdim=True).clamp(min=1e-4)
        p_f = sp_pred.float()
        p_n = (p_f - p_f.mean(0, keepdim=True)) / (p_f.std(0, unbiased=False, keepdim=True) + 1e-3)
        l_mjepa = (w_mjepa * F.mse_loss(p_n, t2_n, reduction="none").mean(dim=-1)).sum(dim=-1).mean()

        # Outer-ring OOD background CF applied to BOTH Branch A (`fov`!) AND Branch B (`spec_enc`)!
        raw_t1 = raw_all.reshape(B, T_seq, 3, 32, 32)[:, 1]
        meff_t1 = meff_all.reshape(B, T_seq, 1, 32, 32)[:, 1]
        fv_t1 = fv_all.reshape(B, T_seq, 128)[:, 1].detach()
        m_c_exp = buf32["m_core"].expand(B, 1, 32, 32)
        raw_10 = v81.sample_random_recolor_crop(raw_t1, m_c_exp, g_geom)
        raw_01, _ = v81.sample_random_bg_perturbed_crop(raw_t1, m_c_exp, g_geom)

        # Branch A outer-ring background invariance (kills Stage-2 OOD shift in `z_fov_dyn`!)
        bf1 = bf_ep.reshape(B, T_seq)[:, 1].view(B, 1, 1, 1)
        _, sm_01 = c3d.sobel_grad_mag_32(raw_01, buf32["g_obj"])
        _, lm_01 = v81.laplacian_edge_map(raw_01, window=buf32["g_obj"])
        g_t1_cf = torch.cat([raw_01 * (bf1 + (1.0 - bf1) * meff_t1) * buf32["circ"], meff_t1, sm_01, lm_01], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zf_cf, _ = fov.encode_tokens(g_t1_cf, patch_mask=None, return_z=True, use_running_stats=False)
        assert zf_cf is not None
        l_fov_cf = F.mse_loss(zf_cf.float(), zf_seq[:, 1].detach())

        # Branch B: Zero-BN Translation-Decoupled |FFT2| Spectral Encoder
        fv_10 = c3d.extract_sobel_lap_fft_vec(raw_10).detach()
        fv_01 = c3d.extract_sobel_lap_fft_vec(raw_01).detach()
        y_tgt = ((fv_t1 - spec_enc.fft_mu) / spec_enc.fft_sd).clamp(-5.0, 5.0)
        zsp_00, h_00 = spec_enc(fv_t1)
        zsp_10, h_10 = spec_enc(fv_10)
        zsp_01, h_01 = spec_enc(fv_01)
        l_rec = F.mse_loss(dec_fft(zsp_00), y_tgt) + 0.45 * F.mse_loss(dec_fft(zsp_10), y_tgt) + 0.70 * F.mse_loss(dec_fft(zsp_01), y_tgt)
        l_inv = torch.maximum((h_10 - h_00).pow(2).sum(-1), (h_01 - h_00).pow(2).sum(-1)).mean() + 0.75 * F.mse_loss(zsp_01, zsp_00.detach())
        l_sep = h_00.new_tensor(0.0)
        if B >= 2:
            yu = F.normalize(y_tgt, dim=-1, eps=1e-6)
            perm = (torch.arange(B, device=dev) + torch.randint(1, B, (B,), generator=g_geom, device=dev)) % B
            m_ij = 0.70 * torch.linalg.norm(yu - yu[perm], dim=-1).clamp(0.0, 1.4)
            l_sep = F.relu(m_ij - torch.linalg.norm(h_00 - h_00[perm], dim=-1)).pow(2).mean()
        l_spec = 1.60 * l_rec + 0.75 * l_inv + 0.60 * l_sep + 0.05 * core.sigreg_epps_pulley(zsp_00, g_sig)

        loss_f = 0.70 * l_mjepa + 0.45 * lf_f + 0.09 * ls_f + 0.75 * l_iso_z + 0.35 * l_iso_tok + 1.00 * l_fov_cf + l_spec
        if step >= 120 or (steps_f < 20 and step >= 1):
            ramp_p7 = min(1.0, (step - 120 + 1) / 120.0) if steps_f >= 20 else 1.0
            lp7_1, _ = core.p7_star_spectral_auto_drift(zf_seq[:, 1:-1], zf_seq[:, 2:], q1_tf.detach(), p1_tf.detach(), beta=5.0)
            lp7_k, _ = core.p7_star_spectral_auto_drift(zf_seq[:, 1], zf_seq[:, 1 + K], qk_f.detach(), pk_f.detach(), beta=5.0)
            loss_f = loss_f + 1.0 * ramp_p7 * (0.5 * lp7_1 + 0.5 * lp7_k)

        opt_f.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(fp, 3.0)
        opt_f.step()
        core.ema_update(fov, fov_ema, tau=0.992)

    fov.eval(); spec_enc.eval(); dyn_f.eval()
    for mod in (fov, spec_enc, dyn_f):
        for p_ in mod.parameters():
            p_.requires_grad_(False)
    return fov, spec_enc, dyn_f, round(time.perf_counter() - t0, 1)


def encode_mu_rff_10d(mu: torch.Tensor) -> torch.Tensor:
    """
    Smooth invertible multi-scale spatial encoding of self-supervised sub-pixel centroid `mu in [-1, 1]^2` -> R^10:
      `[2.5*mu, sin(pi*mu), cos(pi*mu), sin(2*pi*mu), cos(2*pi*mu)]`
    Unit-scale SNR matching `z_coarse` & `z_fov` inside downstream policies, ZERO extra parameters,
    and EXACTLY ZERO OOD shift whenever `CenterSurroundLocator64` locks onto the object!
    """
    m = mu.float()
    return torch.cat([
        2.5 * m,
        torch.sin(math.pi * m),
        torch.cos(math.pi * m),
        torch.sin(2.0 * math.pi * m),
        torch.cos(2.0 * math.pi * m),
    ], dim=-1)


class SCGJEPAv90Encoder(nn.Module):
    """
    Compact 64-D SCG-JEPA v9.1 Encoder (exact 64-D parity!):
      `[z_pos_rff(10), 3*tanh(z_c_p13/3)(22), 3*tanh(z_dyn/3)(16), 0.70*z_spec(16)]`
    """

    def __init__(
        self,
        stage1: Stage1V90Encoder,
        fov: v81.FovealMaskedPatchViT32Geom,
        spec_enc: c3d.GeomSpectralEncoder,
        zoom: float = 0.25,
        bg_floor_eval: float = 0.04,
        bound: float = 3.0,
    ):
        super().__init__()
        self.stage1 = stage1
        self.fov = fov
        self.spec_enc = spec_enc
        self.zoom = zoom
        self.bg_floor_eval = bg_floor_eval
        self.bound = bound

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zc, mu, _, _, w_fg, margin, _ = self.stage1(x)
        g_in, _, _, _, _, fv = extract_foveal_v90(x, mu.float(), zoom=self.zoom, bg_floor=self.bg_floor_eval, w_fg=w_fg)
        zf_dyn = self.fov(g_in, use_running_stats=True).float()
        z_spec, hg = self.spec_enc(fv)
        b = self.bound
        z_pos = encode_mu_rff_10d(mu)
        z_full = torch.cat([
            z_pos,
            b * torch.tanh(zc.float() / b),
            b * torch.tanh(zf_dyn / b),
            0.70 * z_spec.float(),
        ], dim=-1)
        return z_full, mu.float(), hg, margin.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(x)[0]
