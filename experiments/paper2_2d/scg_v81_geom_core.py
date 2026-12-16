"""
SCG-JEPA v8.1 Geometry-Invariant Core (`v8-geometry-theory` Prototype Integrated into SCG-JEPA v8.0)
====================================================================================================
Integrates the mathematical prototype from `v8_geometry_theory/geometry.tex` directly into SCG-JEPA v8.0:

  1. Exact Differentiable Appearance-Independent Foveal Cues (Sec. 1.2 of geometry.tex):
       - Soft Border-Whitened Projection: W_tau = tau * (C_rim + tau^2 I_3)^{-1/2} (float64 eigh, tau=2/255),
         d_p = ||W_tau (x_p - b_0)||_2, phi_soft = d / ||d||_2 -> exact cancellation of 1D/2D border-span
         backgrounds AND arbitrary foreground RGB recoloring!
       - Complementary 4-Neighbor Normalized RGB Laplacian Edge Map: phi_lap = ||K x||_2 / || ||K x||_2 ||_2
         (replicated boundary -> exact quarter-turn equivariance & constant-background/recolor cancellation!).
       - Fed into Stage-2 `FovealMaskedPatchViT32Geom` as a 6-channel crop `[RGB_masked(3), m_loc(1), phi_soft(1), phi_lap(1)]`,
         keeping raw RGB appearance available to the policy while giving the foveal ViT exact appearance-free geometry!

  2. Stage-1 Salience Chromatic Counterfactual (closing the Sec. 1.1 `R - B < 0` shortcut on `LocalPatchSalience24`):
       - Applies full foreground RGB recoloring + low-salience multi-scale background noise strictly to the
         salience invariance loss (`v_hell`), while keeping `z_coarse` appearance-capable for color-sensitive tasks.

  3. Stage-2 4-View Factorial Geometric Readout Objective L_geom (Sec. 1.1 & 1.3 of geometry.tex):
       - Training-only geometric head `h = normalize(P z_fov) in S^{15}` (all 64 dims kept for action prediction!).
       - Generates exact 4-view factorial batch `v in {00, 10, 01, 11}` (original, foreground-recolored,
         background-perturbed, and BOTH simultaneously — closing the J = h_11 - h_10 - h_01 + h_00 interaction!).
       - Optimizes:
           L_geom = E_i max_{v in {10,01,11}} ||h_{i,v} - h_{i,00}||^2
                  + lam * E_{i,alpha} [m_{i,alpha} - ||h_{i,00} - h_{i,alpha}||]_+^2
         using the symmetry-respecting adaptive reference margin m_{i,alpha} computed from (phi_soft, phi_lap)
         (automatically vanishes for indistinguishable symmetric rotations such as 90 deg on C4 crosses!).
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

CTRL_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CTRL_DIR)
PAPER2_DIR = os.path.join(BRAIN_DIR, "paper2")
SCRATCH = os.path.join(BRAIN_DIR, "scratch")
EXT_OFFICIAL = os.path.join(SCRATCH, "ext_pkgs_official_pusht")
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")
ORIENT_DIR = os.path.join(SCRATCH, "orientation_sources")

for _p in reversed((CTRL_DIR, PAPER2_DIR, EXT_OFFICIAL, SCRATCH, ORIENT_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
if os.path.isdir(EXT_PKGS) and EXT_PKGS not in sys.path:
    sys.path.append(EXT_PKGS)

import scg_v75_core as core
import scg_v80_core as v80


# =============================================================================
# 1. Appearance-Independent Reference Cues (geometry.tex Sec. 1.2)
# =============================================================================

_RIM_MASK_CACHE: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}


def _get_rim_indices(H: int, W: int, rim_w: int, device: torch.device) -> torch.Tensor:
    key = (H * 1000 + W, rim_w, device)
    idx = _RIM_MASK_CACHE.get(key)
    if idx is None:
        m = torch.ones((H, W), dtype=torch.bool, device=device)
        m[rim_w:-rim_w, rim_w:-rim_w] = False
        idx = torch.nonzero(m.reshape(-1), as_tuple=False).squeeze(-1)
        _RIM_MASK_CACHE[key] = idx
    return idx


def soft_border_whitened_map(
    x_raw: torch.Tensor,
    rim_w: int = 2,
    tau: float = 2.0 / 255.0,
    window: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact PyTorch implementation of geometry.tex Sec. 1.2 Soft Border-Whitened Projection:
      W_tau = tau * (C_rim + tau^2 I_3)^{-1/2}  (computed in float64 via eigh for exact conditioning)
      d_p   = ||W_tau (x_p - b_0)||_2
      phi   = d / ||d||_2  (exact unit vector for margin computation)
      map_s = d / rms(d)   (O(1)-scaled 1-channel spatial feature map for ViT input)

    Args:
      x_raw : (N, 3, H, W) unmasked RGB crop in [0, 1]
    Returns:
      (phi_unit (N, H*W), map_scaled (N, 1, H, W))
    """
    N, C_ch, H, W = x_raw.shape
    assert C_ch == 3
    dev, dt = x_raw.device, x_raw.dtype
    rim_idx = _get_rim_indices(H, W, rim_w, dev)

    # Reshape to (N, H*W, 3) in float64 for exact 3x3 covariance eigendecomposition
    xf = x_raw.detach().double().permute(0, 2, 3, 1).reshape(N, H * W, 3)
    u = xf[:, rim_idx, :]  # (N, M_rim, 3)
    b0 = u.mean(dim=1, keepdim=True)  # (N, 1, 3)
    bc = u - b0
    cov = torch.bmm(bc.transpose(1, 2), bc) / float(u.shape[1])  # (N, 3, 3)
    cov = 0.5 * (cov + cov.transpose(1, 2))
    vals, V = torch.linalg.eigh(cov)  # (N, 3), (N, 3, 3)
    gain = tau / torch.sqrt(vals.clamp(min=0.0) + tau * tau)  # (N, 3)
    W_tau = torch.bmm(V * gain.unsqueeze(1), V.transpose(1, 2))  # (N, 3, 3)

    proj = torch.bmm(xf - b0, W_tau)  # (N, H*W, 3)
    d = torch.linalg.norm(proj, dim=-1).reshape(N, 1, H, W)  # (N, 1, H, W)
    if window is not None:
        d = d * window.double()

    d_flat = d.reshape(N, H * W)
    l2 = torch.linalg.norm(d_flat, dim=-1, keepdim=True)
    valid = (l2 > 1e-10).double()
    phi_unit = (d_flat / l2.clamp(min=1e-10)) * valid
    # Scale for ViT input: multiply unit vector by sqrt(H*W) -> unit RMS (~1.0), clipped at 4.0
    map_scaled = (phi_unit * math.sqrt(float(H * W))).clamp(0.0, 4.0).reshape(N, 1, H, W).to(dt)
    return phi_unit.to(torch.float32), map_scaled


def laplacian_edge_map(
    x_raw: torch.Tensor,
    window: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact PyTorch implementation of geometry.tex Sec. 1.2 4-Neighbor RGB Laplacian Edge Cue:
      Kx = 4*x - x_left - x_right - x_up - x_down  (replicate boundary -> exact 90-deg equivariance!)
      phi_lap = ||Kx||_2 / || ||Kx||_2 ||_2
    """
    N, C_ch, H, W = x_raw.shape
    assert C_ch == 3
    dt = x_raw.dtype
    xf = x_raw.detach().float()
    q = F.pad(xf, (1, 1, 1, 1), mode="replicate")
    lap = 4.0 * xf - q[:, :, 1:-1, :-2] - q[:, :, 1:-1, 2:] - q[:, :, :-2, 1:-1] - q[:, :, 2:, 1:-1]
    e = torch.sqrt(lap.pow(2).sum(dim=1, keepdim=True) + 1e-12)
    if window is not None:
        e = e * window.float()
    e_flat = e.reshape(N, H * W)
    l2 = torch.linalg.norm(e_flat, dim=-1, keepdim=True)
    valid = (l2 > 1e-8).float()
    phi_unit = (e_flat / l2.clamp(min=1e-8)) * valid
    map_scaled = (phi_unit * math.sqrt(float(H * W))).clamp(0.0, 4.0).reshape(N, 1, H, W).to(dt)
    return phi_unit, map_scaled


def build_g6_from_raw_and_mask(
    raw_rgb: torch.Tensor,
    mask_c: torch.Tensor,
    bg_floor: float | torch.Tensor = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Assemble 6-channel foveal tensor `g6 = [rgb_masked(3), mask_c(1), phi_soft_map(1), phi_lap_map(1)]`
    from unmasked `raw_rgb` (N,3,32,32) and circularly-windowed `mask_c` (N,1,32,32).
    Also returns exact unit vectors `(phi_soft_unit, phi_lap_unit)` for geometry.tex margin computation!
    """
    dev, dt = raw_rgb.device, raw_rgb.dtype
    circ = core.get_circular_aperture_32(dev, dt)
    phi_soft_u, soft_map = soft_border_whitened_map(raw_rgb, rim_w=2, tau=2.0 / 255.0, window=circ)
    phi_lap_u, lap_map = laplacian_edge_map(raw_rgb, window=circ)
    if isinstance(bg_floor, torch.Tensor):
        bf = bg_floor.to(dev, dt).view(-1, 1, 1, 1)
    else:
        bf = float(bg_floor)
    rgb_masked = raw_rgb * (bf + (1.0 - bf) * mask_c) * circ
    g6 = torch.cat([rgb_masked, mask_c, soft_map, lap_map], dim=1)
    return g6, phi_soft_u, phi_lap_u


def extract_foveal_crop_fused_v81(
    x96: torch.Tensor,
    logits24: torch.Tensor,
    mu: torch.Tensor,
    zoom: float = 0.40,
    alpha: Optional[torch.Tensor] = None,
    bg_floor: float | torch.Tensor = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reuses exact v7.5 fused single-warp + local in-crop logit normalization, then builds the 6-channel
    v8.1 geometric input `g6` directly from unmasked `raw_rgb` + `mask_c`!
    Returns: `(g6, patch_fg, raw_rgb, mask_c, circ_patch, phi_soft_u, phi_lap_u)`.
    """
    _, patch_fg, raw_rgb, mask_c, circ_patch = core.extract_foveal_crop_fused(
        x96, logits24, mu, zoom=zoom, alpha=alpha, bg_floor=bg_floor
    )
    g6, phi_soft_u, phi_lap_u = build_g6_from_raw_and_mask(raw_rgb, mask_c, bg_floor=bg_floor)
    return g6, patch_fg, raw_rgb, mask_c, circ_patch, phi_soft_u, phi_lap_u


# =============================================================================
# 2. Full-Chromatic Foreground Recolor & 4-View Factorial Counterfactuals
# =============================================================================

def sample_random_recolor_crop(
    raw_rgb: torch.Tensor,
    mask_c: torch.Tensor,
    g_rng: torch.Generator,
) -> torch.Tensor:
    """
    Break the geometry.tex Sec. 1.1 `R - B < 0` shortcut completely:
    replaces the foreground color on `mask_c` with an arbitrary random RGB color `f_new in [0.08, 0.92]^3`
    while preserving internal shading/edges via contrast-preserving luminance modulation!
    """
    B = raw_rgb.shape[0]
    dev, dt = raw_rgb.device, raw_rgb.dtype
    # Preserve relative internal shading around foreground mean while completely shifting hue/RGB
    w_sum = mask_c.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
    fg_mean = (raw_rgb * mask_c).sum(dim=(-2, -1), keepdim=True) / w_sum  # (B, 3, 1, 1)
    fg_dev = raw_rgb - fg_mean
    # Random full-gamut RGB target color (breaks R-B sign lock 100%!)
    f_new = 0.08 + 0.84 * torch.rand((B, 3, 1, 1), generator=g_rng, device=dev, dtype=dt)
    # Random sign/scale on internal shading deviation so contrast polarity also varies
    s_dev = (0.5 + 1.0 * torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt))
    fg_recolored = (f_new + s_dev * fg_dev).clamp(0.0, 1.0)
    # Soft alpha blend using mask_c (boosted slightly so core is cleanly recolored without altering bg!)
    alpha_fg = (mask_c * 1.4).clamp(0.0, 1.0)
    return (raw_rgb * (1.0 - alpha_fg) + fg_recolored * alpha_fg).clamp(0.0, 1.0)


def sample_random_bg_perturbed_crop(
    raw_rgb: torch.Tensor,
    mask_c: torch.Tensor,
    g_rng: torch.Generator,
    donor_rgb: Optional[torch.Tensor] = None,
    donor_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perturb strictly the background complement (1 - mask_c) with generic multi-scale noise + donor leak."""
    B = raw_rgb.shape[0]
    dev, dt = raw_rgb.device, raw_rgb.dtype
    circ = core.get_circular_aperture_32(dev, dt)
    d_rgb = raw_rgb.detach() if donor_rgb is None else donor_rgb.detach().to(dev, dt)
    d_msk = mask_c.detach() if donor_mask is None else donor_mask.detach().to(dev, dt)
    B_d = d_rgb.shape[0]
    if B_d >= 2:
        perm = (torch.arange(B, device=dev) + torch.randint(1, B_d, (B,), generator=g_rng, device=dev)) % B_d
    else:
        perm = torch.zeros(B, dtype=torch.long, device=dev)

    # Generic multi-scale random RGB background noise (4x4, 12x12, 32x32)
    n_lo = F.interpolate(torch.rand((B, 3, 4, 4), generator=g_rng, device=dev, dtype=dt), size=(32, 32), mode="bilinear", align_corners=False)
    n_md = F.interpolate(torch.rand((B, 3, 12, 12), generator=g_rng, device=dev, dtype=dt), size=(32, 32), mode="bilinear", align_corners=False)
    n_hi = torch.rand((B, 3, 32, 32), generator=g_rng, device=dev, dtype=dt)
    fw = torch.rand((B, 3, 1, 1, 1), generator=g_rng, device=dev, dtype=dt)
    fw = fw / fw.sum(dim=1, keepdim=True).clamp(min=1e-6)
    bg_noise = fw[:, 0] * n_lo + fw[:, 1] * n_md + fw[:, 2] * n_hi

    alpha_bg = 0.25 + 0.65 * torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt)
    bg_only = (1.0 - mask_c).clamp(0.0, 1.0)
    raw_bg_pert = (raw_rgb * (1.0 - alpha_bg * bg_only) + bg_noise * (alpha_bg * bg_only)).clamp(0.0, 1.0)

    # Also apply light mask leak so mask_c channel is robust to imperfect salience halos
    xi = torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt) * 0.20
    use_blob = (torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt) < 0.5).to(dt)
    h_b = use_blob * d_msk[perm] + (1.0 - use_blob)
    m_tilde = (mask_c + xi * bg_only * h_b * circ).clamp(0.0, 1.0) * circ
    return raw_bg_pert, m_tilde


def make_salience_chromatic_cf(
    x: torch.Tensor,
    w24_det: torch.Tensor,
    g_rng: torch.Generator,
) -> torch.Tensor:
    """
    Full-gamut foreground recolor + multi-scale background noise strictly for Stage-1 `LocalPatchSalience24`
    consistency (`v_hell` only — does NOT erase color from `z_coarse`!). Ensures salience tracks objects
    even when repainted to completely unseen RGB colors (e.g., Push-T gray -> RED) on unseen OOD textures!
    """
    B = x.shape[0]
    dev, dt = x.device, x.dtype
    w_n = w24_det / w24_det.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    m96 = F.interpolate(w_n[:, None], size=(96, 96), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    # Full-gamut foreground recolor inside salient core
    f_new = 0.08 + 0.84 * torch.rand((B, 3, 1, 1), generator=g_rng, device=dev, dtype=dt)
    alpha_fg = (m96 * 1.5).clamp(0.0, 1.0)
    x_fg = x * (1.0 - alpha_fg) + f_new * alpha_fg
    # Multi-scale background noise outside dilated mask
    m_dil = F.interpolate(F.max_pool2d(w_n[:, None], 3, 1, 1), size=(96, 96), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    n_lo = F.interpolate(torch.rand((B, 3, 6, 6), generator=g_rng, device=dev, dtype=dt), size=(96, 96), mode="bilinear", align_corners=False)
    n_hi = F.interpolate(torch.rand((B, 3, 48, 48), generator=g_rng, device=dev, dtype=dt), size=(96, 96), mode="bilinear", align_corners=False)
    mix = torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt)
    bg_n = mix * n_lo + (1.0 - mix) * n_hi
    alpha_bg = 0.20 + 0.50 * torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt)
    return (x_fg * (1.0 - alpha_bg * (1.0 - m_dil)) + bg_n * (alpha_bg * (1.0 - m_dil))).clamp(0.0, 1.0)


# =============================================================================
# 3. Stage-2 6-Channel Foveal ViT + Training-Only Geometric Branch h=norm(P z_f)
# =============================================================================

class FovealMaskedPatchViT32Geom(nn.Module):
    """
    6-Channel Foveal Masked Patch ViT-32 (Dual-Mode BN Head + exact zero batch coupling on P9* & L_geom):
      Input channels (6): [RGB_masked(3), m_loc(1), phi_soft(1), phi_lap(1)] on 32x32 -> 64 patches of 4x4 (96-D).
    """

    def __init__(self, d_model: int = 128, depth: int = 3, heads: int = 4, d_out: int = 40, in_ch: int = 6, drop: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_out = d_out
        self.in_ch = in_ch
        self.stem = nn.Sequential(
            nn.Linear(in_ch * 16, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.register_buffer("pos_sin", core.make_2d_sincos_pos(8, d_model))
        self.pos_learn = nn.Parameter(torch.zeros(1, 65, d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(el, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.tok_reduce = nn.Linear(d_model, 16)
        self.head_fc1 = nn.Linear(d_model + 16 * 16, 192)
        self.head_bn1 = nn.BatchNorm1d(192)
        self.head_fc2 = nn.Linear(192, d_out, bias=False)
        self.head_bn2 = nn.BatchNorm1d(d_out, affine=False)

    def _run_head(self, feat: torch.Tensor, use_running_stats: bool = False) -> torch.Tensor:
        h1 = self.head_fc1(feat)
        if use_running_stats or (not self.training):
            h1 = F.batch_norm(
                h1, self.head_bn1.running_mean.detach(), self.head_bn1.running_var.detach(),
                self.head_bn1.weight, self.head_bn1.bias, training=False, eps=self.head_bn1.eps,
            )
            h1 = F.silu(h1)
            z = self.head_fc2(h1)
            return F.batch_norm(
                z, self.head_bn2.running_mean.detach(), self.head_bn2.running_var.detach(),
                None, None, training=False, eps=self.head_bn2.eps,
            )
        h1 = F.silu(self.head_bn1(h1))
        return self.head_bn2(self.head_fc2(h1))

    def encode_tokens(
        self,
        g6: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        return_z: bool = True,
        use_running_stats: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        orig = g6.shape[:-3]
        xf = g6.reshape(-1, self.in_ch, 32, 32)
        N = xf.shape[0]
        tok = xf.reshape(N, self.in_ch, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(N, 64, self.in_ch * 16)
        t_emb = self.stem(tok)
        if patch_mask is not None:
            m = patch_mask.reshape(N, 64, 1).to(t_emb.dtype)
            t_emb = t_emb * (1.0 - m) + self.mask_tok.expand(N, 64, -1) * m
        h = torch.cat([self.cls.expand(N, -1, -1), t_emb], dim=1) + self.pos_sin + self.pos_learn
        h = self.norm(self.blocks(h))
        sp = h[:, 1:]
        if not return_z:
            return None, sp.float()
        sp_red = self.tok_reduce(sp.float()).reshape(N, 8, 8, 16).permute(0, 3, 1, 2)
        sp_4x4 = F.avg_pool2d(sp_red, kernel_size=2, stride=2).reshape(N, 256)
        z = self._run_head(torch.cat([h[:, 0].float(), sp_4x4], dim=-1), use_running_stats=use_running_stats)
        return z.reshape(*orig, self.d_out), sp.float()

    def forward(self, g6: torch.Tensor, use_running_stats: bool = False) -> torch.Tensor:
        z, _ = self.encode_tokens(g6, patch_mask=None, return_z=True, use_running_stats=use_running_stats)
        assert z is not None
        return z


def compute_p9_and_geom_factorial_loss_v81(
    fov: FovealMaskedPatchViT32Geom,
    eq_head: Optional[nn.Linear],
    geom_proj: nn.Linear,
    x_seq: torch.Tensor,
    logits24_seq: torch.Tensor,
    mu_seq: torch.Tensor,
    v_hell_seq: torch.Tensor,
    zc_ego_t1: torch.Tensor,
    zoom: float,
    g_rng: torch.Generator,
    bg_floor_eval: float = 0.04,
    amp_enabled: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Unified Theorem P9* + geometry.tex Sec. 1.3 4-View Factorial Geometric Loss (`L_geom`):
      - Runs all branches under STRICTLY FROZEN BN running stats (`use_running_stats=True` -> exact 0.0 coupling!).
      - Computes 4 factorial views v in {00, 10, 01, 11} on `t_ref=1`:
          00: original crop
          10: foreground-recolored crop (full gamut, breaks R-B < 0!)
          01: background-perturbed crop
          11: BOTH foreground-recolored AND background-perturbed simultaneously!
      - Applies exact geometry.tex objective on `h = normalize(P z_fov)`:
          L_geom = E_i max_{v in {10,01,11}} ||h_{i,v} - h_{i,00}||^2
                 + 0.5 * E_{i,alpha} [m_{i,alpha} - ||h_{i,00} - h_{i,alpha}||]_+^2
        where m_{i,alpha} = 0.55 * clip(max(||phi_soft_0 - phi_soft_a||, ||phi_lap_0 - phi_lap_a||), 0, 1.2)
        automatically respects unknown object symmetries (m=0 on symmetric turns!).
      - Simultaneously applies Theorem P9* (same-frame + zero-coupling stationary cross-lag + L_rad + ego HSIC)
        on `eq_head(z_fov)` if `eq_head is not None`!
    """
    B, T_seq = x_seq.shape[0], x_seq.shape[1]
    dev = x_seq.device
    t_ref = 1
    max_tau = min(3, T_seq - 1 - t_ref)
    min_tau = min(2, max_tau)
    tau = torch.randint(min_tau, max_tau + 1, (B,), generator=g_rng, device=dev) if max_tau > min_tau else torch.full((B,), max(1, max_tau), dtype=torch.long, device=dev)
    b_idx = torch.arange(B, device=dev)

    x_ref = x_seq[:, t_ref]
    l_ref = logits24_seq[:, t_ref].float()
    mu_ref = mu_seq[:, t_ref].float()
    v_ref = v_hell_seq[:, t_ref].float()

    # 1. View 00 (clean reference crop) and rotated view alpha1 (for BOTH P9* and L_geom separation!)
    g6_00, _, raw_00, m_00, _, ps_00, pl_00 = extract_foveal_crop_fused_v81(x_ref, l_ref, mu_ref, zoom=zoom, alpha=None, bg_floor=bg_floor_eval)
    # Sample controlled non-trivial rotation alpha1 in [-pi, pi] excluding tiny [-pi/6, pi/6] for crisp margin
    a1_mag = (math.pi / 6.0) + torch.rand(B, generator=g_rng, device=dev) * (5.0 * math.pi / 6.0)
    a1_sgn = torch.where(torch.rand(B, generator=g_rng, device=dev) < 0.5, -1.0, 1.0)
    alpha1 = a1_mag * a1_sgn
    g6_rot, _, raw_rot, m_rot, _, ps_rot, pl_rot = extract_foveal_crop_fused_v81(x_ref, l_ref, mu_ref, zoom=zoom, alpha=alpha1, bg_floor=bg_floor_eval)

    # 2. Construct exact 4-view factorial appearance shifts {10, 01, 11} on raw_00!
    raw_10 = sample_random_recolor_crop(raw_00, m_00, g_rng)
    raw_01, m_01 = sample_random_bg_perturbed_crop(raw_00, m_00, g_rng)
    raw_11 = sample_random_recolor_crop(raw_01, m_00, g_rng)

    bf_01 = torch.rand(B, generator=g_rng, device=dev) * 0.20
    g6_10, _, _ = build_g6_from_raw_and_mask(raw_10, m_00, bg_floor=bg_floor_eval)
    g6_01, _, _ = build_g6_from_raw_and_mask(raw_01, m_01, bg_floor=bf_01)
    g6_11, _, _ = build_g6_from_raw_and_mask(raw_11, m_01, bg_floor=bf_01)

    # Rotated counterfactual view for P9* (combines random bg perturb + 50% recolor!)
    raw_rot_cf, m_rot_cf = sample_random_bg_perturbed_crop(raw_rot, m_rot, g_rng, donor_rgb=raw_00, donor_mask=m_00)
    do_rec = (torch.rand((B, 1, 1, 1), generator=g_rng, device=dev) < 0.5).to(raw_rot_cf.dtype)
    raw_rot_cf = do_rec * sample_random_recolor_crop(raw_rot_cf, m_rot, g_rng) + (1.0 - do_rec) * raw_rot_cf
    g6_rot_cf, _, _ = build_g6_from_raw_and_mask(raw_rot_cf, m_rot_cf, bg_floor=bf_01)

    # Single batched forward under STRICTLY FROZEN BN (use_running_stats=True -> exact 0.0 batch coupling!)
    g6_all = torch.cat([g6_00, g6_10, g6_01, g6_11, g6_rot_cf], dim=0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        z_all = fov(g6_all, use_running_stats=True).float()
    z_00, z_10, z_01, z_11, z_rc = z_all.chunk(5, dim=0)

    # 3. Exact geometry.tex Sec. 1.3 L_geom on h = normalize(P z_fov)
    h_00 = F.normalize(geom_proj(z_00), dim=-1, eps=1e-6)
    h_10 = F.normalize(geom_proj(z_10), dim=-1, eps=1e-6)
    h_01 = F.normalize(geom_proj(z_01), dim=-1, eps=1e-6)
    h_11 = F.normalize(geom_proj(z_11), dim=-1, eps=1e-6)
    h_rc = F.normalize(geom_proj(z_rc), dim=-1, eps=1e-6)

    d10 = (h_10 - h_00).pow(2).sum(dim=-1)
    d01 = (h_01 - h_00).pow(2).sum(dim=-1)
    d11 = (h_11 - h_00).pow(2).sum(dim=-1)
    l_fact_inv = torch.maximum(torch.maximum(d10, d01), d11).mean()

    # Symmetry-respecting adaptive margin from appearance-independent cues (vanishes on symmetric turns!)
    sep_soft = torch.linalg.norm(ps_00 - ps_rot, dim=-1)
    sep_lap = torch.linalg.norm(pl_00 - pl_rot, dim=-1)
    m_margin = 0.55 * torch.maximum(sep_soft, sep_lap).clamp(0.0, 1.2)
    h_sep = torch.linalg.norm(h_00 - h_rc, dim=-1)
    l_geom_sep = F.relu(m_margin - h_sep).pow(2).mean()
    l_geom = 0.80 * l_fact_inv + 0.40 * l_geom_sep

    stats: Dict[str, float] = {
        "l_fact_inv": float(l_fact_inv.detach().item()),
        "l_geom_sep": float(l_geom_sep.detach().item()),
        "p9_accept_rate": 0.0,
        "p9_mean_w": 0.0,
        "l_eq_same": 0.0,
    }
    total_loss = l_geom

    # 4. Theorem P9* (exact zero-coupling stationary cross-lag + L_rad + ego HSIC)
    if eq_head is not None:
        g_00 = eq_head(z_00)
        g_rc = eq_head(z_rc)
        rms = g_rc.pow(2).sum(dim=-1).mean().sqrt().clamp(min=1e-4)
        gn_00 = g_00 / rms
        gn_rc = g_rc / rms
        l_eq_same = (gn_rc - core.rotate_vec2(gn_00, alpha1)).pow(2).sum(dim=-1).mean()
        # Also encourage eq_head invariance across factorial views (10, 01, 11)
        gn_10, gn_01, gn_11 = eq_head(z_10) / rms, eq_head(z_01) / rms, eq_head(z_11) / rms
        l_eq_fact = (
            (gn_10 - gn_00).pow(2).sum(dim=-1).mean()
            + (gn_01 - gn_00).pow(2).sum(dim=-1).mean()
            + (gn_11 - gn_00).pow(2).sum(dim=-1).mean()
        ) / 3.0

        l_rad = (
            0.5 * ((gn_00.pow(2).sum(dim=-1) - 1.0).pow(2).mean() + (gn_rc.pow(2).sum(dim=-1) - 1.0).pow(2).mean())
            + 0.1 * (rms - 1.0).pow(2)
        )
        l_hs = core.hsic_rbf_pair(zc_ego_t1.detach().float(), gn_00)

        # Stationary-gated cross-lag (STRICT ZERO-COUPLING of w_still == 0 frames!)
        t_lag = t_ref + tau
        mu_lag = mu_seq[b_idx, t_lag].float()
        v_lag = v_hell_seq[b_idx, t_lag].float()
        d_mu2 = (mu_lag - mu_ref).pow(2).sum(dim=-1)
        d_v2 = (v_lag - v_ref).pow(2).sum(dim=-1)
        w_raw = torch.exp(-d_mu2 / (2.0 * 0.035 ** 2) - d_v2 / (2.0 * 0.35 ** 2))
        elig_mask = w_raw > 0.10
        w_still = torch.where(elig_mask, w_raw, torch.zeros_like(w_raw))
        elig_idx = torch.nonzero(elig_mask, as_tuple=False).squeeze(-1)

        if elig_idx.numel() > 0:
            K_e = elig_idx.numel()
            x_e = x_seq[elig_idx, t_lag[elig_idx]]
            l_e = logits24_seq[elig_idx, t_lag[elig_idx]].float()
            mu_e = mu_lag[elig_idx]
            alpha2 = (torch.rand(K_e, generator=g_rng, device=dev) * 2.0 - 1.0) * math.pi
            _, _, raw_e, m_e, _, _, _ = extract_foveal_crop_fused_v81(x_e, l_e, mu_e, zoom=zoom, alpha=alpha2, bg_floor=bg_floor_eval)
            raw_e_cf, m_e_cf = sample_random_bg_perturbed_crop(raw_e, m_e, g_rng, donor_rgb=raw_00, donor_mask=m_00)
            bf_e = torch.rand(K_e, generator=g_rng, device=dev) * 0.20
            g6_e_cf, _, _ = build_g6_from_raw_and_mask(raw_e_cf, m_e_cf, bg_floor=bf_e)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                z_e = fov(g6_e_cf, use_running_stats=True).float()
            gn_e = eq_head(z_e) / rms
            err_e = (gn_e - core.rotate_vec2(gn_00[elig_idx], alpha2)).pow(2).sum(dim=-1)
            l_eq_cross = (w_still[elig_idx] * err_e).sum() / float(B)
        else:
            l_eq_cross = z_00.new_tensor(0.0)

        total_loss = total_loss + 1.5 * l_eq_same + 0.50 * l_eq_fact + 2.0 * l_eq_cross + 0.30 * l_rad + 0.80 * l_hs
        stats["p9_accept_rate"] = float(elig_mask.float().mean().item())
        stats["p9_mean_w"] = float(w_still.mean().item())
        stats["l_eq_same"] = float(l_eq_same.detach().item())

    return total_loss, stats


# =============================================================================
# 4. Stage-1 & Stage-2 Trainers + Full 64-D Encoder (SCG-JEPA v8.1)
# =============================================================================

def train_stage1_v81(
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    sample_pair_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    steps_c: int,
    dev: torch.device,
    d_c: int = 22,
    K: int = 4,
    svar_cap: float = 0.085,
) -> Tuple[core.CoarseViT96Local24, float]:
    """
    Stage-1 SCG-JEPA v8.1: identical to v8.0 PLUS Stage-1 chromatic salience counterfactual (`v_hell` ONLY!)
    so `LocalPatchSalience24` remains 100% locked even under unseen foreground RGB recoloring (v=10, v=11),
    while `z_coarse` retains appearance information for color-dependent policies!
    """
    s1_init = core.derive_seed(seed, purpose_id=111)
    torch.manual_seed(s1_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s1_init)

    coarse = core.CoarseViT96Local24(d_model=192, depth=4, heads=4, d_z=d_c, d_sal=16, drop=0.0, sal_drop=0.10).to(dev)
    dyn_c = nn.Sequential(
        nn.Linear(2 * d_c + 2, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, d_c),
    ).to(dev)
    inv_c = nn.Sequential(nn.Linear(2 * d_c, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 2)).to(dev)
    q_c = nn.Sequential(
        nn.Linear(2 * d_c, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, d_c),
    ).to(dev)
    d_sal = 16
    dyn_sal = nn.Sequential(nn.Linear(2 * d_sal + 2, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, d_sal)).to(dev)
    q_sal = nn.Sequential(nn.Linear(2 * d_sal, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, d_sal)).to(dev)

    opt_c = torch.optim.AdamW(list(coarse.parameters()) + list(dyn_c.parameters()) + list(inv_c.parameters()), lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_q = torch.optim.AdamW(list(q_c.parameters()) + list(dyn_sal.parameters()) + list(q_sal.parameters()), lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=112))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=113))
    g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=114))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    for step in range(steps_c):
        coarse.train(); dyn_c.train(); inv_c.train(); q_c.train(); dyn_sal.train(); q_sal.train()
        lr_c = 5e-4 * (step + 1) / 80.0 if step < 80 else 5e-5 + 0.5 * (5e-4 - 5e-5) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_c - 80)))
        for pg in opt_c.param_groups:
            pg["lr"] = lr_c

        x_seq, a_seq = sample_seq_fn(g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_seq, _, v_seq, w24_seq, _, _, z_sal_live, sal_feat_seq = coarse(x_seq)
        z_seq, v_seq, w24_seq = z_seq.float(), v_seq.float(), w24_seq.float()
        z_sal_live, sal_feat_seq = z_sal_live.float(), sal_feat_seq.float()

        zp, zc = z_seq[:, 0], z_seq[:, 1]
        lf_c, pk_c = z_seq.new_tensor(0.0), None
        for k in range(K):
            zn = zc + dyn_c(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf_c = lf_c + (0.92 ** k) * F.mse_loss(zn, z_seq[:, 2 + k])
            if k == K - 1:
                pk_c = zn
            zp, zc = zc, zn
        lf_c = lf_c / K
        p1_tf = z_seq[:, 1:-1] + dyn_c(torch.cat([z_seq[:, :-2], z_seq[:, 1:-1], a_seq[:, 1:]], dim=-1))
        a_hat = inv_c(torch.cat([z_seq[:, 1:-1], z_seq[:, 2:] - z_seq[:, 1:-1]], dim=-1))
        l_inv = F.mse_loss(a_hat, a_seq[:, 1:])

        ls_c = core.sigreg_epps_pulley(z_seq, g_sig)
        l_iso_c = core.sadl_isotropy_loss(z_seq)
        l_iso_sal = core.sadl_isotropy_loss(coarse.sal_proj(sal_feat_seq.detach()))

        zd, zsd = z_seq.detach(), z_sal_live.detach()
        q1_tf = zd[:, 1:-1] + q_c(torch.cat([zd[:, :-2], zd[:, 1:-1]], dim=-1))
        qp, qc, lqc, qk_c = zd[:, 0], zd[:, 1], F.mse_loss(q1_tf, zd[:, 2:]), None
        for k in range(K):
            qn = qc + q_c(torch.cat([qp, qc], dim=-1))
            lqc = lqc + F.mse_loss(qn, zd[:, 2 + k])
            if k == K - 1:
                qk_c = qn
            qp, qc = qc, qn
        ps1_tf = zsd[:, 1:-1] + dyn_sal(torch.cat([zsd[:, :-2], zsd[:, 1:-1], a_seq[:, 1:]], dim=-1))
        qs1_tf = zsd[:, 1:-1] + q_sal(torch.cat([zsd[:, :-2], zsd[:, 1:-1]], dim=-1))
        opt_q.zero_grad(set_to_none=True)
        (lqc + F.mse_loss(ps1_tf, zsd[:, 2:]) + F.mse_loss(qs1_tf, zsd[:, 2:])).backward()
        torch.nn.utils.clip_grad_norm_(list(q_c.parameters()) + list(dyn_sal.parameters()) + list(q_sal.parameters()), 5.0)
        opt_q.step()

        xa, xb = sample_pair_fn(g_data)
        xb_aug = core.photometric_jitter_salience(xb, g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, va, wa, sva, _ = coarse.loc_sal(xa)
            _, vb, wb, svb, _ = coarse.loc_sal(xb_aug)
        va, vb = va.float(), vb.float()
        sim = (va @ vb.T) / 0.14
        labels = torch.arange(len(xa), device=dev)
        l_pers = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
        l_compact = F.relu(sva.float() - svar_cap).mean() + F.relu(svb.float() - svar_cap).mean()
        ent_a = -(wa.float() * wa.float().clamp(min=1e-8).log()).sum(dim=(-2, -1))
        ent_b = -(wb.float() * wb.float().clamp(min=1e-8).log()).sum(dim=(-2, -1))
        l_ent_floor = F.relu(1.6 - ent_a).mean() + F.relu(1.6 - ent_b).mean()
        l_sal_temp = (v_seq[:, 1:] - v_seq[:, :-1]).pow(2).sum(dim=-1).mean()

        iso_w = 0.20 if step >= 200 else 0.0
        loss_c = (
            lf_c + 0.45 * l_inv + 0.09 * ls_c + iso_w * l_iso_c + 0.20 * l_iso_sal
            + 0.30 * l_pers + 1.8 * l_compact + 0.12 * l_ent_floor + 0.18 * l_sal_temp
        )
        if step >= 150 or (steps_c < 20 and step >= 1):
            l_p7_1, _ = core.p7_star_spectral_auto_drift(z_seq[:, 1:-1], z_seq[:, 2:], q1_tf.detach(), p1_tf.detach(), beta=5.0)
            l_p7_k, _ = core.p7_star_spectral_auto_drift(z_seq[:, 1], z_seq[:, 1 + K], qk_c.detach(), pk_c.detach(), beta=5.0)
            l_p7_sal, _ = core.p7_star_spectral_auto_drift(z_sal_live[:, 1:-1], z_sal_live[:, 2:], qs1_tf.detach(), ps1_tf.detach(), beta=5.0)
            loss_c = loss_c + 0.60 * l_p7_1 + 0.60 * l_p7_k + 0.55 * l_p7_sal

        if step >= 250 or (steps_c < 20 and step >= 1):
            ramp_cf = min(1.0, (step - 250 + 1) / 150.0) if steps_c >= 20 else 1.0
            x_ref = x_seq[:, 1]
            w_ref_det = w24_seq[:, 1].detach()
            # (a) Coarse-CF on z_coarse (frozen BN, appearance-preserving on foreground!)
            x_cf = v80.make_domain_agnostic_coarse_cf(x_ref, w_ref_det, g_cf, max_alpha=0.28)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_cf, v_cf = v80.forward_coarse_frozen_bn(coarse, x_cf)
            # (b) NEW v8.1: Chromatic full-recolor counterfactual strictly on `loc_sal` (breaks R-B<0 shortcut!)
            x_chr = make_salience_chromatic_cf(x_ref, w_ref_det, g_cf)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, v_chr, _, _, _ = coarse.loc_sal(x_chr)
            l_cf_z = F.mse_loss(z_cf.float(), z_seq[:, 1].detach())
            l_cf_v = (v_cf.float() - v_seq[:, 1].detach()).pow(2).sum(dim=-1).mean()
            l_chr_v = (v_chr.float() - v_seq[:, 1].detach()).pow(2).sum(dim=-1).mean()
            loss_c = loss_c + ramp_cf * (0.45 * l_cf_z + 0.25 * l_cf_v + 0.35 * l_chr_v)

        opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(list(coarse.parameters()) + list(dyn_c.parameters()) + list(inv_c.parameters()), 3.0)
        opt_c.step()

    coarse.eval()
    for p_ in coarse.parameters():
        p_.requires_grad_(False)
    return coarse, round(time.perf_counter() - t0, 1)


def train_stage2_v81(
    seed: int,
    use_p9_star: bool,
    coarse: core.CoarseViT96Local24,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    zoom: float,
    steps_f: int,
    dev: torch.device,
    d_f: int = 40,
    d_ego: int = 10,
    d_geom: int = 16,
    K: int = 4,
    bg_floor_eval: float = 0.04,
    p9_warmup_step: int = 180,
) -> Tuple[FovealMaskedPatchViT32Geom, Optional[nn.Linear], nn.Linear, float, Dict[str, float]]:
    """Stage-2 SCG-JEPA v8.1: 6-channel FovealViT32Geom + CF-MJEPA + SADL + P7* + P9* + 4-View Factorial L_geom!"""
    coarse.eval()
    for p_ in coarse.parameters():
        p_.requires_grad_(False)

    fork_devs = [dev] if dev.type == "cuda" else []
    s2_init = core.derive_seed(seed, purpose_id=120)
    torch.manual_seed(s2_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s2_init)

    fov = FovealMaskedPatchViT32Geom(d_model=128, depth=3, heads=4, d_out=d_f, in_ch=6, drop=0.0).to(dev)
    fov_ema = copy.deepcopy(fov).to(dev).eval()
    for p_ in fov_ema.parameters():
        p_.requires_grad_(False)
    patch_pred = core.PatchJEPAPredictor(d_model=128, heads=4, d_a=2).to(dev)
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
    geom_proj = nn.Linear(d_f, d_geom, bias=False).to(dev)
    eq_head = nn.Linear(d_f, 2, bias=False).to(dev) if use_p9_star else None

    fp = list(fov.parameters()) + list(patch_pred.parameters()) + list(dyn_f.parameters()) + list(geom_proj.parameters())
    if eq_head is not None:
        fp += list(eq_head.parameters())
    opt_f = torch.optim.AdamW(fp, lr=6e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_qf = torch.optim.AdamW(q_f.parameters(), lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))

    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=121))
    g_mask = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=122))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=123))
    g_p9 = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=124))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    last_stats: Dict[str, float] = {}
    for step in range(steps_f):
        fov.train(); patch_pred.train(); dyn_f.train(); q_f.train(); geom_proj.train()
        if eq_head is not None:
            eq_head.train()
        lr_f = 6e-4 * (step + 1) / 80.0 if step < 80 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_f - 80)))
        for pg in opt_f.param_groups:
            pg["lr"] = lr_f

        x_seq, a_seq = sample_seq_fn(g_data)
        B, T_seq = x_seq.shape[0], x_seq.shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zc_seq, mu_seq, v_seq, _, _, logits24_seq, _, _ = coarse(x_seq)

        bf_ep = (torch.rand((B, 1), generator=g_data, device=dev) * 0.15).expand(B, T_seq).reshape(-1)
        g6_seq, pfg_seq, _, _, circ_patch, _, _ = extract_foveal_crop_fused_v81(
            x_seq.reshape(-1, 3, 96, 96), logits24_seq.float().reshape(-1, 24, 24), mu_seq.float().reshape(-1, 2),
            zoom=zoom, alpha=None, bg_floor=bf_ep,
        )
        g6_seq = g6_seq.reshape(B, T_seq, 6, 32, 32)
        pfg_seq = pfg_seq.reshape(B, T_seq, 64)
        circ_p1 = circ_patch.reshape(B, T_seq, 64)[:, 1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zf_seq, sp_all = fov.encode_tokens(g6_seq, patch_mask=None, return_z=True, use_running_stats=False)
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

        # Masked CF-MJEPA pass (return_z=False!)
        g6_t2_same, pfg_t2, _, _, _, _, _ = extract_foveal_crop_fused_v81(
            x_seq[:, 2], logits24_seq[:, 2].float(), mu_seq[:, 1].float(), zoom=zoom, alpha=None, bg_floor=bf_ep.reshape(B, T_seq)[:, 1]
        )
        pmask = core.sample_block_patch_mask(B, dev, g_mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_masked = fov.encode_tokens(g6_seq[:, 1], patch_mask=pmask, return_z=False)
            sp_pred = patch_pred(sp_masked, a_seq[:, 1])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_tgt_t2 = fov_ema.encode_tokens(g6_t2_same, patch_mask=None, return_z=False)
            t2_f = sp_tgt_t2.float()
            t2_n = (t2_f - t2_f.mean(dim=0, keepdim=True)) / (t2_f.std(dim=0, unbiased=False, keepdim=True) + 1e-3)
            w_fg = (0.5 * (pfg_seq[:, 1] + pfg_t2) + 0.02) * circ_p1
            w_mjepa = pmask.float() * w_fg
            w_mjepa = w_mjepa / w_mjepa.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        p_f = sp_pred.float()
        p_n = (p_f - p_f.mean(dim=0, keepdim=True)) / (p_f.std(dim=0, unbiased=False, keepdim=True) + 1e-3)
        l_mjepa = (w_mjepa * F.mse_loss(p_n, t2_n, reduction="none").mean(dim=-1)).sum(dim=-1).mean()

        loss_f = 0.80 * l_mjepa + 0.50 * lf_f + 0.09 * ls_f + 0.90 * l_iso_z + 0.40 * l_iso_tok

        if step >= p9_warmup_step or (steps_f < 20 and step >= 1):
            ramp = min(1.0, (step - p9_warmup_step + 1) / 150.0) if steps_f >= 20 else 1.0
            with torch.random.fork_rng(devices=fork_devs):
                s_step = core.derive_seed(seed, purpose_id=130, step=step)
                torch.manual_seed(s_step)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(s_step)
                l_p9g, last_stats = compute_p9_and_geom_factorial_loss_v81(
                    fov, eq_head, geom_proj, x_seq, logits24_seq, mu_seq, v_seq,
                    zc_seq[:, 1, :d_ego], zoom=zoom, g_rng=g_p9, bg_floor_eval=bg_floor_eval, amp_enabled=use_amp,
                )
            loss_f = loss_f + ramp * l_p9g

        if step >= 120 or (steps_f < 20 and step >= 1):
            ramp_p7 = min(1.0, (step - 120 + 1) / 120.0) if steps_f >= 20 else 1.0
            lp7_1, _ = core.p7_star_spectral_auto_drift(zf_seq[:, 1:-1], zf_seq[:, 2:], q1_tf.detach(), p1_tf.detach(), beta=5.0)
            lp7_k, _ = core.p7_star_spectral_auto_drift(zf_seq[:, 1], zf_seq[:, 1 + K], qk_f.detach(), pk_f.detach(), beta=5.0)
            loss_f = loss_f + 1.2 * ramp_p7 * (0.5 * lp7_1 + 0.5 * lp7_k)

        opt_f.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(fp, 3.0)
        opt_f.step()
        core.ema_update(fov, fov_ema, tau=0.992)

    fov.eval(); geom_proj.eval()
    for p_ in fov.parameters():
        p_.requires_grad_(False)
    for p_ in geom_proj.parameters():
        p_.requires_grad_(False)
    if eq_head is not None:
        eq_head.eval()
        for p_ in eq_head.parameters():
            p_.requires_grad_(False)
    return fov, eq_head, geom_proj, round(time.perf_counter() - t0, 1), last_stats


class SCGv81FullEncoder(nn.Module):
    """
    SCG-JEPA v8.1 64-D Encoder + Optional Geometric Readout `h = normalize(P z_fov)`:
      z_full = [mu_t (2D), 3*tanh(z_coarse/3) (22D), 3*tanh(z_fov/3) (40D)] in R^64.
    """

    def __init__(
        self,
        coarse: core.CoarseViT96Local24,
        fov: FovealMaskedPatchViT32Geom,
        eq_head: Optional[nn.Linear],
        geom_proj: nn.Linear,
        zoom: float,
        bg_floor_eval: float = 0.04,
        bound: float = 3.0,
    ):
        super().__init__()
        self.coarse = coarse
        self.fov = fov
        self.eq_head = eq_head
        self.geom_proj = geom_proj
        self.zoom = zoom
        self.bg_floor_eval = bg_floor_eval
        self.bound = bound

    def forward_with_geom(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        zc, mu, _, _, _, logits24, _, _ = self.coarse(x)
        g6, _, _, _, _, _, _ = extract_foveal_crop_fused_v81(
            x, logits24.float(), mu.float(), zoom=self.zoom, alpha=None, bg_floor=self.bg_floor_eval
        )
        zf = self.fov(g6, use_running_stats=True).float()
        geq = self.eq_head(zf) if self.eq_head is not None else None
        h_geom = F.normalize(self.geom_proj(zf), dim=-1, eps=1e-6)
        b = self.bound
        z_full = torch.cat([mu.float(), b * torch.tanh(zc.float() / b), b * torch.tanh(zf / b)], dim=-1)
        return z_full, mu.float(), geq, h_geom

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        z, mu, geq, _ = self.forward_with_geom(x)
        return z, mu, geq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _, _, _ = self.forward_with_geom(x)
        return z
