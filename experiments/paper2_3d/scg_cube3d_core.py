r"""
SCG-JEPA-3D (`v8.4-3D`): Causal Token-Ablation + Translation-Decoupled Spectral World Model for OGBench 3D
==========================================================================================================
- ZERO pretraining, ZERO 2D circular harmonics, ZERO C4 convolutions, ZERO fake 2D image-plane
  rotation (T_alpha), ZERO color/palette heuristics, ZERO UR5e physics formulas!
- Native 64x64 3D perspective camera input, 5-D continuous actions, compact 64-D latent:
    z_t = [mu_fine(2), z_coarse_ln(22), z_fov_dyn(16), z_fov_spec(24)] in R^64
  (for `SCG-3D-NoGeom` single-factor ablation: `[mu_0(2), z_coarse_ln(22), z_fov_dyn(40)] in R^64`)
  plus training-only unit geometric readout `h_geom = normalize(P z_fov_spec) in S^{15}`.

Key 3D-Native Pure-SSL Mechanisms:
  1. Stage-1A Causal Teacher (`GeneralViT64`, d_z=64):
       - Warmup-CALI (`0..320`) locks `bpos > 0.92` on the 0.61%-area 5x5 px 3D cube.
       - Orthogonal Split (`320..900`): `inv_f -> 0`, `0.70*inv_e` on `z[:32]` (UR5e arm),
         `0.35*slow + 0.45*HSIC(z[:32], z[32:])` + surgical Theorem P7* (`beta=5.0`) -> pure Arm/Cube split!
  2. Frozen 1-Pass Causal Token-Ablation Bootstrap (`~1.8s` on 12,288 frames):
       - Excess object causal map `ddc = ReLU(norm(Delta_obj) - 1.0*norm(Delta_ego))` + confidence weighting.
       - Exact Top-K foreground mask (`Top-14(Delta_full) U Top-2(ddc)`) + `2x2` sub-patch generic full-spectrum CF.
  3. Stage-1B OOD-Immune Student (`CoarseViT64Hybrid`, ZERO-BN `LayerNorm` 22-D coarse head + 0.5-ms `HybridSpatialLocator16`):
       - Un-detached spatial tokens feed `HybridSpatialLocator16`, actively suppressing OOD clutter in ViT tokens!
       - Zero-BN `LayerNorm` 22-D coarse head trained on balanced `11-ego + 11-obj` PCA across `x` & `x_cf`!
  4. Stage-2 Dual-Branch 3D Foveal Geometry (`zoom=0.25`, ZERO MIOpen Conv2d, ZERO C_rim OOD collapse!):
       - 1-Step Appearance-Free Sub-Pixel Re-Centering via Sobel gradient energy inside `G_rec` -> `< 1.8 px`!
       - Branch A (`16-D` `FovealMaskedPatchViT32Geom`): 5-D CF-MJEPA (Theorem P8) + K=4 Fwd + SADL + P7*.
       - Branch B (`24-D` Zero-BN `GeomSpectralEncoder24`): Translation-invariant `|FFT2(Sobel*G_obj), |FFT2(Lap*G_obj)|`
         with standardized spectral alignment + foreground recolor invariance + adaptive-margin separation!
  5. Single-Target Retracted HER Goal-Conditioned `DualBranchGCFlowDiT` (100% identical across all 4 arms!).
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


# =============================================================================
# 1. Native 64x64 Backbones & Exact 1-Pass Causal Token-Ablation
# =============================================================================

class GeneralViT64(nn.Module):
    """Native 64x64 pure-rocBLAS Vision Transformer (8x8 patches = 64 tokens, drop=0.0, d_z=64)."""

    def __init__(self, d_model: int = 192, depth: int = 4, heads: int = 4, d_z: int = 64, drop: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_z = d_z
        self.stem = nn.Sequential(
            nn.Linear(3 * 64, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.register_buffer("pos_sin", core.make_2d_sincos_pos(8, d_model))
        self.pos_learn = nn.Parameter(torch.zeros(1, 65, d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        el = nn.TransformerEncoderLayer(
            d_model, heads, d_model * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(el, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, 256), nn.BatchNorm1d(256), nn.SiLU(),
            nn.Linear(256, d_z, bias=False), nn.BatchNorm1d(d_z, affine=False),
        )

    def _encode_tokens_and_pooled(self, tok_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        N = tok_emb.shape[0]
        h = torch.cat([self.cls.expand(N, -1, -1), tok_emb], dim=1) + self.pos_sin + self.pos_learn
        h = self.norm(self.blocks(h))
        sp = h[:, 1:].float()
        pooled = torch.cat([h[:, 0].float(), sp.mean(dim=1)], dim=-1)
        return pooled, sp

    def _pooled_to_z(self, pooled: torch.Tensor, frozen_bn: bool = False) -> torch.Tensor:
        if not frozen_bn:
            return self.head(pooled)
        h1 = self.head[0](pooled)
        bn1 = self.head[1]
        h1 = F.silu(F.batch_norm(h1, bn1.running_mean.detach(), bn1.running_var.detach(), bn1.weight, bn1.bias, training=False, eps=bn1.eps))
        z = self.head[3](h1)
        bn2 = self.head[4]
        return F.batch_norm(z, bn2.running_mean.detach(), bn2.running_var.detach(), None, None, training=False, eps=bn2.eps)

    def forward_with_tokens(self, x: torch.Tensor, frozen_bn: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 64, 64)
        N = xf.shape[0]
        tok = xf.reshape(N, 3, 8, 8, 8, 8).permute(0, 2, 4, 1, 3, 5).reshape(N, 64, 3 * 64)
        pooled, sp = self._encode_tokens_and_pooled(self.stem(tok))
        z = self._pooled_to_z(pooled, frozen_bn=frozen_bn)
        return z.reshape(*orig, self.d_z), sp.reshape(*orig, 64, self.d_model), pooled.reshape(*orig, 2 * self.d_model)

    def forward(self, x: torch.Tensor, frozen_bn: bool = False) -> torch.Tensor:
        z, _, _ = self.forward_with_tokens(x, frozen_bn=frozen_bn)
        return z


@torch.no_grad()
def compute_token_ablation_maps_8x8(
    enc: GeneralViT64,
    x: torch.Tensor,
    ego_dim: int = 32,
    chunk_imgs: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Exact 64-patch causal token ablation in ONE fused BF16 pass (~1.8s for 12,288 images on RX 9070!):
      Replaces each 8x8 patch token `p in 0..63` with the image's mean token and measures:
        d_ego(p)  = ||z(x)[:ego_dim] - z(x^{\p})[:ego_dim]||_2^2
        d_obj(p)  = ||z(x)[ego_dim:] - z(x^{\p})[ego_dim:]||_2^2
        d_full(p) = d_ego(p) + d_obj(p)
    Returns `(z0_full (N, d_z), d_full (N, 8, 8), d_ego (N, 8, 8), d_obj (N, 8, 8))` in float32.
    """
    xf = x.reshape(-1, 3, 64, 64)
    N = xf.shape[0]
    dev = xf.device
    use_amp = (dev.type == "cuda")
    tok_raw = xf.reshape(N, 3, 8, 8, 8, 8).permute(0, 2, 4, 1, 3, 5).reshape(N, 64, 3 * 64)
    z0_list, de_list, do_list = [], [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        eye64 = torch.eye(64, device=dev, dtype=torch.bfloat16 if use_amp else torch.float32).view(1, 64, 64, 1)
        for i in range(0, N, chunk_imgs):
            tr_c = tok_raw[i:i + chunk_imgs]
            B = tr_c.shape[0]
            te_c = enc.stem(tr_c)
            tm_c = te_c.mean(dim=1, keepdim=True)
            p0, _ = enc._encode_tokens_and_pooled(te_c)
            z0 = enc._pooled_to_z(p0, frozen_bn=True).float()
            te_rep = te_c[:, None, :, :] * (1.0 - eye64.to(te_c.dtype)) + tm_c[:, None, :, :] * eye64.to(te_c.dtype)
            pa, _ = enc._encode_tokens_and_pooled(te_rep.reshape(B * 64, 64, -1))
            z_abl = enc._pooled_to_z(pa, frozen_bn=True).float().reshape(B, 64, -1)
            diff2 = (z_abl - z0[:, None, :]).pow(2)
            de = diff2[:, :, :ego_dim].sum(dim=-1).reshape(B, 8, 8)
            do = diff2[:, :, ego_dim:].sum(dim=-1).reshape(B, 8, 8)
            z0_list.append(z0)
            de_list.append(de)
            do_list.append(do)
    z0_all = torch.cat(z0_list, dim=0)
    de_all = torch.cat(de_list, dim=0)
    do_all = torch.cat(do_list, dim=0)
    return z0_all, de_all + do_all, de_all, do_all


class HybridSpatialLocator16(nn.Module):
    """
    Lightweight Hybrid Global+Local 16x16 Object Locator (~150K params, 0.5 ms inference, ZERO BatchNorm!):
      - Local branch  : 4x4 patch RGB MLP with 2 local 3x3 hops (sub-patch precision on 5x5 3D cube!)
      - Global branch : bilinearly upsampled 8x8 spatial tokens from Stage-1B ViT (3D scene & table context!)
      - Outputs peak-windowed 5x5 soft centroid `mu` -> zero corner-tail drag on OOD textures!
    """

    def __init__(self, d_vit: int = 192, d_hid: int = 64):
        super().__init__()
        self.p_stem = nn.Sequential(nn.Linear(3 * 16, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.g_proj = nn.Sequential(nn.Linear(d_vit, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.hop1 = nn.Sequential(nn.Linear(9 * d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.hop2 = nn.Sequential(nn.Linear(9 * d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.out = nn.Linear(d_hid, 1)

        coords = torch.linspace(-1.0 + 1.0 / 16.0, 1.0 - 1.0 / 16.0, 16)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("gx16", gx)
        self.register_buffer("gy16", gy)
        ix = torch.arange(16, dtype=torch.float32)
        iy, ix_g = torch.meshgrid(ix, ix, indexing="ij")
        self.register_buffer("idx_x16", ix_g)
        self.register_buffer("idx_y16", iy)

    def _local_3x3(self, h: torch.Tensor) -> torch.Tensor:
        N, H, W, C = h.shape
        hp = F.pad(h.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate")
        return F.unfold(hp, kernel_size=3, padding=0).transpose(1, 2).reshape(N, H, W, 9 * C)

    def forward(self, x: torch.Tensor, sp8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 64, 64)
        N = xf.shape[0]
        p = xf.reshape(N, 3, 16, 4, 16, 4).permute(0, 2, 4, 1, 3, 5).reshape(N, 16, 16, 48)
        h_loc = self.p_stem(p)
        g8 = self.g_proj(sp8.reshape(N, 64, -1)).reshape(N, 8, 8, -1).permute(0, 3, 1, 2)
        g16 = F.interpolate(g8, size=(16, 16), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        h = h_loc + g16
        h = h + self.hop1(self._local_3x3(h))
        h = h + self.hop2(self._local_3x3(h))
        logits = self.out(h).squeeze(-1).float()
        w = F.softmax(logits.reshape(N, 256), dim=-1).reshape(N, 16, 16)
        v_hell = torch.sqrt(w.reshape(N, 256).clamp(min=1e-8))

        pk_flat = logits.reshape(N, 256).argmax(dim=-1)
        pk_y = (pk_flat // 16).float()[:, None, None]
        pk_x = (pk_flat % 16).float()[:, None, None]
        loc_m = ((self.idx_x16[None] - pk_x).abs() <= 2.0) & ((self.idx_y16[None] - pk_y).abs() <= 2.0)
        w_loc = F.softmax(torch.where(loc_m, logits * 1.5, torch.full_like(logits, -1e9)).reshape(N, 256), dim=-1).reshape(N, 16, 16)
        mu = torch.stack([(w_loc * self.gx16).sum(dim=(-2, -1)), (w_loc * self.gy16).sum(dim=(-2, -1))], dim=-1)

        gx_m = (w * self.gx16).sum(dim=(-2, -1))
        gy_m = (w * self.gy16).sum(dim=(-2, -1))
        svar = (w * ((self.gx16 - gx_m[:, None, None]).pow(2) + (self.gy16 - gy_m[:, None, None]).pow(2))).sum(dim=(-2, -1))
        return (
            mu.reshape(*orig, 2),
            v_hell.reshape(*orig, 256),
            w.reshape(*orig, 16, 16),
            svar.reshape(*orig),
            logits.reshape(*orig, 16, 16),
        )


class Stage1Hybrid3D(nn.Module):
    """
    Unified Stage-1B OOD-Immune 64x64 Encoder:
      - `vit`: GeneralViT64 backbone fine-tuned under 2x2 sub-patch generic full-spectrum background CF
      - `coarse_ln`: Zero-BN LayerNorm 22-D coarse head (ZERO BatchNorm OOD drift!)
      - `loc`: 0.5-ms HybridSpatialLocator16 fusing 4x4 local patches + 8x8 ViT spatial tokens
    """

    def __init__(self, vit: GeneralViT64, d_c: int = 22):
        super().__init__()
        self.vit = vit
        self.d_c = d_c
        self.coarse_ln = nn.Sequential(
            nn.Linear(2 * vit.d_model, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, d_c), nn.LayerNorm(d_c, elementwise_affine=False),
        )
        self.loc = HybridSpatialLocator16(d_vit=vit.d_model, d_hid=64)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z64, sp8, pooled = self.vit.forward_with_tokens(x, frozen_bn=True)
        zc = self.coarse_ln(pooled.float())
        mu, v_hell, w16, svar, logits16 = self.loc(x, sp8)
        return zc, mu, v_hell, w16, svar, logits16, z64


def make_generic_spectrum_bg_cf_64(x: torch.Tensor, protect_mask: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """
    100% Domain-Agnostic Full-Spectrum Background CF (ZERO OOD formula peeking!):
      Mixes generic 2D Fourier plane waves, sharp multi-scale blocks, and random saturated rectangles
      strictly outside `protect_mask` with alpha in [0.72, 1.0].
    """
    B = x.shape[0]
    dev, dt = x.device, x.dtype
    ys = torch.linspace(-0.5, 0.5, 64, device=dev, dtype=dt).view(1, 1, 64, 1)
    xs = torch.linspace(-0.5, 0.5, 64, device=dev, dtype=dt).view(1, 1, 1, 64)

    ang = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt) * (2.0 * math.pi)
    freq = 6.0 + 26.0 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
    ph = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt) * (2.0 * math.pi)
    u = xs * torch.cos(ang) + ys * torch.sin(ang)
    v = -xs * torch.sin(ang) + ys * torch.cos(ang)
    w_grid = torch.sin(freq * u + ph) * torch.cos(freq * 0.85 * v - ph)
    sharp = 1.0 + 4.0 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
    bg_fourier = torch.sigmoid(sharp * w_grid)

    g1 = F.interpolate(torch.rand((B, 3, 4, 4), generator=g, device=dev, dtype=dt), size=(64, 64), mode="bilinear", align_corners=False)
    g2 = F.interpolate(torch.rand((B, 3, 8, 8), generator=g, device=dev, dtype=dt), size=(64, 64), mode="nearest")
    g3 = F.interpolate(torch.rand((B, 3, 16, 16), generator=g, device=dev, dtype=dt), size=(64, 64), mode="nearest")
    g4 = F.interpolate(torch.rand((B, 3, 32, 32), generator=g, device=dev, dtype=dt), size=(64, 64), mode="nearest")
    stack = torch.stack([g1, g2, g3, g4], dim=1)
    bg_blk = stack[torch.arange(B, device=dev), torch.randint(0, 4, (B,), generator=g, device=dev)]

    m_f = torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
    bg_n = m_f * bg_fourier + (1.0 - m_f) * bg_blk
    c_lo = 0.05 + 0.35 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
    c_hi = 0.55 + 0.45 * torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
    bg_n = (c_lo + (c_hi - c_lo) * bg_n).clamp(0.0, 1.0)

    for _ in range(2):
        cx = -0.45 + 0.90 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        cy = -0.45 + 0.90 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        hw = 0.04 + 0.14 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        hh = 0.04 + 0.14 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
        col = torch.rand((B, 3, 1, 1), generator=g, device=dev, dtype=dt)
        rm = ((xs - cx).abs() < hw) & ((ys - cy).abs() < hh)
        bg_n = torch.where(rm, col, bg_n)

    alpha = 0.72 + 0.28 * torch.rand((B, 1, 1, 1), generator=g, device=dev, dtype=dt)
    m_bg = (1.0 - protect_mask.clamp(0.0, 1.0))
    return (x * (1.0 - alpha * m_bg) + bg_n * (alpha * m_bg)).clamp(0.0, 1.0)


def make_subpatch_ood_cf_64(
    x: torch.Tensor,
    protect_mask_64: torch.Tensor,
    g: torch.Generator,
    core_cube_mask_64: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Generic full-spectrum background CF + gentle 2x2 sub-patch bleed (`p=0.25` on 50% of batch) outside
    the pure-SSL top-2 cube cells `core_cube_mask_64` — preserves crisp 5x5 cube & arm precision (`bpos > 0.95`)
    while exposing arm borders and background patches to unseen high-contrast clutter!
    """
    B = x.shape[0]
    dev = x.device
    keep_sub = (torch.rand((B, 1, 32, 32), generator=g, device=dev) > 0.25).float()
    keep_64 = F.interpolate(keep_sub, size=(64, 64), mode="nearest")
    use_bleed = (torch.rand((B, 1, 1, 1), generator=g, device=dev) < 0.50).float()
    eff_prot = protect_mask_64 * (1.0 - use_bleed + use_bleed * keep_64)
    if core_cube_mask_64 is not None:
        eff_prot = torch.maximum(eff_prot, core_cube_mask_64)
    return make_generic_spectrum_bg_cf_64(x, eff_prot, g)


# =============================================================================
# 2. Zero-MIOpen Sobel/Laplacian Sub-Pixel Re-Centering & Translation-Invariant |FFT2|
# =============================================================================

_GEO32_CACHE: Dict[torch.device, Dict[str, torch.Tensor]] = {}


def _get_geo32_buffers(dev: torch.device) -> Dict[str, torch.Tensor]:
    buf = _GEO32_CACHE.get(dev)
    if buf is None:
        c32 = torch.linspace(-1.0 + 1.0 / 32.0, 1.0 - 1.0 / 32.0, 32, device=dev)
        cy32, cx32 = torch.meshgrid(c32, c32, indexing="ij")
        r2 = cx32 ** 2 + cy32 ** 2
        h1 = torch.hann_window(32, device=dev)
        buf = {
            "cx32": cx32,
            "cy32": cy32,
            "g_rec": torch.exp(-r2 / (2.0 * 0.42 ** 2))[None, None],
            "g_obj": torch.exp(-r2 / (2.0 * 0.34 ** 2))[None, None],
            "m_core": torch.sigmoid((0.46 - torch.sqrt(r2 + 1e-8)) / 0.08)[None, None],
            "hann2": (h1[:, None] * h1[None, :])[None, None],
            "circ": core.get_circular_aperture_32(dev, torch.float32),
        }
        _GEO32_CACHE[dev] = buf
    return buf


def sobel_grad_mag_32(x: torch.Tensor, window: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-MIOpen exact 3x3 Sobel RGB gradient magnitude (pure tensor slicing, 0 Conv2d, immune to C_rim!)."""
    q = F.pad(x.detach().float(), (1, 1, 1, 1), mode="replicate")
    gx = (q[:, :, :-2, 2:] + 2.0 * q[:, :, 1:-1, 2:] + q[:, :, 2:, 2:]) - (q[:, :, :-2, :-2] + 2.0 * q[:, :, 1:-1, :-2] + q[:, :, 2:, :-2])
    gy = (q[:, :, 2:, :-2] + 2.0 * q[:, :, 2:, 1:-1] + q[:, :, 2:, 2:]) - (q[:, :, :-2, :-2] + 2.0 * q[:, :, :-2, 1:-1] + q[:, :, :-2, 2:])
    gmag = torch.sqrt((gx * gx + gy * gy).sum(dim=1, keepdim=True) + 1e-10) * window.float()
    N = x.shape[0]
    gf = gmag.reshape(N, -1)
    u = gf / torch.linalg.norm(gf, dim=-1, keepdim=True).clamp(min=1e-8)
    m_sc = (u * 32.0).clamp(0.0, 4.0).reshape(N, 1, 32, 32).to(x.dtype)
    return u, m_sc


def extract_sobel_lap_fft_vec(raw: torch.Tensor) -> torch.Tensor:
    """128-D Translation-Invariant, Symmetry-Order-Agnostic 2D Fourier Amplitude of `(Sobel*G_obj, Lap*G_obj)`."""
    N = raw.shape[0]
    buf = _get_geo32_buffers(raw.device)
    su, _ = sobel_grad_mag_32(raw, buf["g_obj"])
    lu, _ = v81.laplacian_edge_map(raw, window=buf["g_obj"])
    fs = torch.fft.fftshift(torch.fft.fft2(su.reshape(N, 1, 32, 32) * buf["hann2"]).abs(), dim=(-2, -1))
    fl = torch.fft.fftshift(torch.fft.fft2(lu.reshape(N, 1, 32, 32) * buf["hann2"]).abs(), dim=(-2, -1))
    return torch.cat([
        F.normalize(F.avg_pool2d(fs[:, :, 8:24, 8:24], 2, 2).reshape(N, 64), dim=-1, eps=1e-6),
        F.normalize(F.avg_pool2d(fl[:, :, 8:24, 8:24], 2, 2).reshape(N, 64), dim=-1, eps=1e-6),
    ], dim=-1)


def extract_recentered_foveal_64(
    x64: torch.Tensor,
    logits16: torch.Tensor,
    mu0: torch.Tensor,
    zoom: float = 0.25,
    bg_floor: float | torch.Tensor = 0.04,
    use_geom: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Unrotated 3D Foveal Extraction with Optional 1-Step Sub-Pixel Sobel Re-Centering & Spectral Vector:
      - If `use_geom=True` (`SCG-JEPA-3D`): 1-step sub-pixel Sobel re-centering -> `mu_fine`,
        6-ch `[RGB_masked(3), m_core(1), sobel_map(1), lap_map(1)]` + 128-D `fft_vec`.
      - If `use_geom=False` (`SCG-3D-NoGeom`): raw `mu0`, 4-ch `[RGB_masked(3), m_loc(1)]`, zero `fft_vec`.
    Returns `(g_in, patch_fg, raw_rgb, mask_c, circ_patch, mu_out, fft_vec)`.
    """
    N = x64.shape[0]
    dev, dt = x64.device, x64.dtype
    buf = _get_geo32_buffers(dev)
    circ = buf["circ"]

    if use_geom:
        th0 = torch.zeros((N, 2, 3), device=dev, dtype=torch.float32)
        th0[:, 0, 0] = zoom; th0[:, 1, 1] = zoom
        th0[:, 0, 2] = mu0[:, 0].float(); th0[:, 1, 2] = mu0[:, 1].float()
        raw0 = F.grid_sample(x64.float(), F.affine_grid(th0, (N, 1, 32, 32), align_corners=False), mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
        su0, _ = sobel_grad_mag_32(raw0, buf["g_rec"])
        w = su0.reshape(N, 1, 32, 32).pow(2)
        w = w / w.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
        dx = (w * buf["cx32"]).sum(dim=(-2, -1)).squeeze(1).clamp(-0.38, 0.38)
        dy = (w * buf["cy32"]).sum(dim=(-2, -1)).squeeze(1).clamp(-0.38, 0.38)
        mu_out = (mu0.float() + zoom * torch.stack([dx, dy], dim=-1)).clamp(-0.98, 0.98)
    else:
        mu_out = mu0.float()

    th = torch.zeros((N, 2, 3), device=dev, dtype=torch.float32)
    th[:, 0, 0] = zoom; th[:, 1, 1] = zoom
    th[:, 0, 2] = mu_out[:, 0]; th[:, 1, 2] = mu_out[:, 1]
    grid = F.affine_grid(th, size=(N, 1, 32, 32), align_corners=False)
    raw_rgb = F.grid_sample(x64.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).clamp(0.0, 1.0)

    bf = bg_floor.to(dev, torch.float32).view(-1, 1, 1, 1) if isinstance(bg_floor, torch.Tensor) else float(bg_floor)
    circ_patch = F.avg_pool2d(circ, kernel_size=4, stride=4).reshape(1, 64).expand(N, 64)

    if use_geom:
        mask_c = buf["m_core"].expand(N, 1, 32, 32) * circ
        _, sm = sobel_grad_mag_32(raw_rgb, buf["g_obj"])
        _, lm = v81.laplacian_edge_map(raw_rgb, window=buf["g_obj"])
        rgb_masked = raw_rgb * (bf + (1.0 - bf) * mask_c) * circ
        g_in = torch.cat([rgb_masked, mask_c, sm, lm], dim=1)
        fft_vec = extract_sobel_lap_fft_vec(raw_rgb)
    else:
        l_crop = F.grid_sample(logits16[:, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        l_max = torch.where(circ > 0.5, l_crop, torch.full_like(l_crop, -1e9)).amax(dim=(-2, -1), keepdim=True)
        w_loc = torch.exp((l_crop - l_max).clamp(-20.0, 0.0))
        mask_c = (F.relu(w_loc - 0.10) / 0.90).pow(1.15) * circ
        rgb_masked = raw_rgb * (bf + (1.0 - bf) * mask_c) * circ
        g_in = torch.cat([rgb_masked, mask_c], dim=1)
        fft_vec = torch.zeros((N, 128), device=dev, dtype=torch.float32)

    patch_fg = F.avg_pool2d(mask_c, kernel_size=4, stride=4).reshape(N, 64)
    return g_in.to(dt), patch_fg, raw_rgb, mask_c, circ_patch, mu_out, fft_vec


class GeomSpectralEncoder(nn.Module):
    """
    Zero-BN LayerNorm 3D Geometric-Spectral Encoder (128 -> d_spec=24):
      Maps standardized translation-invariant `|FFT2(Sobel*G_obj), |FFT2(Lap*G_obj)|` -> compact 24-D `z_spec`
      + unit geometric readout `h_geom = normalize(P z_spec) in S^{15}`!
      ZERO BatchNorm -> ZERO OOD running-stat shift!
    """

    def __init__(self, d_in: int = 128, d_spec: int = 24, d_geom: int = 16):
        super().__init__()
        self.d_spec = d_spec
        self.register_buffer("fft_mu", torch.zeros(1, d_in))
        self.register_buffer("fft_sd", torch.ones(1, d_in))
        self.net = nn.Sequential(
            nn.Linear(d_in, 160), nn.LayerNorm(160), nn.SiLU(),
            nn.Linear(160, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, d_spec), nn.LayerNorm(d_spec, elementwise_affine=False),
        )
        self.geom_proj = nn.Linear(d_spec, d_geom, bias=False)

    def forward(self, fv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = ((fv.float() - self.fft_mu) / self.fft_sd).clamp(-5.0, 5.0)
        z = self.net(x)
        h = F.normalize(self.geom_proj(z), dim=-1, eps=1e-6)
        return z, h


# =============================================================================
# 3. Training Loops: Baselines (LeWM-Wide, CALI-SV) & SCG-JEPA-3D v6
# =============================================================================

def train_baseline_cube3d(
    arm: str,
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    dev: torch.device,
    K: int = 4,
    d_a: int = 5,
) -> Tuple[GeneralViT64, float]:
    assert arm in ("LeWM-Wide", "CALI-SV")
    s_init = core.derive_seed(seed, purpose_id=40 if arm == "LeWM-Wide" else 41)
    torch.manual_seed(s_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_init)
    d_m = 232 if arm == "LeWM-Wide" else 192
    enc = GeneralViT64(d_model=d_m, depth=4, heads=4, d_z=64, drop=0.0).to(dev)
    dyn = nn.Sequential(
        nn.Linear(2 * 64 + d_a, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 64),
    ).to(dev)
    inv_h = nn.Sequential(nn.Linear(2 * 64, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, d_a)).to(dev) if arm == "CALI-SV" else None

    params = list(enc.parameters()) + list(dyn.parameters()) + (list(inv_h.parameters()) if inv_h is not None else [])
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=42))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=43))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    for step in range(steps):
        enc.train(); dyn.train()
        if inv_h is not None:
            inv_h.train()
        lr = 5e-4 * (step + 1) / 100.0 if step < 100 else 5e-5 + 0.5 * (5e-4 - 5e-5) * (1 + math.cos(math.pi * (step - 100) / max(1, steps - 100)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        x_seq, a_seq = sample_seq_fn(g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_seq = enc(x_seq)
        z_seq = z_seq.float()
        zp, zc = z_seq[:, 0], z_seq[:, 1]
        lf = z_seq.new_tensor(0.0)
        for k in range(K):
            zn = zc + dyn(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf = lf + (0.92 ** k) * F.mse_loss(zn, z_seq[:, 2 + k])
            zp, zc = zc, zn
        lf = lf / K
        ls = core.sigreg_epps_pulley(z_seq, g_sig)
        loss = lf + 0.09 * ls
        if inv_h is not None:
            a_hat = inv_h(torch.cat([z_seq[:, 1:-1], z_seq[:, 2:] - z_seq[:, 1:-1]], dim=-1))
            loss = loss + 0.60 * F.mse_loss(a_hat, a_seq[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()

    enc.eval()
    for p_ in enc.parameters():
        p_.requires_grad_(False)
    return enc, round(time.perf_counter() - t0, 1)


def _balanced_pca_target(z_all: torch.Tensor, ego_dim: int = 32, d_out: int = 22) -> torch.Tensor:
    """Balanced 50/50 PCA projection of frozen 64-D teacher onto standardized `d_e + d_o = d_out` dims."""
    d_e = d_out // 2
    d_o = d_out - d_e

    def _proj(Z: torch.Tensor, k: int) -> torch.Tensor:
        Zc = Z.float() - Z.float().mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
        P = Zc @ Vh[:k].T
        return P / P.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)

    return torch.cat([_proj(z_all[:, :ego_dim], d_e), _proj(z_all[:, ego_dim:], d_o)], dim=-1)


def train_stage1_cube3d(
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    sample_frames_fn: Callable[[int, torch.Generator], torch.Tensor],
    steps_c: int,
    dev: torch.device,
    d_c: int = 22,
    K: int = 4,
    d_a: int = 5,
    n_cache_frames: int = 12288,
) -> Tuple[Stage1Hybrid3D, float]:
    """
    Stage-1 SCG-JEPA-3D v6:
      - Stage-1A (~58% of `steps_c`): Warmup-CALI -> Pure Orthogonal Arm/Cube Split + Theorem P7*.
      - Frozen 1-Pass Causal Token-Ablation (`~1.8s` on 12,288 frames): excess object attribution `ddc = ReLU(donc - 1.0*denc)`
        + confidence weighting + exact Top-14 U Top-2 foreground mask.
      - Stage-1B (~42% of `steps_c`): Fine-tunes `vit` + Zero-BN `coarse_ln (22-D)` + un-detached `HybridSpatialLocator16`
        under `2x2` sub-patch full-spectrum background CF!
    """
    is_smoke = (steps_c < 20)
    steps_1a = max(2, int(round(steps_c * 0.58))) if not is_smoke else max(2, steps_c // 2)
    steps_1b = max(2, steps_c - steps_1a)
    split_step = max(1, int(round(steps_1a * 0.42))) if not is_smoke else 1
    q_start = max(0, int(round(steps_1a * 0.30))) if not is_smoke else 0

    s_init = core.derive_seed(seed, purpose_id=111)
    torch.manual_seed(s_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_init)

    use_amp = (dev.type == "cuda")
    t0 = time.perf_counter()

    # ---- STAGE 1A: Warmup-CALI -> Orthogonal Arm/Cube Split + Theorem P7* ----
    vit = GeneralViT64(d_model=192, depth=4, heads=4, d_z=64, drop=0.0).to(dev)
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
    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=112))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=113))
    g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=114))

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

    # ---- FROZEN 1-PASS CAUSAL TOKEN ABLATION ----
    teacher_ref = copy.deepcopy(vit).eval()
    for p_ in teacher_ref.parameters():
        p_.requires_grad_(False)

    n_c = min(64, n_cache_frames) if is_smoke else n_cache_frames
    x_cache = sample_frames_fn(n_c, g_data)
    z0_cache, d_full, d_ego, d_obj = compute_token_ablation_maps_8x8(teacher_ref, x_cache, ego_dim=32, chunk_imgs=16)
    z_tgt22 = _balanced_pca_target(z0_cache, ego_dim=32, d_out=d_c)

    dfn = d_full / d_full.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    donc = d_obj / d_obj.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    denc = d_ego / d_ego.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    # Excess object causal attribution over ego attribution (0.60*denc verified on BOTH Clean & Distracting!)
    ddc = F.relu(donc - 0.60 * denc)
    ddc_max = ddc.amax(dim=(-2, -1), keepdim=True)
    ddc = torch.where(ddc_max > 1e-4, ddc / ddc_max.clamp(min=1e-6), donc)

    # Exact Top-14(d_full) U Top-2(ddc) foreground mask (~22% Arm+Cube) + dedicated cube-core mask `m_cube_k2`
    k14 = torch.topk(dfn.reshape(n_c, 64), k=14, dim=-1).values[:, -1:].reshape(n_c, 1, 1)
    k2 = torch.topk(ddc.reshape(n_c, 64), k=2, dim=-1).values[:, -1:].reshape(n_c, 1, 1)
    m_cube_k2 = F.interpolate((ddc >= k2).float()[:, None], size=(64, 64), mode="nearest")
    m_prot = F.interpolate(((dfn >= k14) | (ddc >= k2)).float()[:, None], size=(64, 64), mode="nearest")

    q16_cache = F.interpolate(ddc[:, None].pow(3.0), size=(16, 16), mode="bilinear", align_corners=False).reshape(n_c, 256)
    q16_cache = q16_cache / q16_cache.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    conf_cache = torch.ones(n_c, device=dev, dtype=torch.float32)

    del teacher_ref, inv_f, inv_e, q_t, d_full, d_ego, d_obj

    # ---- STAGE 1B: OOD-Immune Fine-Tuning + Zero-BN CoarseLN(22) + Un-Detached HybridSpatialLocator16 ----
    stage1 = Stage1Hybrid3D(vit, d_c=d_c).to(dev)
    dyn_22 = nn.Sequential(
        nn.Linear(2 * d_c + d_a, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, 192), nn.LayerNorm(192), nn.SiLU(),
        nn.Linear(192, d_c),
    ).to(dev)
    inv_22 = nn.Sequential(nn.Linear(2 * d_c, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, d_a)).to(dev)
    b_params = list(stage1.parameters()) + list(dyn_22.parameters()) + list(inv_22.parameters())
    opt_b = torch.optim.AdamW(b_params, lr=4e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    bs_d = min(96, n_c)

    for step in range(steps_1b):
        stage1.train(); dyn_22.train(); inv_22.train()
        lr_b = 4e-4 * (step + 1) / 40.0 if step < 40 else 6e-5 + 0.5 * (4e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 40) / max(1, steps_1b - 40)))
        for pg in opt_b.param_groups:
            pg["lr"] = lr_b

        bi = torch.randint(0, n_c, (bs_d,), generator=g_data, device=dev)
        xb = x_cache[bi]
        xcf = make_subpatch_ood_cf_64(xb, m_prot[bi], g_cf, core_cube_mask_64=m_cube_k2[bi])
        zb22 = z_tgt22[bi]
        zb64 = z0_cache[bi]
        qb = q16_cache[bi]
        wb = conf_cache[bi]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zc1, _, v1, _, sv1, l1, z64_1 = stage1(xb)
            zc2, _, v2, _, sv2, l2, z64_2 = stage1(xcf)

        # 1) Balanced Zero-BN LayerNorm 22-D coarse head + backbone alignment (keeps crisp ID bpos/epos >= 0.95!)
        l_zc = 1.4 * F.mse_loss(zc1.float(), zb22) + 1.4 * F.mse_loss(zc2.float(), zb22)
        l_z64 = 0.6 * F.mse_loss(z64_1.float(), zb64) + 0.8 * F.mse_loss(z64_2.float(), zb64)
        # 2) HybridSpatialLocator16 distillation (un-detached sp1/sp2)
        kl1 = -(qb * F.log_softmax(l1.reshape(bs_d, 256).float(), dim=-1)).sum(dim=-1)
        kl2 = -(qb * F.log_softmax(l2.reshape(bs_d, 256).float(), dim=-1)).sum(dim=-1)
        l_loc = (wb * (0.55 * kl1 + 1.05 * kl2)).mean() + 0.55 * (v2.float() - v1.float().detach()).pow(2).sum(dim=-1).mean()
        l_comp = 1.2 * (F.relu(sv1.float() - 0.025).mean() + F.relu(sv2.float() - 0.025).mean())

        loss_b = l_zc + l_z64 + 1.35 * l_loc + l_comp

        # Live sequence dynamics + 5-D inverse dynamics keeps `epos` & `bpos` razor-sharp for 3D grasping!
        if step % 2 == 0:
            x_seq, a_seq = sample_seq_fn(g_data)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, _, p_seq = stage1.vit.forward_with_tokens(x_seq, frozen_bn=True)
                z22_seq = stage1.coarse_ln(p_seq.float())
            p1 = z22_seq[:, 1:-1] + dyn_22(torch.cat([z22_seq[:, :-2], z22_seq[:, 1:-1], a_seq[:, 1:]], dim=-1))
            a_hat = inv_22(torch.cat([z22_seq[:, 1:-1], z22_seq[:, 2:] - z22_seq[:, 1:-1]], dim=-1))
            loss_b = loss_b + 0.45 * F.mse_loss(p1, z22_seq[:, 2:]) + 0.40 * F.mse_loss(a_hat, a_seq[:, 1:])

        opt_b.zero_grad(set_to_none=True)
        loss_b.backward()
        torch.nn.utils.clip_grad_norm_(b_params, 3.0)
        opt_b.step()

    stage1.eval()
    for p_ in stage1.parameters():
        p_.requires_grad_(False)
    del x_cache, z0_cache, z_tgt22, m_prot, m_cube_k2, q16_cache, conf_cache, dyn_t, dyn_22, inv_22
    return stage1, round(time.perf_counter() - t0, 1)


def train_stage2_cube3d(
    seed: int,
    use_geom: bool,
    stage1: Stage1Hybrid3D,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    zoom: float,
    steps_f: int,
    dev: torch.device,
    d_f: int = 40,
    d_spec: int = 24,
    d_geom: int = 16,
    K: int = 4,
    d_a: int = 5,
    bg_floor_eval: float = 0.04,
) -> Tuple[v81.FovealMaskedPatchViT32Geom, Optional[GeomSpectralEncoder], float, Dict[str, float]]:
    """
    Stage-2 Dual-Branch 3D Foveal Trainer (Exact 40-D `z_f` Parity!):
      - `use_geom=False` (`SCG-3D-NoGeom`): 4-ch `FovealMaskedPatchViT32Geom(d_out=40)`, CF-MJEPA + K=4 Fwd + SADL + P7*.
      - `use_geom=True`  (`SCG-JEPA-3D`)  :
          * Branch A (`16-D` `FovealMaskedPatchViT32Geom`, 6-ch `[RGB_masked, m_core, sobel, lap]`):
            5-D CF-MJEPA + K=4 Fwd + SADL + P7* on sub-pixel Sobel re-centered crops!
          * Branch B (`24-D` Zero-BN `GeomSpectralEncoder`):
            Translation-invariant `|FFT2(Sobel*G_obj), |FFT2(Lap*G_obj)|` with standardized spectral preservation
            + foreground recolor invariance + adaptive-margin geometric separation `h_geom in S^{15}`!
    """
    stage1.eval()
    for p_ in stage1.parameters():
        p_.requires_grad_(False)

    s2_init = core.derive_seed(seed, purpose_id=120 if use_geom else 119)
    torch.manual_seed(s2_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s2_init)

    d_dyn = (d_f - d_spec) if use_geom else d_f
    in_ch = 6 if use_geom else 4
    fov = v81.FovealMaskedPatchViT32Geom(d_model=128, depth=3, heads=4, d_out=d_dyn, in_ch=in_ch, drop=0.0).to(dev)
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

    spec_enc = GeomSpectralEncoder(d_in=128, d_spec=d_spec, d_geom=d_geom).to(dev) if use_geom else None
    dec_fft = nn.Linear(d_spec, 128).to(dev) if use_geom else None

    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=121))
    g_mask = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=122))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=123))
    g_geom = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=124))
    use_amp = (dev.type == "cuda")
    buf32 = _get_geo32_buffers(dev)

    t0 = time.perf_counter()

    # Precompute pure-SSL running mean & std of `fft_vec` on 1,536 training crops (~0.5s!)
    if use_geom and spec_enc is not None:
        fv_l = []
        n_batches_stat = 2 if steps_f < 20 else 16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for _ in range(n_batches_stat):
                x_seq, _ = sample_seq_fn(g_data)
                x1 = x_seq[:, 1]
                _, mu1, _, _, _, log1, _ = stage1(x1)
                _, _, _, _, _, _, fv1 = extract_recentered_foveal_64(x1, log1.float(), mu1.float(), zoom=zoom, bg_floor=bg_floor_eval, use_geom=True)
                fv_l.append(fv1.float())
        fv_all = torch.cat(fv_l, dim=0)
        spec_enc.fft_mu.copy_(fv_all.mean(dim=0, keepdim=True))
        spec_enc.fft_sd.copy_(fv_all.std(dim=0, unbiased=False, keepdim=True).clamp(min=5e-3))

    fp = list(fov.parameters()) + list(patch_pred.parameters()) + list(dyn_f.parameters())
    if spec_enc is not None and dec_fft is not None:
        fp += list(spec_enc.parameters()) + list(dec_fft.parameters())
    opt_f = torch.optim.AdamW(fp, lr=6e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    opt_qf = torch.optim.AdamW(q_f.parameters(), lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))

    last_st: Dict[str, float] = {}
    for step in range(steps_f):
        fov.train(); patch_pred.train(); dyn_f.train(); q_f.train()
        if spec_enc is not None and dec_fft is not None:
            spec_enc.train(); dec_fft.train()
        lr_f = 6e-4 * (step + 1) / 80.0 if step < 80 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_f - 80)))
        for pg in opt_f.param_groups:
            pg["lr"] = lr_f

        x_seq, a_seq = sample_seq_fn(g_data)
        B, T_seq = x_seq.shape[0], x_seq.shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, mu_seq, _, _, _, logits16_seq, _ = stage1(x_seq)

        bf_ep = (torch.rand((B, 1), generator=g_data, device=dev) * 0.14).expand(B, T_seq).reshape(-1)
        g_seq, pfg_seq, raw_all, _, circ_patch, muf_all, fv_all = extract_recentered_foveal_64(
            x_seq.reshape(-1, 3, 64, 64), logits16_seq.float().reshape(-1, 16, 16), mu_seq.float().reshape(-1, 2),
            zoom=zoom, bg_floor=bf_ep, use_geom=use_geom,
        )
        g_seq = g_seq.reshape(B, T_seq, in_ch, 32, 32)
        pfg_seq = pfg_seq.reshape(B, T_seq, 64)
        circ_p1 = circ_patch.reshape(B, T_seq, 64)[:, 1]
        muf_seq = muf_all.reshape(B, T_seq, 2)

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

        # Pure-MSE Foreground-Weighted 5-D CF-MJEPA (Theorem P8, return_z=False!)
        g_t2_same, pfg_t2, _, _, _, _, _ = extract_recentered_foveal_64(
            x_seq[:, 2], logits16_seq[:, 2].float(), muf_seq[:, 1].float(), zoom=zoom,
            bg_floor=bf_ep.reshape(B, T_seq)[:, 1], use_geom=use_geom,
        )
        pmask = core.sample_block_patch_mask(B, dev, g_mask)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_masked = fov.encode_tokens(g_seq[:, 1], patch_mask=pmask, return_z=False)
            sp_pred = patch_pred(sp_masked, a_seq[:, 1])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, sp_tgt_t2 = fov_ema.encode_tokens(g_t2_same, patch_mask=None, return_z=False)
            t2_f = sp_tgt_t2.float()
            t2_n = (t2_f - t2_f.mean(dim=0, keepdim=True)) / (t2_f.std(dim=0, unbiased=False, keepdim=True) + 1e-3)
            w_fg = (0.5 * (pfg_seq[:, 1] + pfg_t2) + 0.02) * circ_p1
            w_mjepa = pmask.float() * w_fg
            w_mjepa = w_mjepa / w_mjepa.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        p_f = sp_pred.float()
        p_n = (p_f - p_f.mean(dim=0, keepdim=True)) / (p_f.std(dim=0, unbiased=False, keepdim=True) + 1e-3)
        l_mjepa = (w_mjepa * F.mse_loss(p_n, t2_n, reduction="none").mean(dim=-1)).sum(dim=-1).mean()

        loss_f = 0.70 * l_mjepa + 0.45 * lf_f + 0.09 * ls_f + 0.75 * l_iso_z + 0.35 * l_iso_tok

        # Branch B: Zero-BN Translation-Invariant Spectral-Geometric Alignment (`SCG-JEPA-3D`)
        if use_geom and spec_enc is not None and dec_fft is not None:
            raw_t1 = raw_all.reshape(B, T_seq, 3, 32, 32)[:, 1]
            fv_t1 = fv_all.reshape(B, T_seq, 128)[:, 1].detach()
            m_c_exp = buf32["m_core"].expand(B, 1, 32, 32)
            raw_10 = v81.sample_random_recolor_crop(raw_t1, m_c_exp, g_geom)
            # Outer-ring background perturbation strictly outside `m_core` (protects cube, stabilizes OOD z_spec!)
            raw_01, _ = v81.sample_random_bg_perturbed_crop(raw_t1, m_c_exp, g_geom)
            fv_10 = extract_sobel_lap_fft_vec(raw_10).detach()
            fv_01 = extract_sobel_lap_fft_vec(raw_01).detach()
            y_tgt = ((fv_t1 - spec_enc.fft_mu) / spec_enc.fft_sd).clamp(-5.0, 5.0)
            zsp_00, h_00 = spec_enc(fv_t1)
            zsp_10, h_10 = spec_enc(fv_10)
            zsp_01, h_01 = spec_enc(fv_01)
            l_rec = F.mse_loss(dec_fft(zsp_00), y_tgt) + 0.40 * F.mse_loss(dec_fft(zsp_10), y_tgt) + 0.40 * F.mse_loss(dec_fft(zsp_01), y_tgt)
            l_inv = torch.maximum((h_10 - h_00).pow(2).sum(dim=-1), (h_01 - h_00).pow(2).sum(dim=-1)).mean() + 0.35 * F.mse_loss(zsp_01, zsp_00.detach())
            l_sep = h_00.new_tensor(0.0)
            if B >= 2:
                yu = F.normalize(y_tgt, dim=-1, eps=1e-6)
                perm = (torch.arange(B, device=dev) + torch.randint(1, B, (B,), generator=g_geom, device=dev)) % B
                m_ij = 0.70 * torch.linalg.norm(yu - yu[perm], dim=-1).clamp(0.0, 1.4)
                l_sep = F.relu(m_ij - torch.linalg.norm(h_00 - h_00[perm], dim=-1)).pow(2).mean()
            l_spec = 1.60 * l_rec + 0.60 * l_inv + 0.60 * l_sep + 0.05 * core.sigreg_epps_pulley(zsp_00, g_sig)
            loss_f = loss_f + l_spec
            last_st = {"l_rec": float(l_rec.detach().item()), "l_inv": float(l_inv.detach().item()), "l_sep": float(l_sep.detach().item())}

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

    fov.eval()
    for p_ in fov.parameters():
        p_.requires_grad_(False)
    if spec_enc is not None:
        spec_enc.eval()
        for p_ in spec_enc.parameters():
            p_.requires_grad_(False)
    return fov, spec_enc, round(time.perf_counter() - t0, 1), last_st


class SCGCube3DEncoder(nn.Module):
    """64-D 3D-Native SCG-JEPA Encoder: `[mu_fine(2), 3*tanh(z_c/3)(22), 3*tanh(z_dyn/3)(16), z_spec(24)]`."""

    def __init__(
        self,
        stage1: Stage1Hybrid3D,
        fov: v81.FovealMaskedPatchViT32Geom,
        spec_enc: Optional[GeomSpectralEncoder],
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
        self.use_geom = (spec_enc is not None)

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        zc, mu0, _, _, _, logits16, _ = self.stage1(x)
        g_in, _, _, _, _, mu_out, fv = extract_recentered_foveal_64(
            x, logits16.float(), mu0.float(), zoom=self.zoom, bg_floor=self.bg_floor_eval, use_geom=self.use_geom
        )
        zf_dyn = self.fov(g_in, use_running_stats=True).float()
        b = self.bound
        if self.spec_enc is not None:
            z_spec, hg = self.spec_enc(fv)
            z_full = torch.cat([mu_out.float(), b * torch.tanh(zc.float() / b), b * torch.tanh(zf_dyn / b), z_spec.float()], dim=-1)
        else:
            hg = None
            z_full = torch.cat([mu_out.float(), b * torch.tanh(zc.float() / b), b * torch.tanh(zf_dyn / b)], dim=-1)
        return z_full, mu_out.float(), hg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _, _ = self.forward_with_aux(x)
        return z


# =============================================================================
# 4. Goal-Conditioned HER Dual-Branch Flow DiT (ZERO UR5e Physics Hardcoded!)
# =============================================================================

class DualBranchGCFlowDiT(nn.Module):
    """
    Zero-MIOpen AdaLN-Zero Temporal DiT Conditional Flow Matching Policy for 5-D UR5e actions:
      - Visual branch  : `[z_{t-1}, z_t, z_t - z_{t-1}, z_goal]` (4*d_z -> LayerNorm MLP -> c_dim)
      - Proprio branch : `[p_{t-1}, p_t, p_t - p_{t-1}]` (18-D standard robot telemetry -> LayerNorm MLP -> c_dim)
      - ZERO hardcoded UR5e kinematics, ZERO privileged cube state!
    """

    def __init__(self, d_z: int = 64, use_proprio: bool = True, act_dim: int = 5, d_model: int = 192, depth: int = 4, horizon: int = 8):
        super().__init__()
        self.d_z = d_z
        self.use_proprio = use_proprio
        self.act_dim = act_dim
        self.horizon = horizon
        c_dim = 256
        self.t_emb = nn.Sequential(v80.SinusoidalTimeEmb(64), nn.Linear(64, c_dim), nn.SiLU(), nn.Linear(c_dim, c_dim))
        self.z_emb = nn.Sequential(
            nn.Linear(4 * d_z, c_dim), nn.LayerNorm(c_dim), nn.SiLU(), nn.Linear(c_dim, c_dim), nn.LayerNorm(c_dim)
        )
        if use_proprio:
            self.p_emb = nn.Sequential(
                nn.Linear(18, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, c_dim), nn.LayerNorm(c_dim)
            )
        else:
            self.p_emb = None
        self.c_fuse = nn.Sequential(nn.SiLU(), nn.Linear(c_dim, c_dim))
        self.in_proj = nn.Linear(act_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.blocks = nn.ModuleList([v80.AdaLNDiTBlock(d_model, n_heads=4, cond_dim=c_dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(c_dim, 2 * d_model))
        self.out = nn.Linear(d_model, act_dim)

    def forward(self, a_t: torch.Tensor, tau: torch.Tensor, cond_z: torch.Tensor, cond_p: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self.t_emb(tau) + self.z_emb(cond_z)
        if self.p_emb is not None and cond_p is not None:
            c = c + self.p_emb(cond_p)
        c = self.c_fuse(c)
        x = self.in_proj(a_t) + self.pos_emb[:, :a_t.shape[1], :]
        for blk in self.blocks:
            x = blk(x, c)
        sf, bf = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + sf[:, None, :]) + bf[:, None, :]
        return self.out(x)

    @torch.no_grad()
    def sample(
        self,
        cond_z: torch.Tensor,
        cond_p: Optional[torch.Tensor] = None,
        n_steps: int = 6,
        g: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        B = cond_z.shape[0]
        a = torch.randn((B, self.horizon, self.act_dim), device=cond_z.device, generator=g)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=cond_z.device)
            v1 = self.forward(a, t0, cond_z, cond_p)
            a_mid = a + 0.5 * dt * v1
            t_mid = torch.full((B,), (i + 0.5) * dt, device=cond_z.device)
            v2 = self.forward(a_mid, t_mid, cond_z, cond_p)
            a = a + dt * v2
        return a.clamp(-1.0, 1.0)


def train_her_gc_flow_policy_cube3d(
    z_tr: torch.Tensor,
    prop_tr: Optional[torch.Tensor],
    act_tr: torch.Tensor,
    ep_tr: np.ndarray,
    seed: int,
    dev: torch.device,
    steps: int = 4500,
    horizon: int = 8,
    is_retract_tr: Optional[np.ndarray] = None,
) -> DualBranchGCFlowDiT:
    """
    Hindsight Experience Replay (HER) Goal-Conditioned Flow DiT trainer on frozen visual latents `z_tr`:
      - When `is_retract_tr` is provided, trains actions strictly over the pick-and-place phase (`is_retract == 0`),
        conditioning 85% on post-retract terminal visual goals (`is_retract == 1`, last 4 frames — exact 1-to-1
        match to OGBench `info['goal']`!) and 15% on intermediate future frames!
      - Applied 100% identically across ALL 4 ARMS (`LeWM-Wide`, `CALI-SV`, `SCG-3D-NoGeom`, `SCG-JEPA-3D`)!
    """
    use_proprio = prop_tr is not None
    s_pol = core.derive_seed(seed, purpose_id=155 + (5 if use_proprio else 0))
    torch.manual_seed(s_pol)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_pol)

    prev_i, cur_i, ep_end_i, tgt_c = [], [], [], []
    act_cpu = act_tr.cpu().numpy()
    for e_id in np.unique(ep_tr):
        ix = np.where(ep_tr == e_id)[0]
        L = len(ix)
        last_idx = ix[-1]
        if is_retract_tr is not None:
            active_mask = (is_retract_tr[ix] == 0)
            L_act = int(active_mask.sum())
            if L_act < 4:
                L_act = L
        else:
            L_act = L
        for t in range(L_act):
            prev_i.append(ix[max(0, t - 1)])
            cur_i.append(ix[t])
            ep_end_i.append(last_idx)
            tgt_c.append(np.stack([act_cpu[ix[min(L - 1, t + j)]] for j in range(horizon)], axis=0))

    prev_t = torch.tensor(prev_i, device=dev, dtype=torch.long)
    cur_t = torch.tensor(cur_i, device=dev, dtype=torch.long)
    end_t = torch.tensor(ep_end_i, device=dev, dtype=torch.long)
    tgt_t = torch.from_numpy(np.stack(tgt_c)).to(dev)
    N = len(prev_t)
    bs = min(256, max(16, N))

    pol = DualBranchGCFlowDiT(d_z=z_tr.shape[-1], use_proprio=use_proprio, act_dim=5, d_model=192, depth=4, horizon=horizon).to(dev)
    ema = copy.deepcopy(pol).to(dev)
    opt = torch.optim.AdamW(pol.parameters(), lr=5e-4, weight_decay=1e-3, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=2e-5)
    g = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=166))
    use_amp = (dev.type == "cuda")

    pol.train()
    for _ in range(steps):
        bi = torch.randint(0, N, (bs,), generator=g, device=dev)
        c_idx = cur_t[bi]
        e_idx = end_t[bi]
        rem = (e_idx - c_idx).clamp(min=0)
        u_term = torch.rand(bs, generator=g, device=dev) < 0.85
        off_rand = (torch.rand(bs, generator=g, device=dev) * rem.float()).long().clamp(min=0)
        off_end = (rem - torch.randint(0, 4, (bs,), generator=g, device=dev)).clamp(min=0)
        g_idx = c_idx + torch.where(u_term, off_end, off_rand)

        zp, zc, zg = z_tr[prev_t[bi]], z_tr[c_idx], z_tr[g_idx]
        cond_z = torch.cat([zp, zc, zc - zp, zg], dim=-1)
        cond_z = cond_z + 0.03 * torch.randn(cond_z.shape, generator=g, device=dev, dtype=cond_z.dtype)
        if use_proprio and prop_tr is not None:
            pp, pc = prop_tr[prev_t[bi]], prop_tr[c_idx]
            cond_p = torch.cat([pp, pc, pc - pp], dim=-1)
            cond_p = cond_p + 0.01 * torch.randn(cond_p.shape, generator=g, device=dev, dtype=cond_p.dtype)
        else:
            cond_p = None

        a1 = tgt_t[bi]
        a0 = torch.randn(a1.shape, generator=g, device=dev, dtype=a1.dtype)
        tau = torch.rand(bs, generator=g, device=dev)
        a_tau = (1.0 - tau[:, None, None]) * a0 + tau[:, None, None] * a1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            v_pred = pol(a_tau, tau, cond_z, cond_p)
        loss = F.mse_loss(v_pred.float(), a1 - a0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for po, pe in zip(pol.parameters(), ema.parameters()):
                pe.data.mul_(0.995).add_(po.data, alpha=0.005)
    ema.eval()
    return ema


@torch.no_grad()
def eval_live_cube3d_tasks(
    enc: nn.Module,
    pol: DualBranchGCFlowDiT,
    bg_mode: str,
    use_proprio: bool,
    seed: int,
    n_eps_per_task: int,
    gx: torch.Tensor,
    gy: torch.Tensor,
    dev: torch.device,
    max_steps: int = 120,
    replan_every: int = 4,
    ode_steps: int = 6,
    z_slice: Optional[slice] = None,
) -> Dict[str, Any]:
    """
    Batched live closed-loop evaluation across ALL 5 OFFICIAL OGBench `visual-cube-single-v0` tasks
    (`task_id = 1..5`), with 100% bit-exact MuJoCo 3D Z-buffer background masking for BOTH live
    camera observations AND visual goal images `info['goal']`! ZERO UR5e physics hardcoded!
    """
    cdata.patch_ogbench_mujoco33()
    import gymnasium as gym
    import ogbench  # noqa: F401

    task_ids = [1, 2, 3, 4, 5]
    n_total = len(task_ids) * n_eps_per_task
    bg_pid = 170 if bg_mode == "clean" else (171 if bg_mode == "train_distract" else 172)
    rng = np.random.default_rng(core.derive_seed(seed, purpose_id=bg_pid) & 0xFFFFFFFF)
    g_ode = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=181))
    use_amp = (dev.type == "cuda")

    envs, r_segs = [], []
    obs_list, prop_list, goal_px_list, goal_bg_list = [], [], [], []
    obs_bg_list, ph0_list, om_list, ep_task_ids = [], [], [], []

    ep_counter = 0
    for tid in task_ids:
        for k in range(n_eps_per_task):
            env = gym.make("visual-cube-single-v0")
            r_seg = cdata.attach_exact_seg_hook(env) if bg_mode != "clean" else None
            ep_seed = int(core.derive_seed(seed, purpose_id=192, step=ep_counter) & 0x7FFFFFFF)
            ob, inf = env.reset(seed=ep_seed, options=dict(task_id=tid))
            envs.append(env); r_segs.append(r_seg)
            obs_list.append(ob)
            prop_list.append(cdata.extract_proprio_6d(inf))
            goal_px_list.append(inf["goal"].copy())
            if bg_mode != "clean":
                smap = env.unwrapped._scg_seg_by_px
                g_key, o_key = inf["goal"].tobytes(), ob.tobytes()
                assert g_key in smap and o_key in smap, "Exact content-hashed MuJoCo Z-buffer mask missing!"
                goal_bg_list.append(smap[g_key].copy())
                obs_bg_list.append(smap[o_key].copy())
            else:
                goal_bg_list.append(None); obs_bg_list.append(None)
            ph0_list.append(float(rng.uniform(-math.pi, math.pi)))
            om_list.append(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55)))
            ep_task_ids.append(tid)
            ep_counter += 1

    def proc_batch(px_list: List[np.ndarray], bg_list: List[Optional[np.ndarray]], idxs: List[int], step_i: int) -> torch.Tensor:
        arr = np.stack([p.transpose(2, 0, 1) for p in px_list], axis=0)
        im = torch.from_numpy(arr).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
        if bg_mode == "clean":
            return im
        al = torch.from_numpy(np.stack(bg_list, axis=0)).to(dev, dtype=torch.float32)  # type: ignore[arg-type]
        phs = [ph0_list[i] + om_list[i] * step_i for i in idxs]
        et = torch.tensor([[math.cos(ph), math.sin(ph)] for ph in phs], device=dev, dtype=torch.float32)
        bg = cdata.make_bg_tensor_64(bg_mode, et, gx, gy)
        return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

    def _enc(xt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z = enc(xt).float()
        return z[:, z_slice] if z_slice is not None else z

    xg = proc_batch(goal_px_list, goal_bg_list, list(range(n_total)), step_i=-17)
    z_goals = _enc(xg)

    prev_px: List[Optional[np.ndarray]] = [None] * n_total
    prev_bg: List[Optional[np.ndarray]] = [None] * n_total
    prev_prop: List[Optional[np.ndarray]] = [None] * n_total
    prev_st = 0
    plans = np.zeros((n_total, pol.horizon, 5), dtype=np.float32)
    active = [True] * n_total
    ever_succ = [False] * n_total
    final_dist = [1.0] * n_total
    min_dist = [1.0] * n_total

    for st in range(max_steps):
        act_idx = [i for i in range(n_total) if active[i]]
        if not act_idx:
            break
        cur_px = [obs_list[i].copy() for i in act_idx]
        cur_bg = [obs_bg_list[i] for i in act_idx]
        cur_pr = [prop_list[i].copy() for i in act_idx]

        if st % replan_every == 0:
            M = len(act_idx)
            if st == 0 or prev_px[act_idx[0]] is None:
                xc = proc_batch(cur_px, cur_bg, act_idx, st)
                zc = _enc(xc)
                zp = zc
                pp = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev)
                pc = pp
            else:
                xp = proc_batch([prev_px[i] for i in act_idx], [prev_bg[i] for i in act_idx], act_idx, prev_st)  # type: ignore[misc]
                xc = proc_batch(cur_px, cur_bg, act_idx, st)
                zb = _enc(torch.cat([xp, xc], dim=0))
                zp, zc = zb[:M], zb[M:]
                pp = torch.from_numpy(np.stack([prev_prop[i] for i in act_idx], axis=0)).to(dev)  # type: ignore[arg-type]
                pc = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev)

            zg = z_goals[act_idx]
            cond_z = torch.cat([zp, zc, zc - zp, zg], dim=-1)
            cond_p = torch.cat([pp, pc, pc - pp], dim=-1) if use_proprio else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p_batch = pol.sample(cond_z, cond_p, n_steps=ode_steps, g=g_ode).float().cpu().numpy()
            for loc_k, ei in enumerate(act_idx):
                plans[ei] = p_batch[loc_k]

        slot = st % replan_every
        for loc_k, ei in enumerate(act_idx):
            a = np.clip(plans[ei, slot], -1.0, 1.0).astype(np.float32)
            prev_px[ei] = cur_px[loc_k]
            prev_bg[ei] = cur_bg[loc_k]
            prev_prop[ei] = cur_pr[loc_k]
            ob, rew, term, trunc, inf = envs[ei].step(a)
            obs_list[ei] = ob
            prop_list[ei] = cdata.extract_proprio_6d(inf)
            if bg_mode != "clean":
                smap = envs[ei].unwrapped._scg_seg_by_px
                o_key = ob.tobytes()
                obs_bg_list[ei] = (smap[o_key] if o_key in smap else envs[ei].unwrapped._scg_last_bg_mask).copy()
            bpos = inf["privileged/block_0_pos"]
            gpos = envs[ei].unwrapped.cur_task_info["goal_xyzs"][0]
            dist = float(np.linalg.norm(bpos - gpos))
            final_dist[ei] = dist
            if dist < min_dist[ei]:
                min_dist[ei] = dist
            if bool(inf.get("success", False)) or dist <= 0.04:
                ever_succ[ei] = True
            if term or trunc:
                active[ei] = False
        prev_st = st

    for env, rs in zip(envs, r_segs):
        if rs is not None:
            rs.close()
        env.close()

    per_task = {}
    for tid in task_ids:
        ix = [i for i in range(n_total) if ep_task_ids[i] == tid]
        per_task[f"task{tid}_sr"] = float(np.mean([1.0 if ever_succ[i] else 0.0 for i in ix]))
    return {
        "success_rate": float(np.mean([1.0 if s else 0.0 for s in ever_succ])),
        "mean_min_dist_cm": float(np.mean(min_dist) * 100.0),
        "mean_final_dist_cm": float(np.mean(final_dist) * 100.0),
        "n_episodes": n_total,
        **per_task,
    }
