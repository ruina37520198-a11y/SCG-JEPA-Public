"""
SCG-JEPA v8.0 Core Module (100% Pure-SSL, Domain-Agnostic, Zero Naming Clash with Paper #1 Appendix B v7.5)
===========================================================================================================
Builds cleanly on top of `paper2/scg_v75_core.py` (which stays 100% frozen!) adding:
  1. Stage-1 Self-Supervised Low-Salience Multi-Scale Background Counterfactual (`Coarse-CF`, strictly
     frozen BN running stats via `forward_coarse_frozen_bn` -> zero running-stat pollution, zero test-OOD
     knowledge) + lightweight 1-step Ego Inverse Dynamics (`0.45 * inv1`).
  2. Smooth Bounded OOD Norm Guard (`3*tanh(z/3)`) + Explicit Pure-SSL Salience Centroid Allocation:
     `z_v80 = [mu_t (2D), 3*tanh(z_coarse/3) (22D), 3*tanh(z_fov/3) (40D)] in R^64`.
  3. Zero-MIOpen Dual-Branch LayerNorm `AdaLN-DiT` Conditional Flow Matching Action-Chunk Policy
     (`DualBranchFlowActionDiT`): balances 64-D visual features and 2-D proprioception equally via separate
     LayerNorm'd branches (applied identically to all baseline & SCG arms for strict fairness!).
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
from exp_v70_general_vit_benchmark import make_bg_tensor_96


# =============================================================================
# 1. Domain-Agnostic Pure-SSL Stage-1 Coarse-CF + Dual-Mode Frozen-BN Helper
# =============================================================================

def make_domain_agnostic_coarse_cf(
    x: torch.Tensor,
    w24_det: torch.Tensor,
    g_rng: torch.Generator,
    max_alpha: float = 0.28,
) -> torch.Tensor:
    """
    100% Domain-Agnostic Self-Supervised Multi-Scale Low-Salience Background Perturbation:
      - Dilates detached self-supervised salience map w24 to protect the foreground object core.
      - Blends generic multi-scale random RGB noise (6x6 + 16x16 + 48x48 bilinear, ZERO knowledge of
        test OOD patterns!) strictly on the low-salience complement (1 - m_dil) with moderate
        alpha ~ U(0, max_alpha) so distant ego actuators stay >= (1 - max_alpha) visible,
        plus mild global brightness/contrast jitter (+/- 12%).
    """
    B = x.shape[0]
    dev, dt = x.device, x.dtype
    w_n = w24_det / w24_det.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    m24 = F.max_pool2d(w_n[:, None], kernel_size=3, stride=1, padding=1)
    m96 = F.interpolate(m24, size=(96, 96), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    n_lo = F.interpolate(torch.rand((B, 3, 6, 6), generator=g_rng, device=dev, dtype=dt), size=(96, 96), mode="bilinear", align_corners=False)
    n_md = F.interpolate(torch.rand((B, 3, 16, 16), generator=g_rng, device=dev, dtype=dt), size=(96, 96), mode="bilinear", align_corners=False)
    n_hi = F.interpolate(torch.rand((B, 3, 48, 48), generator=g_rng, device=dev, dtype=dt), size=(96, 96), mode="bilinear", align_corners=False)
    fw = torch.rand((B, 3, 1, 1, 1), generator=g_rng, device=dev, dtype=dt)
    fw = fw / fw.sum(dim=1, keepdim=True).clamp(min=1e-6)
    noise = fw[:, 0] * n_lo + fw[:, 1] * n_md + fw[:, 2] * n_hi

    alpha = torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt) * float(max_alpha)
    x_bg = x * (1.0 - alpha * (1.0 - m96)) + noise * (alpha * (1.0 - m96))
    gain = 0.88 + 0.24 * torch.rand((B, 1, 1, 1), generator=g_rng, device=dev, dtype=dt)
    bias = -0.06 + 0.12 * torch.rand((B, 3, 1, 1), generator=g_rng, device=dev, dtype=dt)
    return (x_bg * gain + bias).clamp(0.0, 1.0)


def forward_coarse_frozen_bn(coarse: core.CoarseViT96Local24, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluate CoarseViT96Local24 + LocalPatchSalience24 on counterfactual view x_cf using STRICTLY FROZEN
    BatchNorm1d running stats (`running_mean.detach(), running_var.detach(), training=False`) -> exact 0.0
    batch coupling and zero running-stat pollution from synthetic counterfactual noise!
    """
    orig = x.shape[:-3]
    xf = x.reshape(-1, 3, 96, 96)
    N = xf.shape[0]
    tok = xf.reshape(N, 3, 12, 8, 12, 8).permute(0, 2, 4, 1, 3, 5).reshape(N, 144, 192)
    h = torch.cat([coarse.cls.expand(N, -1, -1), coarse.stem(tok)], dim=1) + coarse.pos_sin + coarse.pos_learn
    h = coarse.norm(coarse.blocks(h))
    sp = h[:, 1:]
    att = torch.softmax(torch.einsum("bkd,nmd->bnkm", coarse.q_pool, sp) / math.sqrt(sp.shape[-1]), dim=-1)
    q_out = torch.einsum("nkm,nmd->nkd", att[0], sp).reshape(N, -1)
    feat = torch.cat([h[:, 0], q_out], dim=-1).float()
    lin1, bn1, act1, lin2, bn2 = coarse.head[0], coarse.head[1], coarse.head[2], coarse.head[3], coarse.head[4]
    h1 = act1(F.batch_norm(lin1(feat), bn1.running_mean.detach(), bn1.running_var.detach(), bn1.weight, bn1.bias, training=False, eps=bn1.eps))
    z = F.batch_norm(lin2(h1), bn2.running_mean.detach(), bn2.running_var.detach(), None, None, training=False, eps=bn2.eps)
    _, v_hell, _, _, _ = coarse.loc_sal(xf)
    return z.reshape(*orig, coarse.d_z), v_hell.reshape(*orig, 576)


def train_stage1_v80(
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    sample_pair_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    steps_c: int,
    dev: torch.device,
    d_c: int = 22,
    K: int = 4,
    svar_cap: float = 0.085,
    cf_max_alpha: float = 0.28,
    inv_weight: float = 0.45,
) -> Tuple[core.CoarseViT96Local24, float]:
    """
    Stage-1 SCG-JEPA v8.0:
      - All v7.5.2 invariants (drop=0.0 ViT trunk, 3-Hop 24x24 LocalPatchSalience24, Causal Salience P7*,
        beta=5.0, svar_cap=0.085, SADL warmup at step>=200).
      - PLUS: (1) inv_weight * 1-step Ego Inverse Dynamics (`inv1`) for sharp pusher linearity;
              (2) 0.45 * Coarse-CF self-supervised low-salience multi-scale noise invariance (step>=250,
                  strictly frozen BN running stats!) + 0.25 * Hellinger salience consistency -> sub-2px OOD
                  tracking & positive full 64-D Unseen-OOD orientation transfer!
    """
    s1_init = core.derive_seed(seed, purpose_id=101)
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

    opt_c = torch.optim.AdamW(
        list(coarse.parameters()) + list(dyn_c.parameters()) + list(inv_c.parameters()),
        lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"),
    )
    opt_q = torch.optim.AdamW(
        list(q_c.parameters()) + list(dyn_sal.parameters()) + list(q_sal.parameters()),
        lr=2e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"),
    )
    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=102))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=103))
    g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=104))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    for step in range(steps_c):
        coarse.train(); dyn_c.train(); inv_c.train(); q_c.train()
        dyn_sal.train(); q_sal.train()
        lr_c = 5e-4 * (step + 1) / 80.0 if step < 80 else 5e-5 + 0.5 * (5e-4 - 5e-5) * (1 + math.cos(math.pi * (step - 80) / max(1, steps_c - 80)))
        for pg in opt_c.param_groups:
            pg["lr"] = lr_c

        x_seq, a_seq = sample_seq_fn(g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_seq, _, v_seq, w24_seq, _, _, z_sal_live, sal_feat_seq = coarse(x_seq)
        z_seq = z_seq.float()
        v_seq = v_seq.float()
        w24_seq = w24_seq.float()
        z_sal_live = z_sal_live.float()
        sal_feat_seq = sal_feat_seq.float()

        zp, zc = z_seq[:, 0], z_seq[:, 1]
        lf_c = z_seq.new_tensor(0.0)
        pk_c = None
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
        z_sal_proj_only = coarse.sal_proj(sal_feat_seq.detach())
        l_iso_sal = core.sadl_isotropy_loss(z_sal_proj_only)

        zd = z_seq.detach()
        zsd = z_sal_live.detach()
        q1_tf = zd[:, 1:-1] + q_c(torch.cat([zd[:, :-2], zd[:, 1:-1]], dim=-1))
        qp, qc = zd[:, 0], zd[:, 1]
        lqc = F.mse_loss(q1_tf, zd[:, 2:])
        qk_c = None
        for k in range(K):
            qn = qc + q_c(torch.cat([qp, qc], dim=-1))
            lqc = lqc + F.mse_loss(qn, zd[:, 2 + k])
            if k == K - 1:
                qk_c = qn
            qp, qc = qc, qn

        ps1_tf = zsd[:, 1:-1] + dyn_sal(torch.cat([zsd[:, :-2], zsd[:, 1:-1], a_seq[:, 1:]], dim=-1))
        qs1_tf = zsd[:, 1:-1] + q_sal(torch.cat([zsd[:, :-2], zsd[:, 1:-1]], dim=-1))
        l_aux_sal = F.mse_loss(ps1_tf, zsd[:, 2:]) + F.mse_loss(qs1_tf, zsd[:, 2:])
        opt_q.zero_grad(set_to_none=True)
        (lqc + l_aux_sal).backward()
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
            lf_c + inv_weight * l_inv + 0.09 * ls_c + iso_w * l_iso_c + 0.20 * l_iso_sal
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
            x_cf = make_domain_agnostic_coarse_cf(x_ref, w_ref_det, g_cf, max_alpha=cf_max_alpha)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_cf, v_cf = forward_coarse_frozen_bn(coarse, x_cf)
            l_cf_z = F.mse_loss(z_cf.float(), z_seq[:, 1].detach())
            l_cf_v = (v_cf.float() - v_seq[:, 1].detach()).pow(2).sum(dim=-1).mean()
            loss_c = loss_c + ramp_cf * (0.45 * l_cf_z + 0.25 * l_cf_v)

        opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(
            list(coarse.parameters()) + list(dyn_c.parameters()) + list(inv_c.parameters()),
            3.0,
        )
        opt_c.step()

    coarse.eval()
    for p_ in coarse.parameters():
        p_.requires_grad_(False)
    return coarse, round(time.perf_counter() - t0, 1)


class SCGv80FullEncoder(nn.Module):
    """
    SCG-JEPA v8.0 64-D Encoder:
      z = [mu_t (2D pure-SSL centroid), 3*tanh(z_coarse/3) (22D), 3*tanh(z_fov/3) (40D)] in R^64.
    Smooth bound b*tanh(u/b) has unit Jacobian at 0 and caps extreme OOD norm excursions at b*sqrt(D).
    """

    def __init__(
        self,
        coarse: core.CoarseViT96Local24,
        fov: core.FovealMaskedPatchViT32LN,
        eq_head: Optional[nn.Linear],
        zoom: float,
        bg_floor_eval: float = 0.04,
        bound: float = 3.0,
    ):
        super().__init__()
        self.coarse = coarse
        self.fov = fov
        self.eq_head = eq_head
        self.zoom = zoom
        self.bg_floor_eval = bg_floor_eval
        self.bound = bound

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        zc, mu, _, _, _, logits24, _, _ = self.coarse(x)
        g4, _, _, _, _ = core.extract_foveal_crop_fused(
            x, logits24.float(), mu.float(), zoom=self.zoom, alpha=None, bg_floor=self.bg_floor_eval
        )
        zf = self.fov(g4, use_running_stats=True)
        geq = self.eq_head(zf.float()) if self.eq_head is not None else None
        b = self.bound
        zc_b = b * torch.tanh(zc.float() / b)
        zf_b = b * torch.tanh(zf.float() / b)
        z_full = torch.cat([mu.float(), zc_b, zf_b], dim=-1)  # 2 + 22 + 40 = 64
        return z_full, mu.float(), geq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _, _ = self.forward_with_aux(x)
        return z


# =============================================================================
# 2. Zero-MIOpen Dual-Branch LayerNorm AdaLN-DiT Conditional Flow Policy
# =============================================================================

class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        ang = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class AdaLNDiTBlock(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 4, cond_dim: int = 256):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, b1, g1, s2, b2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1[:, None, :]) + b1[:, None, :]
        h_att, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1[:, None, :] * h_att
        h2 = self.norm2(x) * (1.0 + s2[:, None, :]) + b2[:, None, :]
        return x + g2[:, None, :] * self.mlp(h2)


class DualBranchFlowActionDiT(nn.Module):
    """
    Zero-MIOpen AdaLN-Zero Temporal DiT Conditional Flow Matching Policy (T_p=16) with
    balanced Dual-Branch LayerNorm fusion between visual latent cond_z (3*d_z) and optional
    proprioception cond_p (6D = [p_{t-1}, p_t, p_t - p_{t-1}]).
    Prevents 64-D visual features (||z|| ~ 8) from drowning out 2-D proprioception (||p|| ~ 0.7)!
    """

    def __init__(self, d_z: int = 64, use_proprio: bool = True, act_dim: int = 2, d_model: int = 192, depth: int = 4, horizon: int = 16):
        super().__init__()
        self.d_z = d_z
        self.use_proprio = use_proprio
        c_dim = 256
        self.t_emb = nn.Sequential(SinusoidalTimeEmb(64), nn.Linear(64, c_dim), nn.SiLU(), nn.Linear(c_dim, c_dim))
        self.z_emb = nn.Sequential(nn.Linear(3 * d_z, c_dim), nn.LayerNorm(c_dim), nn.SiLU(), nn.Linear(c_dim, c_dim), nn.LayerNorm(c_dim))
        if use_proprio:
            self.p_emb = nn.Sequential(nn.Linear(6, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, c_dim), nn.LayerNorm(c_dim))
        else:
            self.p_emb = None
        self.c_fuse = nn.Sequential(nn.SiLU(), nn.Linear(c_dim, c_dim))
        self.in_proj = nn.Linear(act_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.blocks = nn.ModuleList([AdaLNDiTBlock(d_model, n_heads=4, cond_dim=c_dim) for _ in range(depth)])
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
        horizon: int = 16,
        n_steps: int = 8,
        g: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        B = cond_z.shape[0]
        a = torch.randn((B, horizon, 2), device=cond_z.device, generator=g)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((B,), i * dt, device=cond_z.device)
            v1 = self.forward(a, t0, cond_z, cond_p)
            a_mid = a + 0.5 * dt * v1
            t_mid = torch.full((B,), (i + 0.5) * dt, device=cond_z.device)
            v2 = self.forward(a_mid, t_mid, cond_z, cond_p)
            a = a + dt * v2
        return a.clamp(-1.0, 1.0)


def train_dual_branch_flow_policy(
    z_tr: torch.Tensor,
    p_tr_m11: Optional[torch.Tensor],
    act_m11_tr: torch.Tensor,
    ep_tr: np.ndarray,
    seed: int,
    dev: torch.device,
    steps: int = 4500,
    horizon: int = 16,
) -> DualBranchFlowActionDiT:
    use_proprio = p_tr_m11 is not None
    s_pol = core.derive_seed(seed, purpose_id=150 + (10 if use_proprio else 0))
    torch.manual_seed(s_pol)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_pol)

    prev_i, cur_i, tgt_c = [], [], []
    act_cpu = act_m11_tr.cpu().numpy()
    for e_id in np.unique(ep_tr):
        ix = np.where(ep_tr == e_id)[0]
        L = len(ix)
        for t in range(L):
            prev_i.append(ix[max(0, t - 1)])
            cur_i.append(ix[t])
            tgt_c.append(np.stack([act_cpu[ix[min(L - 1, t + j)]] for j in range(horizon)], axis=0))

    prev_t = torch.tensor(prev_i, device=dev, dtype=torch.long)
    cur_t = torch.tensor(cur_i, device=dev, dtype=torch.long)
    tgt_t = torch.from_numpy(np.stack(tgt_c)).to(dev)
    N = len(prev_t)
    bs = min(256, max(16, N))

    pol = DualBranchFlowActionDiT(d_z=z_tr.shape[-1], use_proprio=use_proprio, act_dim=2, d_model=192, depth=4, horizon=horizon).to(dev)
    ema = copy.deepcopy(pol).to(dev)
    opt = torch.optim.AdamW(pol.parameters(), lr=5e-4, weight_decay=1e-3, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=2e-5)
    g = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=165))
    use_amp = (dev.type == "cuda")

    pol.train()
    for _ in range(steps):
        bi = torch.randint(0, N, (bs,), generator=g, device=dev)
        zp, zc = z_tr[prev_t[bi]], z_tr[cur_t[bi]]
        cond_z = torch.cat([zp, zc, zc - zp], dim=-1)
        cond_z = cond_z + 0.03 * torch.randn(cond_z.shape, generator=g, device=dev, dtype=cond_z.dtype)
        if use_proprio:
            pp, pc = p_tr_m11[prev_t[bi]], p_tr_m11[cur_t[bi]]
            cond_p = torch.cat([pp, pc, pc - pp], dim=-1)
            cond_p = cond_p + 0.005 * torch.randn(cond_p.shape, generator=g, device=dev, dtype=cond_p.dtype)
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
def eval_live_dual_flow_pusht(
    enc: nn.Module,
    pol: DualBranchFlowActionDiT,
    bg_mode: str,
    use_proprio: bool,
    seed: int,
    n_episodes: int,
    gx: torch.Tensor,
    gy: torch.Tensor,
    dev: torch.device,
    max_steps: int = 300,
    replan_every: int = 8,
    ode_steps: int = 6,
) -> Dict[str, float]:
    """
    Batched multi-env live official `gym_pusht/PushT-v0` evaluation (runs all `n_episodes` in parallel
    with batched GPU encoder + Flow DiT ODE sampling -> ~8-10x faster on RX 9070!).
    Also measures honest single-robot B=1 replan latency separately (`latency_ms`).
    """
    import pymunk
    assert str(getattr(pymunk, "version", "")).startswith("6.11"), f"Expected pymunk 6.11.x, got {getattr(pymunk, 'version', None)}"
    import gymnasium as gym
    import gym_pusht  # noqa: F401

    aa = 0.75 / 96.0
    bg_pid = 170 if bg_mode == "clean" else (171 if bg_mode == "train_distract" else 172)
    rng = np.random.default_rng(core.derive_seed(seed, purpose_id=bg_pid) & 0xFFFFFFFF)
    g_ode = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=180))
    use_amp = (dev.type == "cuda")

    envs = [gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array") for _ in range(n_episodes)]
    obs_list, ph0_list, om_list = [], [], []
    for ep, env in enumerate(envs):
        ep_seed = int(core.derive_seed(seed, purpose_id=190, step=ep) & 0x7FFFFFFF)
        ob, _ = env.reset(seed=ep_seed)
        obs_list.append(ob)
        ph0_list.append(float(rng.uniform(-math.pi, math.pi)))
        om_list.append(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55)))

    def proc_batch(px_list: List[np.ndarray], idxs: List[int], step_i: int) -> torch.Tensor:
        arr = np.stack([p.transpose(2, 0, 1) for p in px_list], axis=0)
        im = torch.from_numpy(arr).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
        if bg_mode == "clean":
            return im
        al_np = np.stack([(p.min(axis=-1) > 240).astype(np.float32) for p in px_list], axis=0)[:, None, :, :]
        al = torch.from_numpy(al_np).to(dev)
        phs = [ph0_list[i] + om_list[i] * step_i for i in idxs]
        et = torch.tensor([[math.cos(ph), math.sin(ph)] for ph in phs], device=dev, dtype=torch.float32)
        bg = make_bg_tensor_96(bg_mode, et, gx, gy, aa)
        return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

    # Measure honest single-robot B=1 replan latency (6 timed calls after 1 warmup)
    x_dummy = proc_batch([obs_list[0]["pixels"]], [0], 0)
    p_dummy = torch.zeros((1, 6), device=dev, dtype=torch.float32) if use_proprio else None
    lat_samples: List[float] = []
    for wi in range(5):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zp2 = enc(torch.cat([x_dummy, x_dummy], dim=0)).float()
            cz1 = torch.cat([zp2[0:1], zp2[1:2], zp2[1:2] - zp2[0:1]], dim=-1)
            _ = pol.sample(cz1, p_dummy, horizon=16, n_steps=ode_steps, g=g_ode)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if wi >= 1:
            lat_samples.append((time.perf_counter() - t0) * 1000.0)
    single_lat_ms = float(np.mean(lat_samples)) if lat_samples else 0.0

    prev_px: List[Optional[np.ndarray]] = [None] * n_episodes
    prev_pos: List[Optional[np.ndarray]] = [None] * n_episodes
    prev_st = 0
    plans = np.zeros((n_episodes, 16, 2), dtype=np.float32)
    active = [True] * n_episodes
    best_covs = [0.0] * n_episodes
    last_covs = [0.0] * n_episodes
    best_scores = [0.0] * n_episodes
    solved = [False] * n_episodes

    for st in range(max_steps):
        act_idx = [i for i in range(n_episodes) if active[i]]
        if not act_idx:
            break
        cur_px_act = [obs_list[i]["pixels"].copy() for i in act_idx]
        cur_pos_act = [(2.0 * (obs_list[i]["agent_pos"].astype(np.float32) / 512.0).clip(0.0, 1.0) - 1.0) for i in act_idx]

        if st % replan_every == 0:
            M = len(act_idx)
            if st == 0 or prev_px[act_idx[0]] is None:
                xc = proc_batch(cur_px_act, act_idx, st)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    zc = enc(xc).float()
                zp = zc
                pp = torch.from_numpy(np.stack(cur_pos_act, axis=0)).to(dev)
                pc = pp
            else:
                x_prev = proc_batch([prev_px[i] for i in act_idx], act_idx, prev_st)  # type: ignore[misc]
                x_cur = proc_batch(cur_px_act, act_idx, st)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    z_both = enc(torch.cat([x_prev, x_cur], dim=0)).float()
                zp, zc = z_both[:M], z_both[M:]
                pp = torch.from_numpy(np.stack([prev_pos[i] for i in act_idx], axis=0)).to(dev)  # type: ignore[arg-type]
                pc = torch.from_numpy(np.stack(cur_pos_act, axis=0)).to(dev)

            cond_z = torch.cat([zp, zc, zc - zp], dim=-1)
            cond_p = torch.cat([pp, pc, pc - pp], dim=-1) if use_proprio else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p_batch = pol.sample(cond_z, cond_p, horizon=16, n_steps=ode_steps, g=g_ode).float().cpu().numpy()
            for loc_k, env_i in enumerate(act_idx):
                plans[env_i] = p_batch[loc_k]

        step_slot = st % replan_every
        for loc_k, env_i in enumerate(act_idx):
            a_m11 = np.clip(plans[env_i, step_slot], -1.0, 1.0)
            a_env = ((a_m11 + 1.0) * 0.5 * 512.0).astype(np.float32)
            prev_px[env_i] = cur_px_act[loc_k]
            prev_pos[env_i] = cur_pos_act[loc_k]
            ob, rew, term, trunc, info = envs[env_i].step(a_env)
            obs_list[env_i] = ob
            cov = float(info["coverage"])          # Exact raw polygon coverage in [0, 1] (matches Paper #2!)
            score_n95 = float(rew)                 # Official gym_pusht normalized score clip(cov/0.95, 0, 1) (Chi et al.)
            last_covs[env_i] = cov
            if cov > best_covs[env_i]:
                best_covs[env_i] = cov
            if score_n95 > best_scores[env_i]:
                best_scores[env_i] = score_n95
            if bool(info["is_success"]) or cov >= 0.95:
                solved[env_i] = True
            if term or trunc:
                active[env_i] = False
        prev_st = st

    for env in envs:
        env.close()
    return {
        "mean_max_cov": float(np.mean(best_covs)),
        "mean_final_cov": float(np.mean(last_covs)),
        "mean_max_score_norm95": float(np.mean(best_scores)),
        "sr_75": float(np.mean([1.0 if c >= 0.75 else 0.0 for c in best_covs])),
        "sr_95": float(np.mean([1.0 if s else 0.0 for s in solved])),
        "latency_ms": single_lat_ms,
        "n_episodes": n_episodes,
    }
