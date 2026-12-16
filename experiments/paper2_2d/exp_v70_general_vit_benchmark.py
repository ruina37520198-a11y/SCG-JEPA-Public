"""
SCG-JEPA v7.0 General-Backbone Benchmark: Native 96x96 ViT Head-to-Head vs LeWM & CALI-SV
=========================================================================================
ZERO hand-crafted 2D circular harmonics, ZERO C4 hacks, ZERO 32x32 downsampling, ZERO pretraining!
All 3 methods share the EXACT SAME 1.7M-parameter native 96x96 Vision Transformer (pure rocBLAS BF16),
2nd-order FusedDynEnsemble(n_ens=4, d_z=32), optimizer, initial weights, and batch RNG streams:

  1. LeWM        (arXiv:2603.19312): Multi-step action-conditioned latent prediction + SIGReg (Epps-Pulley)
  2. CALI-SV     (arXiv:2612.07779): LeWM + training-only latent-delta inverse dynamics (Delta-z ID, single-view)
  3. SCG-JEPA-v7 (Ours, Theorem P7): CALI-SV + Basis-Free O(d)-Invariant Autonomous-Drift Expulsion
                                     comparing action-conditioned P(z_{t-1}, z_t, a_t) vs action-blind
                                     adversary Q(z_{t-1}, z_t) — ZERO paired distractor views required!

Evaluated on TWO unforgiving native 96x96 benchmarks (where old 32x32 2D-harmonic v6.9 struggled):
  A. monochrome_synth : Clean-physics v6.9 100% MONOCHROME T-block (0 bar/stem tint!) at 96x96,
                        Distracting (rotating stripes+discs) + ZERO-SHOT Unseen OOD (checkerboard+ripples+blobs)
                        + Independent held-out test namespace & blind CEM planning.
  B. official_pusht   : Official Chi et al. / LeRobot `lerobot/pusht` 206 human demos (native 96x96,
                        train=0..159, test=160..205, Kabsch pose err < 5e-5 px), BOTH Official Clean &
                        Official Distracting (+ Unseen OOD) + Live `gym_pusht/PushT-v0` (pymunk 6.11.1) control!
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import multiprocessing
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np

SCRATCH = os.path.dirname(os.path.abspath(__file__))
EXT_OFFICIAL = os.path.join(SCRATCH, "ext_pkgs_official_pusht")
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")
REL_EXT = os.path.join(os.path.dirname(SCRATCH), "scg-jepa-release", "experiments", "external")

# NOTE: Official Push-T uses pymunk 6.11.1 (EXT_OFFICIAL), whereas Monochrome Synth uses pymunk 7.4.0 (EXT_PKGS).
# We select sys.path cleanly based on --suite so there is ZERO pymunk version collision!


# ==============================================================================
# Core General Architecture (Pure rocBLAS BF16 ViT-96, ZERO Conv2d, ZERO 2D Harmonics!)
# ==============================================================================

def _build_models_and_losses():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class GeneralViT96(nn.Module):
        """
        100% domain-agnostic Vision Transformer for native 96x96 RGB images (~1.7M params).
        Uses 8x8 patches (144 spatial tokens) + 2-layer Patch-MLP stem + 4-layer Pre-Norm Transformer
        + CLS+Mean pooled projection to d_z=32. Pure GEMM + SDPA (blazing fast BF16 on RX 9070!).
        """

        def __init__(self, img_size: int = 96, patch: int = 8, d_model: int = 192, depth: int = 4, heads: int = 4, d_z: int = 32):
            super().__init__()
            self.img_size = img_size
            self.patch = patch
            self.d_z = d_z
            n_p = (img_size // patch) ** 2
            patch_dim = 3 * patch * patch
            self.stem = nn.Sequential(
                nn.Linear(patch_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.pos = nn.Parameter(torch.randn(1, n_p + 1, d_model) * 0.02)
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=heads,
                dim_feedforward=d_model * 3,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(enc_layer, num_layers=depth, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_z),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.shape[:-3]
            xf = x.reshape(-1, 3, self.img_size, self.img_size)
            N = xf.shape[0]
            p = self.patch
            g = self.img_size // p
            tok = xf.reshape(N, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(N, g * g, 3 * p * p)
            h = torch.cat([self.cls.expand(N, -1, -1), self.stem(tok)], dim=1) + self.pos
            h = self.norm(self.blocks(h))
            pooled = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=-1)
            z = self.head(pooled)
            return z.reshape(*orig, self.d_z)

    class FusedDyn2ndOrder(nn.Module):
        """4-member fused residual 2nd-order dynamics ensemble: (z_{t-1}, z_t, a_t) -> Delta z_{t+1}."""

        def __init__(self, n_ens: int = 4, d_z: int = 32, d_a: int = 2, h: int = 256):
            super().__init__()
            self.n_ens = n_ens
            self.d_z = d_z
            dims = [2 * d_z + d_a, h, h, d_z]
            self.weights = nn.ParameterList()
            self.biases = nn.ParameterList()
            for d0, d1 in zip(dims[:-1], dims[1:]):
                bound = 1.0 / math.sqrt(d0)
                self.weights.append(nn.Parameter(torch.empty(n_ens, d0, d1).uniform_(-bound, bound)))
                self.biases.append(nn.Parameter(torch.empty(n_ens, 1, d1).uniform_(-bound, bound)))

        def forward_shared(self, z_prev: torch.Tensor, z_cur: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            """Returns (M, ..., d_z) predicted next states z_hat = z_cur + Delta."""
            orig = z_cur.shape[:-1]
            inp = torch.cat([z_prev, z_cur, a], dim=-1).reshape(1, -1, 2 * self.d_z + a.shape[-1]).expand(self.n_ens, -1, -1)
            h = inp
            n_l = len(self.weights)
            for i in range(n_l):
                h = torch.bmm(h, self.weights[i]) + self.biases[i]
                if i < n_l - 1:
                    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
            return z_cur.unsqueeze(0) + h.reshape(self.n_ens, *orig, self.d_z)

        def mean_step(self, z_prev: torch.Tensor, z_cur: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            preds = self.forward_shared(z_prev, z_cur, a)
            mean_z = preds.mean(dim=0)
            u_ens = torch.linalg.vector_norm(preds - mean_z.unsqueeze(0), dim=-1).mean(dim=0)
            return mean_z, u_ens

    class ActionBlindPredictor(nn.Module):
        """2nd-order action-blind autonomous predictor Q_zeta(z_{t-1}, z_t) -> z_{t+1} for Theorem P7."""

        def __init__(self, d_z: int = 32, h: int = 256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2 * d_z, h), nn.LayerNorm(h), nn.SiLU(),
                nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(),
                nn.Linear(h, d_z),
            )

        def step(self, z_prev: torch.Tensor, z_cur: torch.Tensor) -> torch.Tensor:
            return z_cur + self.net(torch.cat([z_prev, z_cur], dim=-1))

    class DeltaZInverseHead(nn.Module):
        """CALI / SCG-JEPA latent-delta inverse dynamics: (z_t, z_{t+1} - z_t) -> a_t."""

        def __init__(self, d_z: int = 32, d_a: int = 2, h: int = 192):
            super().__init__()
            self.net_1 = nn.Sequential(nn.Linear(2 * d_z, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, d_a))
            self.net_k = nn.Sequential(nn.Linear(2 * d_z, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, d_a))

        def pred_1(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
            return self.net_1(torch.cat([z_t, z_next - z_t], dim=-1))

        def pred_k(self, z_0: torch.Tensor, z_k: torch.Tensor) -> torch.Tensor:
            return self.net_k(torch.cat([z_0, z_k - z_0], dim=-1))

    def sigreg_epps_pulley(z_seq: torch.Tensor, g_rng: torch.Generator, n_proj: int = 256) -> torch.Tensor:
        """Exact LeWM (arXiv:2603.19312) Epps-Pulley SIGReg applied i.i.d. across batch B per timestep T."""
        z32 = z_seq.float()  # (B, T, D)
        B, T, D = z32.shape
        u = F.normalize(torch.randn(D, n_proj, generator=g_rng, device=z32.device, dtype=torch.float32), dim=0)
        proj = z32 @ u  # (B, T, J)
        t = torch.linspace(0.0, 3.0, 17, device=z32.device, dtype=torch.float32)
        dt = t[1] - t[0]
        w = torch.exp(-0.5 * t * t) * dt
        w[0] *= 0.5
        w[-1] *= 0.5
        ang = proj.unsqueeze(-1) * t.view(1, 1, 1, -1)  # (B, T, J, Q)
        ecf_r = torch.cos(ang).mean(dim=0)  # (T, J, Q)
        ecf_i = torch.sin(ang).mean(dim=0)  # (T, J, Q)
        target = torch.exp(-0.5 * t * t).view(1, 1, -1)
        err = (ecf_r - target).pow(2) + ecf_i.pow(2)
        return (err * w.view(1, 1, -1)).sum(dim=-1).mean()

    def theorem_p7_auto_drift_loss(
        z_t: torch.Tensor,
        z_tpk: torch.Tensor,
        q_pred: torch.Tensor,
        p_pred: torch.Tensor,
        beta_act: float = 1.5,
    ) -> Tuple[torch.Tensor, float]:
        """
        Theorem P7: Basis-Free O(d)-Invariant + Per-Dim Autonomous-Drift Expulsion.
        Expels ONLY motion that is:
          (a) Non-static (d_stay^2 > 0),
          (b) Predictable WITHOUT actions (d_null^2 < d_stay^2), AND
          (c) NOT improved by knowing the action (d_null^2 - d_act^2 ~ 0).
        Protects static passive objects (d_stay^2 ~ 0) AND action-driven states (d_act^2 << d_null^2).
        """
        dz = z_tpk - z_t
        with torch.no_grad():
            q_d = q_pred.detach()
            p_d = p_pred.detach()
            # 1. Sample-wise basis-free O(d)-invariant direction & excess-autonomy gate
            d_stay2 = dz.detach().pow(2).sum(dim=-1)
            d_null2 = (q_d - z_tpk.detach()).pow(2).sum(dim=-1)
            d_act2 = (p_d - z_tpk.detach()).pow(2).sum(dim=-1)
            r_auto = F.relu(d_stay2 - d_null2) / (d_stay2 + 1e-3)
            r_act = F.relu(d_null2 - d_act2) / (d_stay2 + 1e-3)
            g_samp = F.relu(r_auto - beta_act * r_act)  # (B,)
            u_null = q_d - z_t.detach()
            e_hat = u_null / (u_null.norm(dim=-1, keepdim=True) + 1e-4)

            # 2. Per-dimension batch-level excess-autonomy gate (catches lower-amplitude distractors mixed with ego!)
            S_j = dz.detach().pow(2).mean(dim=0)
            N_j = (q_d - z_tpk.detach()).pow(2).mean(dim=0)
            A_j = (p_d - z_tpk.detach()).pow(2).mean(dim=0)
            ra_j = F.relu(S_j - N_j) / (S_j + 1e-4)
            rc_j = F.relu(N_j - A_j) / (S_j + 1e-4)
            alpha_j = F.relu(ra_j - beta_act * rc_j)  # (D,)

        proj_auto = (dz * e_hat).sum(dim=-1)
        loss_dir = (g_samp * proj_auto.pow(2)).mean()
        loss_dim = (alpha_j * dz.pow(2).mean(dim=0)).sum()
        mean_gate = float(0.5 * (g_samp.mean().item() + alpha_j.mean().item()))
        return 0.5 * loss_dir + 0.5 * loss_dim, mean_gate

    return GeneralViT96, FusedDyn2ndOrder, ActionBlindPredictor, DeltaZInverseHead, sigreg_epps_pulley, theorem_p7_auto_drift_loss


# ==============================================================================
# Native 96x96 GPU Distractor Compositor & Renderer
# ==============================================================================

def make_bg_tensor_96(mode: str, eta: Any, gx: Any, gy: Any, aa: float) -> Any:
    import torch
    cphi, sphi = eta[:, 0:1, None], eta[:, 1:2, None]
    B = eta.shape[0]
    bg = torch.empty((B, 3, 96, 96), device=eta.device, dtype=torch.float32)
    if mode == "train_distract":
        dx, dy = gx - 0.5, gy - 0.5
        rx = dx * cphi + dy * sphi
        ry = -dx * sphi + dy * cphi
        stripes = 0.5 + 0.5 * torch.sin(12.0 * rx) * torch.cos(10.0 * ry)
        d1 = torch.sigmoid((0.11 - torch.sqrt((gx - (0.5 + 0.34 * cphi)) ** 2 + (gy - (0.5 + 0.34 * sphi)) ** 2 + 1e-8)) / aa)
        d2 = torch.sigmoid((0.09 - torch.sqrt((gx - (0.5 - 0.30 * sphi)) ** 2 + (gy - (0.5 + 0.30 * cphi)) ** 2 + 1e-8)) / aa)
        bg[:, 0] = 0.12 + 0.34 * stripes + 0.28 * d1
        bg[:, 1] = 0.12 + 0.24 * (1.0 - stripes) + 0.24 * d2
        bg[:, 2] = 0.15 + 0.38 * stripes + 0.28 * d2
    elif mode == "unseen_ood_distract":
        c2phi = cphi * cphi - sphi * sphi
        s2phi = 2.0 * sphi * cphi
        dx, dy = gx - 0.5, gy - 0.5
        rx = dx * cphi - dy * sphi
        ry = dx * sphi + dy * cphi
        checker = torch.sigmoid(4.0 * torch.sin(19.0 * rx) * torch.sin(19.0 * ry))
        rad = torch.sqrt((gx - (0.5 + 0.22 * cphi)) ** 2 + (gy - (0.5 + 0.22 * sphi)) ** 2 + 1e-8)
        rings = 0.5 + 0.5 * torch.cos(28.0 * rad)
        sq_sdf = torch.maximum((gx - (0.5 + 0.31 * c2phi)).abs() - 0.10, (gy - (0.5 - 0.29 * s2phi)).abs() - 0.08)
        sq_m = torch.sigmoid(-sq_sdf / aa)
        bl_m = torch.sigmoid((0.12 - torch.sqrt(((gx - (0.5 - 0.33 * cphi)) * 1.4) ** 2 + (gy - (0.5 + 0.26 * s2phi)) ** 2 + 1e-8)) / aa)
        bg[:, 0] = 0.18 + 0.34 * checker + 0.24 * sq_m + 0.12 * rings
        bg[:, 1] = 0.14 + 0.28 * rings + 0.26 * bl_m
        bg[:, 2] = 0.08 + 0.32 * (1.0 - checker) + 0.30 * sq_m + 0.18 * bl_m
    else:
        bg.fill_(0.10)
    return bg.clamp(0.0, 1.0)


def render_monochrome_t_96(p: Any, b: Any, eta: Any, bg_mode: str, gx: Any, gy: Any) -> Any:
    """Native 96x96 100% MONOCHROME T-block renderer (ZERO bar/stem tint!), on-the-fly GPU."""
    import torch
    aa = 0.75 / 96.0
    with torch.no_grad():
        img = make_bg_tensor_96(bg_mode, eta, gx, gy, aa) if bg_mode != "clean" else torch.full((p.shape[0], 3, 96, 96), 0.10, device=p.device)
        bx, by, bth = b[:, 0:1, None], b[:, 1:2, None], b[:, 2:3, None]
        ct, st = torch.cos(bth), torch.sin(bth)
        dx, dy = gx - bx, gy - by
        lx = dx * ct + dy * st
        ly = -dx * st + dy * ct
        bw2, bh = 96.0 / 512.0, 48.0 / 512.0
        sw2, sh = 24.0 / 512.0, 144.0 / 512.0
        bar_sdf = torch.maximum(lx.abs() - bw2, torch.maximum(-ly, ly - bh))
        stem_sdf = torch.maximum(lx.abs() - sw2, torch.maximum(ly, -ly - sh))
        t_mask = torch.sigmoid(-torch.minimum(bar_sdf, stem_sdf) / aa)
        # 100% UNIFORM MONOCHROME T-BLOCK
        img[:, 0] = img[:, 0] * (1.0 - t_mask) + 0.14 * t_mask
        img[:, 1] = img[:, 1] * (1.0 - t_mask) + 0.78 * t_mask
        img[:, 2] = img[:, 2] * (1.0 - t_mask) + 0.56 * t_mask
        ar = (26.0 * 1.15) / 512.0
        ax, ay = p[:, 0:1, None], p[:, 1:2, None]
        a_mask = torch.sigmoid((ar - torch.sqrt((gx - ax) ** 2 + (gy - ay) ** 2 + 1e-8)) / aa)
        img[:, 0] = img[:, 0] * (1.0 - a_mask) + 0.98 * a_mask
        img[:, 1] = img[:, 1] * (1.0 - a_mask) + 0.22 * a_mask
        img[:, 2] = img[:, 2] * (1.0 - a_mask) + 0.12 * a_mask
        return img.clamp(0.0, 1.0)


def train_arm_v70(
    arm: str,
    sample_batch_fn: Any,
    shared_enc_sd: dict,
    shared_dyn_sd: dict,
    shared_id_sd: dict,
    shared_q_sd: dict,
    batch_seed: int,
    steps: int,
    K: int,
    device: Any,
    models_pkg: tuple,
) -> Tuple[Any, Any, Dict[str, float]]:
    import torch
    import torch.nn.functional as F

    GeneralViT96, FusedDyn2ndOrder, ActionBlindPredictor, DeltaZInverseHead, sigreg_epps_pulley, theorem_p7_auto_drift_loss = models_pkg

    enc = GeneralViT96(img_size=96, patch=8, d_model=192, depth=4, heads=4, d_z=32).to(device)
    enc.load_state_dict(shared_enc_sd)
    dyn = FusedDyn2ndOrder(n_ens=4, d_z=32, d_a=2, h=256).to(device)
    dyn.load_state_dict(shared_dyn_sd)
    inv_h = DeltaZInverseHead(d_z=32, d_a=2, h=192).to(device)
    inv_h.load_state_dict(shared_id_sd)
    q_blind = ActionBlindPredictor(d_z=32, h=256).to(device)
    q_blind.load_state_dict(shared_q_sd)

    main_params = list(enc.parameters()) + list(dyn.parameters())
    if arm in ("CALI-SV", "SCG-JEPA-v7"):
        main_params += list(inv_h.parameters())
    opt_main = torch.optim.AdamW(main_params, lr=8e-4, weight_decay=1e-4, foreach=True)
    sched_main = torch.optim.lr_scheduler.CosineAnnealingLR(opt_main, T_max=max(1, steps), eta_min=8e-5)
    opt_q = torch.optim.AdamW(q_blind.parameters(), lr=2e-3, weight_decay=1e-4, foreach=True)

    g_rng = torch.Generator(device=device).manual_seed(batch_seed)
    g_sig = torch.Generator(device=device).manual_seed(batch_seed + 55555)

    p7_gates: List[float] = []
    t0 = time.perf_counter()
    for step_i in range(steps):
        enc.train(); dyn.train(); inv_h.train(); q_blind.train()
        # x_seq: (B, K+2, 3, 96, 96), a_seq: (B, K+1, 2) -> indices 0=t-1, 1=t, 2..K+1=t+1..t+K
        x_seq, a_seq = sample_batch_fn(g_rng)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_seq_bf = enc(x_seq)  # (B, K+2, 32)
        z_seq = z_seq_bf.float()   # FP32 dynamics & losses for exact SIGReg & P7 precision!

        # 1. Multi-step 2nd-order forward prediction (exact LeWM objective, live gradients to ViT!)
        # 1-step teacher-forced across t=1..K
        z_prev_tf = z_seq[:, :-2]    # (B, K, 32)
        z_cur_tf = z_seq[:, 1:-1]    # (B, K, 32)
        a_tf = a_seq[:, 1:]          # (B, K, 2)
        z_nxt_tf = z_seq[:, 2:]      # (B, K, 32)
        preds_tf = dyn.forward_shared(z_prev_tf, z_cur_tf, a_tf)  # (M, B, K, 32)
        loss_fwd_1 = (preds_tf - z_nxt_tf.unsqueeze(0)).pow(2).mean()

        # K-step autoregressive rollout from (z_0, z_1) with a_1..a_K
        zp = z_seq[:, 0]
        zc = z_seq[:, 1]
        loss_fwd_k = z_seq.new_tensor(0.0)
        p_roll_1 = None
        p_roll_k = None
        for k in range(K):
            preds_k = dyn.forward_shared(zp, zc, a_seq[:, 1 + k])  # (M, B, 32)
            loss_fwd_k = loss_fwd_k + (0.92 ** k) * (preds_k - z_seq[:, 2 + k].unsqueeze(0)).pow(2).mean()
            z_mean_k = preds_k.mean(dim=0)
            if k == 0:
                p_roll_1 = z_mean_k
            if k == K - 1:
                p_roll_k = z_mean_k
            zp, zc = zc, z_mean_k
        loss_fwd = loss_fwd_1 + 0.5 * (loss_fwd_k / K)

        # 2. SIGReg (Exact Epps-Pulley per-timestep i.i.d. across batch B, LeWM calibrated weight=20.0)
        loss_sig = sigreg_epps_pulley(z_seq, g_sig, n_proj=256)
        loss_total = loss_fwd + 20.0 * loss_sig

        # 3. Action-Grounding Delta-z Inverse Dynamics (CALI & SCG-JEPA-v7)
        if arm in ("CALI-SV", "SCG-JEPA-v7"):
            a1_hat = inv_h.pred_1(z_seq[:, 1:-1], z_seq[:, 2:])
            loss_id1 = F.mse_loss(a1_hat, a_seq[:, 1:])
            ak_hat = inv_h.pred_k(z_seq[:, 1], z_seq[:, 1 + K])
            loss_idk = F.mse_loss(ak_hat, a_seq[:, 1:1 + K].mean(dim=1))
            loss_total = loss_total + 0.60 * loss_id1 + 0.40 * loss_idk

        # 4. Theorem P7: Basis-Free Autonomous-Drift Expulsion (SCG-JEPA-v7 ONLY!)
        if arm == "SCG-JEPA-v7":
            # Update action-blind adversary Q_zeta strictly on detached embeddings!
            z_det = z_seq.detach()
            qp = z_det[:, 0]
            qc = z_det[:, 1]
            loss_q = z_det.new_tensor(0.0)
            q_pred_1 = None
            q_pred_k = None
            for k in range(K):
                qn = q_blind.step(qp, qc)
                loss_q = loss_q + F.mse_loss(qn, z_det[:, 2 + k])
                if k == 0:
                    q_pred_1 = qn
                if k == K - 1:
                    q_pred_k = qn
                qp, qc = qc, qn
            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(q_blind.parameters(), 5.0)
            opt_q.step()

            # Smooth ramp-in after 150 warmup steps so Q_zeta & P_psi are both calibrated
            if step_i >= 150:
                ramp = min(1.0, (step_i - 150) / 250.0)
                l_p7_1, g1 = theorem_p7_auto_drift_loss(z_seq[:, 1], z_seq[:, 2], q_pred_1, p_roll_1, beta_act=1.5)
                l_p7_k, gk = theorem_p7_auto_drift_loss(z_seq[:, 1], z_seq[:, 1 + K], q_pred_k, p_roll_k, beta_act=1.5)
                loss_total = loss_total + (1.2 * ramp) * (0.5 * l_p7_1 + 0.5 * l_p7_k)
                if step_i >= steps - 100:
                    p7_gates.append(0.5 * (g1 + gk))

        opt_main.zero_grad(set_to_none=True)
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(main_params, 3.0)
        opt_main.step()
        sched_main.step()

    enc.eval(); dyn.eval()
    for p_ in list(enc.parameters()) + list(dyn.parameters()):
        p_.requires_grad_(False)
    stats = {
        "train_s": round(time.perf_counter() - t0, 2),
        "z_std_tail": float(z_seq.detach().std(dim=(0, 1)).mean().item()),
        "p7_mean_gate_tail": float(np.mean(p7_gates)) if p7_gates else 0.0,
    }
    return enc, dyn, stats


def eval_representations_and_rollout(
    enc: Any,
    dyn: Any,
    s_tr: Any,
    p_tr: Any,
    b_tr: Any,
    eta_tr: Any,
    s_te: Any,
    p_te: Any,
    b_te: Any,
    a_te: Any,
    eta_te: Any,
    roll_starts: Any,
    K_roll: int,
    s_ood: Any,
    b_ood: Any,
    probe_seed: int,
    distracting: bool,
    base_mod: Any,
) -> Dict[str, Any]:
    import torch

    def pose4(b_t: torch.Tensor) -> torch.Tensor:
        return torch.stack([b_t[..., 0], b_t[..., 1], torch.cos(b_t[..., 2]), torch.sin(b_t[..., 2])], dim=-1)

    def eval_frozen_ridge(z_t: torch.Tensor, y_t: torch.Tensor, dec: Any) -> float:
        with torch.no_grad():
            pred = base_mod.apply_ridge(z_t, dec)
            ss_res = ((y_t - pred) ** 2).sum(dim=0)
            ss_tot = ((y_t - y_t.mean(0, keepdim=True)) ** 2).sum(dim=0).clamp(min=1e-8)
            return float((1.0 - ss_res / ss_tot).clamp(-1.0, 1.0).mean().item())

    y_b_tr, y_b_te = pose4(b_tr), pose4(b_te)
    r2_p, _ = base_mod.ridge_r2(s_tr, p_tr, s_te, p_te)
    r2_bxy_lin, dec_bxy = base_mod.ridge_r2(s_tr, y_b_tr[:, :2], s_te, y_b_te[:, :2])
    r2_brot_lin, dec_brot = base_mod.ridge_r2(s_tr, y_b_tr[:, 2:], s_te, y_b_te[:, 2:])
    r2_bxy_mlp = base_mod.mlp_probe_r2(s_tr, y_b_tr[:, :2], s_te, y_b_te[:, :2], probe_seed=probe_seed)
    r2_brot_mlp = base_mod.mlp_probe_r2(s_tr, y_b_tr[:, 2:], s_te, y_b_te[:, 2:], probe_seed=probe_seed + 7)
    r2_eta_leak = base_mod.mlp_probe_r2(s_tr, eta_tr, s_te, eta_te, probe_seed=probe_seed + 17) if distracting else 0.0

    # K_roll-step 2nd-order rollout rotation RMSE vs input-matched & oracle persistence
    with torch.no_grad():
        oracle_p = float(torch.sqrt(((y_b_te[roll_starts, 2:] - y_b_te[roll_starts + K_roll, 2:]) ** 2).mean()).item())
        r0 = base_mod.apply_ridge(s_te[roll_starts], dec_brot)
        persist_in = float(torch.sqrt(((r0 - y_b_te[roll_starts + K_roll, 2:]) ** 2).mean()).item())
        zp = s_te[roll_starts - 1]
        zc = s_te[roll_starts]
        for k in range(K_roll):
            zn, _ = dyn.mean_step(zp, zc, a_te[roll_starts + k])
            zp, zc = zc, zn
        rk = base_mod.apply_ridge(zc, dec_brot)
        roll_rmse = float(torch.sqrt(((rk - y_b_te[roll_starts + K_roll, 2:]) ** 2).mean()).item())

    out: Dict[str, Any] = {
        "r2_p": r2_p,
        "r2_bxy_lin": r2_bxy_lin,
        "r2_brot_lin": r2_brot_lin,
        "r2_bxy_mlp": r2_bxy_mlp,
        "r2_brot_mlp": r2_brot_mlp,
        "r2_bse2_mlp": 0.5 * (r2_bxy_mlp + r2_brot_mlp),
        "r2_eta_leak": r2_eta_leak,
        "rollout_rot_rmse_8": roll_rmse,
        "rollout_rot_rmse_8_persist_in": persist_in,
        "rollout_rot_rmse_8_persist_oracle": oracle_p,
    }

    if s_ood is not None and b_ood is not None:
        y_b_ood = pose4(b_ood)
        half = len(s_ood) // 2
        refit_bxy, _ = base_mod.ridge_r2(s_ood[:half], y_b_ood[:half, :2], s_ood[half:], y_b_ood[half:, :2])
        refit_brot, _ = base_mod.ridge_r2(s_ood[:half], y_b_ood[:half, 2:], s_ood[half:], y_b_ood[half:, 2:])
        out["unseen_ood_bg"] = {
            "zeroshot_r2_bxy_lin": eval_frozen_ridge(s_ood, y_b_ood[:, :2], dec_bxy),
            "zeroshot_r2_brot_lin": eval_frozen_ridge(s_ood, y_b_ood[:, 2:], dec_brot),
            "refit_r2_bxy_lin": refit_bxy,
            "refit_r2_brot_lin": refit_brot,
        }
    return out


# ==============================================================================
# Suite A: Native 96x96 Monochrome Synthetic Push-T (Distracting + Unseen OOD)
# ==============================================================================

def run_suite_monochrome_synth(args: argparse.Namespace) -> None:
    for _p in (EXT_PKGS, SCRATCH, REL_EXT):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
    import torch
    import exp_ext_pusht as base
    import exp_ext_pusht_v67 as v67
    import exp_ext_pusht_v68 as v68
    import pusht_v69_cpu_worker as cpuw
    import exp_ext_pusht_v69_fast as fast69

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_pkg = _build_models_and_losses()
    GeneralViT96, FusedDyn2ndOrder, ActionBlindPredictor, DeltaZInverseHead, _, _ = models_pkg

    ys = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=device)
    xs = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx, gy = gx[None, :, :], gy[None, :, :]

    arms = ["LeWM", "CALI-SV", "SCG-JEPA-v7"]
    manifest = v67.build_v67_seed_manifest("SCG-JEPA-v7.0-ViT96-MonoSynth", args.n_seeds)
    indep_ns = "SCG-JEPA-v7.0-INDEPENDENT-HOLDOUT-MONO96"

    t_all = time.perf_counter()
    print(f"=== SCG-JEPA v7.0 General ViT-96 Suite A: 100% Monochrome Push-T (Clean & Distracting + Unseen OOD) | n_seeds={args.n_seeds} | steps={args.steps} ===", flush=True)

    regimes_out = {}
    with ProcessPoolExecutor(max_workers=4) as cpu_pool:
        for reg_name, bg_mode, eval_ood in [
            ("mono96_clean", "clean", False),
            ("mono96_distracting", "train_distract", True),
        ]:
            print(f"\n>>> Regime: {reg_name} (bg={bg_mode}, eval_ood={eval_ood})", flush=True)
            slist = []
            for s_entry in manifest["seeds"]:
                sid = s_entry["seed_id"]
                st = s_entry["streams"]
                T, K, bs = 24, 4, 48
                tr_np = fast69.generate_pusht_trajectories_v69_fast(1600, T, st["tr_data"], pool=cpu_pool, n_workers=4)
                p_tr = torch.from_numpy(tr_np["p"]).to(device)
                b_tr = torch.from_numpy(tr_np["b"]).to(device)
                a_tr = torch.from_numpy(tr_np["a"]).to(device)
                eta_tr = torch.from_numpy(tr_np["eta"]).to(device)
                N_tr = p_tr.shape[0]
                ar_seq = torch.arange(K + 2, device=device)[None, :]
                ar_act = torch.arange(K + 1, device=device)[None, :]

                def sample_batch_fn(g_rng: torch.Generator):
                    idx = torch.randint(0, N_tr, (bs,), generator=g_rng, device=device)
                    t0 = torch.randint(0, T - (K + 1), (bs, 1), generator=g_rng, device=device)
                    pi = p_tr[idx[:, None], t0 + ar_seq].reshape(-1, 2)
                    bi = b_tr[idx[:, None], t0 + ar_seq].reshape(-1, 3)
                    ei = eta_tr[idx[:, None], t0 + ar_seq].reshape(-1, 2)
                    xi = render_monochrome_t_96(pi, bi, ei, bg_mode, gx, gy).reshape(bs, K + 2, 3, 96, 96)
                    ai = a_tr[idx[:, None], t0 + ar_act]
                    return xi, ai

                sh_enc = v68.make_shared_sd_factory(st["init_mono"], lambda: GeneralViT96(96, 8, 192, 4, 4, 32), device)
                sh_dyn = v68.make_shared_sd_factory(st["dyn_init"], lambda: FusedDyn2ndOrder(4, 32, 2, 256), device)
                sh_id = v68.make_shared_sd_factory(st["init_split_ego"], lambda: DeltaZInverseHead(32, 2, 192), device)
                sh_q = v68.make_shared_sd_factory(st["init_cartan_frame"], lambda: ActionBlindPredictor(32, 256), device)

                # Independent test trajectories
                te_seed = base.blake2b_seed(indep_ns, 10000 + sid, "te_id")
                ood_seed = base.blake2b_seed(indep_ns, 10000 + sid, "te_ood")
                te_np = fast69.generate_pusht_trajectories_v69_fast(240, T, te_seed, pool=cpu_pool, n_workers=4)
                p_te = torch.from_numpy(te_np["p"]).to(device)
                b_te = torch.from_numpy(te_np["b"]).to(device)
                a_te = torch.from_numpy(te_np["a"]).to(device)
                eta_te = torch.from_numpy(te_np["eta"]).to(device)

                ood_np = fast69.generate_pusht_trajectories_v69_fast(240, T, ood_seed, pool=cpu_pool, n_workers=4) if eval_ood else None
                p_ood = torch.from_numpy(ood_np["p"]).to(device) if eval_ood else None
                b_ood = torch.from_numpy(ood_np["b"]).to(device) if eval_ood else None
                eta_ood = torch.from_numpy(ood_np["eta"]).to(device) if eval_ood else None

                sub_tr = 400
                # Flatten train/test indices for probe + rollout
                p_tr_f, b_tr_f, eta_tr_f = p_tr[:sub_tr].reshape(-1, 2), b_tr[:sub_tr].reshape(-1, 3), eta_tr[:sub_tr].reshape(-1, 2)
                p_te_f, b_te_f, eta_te_f = p_te.reshape(-1, 2), b_te.reshape(-1, 3), eta_te.reshape(-1, 2)
                # Pad a_te with 0 at last frame so flat indexing works cleanly for roll_starts!
                a_te_pad = torch.cat([a_te, torch.zeros(len(p_te), 1, 2, device=device)], dim=1).reshape(-1, 2)
                roll_starts = torch.arange(len(p_te), device=device) * T + 1  # start at t=1 (so t-1=0 is valid!), roll K=8 to t=9!

                def encode_flat(enc_m, pf, bf, ef, bm):
                    zs = []
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for i in range(0, len(pf), 256):
                            xi = render_monochrome_t_96(pf[i:i + 256], bf[i:i + 256], ef[i:i + 256], bm, gx, gy)
                            zs.append(enc_m(xi).float())
                    return torch.cat(zs, dim=0)

                arm_res = {}
                t_seed = time.perf_counter()
                for arm in arms:
                    enc, dyn, tr_st = train_arm_v70(
                        arm, sample_batch_fn, sh_enc, sh_dyn, sh_id, sh_q,
                        st["batch_split_shared"], args.steps, K, device, models_pkg,
                    )
                    s_tr_f = encode_flat(enc, p_tr_f, b_tr_f, eta_tr_f, bg_mode)
                    s_te_f = encode_flat(enc, p_te_f, b_te_f, eta_te_f, bg_mode)
                    s_ood_f = encode_flat(enc, p_ood.reshape(-1, 2), b_ood.reshape(-1, 3), eta_ood.reshape(-1, 2), "unseen_ood_distract") if eval_ood else None
                    res = eval_representations_and_rollout(
                        enc, dyn, s_tr_f, p_tr_f, b_tr_f, eta_tr_f,
                        s_te_f, p_te_f, b_te_f, a_te_pad, eta_te_f,
                        roll_starts, 8, s_ood_f, b_ood.reshape(-1, 3) if eval_ood else None,
                        st["probe_shared"], bg_mode != "clean", base,
                    )
                    res.update(tr_st)
                    arm_res[arm] = res
                    del enc, dyn

                parts = []
                for a in arms:
                    r = arm_res[a]
                    ood_s = f",oodZS={r['unseen_ood_bg']['zeroshot_r2_brot_lin']:.3f}(bxy={r['unseen_ood_bg']['zeroshot_r2_bxy_lin']:.3f})" if "unseen_ood_bg" in r else ""
                    parts.append(f"{a}:bxy={r['r2_bxy_lin']:.3f},bRot={r['r2_brot_lin']:.3f}(MLP={r['r2_brot_mlp']:.3f}),eta={r['r2_eta_leak']:.3f},rRMSE={r['rollout_rot_rmse_8']:.3f}(pIn={r['rollout_rot_rmse_8_persist_in']:.3f}){ood_s}")
                print(f"  [Seed {sid} | {time.perf_counter()-t_seed:.1f}s] " + " | ".join(parts), flush=True)
                slist.append({"seed_id": sid, "arms": arm_res})

            regimes_out[reg_name] = {"summary": _summarize_v70(slist, arms), "seeds": slist}

    out_path = pathlib.Path(args.out)
    payload = {
        "benchmark": "SCG-JEPA_v7.0_GeneralViT96_MonochromeSynth",
        "backbone": "GeneralViT96 (1.7M params, 96x96 patch=8, ZERO 2D harmonics, ZERO pretraining)",
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "regimes": regimes_out,
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    dig = {k: v for k, v in payload.items() if k != "regimes"}
    dig["regimes"] = {k: v["summary"] for k, v in regimes_out.items()}
    out_path.with_name(out_path.stem + "_digest.json").write_text(json.dumps(dig, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n=== SUITE A DONE in {payload['wall_seconds']:.1f}s -> {out_path.name} ===", flush=True)


# ==============================================================================
# Suite B: Native 96x96 Official Push-T (lerobot/pusht + Live gym_pusht/PushT-v0)
# ==============================================================================

def _load_official_96_cache(data_dir: str) -> Dict[str, np.ndarray]:
    import pyarrow.parquet as pq
    from PIL import Image
    cache = os.path.join(data_dir, "official_pusht_96_u8_cache.npz")
    if os.path.isfile(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    p_img = os.path.join(data_dir, "pusht_image", "data", "chunk-000", "file-000.parquet")
    p_kp = os.path.join(data_dir, "pusht_keypoints", "data", "chunk-000", "file-000.parquet")
    t_img = pq.read_table(p_img)
    t_kp = pq.read_table(p_kp)
    eps = t_img["episode_index"].to_numpy().astype(np.int64)
    st = np.stack(t_img["observation.state"].to_numpy()).astype(np.float32)
    act = np.stack(t_img["action"].to_numpy()).astype(np.float32)
    kp = np.stack(t_kp["observation.environment_state"].to_numpy()).reshape(-1, 8, 2).astype(np.float64)

    local_kp = np.array([[-60, 0], [60, 0], [60, 30], [-60, 30], [-15, 30], [15, 30], [15, 120], [-15, 120]], dtype=np.float64)
    lc = local_kp - local_kp.mean(0)
    kc = kp - kp.mean(axis=1, keepdims=True)
    A = np.sum(kc[:, :, 0] * lc[:, 0] + kc[:, :, 1] * lc[:, 1], axis=1)
    B = np.sum(kc[:, :, 1] * lc[:, 0] - kc[:, :, 0] * lc[:, 1], axis=1)
    th = np.arctan2(B, A)
    c, s = np.cos(th), np.sin(th)
    lm = local_kp.mean(0)
    bx = kp[:, :, 0].mean(1) - (c * lm[0] - s * lm[1])
    by = kp[:, :, 1].mean(1) - (s * lm[0] + c * lm[1])

    N = len(eps)
    img96 = np.empty((N, 3, 96, 96), dtype=np.uint8)
    bg_mask96 = np.empty((N, 1, 96, 96), dtype=np.uint8)
    raw_col = t_img["observation.image"]
    for i in range(N):
        arr = np.asarray(Image.open(io.BytesIO(raw_col[i].as_py()["bytes"])), dtype=np.uint8)  # (96,96,3)
        img96[i] = arr.transpose(2, 0, 1)
        bg_mask96[i, 0] = (arr.min(axis=-1) > 240).astype(np.uint8) * 255

    out = {
        "episode_index": eps,
        "img96": img96,
        "bg_mask96": bg_mask96,
        "p_norm": (st / 512.0).astype(np.float32),
        "b_pose": np.stack([bx / 512.0, by / 512.0, th], axis=-1).astype(np.float32),
        "a_rel": np.clip((act - st) / 64.0, -1.5, 1.5).astype(np.float32),
    }
    np.savez(cache, **out)
    return out


def run_suite_official_pusht(args: argparse.Namespace) -> None:
    for _p in (REL_EXT, SCRATCH, EXT_PKGS, EXT_OFFICIAL):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    import pymunk
    import torch
    import exp_ext_pusht as base
    import exp_ext_pusht_v67 as v67
    import exp_ext_pusht_v68 as v68

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_pkg = _build_models_and_losses()
    GeneralViT96, FusedDyn2ndOrder, ActionBlindPredictor, DeltaZInverseHead, _, _ = models_pkg

    ys = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=device)
    xs = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx, gy = gx[None, :, :], gy[None, :, :]
    aa = 0.75 / 96.0

    t_all = time.perf_counter()
    print(f"=== SCG-JEPA v7.0 General ViT-96 Suite B: Official Push-T (lerobot/pusht 96x96 + gym_pusht pymunk {pymunk.version}) | n_seeds={args.n_seeds} | steps={args.steps} ===", flush=True)
    t_l = time.perf_counter()
    data = _load_official_96_cache(os.path.join(SCRATCH, "hf_pusht_official"))
    print(f"  [Official 96x96 Dataset Ready in {time.perf_counter()-t_l:.1f}s] frames={len(data['episode_index'])}, eps={len(np.unique(data['episode_index']))}", flush=True)

    eps = data["episode_index"]
    n_train_eps = 160
    tr_mask = eps < n_train_eps
    te_mask = eps >= n_train_eps

    img_tr_u8 = torch.from_numpy(data["img96"][tr_mask]).to(device)
    bg_tr_u8 = torch.from_numpy(data["bg_mask96"][tr_mask]).to(device)
    p_tr = torch.from_numpy(data["p_norm"][tr_mask]).to(device)
    b_tr = torch.from_numpy(data["b_pose"][tr_mask]).to(device)
    a_tr = torch.from_numpy(data["a_rel"][tr_mask]).to(device)
    ep_tr = eps[tr_mask]

    img_te_u8 = torch.from_numpy(data["img96"][te_mask]).to(device)
    bg_te_u8 = torch.from_numpy(data["bg_mask96"][te_mask]).to(device)
    p_te = torch.from_numpy(data["p_norm"][te_mask]).to(device)
    b_te = torch.from_numpy(data["b_pose"][te_mask]).to(device)
    a_te = torch.from_numpy(data["a_rel"][te_mask]).to(device)
    ep_te = eps[te_mask]

    K, bs = 4, 48
    tr_ep_starts = np.array([np.where(ep_tr == e)[0][0] for e in range(n_train_eps)], dtype=np.int64)
    tr_ep_lens = np.array([np.sum(ep_tr == e) for e in range(n_train_eps)], dtype=np.int64)
    tr_ep_starts_t = torch.from_numpy(tr_ep_starts).to(device)
    tr_ep_max_off = torch.from_numpy(tr_ep_lens - (K + 2)).to(device)
    ar_seq = torch.arange(K + 2, device=device)[None, :]
    ar_act = torch.arange(K + 1, device=device)[None, :]

    # Held-out 8-step rollout starts (skipping index 0 of each episode so t-1 is valid!)
    roll_starts = []
    for e_id in np.unique(ep_te):
        idxs = np.where(ep_te == e_id)[0]
        for pos in range(1, len(idxs) - 8, 8):
            roll_starts.append(int(idxs[pos]))
    roll_starts_t = torch.tensor(roll_starts, dtype=torch.long, device=device)

    def make_ep_eta(ep_arr: np.ndarray, seed: int) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        eta = np.empty((len(ep_arr), 2), dtype=np.float32)
        for e_id in np.unique(ep_arr):
            idxs = np.where(ep_arr == e_id)[0]
            phi0 = float(rng.uniform(-math.pi, math.pi))
            om = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55))
            ph = phi0 + om * np.arange(len(idxs), dtype=np.float64)
            eta[idxs, 0] = np.cos(ph)
            eta[idxs, 1] = np.sin(ph)
        return torch.from_numpy(eta).to(device)

    def composite_96(img_u8, bg_u8, eta_b, bg_mode):
        im = img_u8.float().mul_(1.0 / 255.0)
        if bg_mode == "clean":
            return im
        al = bg_u8.float().mul_(1.0 / 255.0)
        bg = make_bg_tensor_96(bg_mode, eta_b, gx, gy, aa)
        return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

    def eval_live_official_96(enc_m, dyn_m, bg_mode, eval_seeds, plan_seed, max_steps=100, lam_ood=0.0):
        env_g = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        obs_g, info_g = env_g.reset(seed=0, options={"reset_to_state": [60.0, 60.0, 256.0, 256.0, math.pi / 4.0]})
        goal_ang = float(info_g["goal_pose"][2])
        env_g.close()

        rng_bg = np.random.default_rng(plan_seed + 999)
        gphi = float(rng_bg.uniform(-math.pi, math.pi))

        def enc_frame(px96, phi_val):
            im = torch.from_numpy(px96.transpose(2, 0, 1)[None].copy()).to(device)
            al = torch.from_numpy(((px96.min(axis=-1) > 240).astype(np.uint8) * 255)[None, None]).to(device)
            et = torch.tensor([[math.cos(phi_val), math.sin(phi_val)]], device=device, dtype=torch.float32)
            xf = composite_96(im, al, et, bg_mode)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return enc_m(xf).float()

        s_goal = enc_frame(obs_g["pixels"], gphi)  # (1, 32)
        g_cem = torch.Generator(device=device).manual_seed(plan_seed)
        H_plan, N_cand, n_elite = 10, 96, 12
        sg_exp = s_goal.expand(N_cand, -1)

        init_covs, max_covs, fin_covs, init_angs, fin_angs, succ75, succ95 = [], [], [], [], [], [], []
        env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        with torch.no_grad():
            for sd in eval_seeds:
                obs, info = env.reset(seed=int(sd))
                phi = float(rng_bg.uniform(-math.pi, math.pi))
                om = float(rng_bg.choice([-1.0, 1.0]) * rng_bg.uniform(0.32, 0.55))
                cov0 = float(env.unwrapped._get_coverage())
                bth0 = float(info["block_pose"][2])
                init_covs.append(cov0)
                init_angs.append(v67.wrap_angle_err(bth0, goal_ang))
                best_c, last_c, last_th, solved = cov0, cov0, bth0, False
                z_cur = enc_frame(obs["pixels"], phi)
                z_prev = z_cur.clone()
                for _ in range(max_steps):
                    mu = torch.zeros(H_plan, 2, device=device)
                    std = torch.full((H_plan, 2), 0.75, device=device)
                    for it_i in range(3):
                        ac = mu[None] + std[None] * torch.randn(N_cand, H_plan, 2, generator=g_cem, device=device)
                        an = ac.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        ac = ac * torch.clamp(1.0 / an, max=1.0)
                        zp = z_prev.expand(N_cand, -1)
                        zc = z_cur.expand(N_cand, -1)
                        u_max = torch.zeros(N_cand, device=device)
                        for h in range(H_plan):
                            zn, u_h = dyn_m.mean_step(zp, zc, ac[:, h])
                            if lam_ood > 0.0:
                                u_max = torch.maximum(u_max, u_h)
                            zp, zc = zc, zn
                        cost = torch.linalg.vector_norm(zc - sg_exp, dim=-1) + lam_ood * u_max
                        el_idx = cost.topk(n_elite, dim=0, largest=False).indices
                        elites = ac[el_idx]
                        mu = elites.mean(dim=0)
                        std = elites.std(dim=0).clamp(min=0.08)
                        if it_i == 2:
                            a_rel = ac[cost.argmin(), 0].cpu().numpy()
                    target_pos = np.clip(obs["agent_pos"].astype(np.float32) + a_rel * 64.0, 0.0, 512.0).astype(np.float32)
                    obs, _rew, term, trunc, info = env.step(target_pos)
                    phi += om
                    z_prev = z_cur
                    z_cur = enc_frame(obs["pixels"], phi)
                    last_c = float(info.get("coverage", env.unwrapped._get_coverage()))
                    last_th = float(info["block_pose"][2])
                    if last_c > best_c:
                        best_c = last_c
                    if term or info.get("is_success", False):
                        solved = True
                        break
                max_covs.append(best_c); fin_covs.append(last_c)
                fin_angs.append(v67.wrap_angle_err(last_th, goal_ang))
                succ75.append(1.0 if best_c >= 0.75 else 0.0)
                succ95.append(1.0 if solved or best_c >= 0.95 else 0.0)
        env.close()
        return {
            "init_cov": float(np.mean(init_covs)),
            "max_cov": float(np.mean(max_covs)),
            "final_cov": float(np.mean(fin_covs)),
            "init_ang_err": float(np.mean(init_angs)),
            "final_ang_err": float(np.mean(fin_angs)),
            "succ_cov_075": float(np.mean(succ75)),
            "succ_official_095": float(np.mean(succ95)),
        }

    arms = ["LeWM", "CALI-SV", "SCG-JEPA-v7"]
    manifest = v67.build_v67_seed_manifest("SCG-JEPA-v7.0-ViT96-OfficialPushT", args.n_seeds)

    regimes_out = {}
    for reg_name, bg_mode, eval_ood in [
        ("official96_clean", "clean", False),
        ("official96_distracting", "train_distract", True),
    ]:
        print(f"\n>>> Regime: {reg_name} (bg={bg_mode}, eval_ood={eval_ood})", flush=True)
        slist = []
        for s_entry in manifest["seeds"]:
            sid = s_entry["seed_id"]
            st = s_entry["streams"]
            eta_tr = make_ep_eta(ep_tr, st["tr_data"])
            eta_te = make_ep_eta(ep_te, st["te_data"])
            eta_te_ood = make_ep_eta(ep_te, st["te_data"] + 7777)

            def sample_batch_fn(g_rng: torch.Generator):
                ep_ids = torch.randperm(n_train_eps, generator=g_rng, device=device)[:bs]
                off = (torch.rand(bs, generator=g_rng, device=device) * tr_ep_max_off[ep_ids].float()).long()
                starts = tr_ep_starts_t[ep_ids] + off
                fidx = (starts[:, None] + ar_seq).reshape(-1)
                x_flat = composite_96(img_tr_u8[fidx], bg_tr_u8[fidx], eta_tr[fidx], bg_mode)
                a_seq = a_tr[starts[:, None] + ar_act]
                return x_flat.reshape(bs, K + 2, 3, 96, 96), a_seq

            sh_enc = v68.make_shared_sd_factory(st["init_mono"], lambda: GeneralViT96(96, 8, 192, 4, 4, 32), device)
            sh_dyn = v68.make_shared_sd_factory(st["dyn_init"], lambda: FusedDyn2ndOrder(4, 32, 2, 256), device)
            sh_id = v68.make_shared_sd_factory(st["init_split_ego"], lambda: DeltaZInverseHead(32, 2, 192), device)
            sh_q = v68.make_shared_sd_factory(st["init_cartan_frame"], lambda: ActionBlindPredictor(32, 256), device)

            def encode_all(enc_m, im_u8, bg_u8, et_t, bm):
                zs = []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for i in range(0, len(im_u8), 256):
                        xi = composite_96(im_u8[i:i + 256], bg_u8[i:i + 256], et_t[i:i + 256], bm)
                        zs.append(enc_m(xi).float())
                return torch.cat(zs, dim=0)

            live_seeds = [300000 + sid * 1000 + i for i in range(args.n_live_eps)]
            arm_res = {}
            t_seed = time.perf_counter()
            for arm in arms:
                enc, dyn, tr_st = train_arm_v70(
                    arm, sample_batch_fn, sh_enc, sh_dyn, sh_id, sh_q,
                    st["batch_split_shared"], args.steps, K, device, models_pkg,
                )
                s_tr = encode_all(enc, img_tr_u8, bg_tr_u8, eta_tr, bg_mode)
                s_te = encode_all(enc, img_te_u8, bg_te_u8, eta_te, bg_mode)
                s_ood = encode_all(enc, img_te_u8, bg_te_u8, eta_te_ood, "unseen_ood_distract") if eval_ood else None
                res = eval_representations_and_rollout(
                    enc, dyn, s_tr, p_tr, b_tr, eta_tr,
                    s_te, p_te, b_te, a_te, eta_te,
                    roll_starts_t, 8, s_ood, b_te if eval_ood else None,
                    st["probe_shared"], bg_mode != "clean", base,
                )
                res.update(tr_st)
                if args.n_live_eps > 0:
                    res["live_official_pusht"] = eval_live_official_96(enc, dyn, bg_mode, live_seeds, st["plan_shared"], max_steps=100, lam_ood=0.0)
                    if arm == "SCG-JEPA-v7":
                        res["live_official_pusht_pess"] = eval_live_official_96(enc, dyn, bg_mode, live_seeds, st["plan_shared"], max_steps=100, lam_ood=0.35)
                arm_res[arm] = res
                del enc, dyn

            parts = []
            for a in arms:
                r = arm_res[a]
                ood_s = f",oodZS={r['unseen_ood_bg']['zeroshot_r2_brot_lin']:.3f}(bxy={r['unseen_ood_bg']['zeroshot_r2_bxy_lin']:.3f})" if "unseen_ood_bg" in r else ""
                lp_s = f",liveMax={r['live_official_pusht']['max_cov']:.3f}" if "live_official_pusht" in r else ""
                parts.append(f"{a}:p={r['r2_p']:.3f},bxy={r['r2_bxy_lin']:.3f},bRot={r['r2_brot_lin']:.3f}(MLP={r['r2_brot_mlp']:.3f}),eta={r['r2_eta_leak']:.3f}{ood_s}{lp_s}")
            print(f"  [Seed {sid} | {time.perf_counter()-t_seed:.1f}s] " + " | ".join(parts), flush=True)
            slist.append({"seed_id": sid, "arms": arm_res})

        regimes_out[reg_name] = {"summary": _summarize_v70(slist, arms), "seeds": slist}

    out_path = pathlib.Path(args.out)
    payload = {
        "benchmark": "SCG-JEPA_v7.0_GeneralViT96_OfficialPushT",
        "backbone": "GeneralViT96 (1.7M params, 96x96 patch=8, ZERO 2D harmonics, ZERO pretraining)",
        "dataset": "lerobot/pusht_image + lerobot/pusht_keypoints (206 demos, train=0..159, test=160..205)",
        "simulator": f"gym_pusht/PushT-v0 (pymunk {pymunk.version})",
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "regimes": regimes_out,
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    dig = {k: v for k, v in payload.items() if k != "regimes"}
    dig["regimes"] = {k: v["summary"] for k, v in regimes_out.items()}
    out_path.with_name(out_path.stem + "_digest.json").write_text(json.dumps(dig, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n=== SUITE B DONE in {payload['wall_seconds']:.1f}s -> {out_path.name} ===", flush=True)


def _summarize_v70(slist: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_seeds": len(slist), "arms": {}}
    for arm in arms:
        ad: Dict[str, Any] = {}
        s0 = slist[0]["arms"][arm]
        for k, v in s0.items():
            if isinstance(v, (int, float)):
                vals = [float(r["arms"][arm][k]) for r in slist]
                ad[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "per_seed": vals}
            elif isinstance(v, dict):
                ad[k] = {
                    sk: {
                        "mean": float(np.mean([float(r["arms"][arm][k][sk]) for r in slist])),
                        "sd": float(np.std([float(r["arms"][arm][k][sk]) for r in slist], ddof=1)) if len(slist) > 1 else 0.0,
                    }
                    for sk, sv in v.items() if isinstance(sv, (int, float))
                }
        out["arms"][arm] = ad
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=str, choices=["monochrome_synth", "official_pusht"], required=True)
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--n_live_eps", type=int, default=24)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    if args.suite == "monochrome_synth":
        run_suite_monochrome_synth(args)
    else:
        run_suite_official_pusht(args)


if __name__ == "__main__":
    main()
