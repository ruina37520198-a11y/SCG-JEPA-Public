r"""
SCG-JEPA v10.1 Layer-2 Unified Core (`paper3_cube3d/scg_v10_flow_jepa.py`):
Domain-Agnostic Relational Flow-JEPA + Windowed Energy-Guided ODE + 8-Slot SE(2)-Canonical 3D Humanoid Front-End
=================================================================================================================
Unifies BOTH domains under ONE identical Zero-BN Layer-2 `RelationalFlowJEPA` core:
  - Phase 2A (Visual Robotics): operates over `M = 2 + M_obj` slots `(s_scene, s_eff, s_obj_1..M)` from
    `SCGJEPAv10Encoder` conditioned on robot actions `a_t`.
  - Phase 2B (3D Articulated Character Motion): operates over Claude Fable High's **8-Slot SE(2)-Canonical
    Kinematic Front-End** (`Trajectory Root`, `Pelvis`, `Chest/Spine`, `Head`, weight-shared mirrored `L/R Arms`
    with clavicle & chest-relative hand offsets, weight-shared mirrored `L/R Legs` with dual heel/toe contacts),
    paired with:
      * 4 Zero-In-Distribution Hinged Physical Energies (contact velocity lock with `stop_grad(contact)`,
        ground penetration barrier, anti-float support hinge, anatomical bone-length & knee-angle hinge —
        NO `||Delta^3 q||^2` jerk penalty!),
      * Windowed Energy-Guided ODE (`eta(tau) = 0` for `tau < 0.45`, detached `v_psi` per Astra P1 #3,
        per-slot gradient routing, `0.25` trust-region clip, unguided autoregressive history),
      * Exact Closed-Form Analytic 2-Bone Leg IK (`Hip -> Knee -> Ankle`) preserving femur/tibia lengths!
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CUBE_DIR)
PAPER2_DIR = os.path.join(BRAIN_DIR, "paper2")
for _p in reversed((CUBE_DIR, PAPER2_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


# =============================================================================
# 1. Unified Domain-Agnostic Layer-2 Core: Zero-BN `RelationalFlowJEPA`
# =============================================================================

class _SinusoidalTimeEmbed(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        half = d_model // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("freqs", freqs)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau.float()[:, None] * self.freqs[None, :] * (2.0 * math.pi)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return emb


class _AdaLNRelationalBlock(nn.Module):
    """Zero-BN Pre-LayerNorm Relational Slot Attention + FFN with AdaLN-Zero `(tau, cond)` conditioning."""

    def __init__(self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.5):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.n2 = nn.LayerNorm(d_model, elementwise_affine=False)
        d_ff = int(round(d_model * mlp_ratio))
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g1, b1, a1, g2, b2, a2 = self.ada(c).chunk(6, dim=-1)
        h = self.n1(x) * (1.0 + g1[:, None, :]) + b1[:, None, :]
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + a1[:, None, :] * attn_out
        h2 = self.n2(x) * (1.0 + g2[:, None, :]) + b2[:, None, :]
        return x + a2[:, None, :] * self.ff(h2)


class RelationalFlowJEPA(nn.Module):
    r"""
    Unified Zero-BN Relational Slot Rectified Flow-JEPA Core:
      - Models multi-modal conditional transition distribution `p(S_{t+1} | S_{t-1}, S_t, c_t)` over
        `M` semantic slots `S_t in R^{M x d_slot}` (handles BOTH robotics multi-object slots AND
        8-slot SE(2)-canonical 3D humanoid motion with the exact same architecture!).
      - Predicts rectified flow velocity `v_psi(S_tau, tau | S_{t-1}, S_t, c_t) -> S_{t+1} - S_0` where
        `S_tau = (1 - tau) * S_0 + tau * S_{t+1}`, `S_0 ~ N(0, I)`.
      - Supports **Windowed Energy-Guided ODE** (Astra P1 #3 + Fable High):
          * `eta(tau) = 0` for `tau < tau_start` (default `0.45`), smooth quadratic ramp on `[tau_start, 1]`.
          * Detached `v_psi` at Tweedie endpoint `S_hat_1 = S_tau + (1 - tau) * v_psi.detach()` -> ZERO
            `1/(1-tau)` Jacobian blowup!
          * Per-slot gradient routing mask `slot_mask in {0, 1}^M` + relative trust-region clip (`<= clip_ratio * ||v||`).
    """

    def __init__(
        self,
        n_slots: int,
        d_slot: int,
        d_cond: int = 0,
        d_model: int = 160,
        depth: int = 3,
        n_heads: int = 4,
        residual_anchor: bool = False,
    ):
        super().__init__()
        self.n_slots = n_slots
        self.d_slot = d_slot
        self.d_cond = d_cond
        self.d_model = d_model
        self.residual_anchor = bool(residual_anchor)

        # Concatenate `[S_tau, S_t, S_t - S_{t-1}]` (or + `S_t - S_anchor` when P22 `residual_anchor=True`!)
        n_cat = 4 if self.residual_anchor else 3
        self.slot_in = nn.Sequential(nn.Linear(n_cat * d_slot, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.slot_pos = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.tau_emb = _SinusoidalTimeEmbed(d_model)
        self.tau_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.cond_mlp = nn.Sequential(nn.Linear(d_cond, d_model), nn.SiLU(), nn.Linear(d_model, d_model)) if d_cond > 0 else None
        self.blocks = nn.ModuleList([_AdaLNRelationalBlock(d_model, n_heads=n_heads) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, d_slot)

    def forward(
        self,
        s_tau: torch.Tensor,
        tau: torch.Tensor,
        s_prev: torch.Tensor,
        s_cur: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        s_anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
          s_tau, s_prev, s_cur : (B, M, d_slot)
          tau                  : (B,) in [0, 1]
          cond                 : optional (B, d_cond)
          s_anchor             : optional (B, M, d_slot) P22 transported-hold anchor pose
        Returns:
          v_pred               : (B, M, d_slot) predicted rectified flow velocity `target - S_0`
        """
        if self.residual_anchor:
            sa = s_anchor if s_anchor is not None else s_cur
            x_in = torch.cat([s_tau, s_cur, s_cur - s_prev, s_cur - sa], dim=-1)
        else:
            x_in = torch.cat([s_tau, s_cur, s_cur - s_prev], dim=-1)
        h = self.slot_in(x_in) + self.slot_pos
        c = self.tau_mlp(self.tau_emb(tau))
        if self.cond_mlp is not None and cond is not None:
            c = c + self.cond_mlp(cond.float())
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_head(self.out_norm(h))

    def flow_matching_loss(
        self,
        s_prev: torch.Tensor,
        s_cur: torch.Tensor,
        s_next: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        g: Optional[torch.Generator] = None,
        slot_weights: Optional[torch.Tensor] = None,
        s_anchor: Optional[torch.Tensor] = None,
        res_scale: float = 1.0,
    ) -> torch.Tensor:
        B = s_cur.shape[0]
        dev = s_cur.device
        tgt = (s_next - s_anchor) / float(res_scale) if (self.residual_anchor and s_anchor is not None) else s_next
        s0 = torch.randn(tgt.shape, generator=g, device=dev, dtype=tgt.dtype)
        tau = torch.rand((B,), generator=g, device=dev, dtype=torch.float32)
        t3 = tau[:, None, None].to(tgt.dtype)
        s_tau = (1.0 - t3) * s0 + t3 * tgt
        v_tgt = tgt - s0
        v_pred = self.forward(s_tau, tau, s_prev, s_cur, cond=cond, s_anchor=s_anchor)
        sq = (v_pred.float() - v_tgt.float()).pow(2)
        if slot_weights is not None:
            w = slot_weights.to(dev, dtype=torch.float32)[None, :, None]
            return (sq * w).mean()
        return sq.mean()

    @staticmethod
    def guidance_schedule(tau_val: float, eta_max: float, tau_start: float = 0.45) -> float:
        """Windowed schedule (Fable High + Astra P1 #3): strictly 0 for tau < 0.45, smooth quadratic ramp after."""
        if tau_val < tau_start or eta_max <= 0.0:
            return 0.0
        u = (tau_val - tau_start) / max(1e-6, 1.0 - tau_start)
        return float(eta_max * (u * u))

    def sample_guided(
        self,
        s_prev: torch.Tensor,
        s_cur: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        n_steps: int = 8,
        g: Optional[torch.Generator] = None,
        energy_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        eta_max: float = 0.0,
        tau_start: float = 0.45,
        slot_mask: Optional[torch.Tensor] = None,
        trust_clip_ratio: float = 0.25,
        noise_scale: float = 1.0,
        init_noise: Optional[torch.Tensor] = None,
        s_anchor: Optional[torch.Tensor] = None,
        res_scale: float = 1.0,
        res_alpha: float = 1.0,
    ) -> torch.Tensor:
        """
        Windowed Energy-Guided Rectified-Flow ODE Integrator (Astra P1 #3 + Fable High):
          - Integrates `tau: 0 -> 1` in `n_steps` Euler steps.
          - Optional `init_noise` allows coupled-noise output-branch guidance while keeping autoregressive history unguided!
          - When `energy_fn` is provided and `tau >= tau_start`:
              1) Computes detached Tweedie endpoint `s_hat1 = s_tau + (1 - tau) * v_pred.detach()`.
              2) Computes `grad = dE(s_hat1) / d(s_hat1)` (strictly NO `dv_psi/dS_tau` Jacobian!).
              3) Routes gradient strictly to permitted slots via `slot_mask`.
              4) Applies per-slot trust-region clip `||delta_v_m|| <= trust_clip_ratio * (||v_m|| + 1e-3)`.
        """
        B, M, D = s_cur.shape
        dev = s_cur.device
        if init_noise is not None:
            s = init_noise.to(dev, dtype=torch.float32).clone()
        else:
            s = torch.randn((B, M, D), generator=g, device=dev, dtype=torch.float32) * float(noise_scale)
        dt = 1.0 / float(n_steps)
        s_mask = slot_mask.to(dev, dtype=torch.float32).reshape(1, M, 1) if slot_mask is not None else None

        for step_i in range(n_steps):
            tau_val = step_i * dt
            tau_t = torch.full((B,), tau_val, device=dev, dtype=torch.float32)
            with torch.no_grad():
                v = self.forward(s, tau_t, s_prev.float(), s_cur.float(), cond=cond, s_anchor=(s_anchor.float() if s_anchor is not None else None)).float()

            eta = self.guidance_schedule(tau_val, eta_max, tau_start=tau_start)
            if energy_fn is not None and eta > 0.0:
                with torch.enable_grad():
                    # Detached v_psi -> exact Tweedie endpoint gradient with ZERO 1/(1-tau) Jacobian blowup!
                    s_hat1 = (s + (1.0 - tau_val) * v.detach()).detach().requires_grad_(True)
                    s_e_in = (s_anchor.float() + float(res_alpha) * float(res_scale) * s_hat1) if (self.residual_anchor and s_anchor is not None) else s_hat1
                    e_val = energy_fn(s_e_in).sum()
                    grad = torch.autograd.grad(e_val, s_hat1, create_graph=False)[0]
                if s_mask is not None:
                    grad = grad * s_mask
                # Per-slot trust-region clip (`<= 0.25 * ||v_m||`) preventing jitter or overshooting!
                step_g = -eta * grad
                v_norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=0.1)
                g_norm = torch.linalg.norm(step_g, dim=-1, keepdim=True).clamp(min=1e-8)
                max_g = trust_clip_ratio * v_norm
                scale = torch.clamp(max_g / g_norm, max=1.0)
                v = v + step_g * scale

            s = s + dt * v
        if self.residual_anchor and s_anchor is not None:
            return s_anchor.float() + float(res_alpha) * float(res_scale) * s
        return s


# =============================================================================
# 2. Claude Fable High's 8-Slot SE(2)-Canonical 3D Humanoid Kinematic Front-End
#    (SMPL 22-Joint Standard Y-Up Meters)
# =============================================================================

# Exact SMPL 22-joint topology (standard Y-up meters)
SMPL22_PARENTS = [
    -1,  # 0: Pelvis
    0,   # 1: L_Hip
    0,   # 2: R_Hip
    0,   # 3: Spine1
    1,   # 4: L_Knee
    2,   # 5: R_Knee
    3,   # 6: Spine2
    4,   # 7: L_Ankle
    5,   # 8: R_Ankle
    6,   # 9: Spine3 (Chest)
    7,   # 10: L_Foot (Toe)
    8,   # 11: R_Foot (Toe)
    9,   # 12: Neck
    9,   # 13: L_Collar (Clavicle)
    9,   # 14: R_Collar (Clavicle)
    12,  # 15: Head
    13,  # 16: L_Shoulder
    14,  # 17: R_Shoulder
    16,  # 18: L_Elbow
    17,  # 19: R_Elbow
    18,  # 20: L_Wrist
    19,  # 21: R_Wrist
]

# Slot indices in the 8-Slot SE(2)-Canonical representation:
SLOT_ROOT = 0     # Trajectory Root (vx, vz, wyaw, y_pelvis)
SLOT_PELVIS = 1   # Pelvis (joint 0)
SLOT_CHEST = 2    # Chest / Spine (joints 3, 6, 9)
SLOT_HEAD = 3     # Head / Neck (joints 12, 15)
SLOT_L_ARM = 4    # Left Arm (13, 16, 18, 20 + chest-relative wrist offset)
SLOT_R_ARM = 5    # Right Arm (14, 17, 19, 21 + chest-relative wrist offset; weight-shared mirrored!)
SLOT_L_LEG = 6    # Left Leg (1, 4, 7, 10 + dual heel/toe contacts)
SLOT_R_LEG = 7    # Right Leg (2, 5, 8, 11 + dual heel/toe contacts; weight-shared mirrored!)

SLOT_JOINT_GROUPS = {
    SLOT_PELVIS: [0],
    SLOT_CHEST: [3, 6, 9],
    SLOT_HEAD: [12, 15],
    SLOT_L_ARM: [13, 16, 18, 20],
    SLOT_R_ARM: [14, 17, 19, 21],
    SLOT_L_LEG: [1, 4, 7, 10],
    SLOT_R_LEG: [2, 5, 8, 11],
}


def compute_pelvis_heading_yaw(joints: torch.Tensor) -> torch.Tensor:
    """
    Computes ground-projected horizontal facing yaw `psi_t` (Y-up, +Z forward, +X left) from hip/shoulder
    left-to-right axis: `right = (R_Hip - L_Hip) + (R_Shoulder - L_Shoulder)` projected onto XZ plane!
    """
    # Left vector = (L_Hip - R_Hip) + 0.5*(L_Shoulder - R_Shoulder)
    left = (joints[..., 1, :] - joints[..., 2, :]) + 0.5 * (joints[..., 16, :] - joints[..., 17, :])
    # Forward = cross(up=(0,1,0), left=(lx, ly, lz)) = (lz, 0, -lx) -> check: left=(1,0,0) -> fwd=(0,0,-1)?
    # Wait: in right-handed Y-up where +X=Left, +Y=Up, +Z=Forward:
    # cross(left=(1,0,0), up=(0,1,0)) = (0, 0, +1) = +Z Forward!
    fwd_x = -left[..., 2]
    fwd_z = left[..., 0]
    return torch.atan2(fwd_x, fwd_z)  # yaw=0 when facing +Z (fwd_x=0, fwd_z=1)!


def rot_y_xz(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate 3D Y-up vector `v (..., 3)` around Y axis by `yaw (...)`."""
    c = torch.cos(yaw)[..., None]
    s = torch.sin(yaw)[..., None]
    vx, vy, vz = v[..., 0:1], v[..., 1:2], v[..., 2:3]
    rx = c * vx + s * vz
    rz = -s * vx + c * vz
    return torch.cat([rx, vy, rz], dim=-1)


def world_to_se2_canonical_clip(
    joints_w: torch.Tensor,
    fps: float = 24.0,
    contact_v_thresh: float = 0.14,
    contact_h_thresh: float = 0.11,
    floor_mode: str = "full_clip_p02",
) -> Dict[str, torch.Tensor]:
    """
    Converts a raw 3D world-space SMPL 22-joint clip `joints_w: (T, 22, 3)` (Y-up meters) into
    EXACT SE(2)-Canonical per-frame kinematic state (100% invariant to initial yaw & XZ translation!):
      - `floor_mode="full_clip_p02"` : retrospective 2nd-percentile floor across full clip (archived convention).
      - `floor_mode="causal_init2"`  : STRICTLY causal floor from minimum of 8 ankle/toe heights in frames 0 & 1
                                       (0% future frame leakage into initial S[0], S[1]!).
    """
    T = joints_w.shape[0]
    dt = 1.0 / float(fps)
    feet_y = joints_w[:, [7, 8, 10, 11], 1]
    if floor_mode == "causal_init2":
        y_ground = feet_y[:min(2, T)].min()
    else:
        y_ground = torch.quantile(feet_y.reshape(-1), 0.02)
    jw = joints_w.clone()
    jw[..., 1] = jw[..., 1] - y_ground  # shift so ground is exact Y = 0.0 m!

    yaw = compute_pelvis_heading_yaw(jw)  # (T,)
    # Smooth unwrap heading delta in [-pi, pi]
    dyaw = torch.zeros_like(yaw)
    dyaw[1:] = torch.atan2(torch.sin(yaw[1:] - yaw[:-1]), torch.cos(yaw[1:] - yaw[:-1]))
    wyaw = dyaw / dt  # rad/s

    pelvis_xz = torch.stack([jw[:, 0, 0], torch.zeros_like(jw[:, 0, 0]), jw[:, 0, 2]], dim=-1)  # (T, 3)
    droot_w = torch.zeros_like(pelvis_xz)
    droot_w[1:] = (pelvis_xz[1:] - pelvis_xz[:-1]) / dt  # m/s in world
    # Express root velocity in previous frame's canonical heading frame
    yaw_prev = torch.cat([yaw[:1], yaw[:-1]], dim=0)
    droot_c = rot_y_xz(droot_w, -yaw_prev)
    root_vel = torch.stack([droot_c[:, 0], droot_c[:, 2], wyaw, jw[:, 0, 1]], dim=-1)  # (T, 4)

    # Canonical joint positions (pelvis XZ = 0, Y = height above ground, heading rotated to +Z!)
    rel_w = jw - pelvis_xz[:, None, :]
    pos_can = rot_y_xz(rel_w, -yaw[:, None])  # (T, 22, 3)

    # World joint velocities rotated into current canonical heading (m/s)
    vel_w = torch.zeros_like(jw)
    vel_w[1:] = (jw[1:] - jw[:-1]) / dt
    vel_can = rot_y_xz(vel_w, -yaw[:, None])

    # Dual Heel (7, 8) / Toe (10, 11) ground contact detection (height & world horizontal speed!)
    c_list = []
    for jid in (7, 10, 8, 11):
        spd = torch.linalg.norm(vel_w[:, jid, [0, 2]], dim=-1)
        h = jw[:, jid, 1]
        c_list.append(((spd < contact_v_thresh) & (h < contact_h_thresh)).float())
    contacts = torch.stack(c_list, dim=-1)  # (T, 4)

    # Exact bone lengths from clip median (anatomical invariant!)
    bl = torch.zeros(22, device=jw.device, dtype=jw.dtype)
    for j in range(1, 22):
        p = SMPL22_PARENTS[j]
        bl[j] = torch.linalg.norm(jw[:, j] - jw[:, p], dim=-1).median()

    return {
        "pos_can": pos_can,
        "vel_can": vel_can,
        "root_vel": root_vel,
        "contacts": contacts,
        "bone_lens": bl,
        "yaw0": yaw[0],
        "root_xz0": pelvis_xz[0, [0, 2]],
        "yaw_all": yaw,
        "root_xz_all": pelvis_xz[:, [0, 2]],
        "joints_w_shifted": jw,
    }


def se2_canonical_to_world_step(
    pos_can_t: torch.Tensor,
    root_vel_t: torch.Tensor,
    prev_root_xz: torch.Tensor,
    prev_yaw: torch.Tensor,
    fps: float = 24.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrates one canonical step `(pos_can_t, root_vel_t)` into world-space 3D joints `(B, 22, 3)`."""
    dt = 1.0 / float(fps)
    # Advance root XZ in prev heading frame, then advance yaw
    v_loc = torch.stack([root_vel_t[..., 0], torch.zeros_like(root_vel_t[..., 0]), root_vel_t[..., 1]], dim=-1)
    v_w = rot_y_xz(v_loc, prev_yaw)
    cur_xz = prev_root_xz + v_w[..., [0, 2]] * dt
    cur_yaw = prev_yaw + root_vel_t[..., 2] * dt
    jw_rel = rot_y_xz(pos_can_t, cur_yaw[..., None])
    offset = torch.stack([cur_xz[..., 0], torch.zeros_like(cur_xz[..., 0]), cur_xz[..., 1]], dim=-1)
    return jw_rel + offset[..., None, :], cur_xz, cur_yaw


def pack_8slots_from_canonical(
    pos_can: torch.Tensor,
    vel_can: torch.Tensor,
    root_vel: torch.Tensor,
    contacts: torch.Tensor,
) -> torch.Tensor:
    """
    Packs SE(2)-canonical kinematic frame into **exact 8-Slot tensor `(..., 8, 32)`** (Claude Fable High spec!):
      - Slot 0 (Trajectory Root): `[root_vel(4), pelvis_vel(3), contact_summary(4), pad]`
      - Slot 1 (Pelvis)         : `[pelvis_pos(3), pelvis_vel(3), L/R_hip_pos(6), pad]`
      - Slot 2 (Chest/Spine)    : `[3 spine pos(9), 3 spine vel(9), pad]`
      - Slot 3 (Head/Neck)      : `[2 head pos(6), 2 head vel(6), chest->head(3), pad]`
      - Slot 4 (L_Arm)          : `[4 arm pos(12), 4 arm vel(12), chest-rel wrist(3), side=+1, pad]`
      - Slot 5 (R_Arm, MIRRORED X -> weight-shared left basis!): `[mirrored 4 arm pos(12), vel(12), chest-rel wrist(3), side=-1, pad]`
      - Slot 6 (L_Leg)          : `[4 leg pos(12), 4 leg vel(12), c_heel, c_toe, side=+1, pad]`
      - Slot 7 (R_Leg, MIRRORED X -> weight-shared left basis!): `[mirrored 4 leg pos(12), vel(12), c_heel, c_toe, side=-1, pad]`
    """
    orig = pos_can.shape[:-2]
    p = pos_can.reshape(-1, 22, 3)
    v = vel_can.reshape(-1, 22, 3)
    rv = root_vel.reshape(-1, 4)
    ct = contacts.reshape(-1, 4)
    N = p.shape[0]
    S = p.new_zeros((N, 8, 32))

    # Slot 0: Trajectory Root
    S[:, SLOT_ROOT, 0:4] = rv
    S[:, SLOT_ROOT, 4:7] = v[:, 0]
    S[:, SLOT_ROOT, 7:11] = ct

    # Slot 1: Pelvis
    S[:, SLOT_PELVIS, 0:3] = p[:, 0]
    S[:, SLOT_PELVIS, 3:6] = v[:, 0]
    S[:, SLOT_PELVIS, 6:9] = p[:, 1]
    S[:, SLOT_PELVIS, 9:12] = p[:, 2]

    # Slot 2: Chest / Spine (3, 6, 9)
    ch_idx = SLOT_JOINT_GROUPS[SLOT_CHEST]
    S[:, SLOT_CHEST, 0:9] = p[:, ch_idx].reshape(N, 9)
    S[:, SLOT_CHEST, 9:18] = v[:, ch_idx].reshape(N, 9)

    # Slot 3: Head / Neck (12, 15) + chest-to-head vector
    hd_idx = SLOT_JOINT_GROUPS[SLOT_HEAD]
    S[:, SLOT_HEAD, 0:6] = p[:, hd_idx].reshape(N, 6)
    S[:, SLOT_HEAD, 6:12] = v[:, hd_idx].reshape(N, 6)
    S[:, SLOT_HEAD, 12:15] = p[:, 15] - p[:, 9]

    # Slots 4 & 5: Weight-Shared Mirrored Arms (with Fable High's chest-relative hand offset!)
    mirror = torch.tensor([-1.0, 1.0, 1.0], device=p.device, dtype=p.dtype)
    for slot_id, j_idx, is_right in ((SLOT_L_ARM, SLOT_JOINT_GROUPS[SLOT_L_ARM], False), (SLOT_R_ARM, SLOT_JOINT_GROUPS[SLOT_R_ARM], True)):
        pa = p[:, j_idx] * (mirror if is_right else 1.0)
        va = v[:, j_idx] * (mirror if is_right else 1.0)
        w_rel = (p[:, j_idx[-1]] - p[:, 9]) * (mirror if is_right else 1.0)
        S[:, slot_id, 0:12] = pa.reshape(N, 12)
        S[:, slot_id, 12:24] = va.reshape(N, 12)
        S[:, slot_id, 24:27] = w_rel
        S[:, slot_id, 27] = -1.0 if is_right else 1.0

    # Slots 6 & 7: Weight-Shared Mirrored Legs (with dual heel/toe contacts!)
    for slot_id, j_idx, c_sl, is_right in (
        (SLOT_L_LEG, SLOT_JOINT_GROUPS[SLOT_L_LEG], slice(0, 2), False),
        (SLOT_R_LEG, SLOT_JOINT_GROUPS[SLOT_R_LEG], slice(2, 4), True),
    ):
        pl = p[:, j_idx] * (mirror if is_right else 1.0)
        vl = v[:, j_idx] * (mirror if is_right else 1.0)
        S[:, slot_id, 0:12] = pl.reshape(N, 12)
        S[:, slot_id, 12:24] = vl.reshape(N, 12)
        S[:, slot_id, 24:26] = ct[:, c_sl]
        S[:, slot_id, 26] = -1.0 if is_right else 1.0

    return S.reshape(*orig, 8, 32)


def unpack_8slots_to_canonical(S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable inverse of `pack_8slots_from_canonical` -> `(pos_can, vel_can, root_vel, contacts)`."""
    orig = S.shape[:-2]
    Sf = S.reshape(-1, 8, 32)
    N = Sf.shape[0]
    p = Sf.new_zeros((N, 22, 3))
    v = Sf.new_zeros((N, 22, 3))
    rv = Sf[:, SLOT_ROOT, 0:4]
    ct = torch.cat([Sf[:, SLOT_L_LEG, 24:26], Sf[:, SLOT_R_LEG, 24:26]], dim=-1).clamp(0.0, 1.0)

    p[:, 0] = Sf[:, SLOT_PELVIS, 0:3]
    v[:, 0] = Sf[:, SLOT_PELVIS, 3:6]
    p[:, SLOT_JOINT_GROUPS[SLOT_CHEST]] = Sf[:, SLOT_CHEST, 0:9].reshape(N, 3, 3)
    v[:, SLOT_JOINT_GROUPS[SLOT_CHEST]] = Sf[:, SLOT_CHEST, 9:18].reshape(N, 3, 3)
    p[:, SLOT_JOINT_GROUPS[SLOT_HEAD]] = Sf[:, SLOT_HEAD, 0:6].reshape(N, 2, 3)
    v[:, SLOT_JOINT_GROUPS[SLOT_HEAD]] = Sf[:, SLOT_HEAD, 6:12].reshape(N, 2, 3)

    mirror = torch.tensor([-1.0, 1.0, 1.0], device=Sf.device, dtype=Sf.dtype)
    for slot_id, j_idx, is_right in (
        (SLOT_L_ARM, SLOT_JOINT_GROUPS[SLOT_L_ARM], False),
        (SLOT_R_ARM, SLOT_JOINT_GROUPS[SLOT_R_ARM], True),
        (SLOT_L_LEG, SLOT_JOINT_GROUPS[SLOT_L_LEG], False),
        (SLOT_R_LEG, SLOT_JOINT_GROUPS[SLOT_R_LEG], True),
    ):
        mult = mirror if is_right else 1.0
        p[:, j_idx] = Sf[:, slot_id, 0:12].reshape(N, 4, 3) * mult
        v[:, j_idx] = Sf[:, slot_id, 12:24].reshape(N, 4, 3) * mult
    # Blend predicted wrist with chest-relative wrist offset for tighter upper-body coherence!
    p[:, 20] = 0.5 * p[:, 20] + 0.5 * (p[:, 9] + Sf[:, SLOT_L_ARM, 24:27])
    p[:, 21] = 0.5 * p[:, 21] + 0.5 * (p[:, 9] + Sf[:, SLOT_R_ARM, 24:27] * mirror)

    return p.reshape(*orig, 22, 3), v.reshape(*orig, 22, 3), rv.reshape(*orig, 4), ct.reshape(*orig, 4)


# =============================================================================
# 3. Claude Fable High's 4 Zero-In-Distribution Hinged Physical Energies & 2-Bone IK
# =============================================================================

def humanoid_4_hinged_energies(
    pos_can_pred: torch.Tensor,
    root_vel_pred: torch.Tensor,
    contacts_pred: torch.Tensor,
    prev_pos_w: torch.Tensor,
    prev_root_xz: torch.Tensor,
    prev_yaw: torch.Tensor,
    bone_lens: torch.Tensor,
    fps: float = 24.0,
    y_ground: float = 0.0,
    h_float_tol: float = 0.08,
    w_contact: float = 12.0,
    w_ground: float = 25.0,
    w_float: float = 8.0,
    w_anat: float = 15.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Exact 4 Zero-In-Distribution Hinged Physical Energies (Claude Fable High spec — ZERO `||Delta^3 q||^2`!):
      1. `E_contact`: `stop_grad(contact)`-weighted world horizontal velocity lock on BOTH heels (7, 8) and toes (10, 11).
      2. `E_ground` : non-penetration hinge `ReLU(y_ground - y_foot)^2` across all 4 foot points.
      3. `E_float`  : anti-float hinge `ReLU(min_contact_foot_y - (y_ground + h_float_tol))^2` when grounded.
      4. `E_anat`   : femur/tibia/spine bone-length hinge + anatomical knee-angle hinge (prevents hyperextension!).
    All 4 terms are EXACTLY 0.0 on valid physically grounded poses!
    """
    jw_pred, _, _ = se2_canonical_to_world_step(pos_can_pred, root_vel_pred, prev_root_xz, prev_yaw, fps=fps)
    dt = 1.0 / float(fps)

    # 1) Dual Heel/Toe Contact Lock (`stop_grad(contact)` so energy never cheats by turning off contact!)
    c_det = (contacts_pred.detach() > 0.5).float()  # (B, 4) for [7, 10, 8, 11]
    foot_ids = [7, 10, 8, 11]
    e_contact = jw_pred.new_zeros(jw_pred.shape[0])
    for k, jid in enumerate(foot_ids):
        v_xz = (jw_pred[:, jid, [0, 2]] - prev_pos_w[:, jid, [0, 2]]) / dt
        e_contact = e_contact + c_det[:, k] * (v_xz.pow(2).sum(dim=-1))

    # 2) Ground Penetration Barrier (`y >= y_ground`)
    feet_y = jw_pred[:, foot_ids, 1]  # (B, 4)
    e_ground = F.relu(y_ground - feet_y).pow(2).sum(dim=-1)

    # 3) Anti-Float Hinge (when any foot is marked grounded, lowest grounded foot must stay <= h_float_tol!)
    any_c = (c_det.sum(dim=-1) > 0.5).float()
    min_fy = feet_y.min(dim=-1).values
    e_float = any_c * F.relu(min_fy - (y_ground + h_float_tol)).pow(2)

    # 4) Anatomical Bone-Length + Knee-Angle Limits (femur/tibia length tolerance +/-1.5cm, knee bend in [5, 160] deg!)
    e_anat = jw_pred.new_zeros(jw_pred.shape[0])
    bl = bone_lens.to(jw_pred.device, dtype=jw_pred.dtype)
    for j in (1, 2, 4, 5, 7, 8, 10, 11, 3, 6, 9):
        p_id = SMPL22_PARENTS[j]
        dist = torch.linalg.norm(pos_can_pred[:, j] - pos_can_pred[:, p_id] + 1e-8, dim=-1)
        e_anat = e_anat + F.relu((dist - bl[j]).abs() - 0.015).pow(2)

    # Knee angle hinge: cos(theta_ext) between (Hip - Knee) and (Ankle - Knee); straight leg = -1 (180 deg), bent = > -1
    # Hyperextension check: knee must stay slightly behind/inline with forward toe direction (or angle in [25, 178] deg)
    for hip_i, knee_i, ank_i in ((1, 4, 7), (2, 5, 8)):
        u = F.normalize(pos_can_pred[:, hip_i] - pos_can_pred[:, knee_i], dim=-1, eps=1e-6)
        w = F.normalize(pos_can_pred[:, ank_i] - pos_can_pred[:, knee_i], dim=-1, eps=1e-6)
        cos_a = (u * w).sum(dim=-1).clamp(-0.9999, 0.9999)
        # Disallow extreme folding (< 25 deg -> cos > 0.906) and hyperextension (knee bending backwards: z_knee < mid_z - 0.04)
        e_anat = e_anat + F.relu(cos_a - math.cos(math.radians(25.0))).pow(2)
        mid_z = 0.5 * (pos_can_pred[:, hip_i, 2] + pos_can_pred[:, ank_i, 2])
        e_anat = e_anat + F.relu(mid_z - pos_can_pred[:, knee_i, 2] - 0.04).pow(2)

    total = w_contact * e_contact + w_ground * e_ground + w_float * e_float + w_anat * e_anat
    return total, {"e_contact": e_contact, "e_ground": e_ground, "e_float": e_float, "e_anat": e_anat}


def analytic_two_bone_leg_ik(
    hip: torch.Tensor,
    knee: torch.Tensor,
    ankle: torch.Tensor,
    target_ankle: torch.Tensor,
    len_femur: float,
    len_tibia: float,
    pole_hint: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Closed-Form 3D Analytic 2-Bone Leg IK (`Hip -> Knee -> Ankle`):
      - Preserves EXACT `len_femur` and `len_tibia` to `< 1e-5 m`.
      - Reaches `target_ankle` exactly whenever reachable (`|target - hip| <= len_femur + len_tibia - eps`).
      - Uses existing knee bend plane (or forward `pole_hint` when nearly straight) -> ZERO backwards-knee flips!
    Args:
      hip, knee, ankle, target_ankle : (..., 3)
    Returns:
      (new_knee, new_ankle)          : (..., 3)
    """
    eps = 1e-6
    d_vec = target_ankle - hip
    d = torch.linalg.norm(d_vec, dim=-1, keepdim=True).clamp(min=eps)
    l1 = float(len_femur)
    l2 = float(len_tibia)
    max_reach = l1 + l2 - 1e-4
    min_reach = abs(l1 - l2) + 1e-4
    d_clamped = d.clamp(min=min_reach, max=max_reach)
    e1 = d_vec / d  # unit vector from hip to target

    # Law of cosines: angle alpha at hip between e1 and femur
    cos_a = ((l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)).clamp(-1.0 + eps, 1.0 - eps)
    sin_a = torch.sqrt((1.0 - cos_a * cos_a).clamp(min=0.0))

    # Bend plane normal direction `e2` perpendicular to `e1` pointing toward current knee / pole_hint
    pole = (knee - hip) if pole_hint is None else pole_hint
    proj = pole - (pole * e1).sum(dim=-1, keepdim=True) * e1
    proj_n = torch.linalg.norm(proj, dim=-1, keepdim=True)
    # Fallback forward pole (+Z) if current leg is perfectly straight
    fallback = torch.zeros_like(hip)
    fallback[..., 2] = 1.0
    fb_perp = fallback - (fallback * e1).sum(dim=-1, keepdim=True) * e1
    e2 = torch.where(proj_n > 1e-4, proj / proj_n.clamp(min=eps), fb_perp / torch.linalg.norm(fb_perp, dim=-1, keepdim=True).clamp(min=eps))

    new_knee = hip + l1 * (cos_a * e1 + sin_a * e2)
    new_ankle = hip + d_clamped * e1
    return new_knee, new_ankle


# =============================================================================
# 3b. Exact Propositions P16, P17, and P18 (`p16_p17_p18.tex`)
# =============================================================================

def p16_causal_track_assign_2obj(
    cand_px: torch.Tensor,          # (B, K, 2) candidate locations in 64x64 pixels
    cand_ev: torch.Tensor,          # (B, K) nonnegative evidence scores s_ij
    prev1_px: Optional[torch.Tensor] = None,  # (B, 2, 2) last accepted locations for tracks (0, 1)
    prev2_px: Optional[torch.Tensor] = None,  # (B, 2, 2) two frames ago
    cand_app: Optional[torch.Tensor] = None,  # optional (B, K, d_app) appearance codes for identity lock
    track_app: Optional[torch.Tensor] = None, # optional (B, 2, d_app) track appearance prototypes
    min_pair_px: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Proposition P16 Causal Assignment (`p16_p17_p18.tex` Sec. P16):
      c_{ij} = -log(1e-4 + [s_{ij}]_+) + 0.65 * min(4, ||p_{ij} - a_i||^2 / 16) [+ appearance match],
      a_i = x_{i,t-1} + 0.5 * (x_{i,t-1} - x_{i,t-2}), rejecting candidate pairs closer than `min_pair_px`.
    Returns `(idx_pair (B, 2) long, best_margin (B,))` — exact gap to runner-up feasible pair!
    """
    B, K, _ = cand_px.shape
    dev = cand_px.device
    unary = -torch.log(1e-4 + cand_ev.clamp(min=0.0))  # (B, K)
    cost_i = unary[:, None, :].expand(B, 2, K).clone()
    if prev1_px is not None:
        a = prev1_px if prev2_px is None else (prev1_px + 0.5 * (prev1_px - prev2_px))
        d2 = (cand_px[:, None, :, :] - a[:, :, None, :]).pow(2).sum(dim=-1)  # (B, 2, K)
        cost_i = cost_i + 0.65 * (d2 / 16.0).clamp(max=4.0)
    if cand_app is not None and track_app is not None:
        c_n = F.normalize(cand_app.float(), dim=-1, eps=1e-6)
        t_n = F.normalize(track_app.float(), dim=-1, eps=1e-6)
        sim = torch.einsum("bkd,bid->bik", c_n, t_n)  # (B, 2, K) in [-1, 1]
        cost_i = cost_i + 0.80 * (1.0 - sim)

    # Evaluate all ordered feasible pairs (j0 != j1, ||p_j0 - p_j1|| >= min_pair_px)
    dist_mat = torch.cdist(cand_px.float(), cand_px.float())  # (B, K, K)
    pair_cost = cost_i[:, 0, :, None] + cost_i[:, 1, None, :]  # (B, K, K)
    eye = torch.eye(K, device=dev, dtype=torch.bool)[None]
    infeas = eye | (dist_mat < min_pair_px)
    pair_cost = pair_cost.masked_fill(infeas, 1e6)
    flat = pair_cost.reshape(B, K * K)
    top2 = torch.topk(flat, k=min(2, K * K), dim=-1, largest=False)
    best_idx = top2.indices[:, 0]
    j0 = best_idx // K
    j1 = best_idx % K
    margin = (top2.values[:, 1] - top2.values[:, 0]) if top2.values.shape[1] > 1 else torch.zeros(B, device=dev)
    return torch.stack([j0, j1], dim=-1), margin


def _gather_cand_pair(t: torch.Tensor, idx_pair: torch.Tensor) -> torch.Tensor:
    """Gathers `(B, 2, ...)` from `(B, K, ...)` using `idx_pair (B, 2)`."""
    B = t.shape[0]
    b_ar = torch.arange(B, device=t.device)[:, None]
    return t[b_ar, idx_pair]


class P16OnlineTracker2Obj:
    """
    Stateful Online Proposition P16 Causal 2-Object Identity Tracker (`p16_p17_p18.tex` Sec. P16):
      - Calls `p16_causal_track_assign_2obj` at every frame `t` using:
          1) Constant-velocity kinematic anchor `a_i = x_{t-1} + 0.5*(x_{t-1} - x_{t-2})`,
          2) Margin-gated EMA appearance prototype `track_app` (frozen when `margin < margin_freeze` to survive gripper occlusion!),
          3) Minimum spatial separation `min_pair_px` preventing duplicate lock on the same cube.
      - Locks `(goal_0 <-> track_0, goal_1 <-> track_1)` ONCE via `init_with_goal`, guaranteeing
        `so_c - so_p` and `so_g - so_c` in `RelationalSlotGCFlowPolicy` NEVER mix object A's history with object B's goal!
    """

    def __init__(self, min_pair_px: float = 3.5, app_ema: float = 0.85, margin_freeze: float = 0.15):
        self.min_pair_px = float(min_pair_px)
        self.app_ema = float(app_ema)
        self.margin_freeze = float(margin_freeze)
        self.prev1_px: Optional[torch.Tensor] = None
        self.prev2_px: Optional[torch.Tensor] = None
        self.track_app: Optional[torch.Tensor] = None
        self.z_goal_locked: Optional[torch.Tensor] = None

    def init_episode(
        self,
        init_pack: Dict[str, torch.Tensor],
        goal_pack: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Initializes `(Track 0, Track 1)` at `t = 0` and locks persistent goal-pair alignment."""
        idx0, margin0 = p16_causal_track_assign_2obj(
            init_pack["cand_px"], init_pack["cand_ev"], min_pair_px=self.min_pair_px,
        )
        sel_slots = _gather_cand_pair(init_pack["cand_slots"], idx0)  # (B, 2, 32)
        sel_mu = _gather_cand_pair(init_pack["cand_mu"], idx0)        # (B, 2, 2)
        sel_px = _gather_cand_pair(init_pack["cand_px"], idx0)        # (B, 2, 2)
        sel_app = F.normalize(_gather_cand_pair(init_pack["cand_app"], idx0).float(), dim=-1, eps=1e-6)

        self.prev1_px = sel_px.clone()
        self.prev2_px = None
        self.track_app = sel_app.clone()

        if goal_pack is not None:
            g_idx, _ = p16_causal_track_assign_2obj(
                goal_pack["cand_px"], goal_pack["cand_ev"],
                cand_app=goal_pack["cand_app"], track_app=self.track_app,
                min_pair_px=self.min_pair_px,
            )
            g_slots = _gather_cand_pair(goal_pack["cand_slots"], g_idx)
            self.z_goal_locked = torch.cat([goal_pack["s_base"], g_slots[:, 0], g_slots[:, 1]], dim=-1)
        else:
            self.z_goal_locked = None

        z0 = torch.cat([init_pack["s_base"], sel_slots[:, 0], sel_slots[:, 1]], dim=-1)
        return z0, sel_mu, margin0

    def step(self, obs_pack: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal update at step `t >= 1` using exact `p16_causal_track_assign_2obj`."""
        if self.prev1_px is None:
            return self.init_episode(obs_pack, goal_pack=None)
        idx, margin = p16_causal_track_assign_2obj(
            obs_pack["cand_px"], obs_pack["cand_ev"],
            prev1_px=self.prev1_px, prev2_px=self.prev2_px,
            cand_app=obs_pack["cand_app"], track_app=self.track_app,
            min_pair_px=self.min_pair_px,
        )
        sel_slots = _gather_cand_pair(obs_pack["cand_slots"], idx)
        sel_mu = _gather_cand_pair(obs_pack["cand_mu"], idx)
        sel_px = _gather_cand_pair(obs_pack["cand_px"], idx)
        sel_app = F.normalize(_gather_cand_pair(obs_pack["cand_app"], idx).float(), dim=-1, eps=1e-6)

        self.prev2_px = self.prev1_px.clone()
        self.prev1_px = sel_px.clone()
        # Margin-gated appearance prototype update (protects identity during temporary gripper occlusion!)
        if self.track_app is not None:
            upd = (margin >= self.margin_freeze)[:, None, None]
            ema_app = F.normalize(self.app_ema * self.track_app + (1.0 - self.app_ema) * sel_app, dim=-1, eps=1e-6)
            self.track_app = torch.where(upd, ema_app, self.track_app)

        z_t = torch.cat([obs_pack["s_base"], sel_slots[:, 0], sel_slots[:, 1]], dim=-1)
        return z_t, sel_mu, margin


def _z96_to_k2_pack(z96: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Reconstructs a `K=2` candidate pack directly from `96-D` `SCGJEPAv10Encoder` latents."""
    s_base = z96[:, :32]
    s0, s1 = z96[:, 32:64], z96[:, 64:96]
    cand_slots = torch.stack([s0, s1], dim=1)               # (N, 2, 32)
    cand_mu = cand_slots[:, :, 0:2] / 2.5                   # exact inverse of encode_coord_geom `2.5 * mu`!
    cand_px = (cand_mu + 1.0) * 32.0
    cand_ev = torch.ones((z96.shape[0], 2), device=z96.device, dtype=torch.float32)
    cand_app = cand_slots[:, :, 10:].float()
    return {
        "s_base": s_base, "cand_slots": cand_slots, "cand_mu": cand_mu,
        "cand_px": cand_px, "cand_ev": cand_ev, "cand_app": cand_app,
    }


@torch.no_grad()
def p16_causal_track_candidates_episodes(
    cand_pack: Dict[str, torch.Tensor],
    ep_ids: np.ndarray,
    cf_cand_pack: Optional[Dict[str, torch.Tensor]] = None,
    min_pair_px: float = 3.5,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
    """
    Runs exact `P16OnlineTracker2Obj` (`p16_causal_track_assign_2obj`) causally frame-by-frame across every
    episode in `ep_ids`! When `cf_cand_pack` is given, aligns each counterfactual frame `t` directly to the
    causally tracked clean frame `t` using BOTH position + appearance (preventing P15 paired-flow flips!).
    Returns `(z_tracked (N, 96), mu_tracked (N, 2, 2), z_cf_tracked_or_None, mean_margin)`.
    """
    N = cand_pack["s_base"].shape[0]
    dev = cand_pack["s_base"].device
    z_out = torch.empty((N, 96), device=dev, dtype=torch.float32)
    mu_out = torch.empty((N, 2, 2), device=dev, dtype=torch.float32)
    z_cf_out = torch.empty((N, 96), device=dev, dtype=torch.float32) if cf_cand_pack is not None else None
    margins_sum, margins_cnt = 0.0, 0

    for e_id in np.unique(ep_ids):
        ix = np.where(ep_ids == e_id)[0]
        tracker = P16OnlineTracker2Obj(min_pair_px=min_pair_px)
        for t_pos, idx_i in enumerate(ix):
            sl = slice(int(idx_i), int(idx_i) + 1)
            obs_t = {k: cand_pack[k][sl] for k in ("s_base", "cand_slots", "cand_mu", "cand_px", "cand_ev", "cand_app")}
            if t_pos == 0:
                zt, mut, mgt = tracker.init_episode(obs_t, goal_pack=None)
            else:
                zt, mut, mgt = tracker.step(obs_t)
            z_out[idx_i] = zt[0]
            mu_out[idx_i] = mut[0]
            margins_sum += float(mgt[0].item())
            margins_cnt += 1

            if cf_cand_pack is not None and z_cf_out is not None:
                cf_t = {k: cf_cand_pack[k][sl] for k in ("s_base", "cand_slots", "cand_mu", "cand_px", "cand_ev", "cand_app")}
                # Align counterfactual view directly to the causally tracked `(px, app)` at this EXACT frame `t`!
                cf_idx, _ = p16_causal_track_assign_2obj(
                    cf_t["cand_px"], cf_t["cand_ev"],
                    prev1_px=(mut + 1.0) * 32.0,
                    cand_app=cf_t["cand_app"],
                    track_app=torch.stack([zt[:, 42:64], zt[:, 74:96]], dim=1),
                    min_pair_px=min_pair_px,
                )
                cf_sl = _gather_cand_pair(cf_t["cand_slots"], cf_idx)
                z_cf_out[idx_i] = torch.cat([cf_t["s_base"], cf_sl[:, 0], cf_sl[:, 1]], dim=-1)[0]

    return z_out, mu_out, z_cf_out, (margins_sum / max(1, margins_cnt))


@torch.no_grad()
def p16_causal_track_z_episodes(
    z_all: torch.Tensor,
    ep_ids: np.ndarray,
    z_cf: Optional[torch.Tensor] = None,
    min_pair_px: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
    """Runs exact P16 causal episode tracking directly on `96-D` `z_all` (and optional `z_cf`)."""
    p_clean = _z96_to_k2_pack(z_all)
    p_cf = _z96_to_k2_pack(z_cf) if z_cf is not None else None
    return p16_causal_track_candidates_episodes(p_clean, ep_ids, cf_cand_pack=p_cf, min_pair_px=min_pair_px)


def p17_nearest_reachable_ankle(
    hip: torch.Tensor,            # (B, 3)
    req_ankle: torch.Tensor,      # (B, 3)
    L1: float,
    L2: float,
    y0: torch.Tensor,             # (B,) floor clearance plane a_y >= y0 = max(g, g - b_y)
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Exact Proposition P17 Nearest Reachable Ankle (`p16_p17_p18.tex` Prop. P17):
      Projects `req_ankle` onto the exact intersection of the reachable shell `r_- <= ||a - h|| <= r_+`
      and floor clearance plane `a_y >= y0` via radial clamping followed (only if needed) by
      projection onto the floor-plane annulus `sqrt([r_+-^2 - (y0 - h_y)^2]_+)`.
    """
    r_lo = abs(float(L1) - float(L2)) + float(eps)
    r_hi = float(L1) + float(L2) - float(eps)
    v = req_ankle - hip
    d = torch.linalg.norm(v, dim=-1, keepdim=True)
    up = torch.zeros_like(v); up[:, 1] = 1.0
    dir_v = torch.where(d > 1e-9, v / d.clamp(min=1e-9), up)
    a_unc = hip + dir_v * d.clamp(min=r_lo, max=r_hi)

    # Check if unconstrained radial-clamped solution violates floor clearance `a_y < y0`
    viol = a_unc[:, 1] < y0
    if not viol.any():
        return a_unc

    dy = (y0 - hip[:, 1])  # (B,)
    rho_lo = torch.sqrt((r_lo * r_lo - dy * dy).clamp(min=0.0))
    rho_hi = torch.sqrt((r_hi * r_hi - dy * dy).clamp(min=0.0))
    dxz = req_ankle[:, [0, 2]] - hip[:, [0, 2]]
    rho = torch.linalg.norm(dxz, dim=-1)
    # Retain azimuth when defined; default +Z forward if degenerate
    az = torch.where(rho[:, None] > 1e-9, dxz / rho.clamp(min=1e-9)[:, None], torch.tensor([[0.0, 1.0]], device=hip.device, dtype=hip.dtype))
    rho_cl = torch.clamp(rho, min=rho_lo, max=rho_hi)
    a_flr = torch.stack([hip[:, 0] + rho_cl * az[:, 0], y0, hip[:, 2] + rho_cl * az[:, 1]], dim=-1)
    return torch.where(viol[:, None], a_flr, a_unc)


def p17_exact_knee_circle(
    hip: torch.Tensor,          # (B, 3)
    obs_knee: torch.Tensor,     # (B, 3)
    ankle: torch.Tensor,        # (B, 3)
    L1: float,
    L2: float,
    fwd_n: torch.Tensor,        # (B, 3) unit horizontal forward heading axis
    min_fwd_m: float = -0.04,
) -> torch.Tensor:
    """
    Exact Proposition P17 Knee Circle (`p16_p17_p18.tex` Sec. P17):
      Every exact knee lies on `k = c + r * u` (`u perp e`), enforcing exact femur `L1` and tibia `L2`
      to `< 1e-7 m` while clamping to the anatomical forward half-space `n^T(k - (h+a)/2) >= -0.04 m`!
    """
    vec = ankle - hip
    d = torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-7)
    e = vec / d
    s = (L1 * L1 - L2 * L2 + d * d) / (2.0 * d)
    c = hip + s * e
    r = torch.sqrt((L1 * L1 - s * s).clamp(min=0.0))  # (B, 1)

    # Orthonormal basis `(b1, b2)` on the circle plane perpendicular to `e`, with `b1` aligned to projected `fwd_n`
    n_proj = fwd_n - (fwd_n * e).sum(dim=-1, keepdim=True) * e
    n_norm = torch.linalg.norm(n_proj, dim=-1, keepdim=True)
    # Fallback basis if `fwd_n || e`
    alt = torch.zeros_like(e); alt[:, 0] = 1.0
    alt_p = alt - (alt * e).sum(dim=-1, keepdim=True) * e
    b1 = torch.where(n_norm > 1e-6, n_proj / n_norm.clamp(min=1e-6), F.normalize(alt_p, dim=-1, eps=1e-6))
    b2 = torch.cross(e, b1, dim=-1)

    # Project observed knee onto the circle: angle phi in [-pi, pi] where cos(phi) aligns with `b1` (forward!)
    obs_p = obs_knee - c
    obs_p = obs_p - (obs_p * e).sum(dim=-1, keepdim=True) * e
    x1 = (obs_p * b1).sum(dim=-1, keepdim=True)
    x2 = (obs_p * b2).sum(dim=-1, keepdim=True)
    obs_r = torch.sqrt(x1 * x1 + x2 * x2)
    u_obs = torch.where(obs_r > 1e-7, (x1 * b1 + x2 * b2) / obs_r.clamp(min=1e-7), b1)

    # Half-space constraint: n^T(c + r*u - mid) >= min_fwd_m -> (r * n_norm) * (u . b1) >= min_fwd_m - n^T(c - mid)
    mid = 0.5 * (hip + ankle)
    c_fwd = (fwd_n * (c - mid)).sum(dim=-1, keepdim=True)
    denom = (r * n_norm).clamp(min=1e-9)
    cos_min = (float(min_fwd_m) - c_fwd) / denom  # required `u . b1 >= cos_min`
    u_dot_b1 = (u_obs * b1).sum(dim=-1, keepdim=True)
    viol = (n_norm > 1e-6) & (r > 1e-7) & (u_dot_b1 < cos_min)

    # Clamp `u` to nearer endpoint of permitted arc (or pure `b1` if `cos_min >= 1.0` infeasible!)
    cos_cl = cos_min.clamp(-1.0, 1.0)
    sin_cl = torch.sqrt((1.0 - cos_cl * cos_cl).clamp(min=0.0))
    sgn_b2 = torch.where(x2 >= 0.0, torch.ones_like(x2), -torch.ones_like(x2))
    u_cl = cos_cl * b1 + sgn_b2 * sin_cl * b2
    u_final = torch.where(viol, u_cl, u_obs)
    return c + r * u_final


def p17_solve_full_skeleton_step(
    jw_raw: torch.Tensor,         # (B, 22, 3) raw predicted world pose (after P18 root update)
    prev_jw_corr: torch.Tensor,   # (B, 22, 3) previous corrected world pose
    contacts: torch.Tensor,       # (B, 4) [L_heel, L_toe, R_heel, R_toe]
    yaw_cur: torch.Tensor,        # (B,) current world heading yaw
    bone_lens: torch.Tensor,      # (22,) exact template bone lengths
    fps: float = 24.0,
    g_clear: float = 0.002,
    cap_mm: float = 0.012,
) -> torch.Tensor:
    """
    Exact Proposition P17 Full-Body Kinematic Solve (`p16_p17_p18.tex` Sec. P17):
      1. Keep pelvis fixed; rescale ALL non-leg chains outward from parent to exact bone lengths (0.00mm error!).
      2. Velocity-guarded target ankle + toe blending BEFORE IK (w = 0.75 * clip((0.24 - v)/0.16, 0, 1), cap 12mm).
      3. Exact nearest reachable ankle onto shell intersect floor clearance plane `y0 = max(g, g - b_y)`.
      4. Exact knee circle solve with forward half-space constraint -> 0.00mm bone error, 0.00mm penetration, 0% back-knee!
    """
    B = jw_raw.shape[0]
    dt = 1.0 / float(fps)
    bl = bone_lens.to(jw_raw.device, dtype=jw_raw.dtype)
    jw = jw_raw.clone()

    # 1) Rescale non-leg chains & hips outward from pelvis (topological order!)
    for j in (1, 2, 3, 6, 9, 12, 15, 13, 16, 18, 20, 14, 17, 19, 21):
        p = SMPL22_PARENTS[j]
        vec = jw_raw[:, j] - jw_raw[:, p]
        nrm = torch.linalg.norm(vec, dim=-1, keepdim=True)
        fallback = prev_jw_corr[:, j] - prev_jw_corr[:, p]
        fb_n = torch.linalg.norm(fallback, dim=-1, keepdim=True).clamp(min=1e-6)
        unit = torch.where(nrm > 1e-6, vec / nrm.clamp(min=1e-6), fallback / fb_n)
        jw[:, j] = jw[:, p] + unit * bl[j]

    # 2) Velocity-guarded target blending + exact P17 shell/annulus & knee-circle solve on BOTH legs
    fwd_n = torch.stack([torch.sin(yaw_cur), torch.zeros_like(yaw_cur), torch.cos(yaw_cur)], dim=-1)
    for hip_i, knee_i, ank_i, toe_i, c_sl in ((1, 4, 7, 10, slice(0, 2)), (2, 5, 8, 11, slice(2, 4))):
        L1, L2, L_toe = float(bl[knee_i].item()), float(bl[ank_i].item()), float(bl[toe_i].item())
        c_on = (contacts[:, c_sl].max(dim=-1).values > 0.5) & (torch.minimum(jw_raw[:, ank_i, 1], jw_raw[:, toe_i, 1]) < 0.07)
        v_ank = torch.linalg.norm(jw_raw[:, ank_i, [0, 2]] - prev_jw_corr[:, ank_i, [0, 2]], dim=-1) / dt
        v_toe = torch.linalg.norm(jw_raw[:, toe_i, [0, 2]] - prev_jw_corr[:, toe_i, [0, 2]], dim=-1) / dt
        v_max = torch.maximum(v_ank, v_toe)
        w = torch.where(c_on, 0.75 * ((0.24 - v_max) / 0.16).clamp(0.0, 1.0), torch.zeros_like(v_max))

        # Move requested ankle horizontally toward previous corrected ankle by w, capped at `cap_mm` (12 mm)!
        req_ank = jw_raw[:, ank_i].clone()
        delta_xz = w[:, None] * (prev_jw_corr[:, ank_i, [0, 2]] - req_ank[:, [0, 2]])
        d_n = torch.linalg.norm(delta_xz, dim=-1, keepdim=True).clamp(min=1e-9)
        delta_xz = delta_xz * torch.clamp(cap_mm / d_n, max=1.0)
        req_ank[:, 0] = req_ank[:, 0] + delta_xz[:, 0]
        req_ank[:, 2] = req_ank[:, 2] + delta_xz[:, 1]

        # Blend toe offset `b` with previous corrected offset & renormalize to exact `L_toe` BEFORE reach solve!
        b_raw = jw_raw[:, toe_i] - jw_raw[:, ank_i]
        b_prev = prev_jw_corr[:, toe_i] - prev_jw_corr[:, ank_i]
        b_bl = (1.0 - w[:, None]) * b_raw + w[:, None] * b_prev
        b_unit = F.normalize(b_bl, dim=-1, eps=1e-6)
        b_exact = b_unit * L_toe

        # Exact floor clearance `y0 = max(g, g - b_y)` guarantees BOTH ankle and toe stay >= g_clear!
        y0 = torch.maximum(torch.full((B,), g_clear, device=jw.device, dtype=jw.dtype), g_clear - b_exact[:, 1])
        new_ank = p17_nearest_reachable_ankle(jw[:, hip_i], req_ank, L1, L2, y0, eps=1e-5)
        new_knee = p17_exact_knee_circle(jw[:, hip_i], jw_raw[:, knee_i], new_ank, L1, L2, fwd_n, min_fwd_m=-0.04)
        jw[:, knee_i] = new_knee
        jw[:, ank_i] = new_ank
        jw[:, toe_i] = new_ank + b_exact

    return jw


def p18_root_track_step(
    pos_can_t: torch.Tensor,      # (B, 22, 3) canonical pose at t
    root_vel_hat: torch.Tensor,   # (B, 4) generated [vx, vz, wyaw, y_pelvis]
    prev_xz: torch.Tensor,        # (B, 2) previous tracked world XZ
    prev_yaw: torch.Tensor,       # (B,) previous tracked world yaw
    bar_xz_t: torch.Tensor,       # (B, 2) integrated commanded world XZ at t
    bar_yaw_t: torch.Tensor,      # (B,) integrated commanded world yaw at t
    beta: float = 0.08001,        # 1 - exp(-1/12) from p16_p17_p18.tex!
    fps: float = 24.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Proposition P18 Uniform Root Tracking Update (`p16_p17_p18.tex` Prop. P18):
      p^- = p_{t-1} + R(theta_{t-1}) u_hat,   theta^- = theta_{t-1} + omega_hat
      p_t = p^- + beta * (p_bar_t - p^-),     theta_t = theta^- + beta * wrap(theta_bar_t - theta^-)
    Rigidly rotates & translates `pos_can_t` about pelvis (preserves exact intra-frame distances & heights!).
    """
    dt = 1.0 / float(fps)
    v_loc = torch.stack([root_vel_hat[..., 0], torch.zeros_like(root_vel_hat[..., 0]), root_vel_hat[..., 1]], dim=-1)
    v_w = rot_y_xz(v_loc, prev_yaw)
    p_minus = prev_xz + v_w[..., [0, 2]] * dt
    th_minus = prev_yaw + root_vel_hat[..., 2] * dt

    p_t = p_minus + float(beta) * (bar_xz_t - p_minus)
    d_th = torch.atan2(torch.sin(bar_yaw_t - th_minus), torch.cos(bar_yaw_t - th_minus))
    th_t = th_minus + float(beta) * d_th

    jw_rel = rot_y_xz(pos_can_t, th_t[..., None])
    offset = torch.stack([p_t[..., 0], torch.zeros_like(p_t[..., 0]), p_t[..., 1]], dim=-1)
    return jw_rel + offset[..., None, :], p_t, th_t


# =============================================================================
# 4. Permutation-Equivariant Relational Slot GC-Flow Policy (`Phase 2A Robotics`)
#    (Solves multi-object slot permutation & pairwise effector-object-goal matching!)
# =============================================================================

class RelationalSlotGCFlowPolicy(nn.Module):
    r"""
    Exact Proposition P16 Coupled-Pair Relational Slot Flow Policy (`p16_p17_p18.tex` Eq. 161):
      - Parses unified `SCGJEPAv10Encoder` latent `z_full` (`16 + 16 + 32*M_obj`) into typed slots:
          `s_scene (16-D)`, `s_eff (16-D)`, and `M_obj` coupled track–goal pairs `(z_i, g_i)`.
      - Implements exact P16 pairwise relational DeepSets message passing BEFORE DiT cross-attention:
            h_i = phi(z_i, g_i - z_i, p_emb, sum_{j != i} psi(z_j - z_i, g_j - g_i, p_emb))
      - **EXACT SYMMETRY CONTRACT (`p16_p17_p18.tex` line 165)**:
          * Simultaneously permuting `(z_i, g_i)` pairs leaves `sum_i h_i` and predicted action 100% INVARIANT!
          * A **goal-only swap** `(g_1 <-> g_2)` changes `g_i - z_i` and MUST change the predicted action
            (preventing red/blue target confusion on `visual-cube-double`!).
      - Supports optional pure-SSL appearance matching (`match_goals_by_appearance=True`) when raw slot
        indices are unordered between current observation and goal image.
    """

    def __init__(
        self,
        n_obj_slots: int = 1,
        d_scene: int = 16,
        d_eff: int = 16,
        d_obj: int = 32,
        use_proprio: bool = True,
        act_dim: int = 5,
        d_model: int = 192,
        depth: int = 4,
        horizon: int = 8,
        object_only_route: bool = False,
        use_aux_dyn: bool = False,
    ):
        super().__init__()
        self.n_obj_slots = int(n_obj_slots)
        self.d_scene = int(d_scene)
        self.d_eff = int(d_eff)
        self.d_obj = int(d_obj)
        self.d_z = d_scene + d_eff + n_obj_slots * d_obj
        self.use_proprio = bool(use_proprio)
        self.act_dim = int(act_dim)
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.object_only_route = bool(object_only_route)
        self.use_aux_dyn = bool(use_aux_dyn)

        # Proprioception encoder (18-D `[pp, pc, pc-pp]`)
        self.prop_enc = (
            nn.Sequential(nn.Linear(18, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            if use_proprio else None
        )
        # Global scene & effector context tokens (omitted from graph when P26 `object_only_route=True`!)
        if not self.object_only_route:
            self.enc_scene = nn.Sequential(nn.Linear(3 * d_scene, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            self.enc_eff = nn.Sequential(nn.Linear(3 * d_eff, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            self.role_scene = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.role_eff = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        else:
            self.enc_scene = None
            self.enc_eff = None
            self.role_scene = None
            self.role_eff = None

        # Exact Proposition P16 DeepSets Pairwise Relational Encoder (`psi` + `phi`):
        #   psi(z_j - z_i, g_j - g_i, p_emb) -> d_model
        #   phi(z_i, g_i - z_i, dz_i, p_emb, sum_{j!=i} psi_ij) -> h_i in R^{d_model}
        self.p16_psi = nn.Sequential(nn.Linear(2 * d_obj + d_model, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.p16_phi = nn.Sequential(nn.Linear(3 * d_obj + 2 * d_model, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        self.role_obj_pair = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        rel_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.rel_matcher = nn.TransformerEncoder(rel_layer, num_layers=2, enable_nested_tensor=False)
        self.rel_norm = nn.LayerNorm(d_model)

        if self.object_only_route:
            self.cond_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        else:
            self.cond_proj = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        # Optional Proposition P25 ordinary (unprojected) joint object-slot dynamics head (0 inference cost!)
        if self.use_aux_dyn:
            self.aux_dyn_head = nn.Sequential(
                nn.Linear(2 * d_model + 4 * act_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(),
                nn.Linear(d_model, n_obj_slots * d_obj),
            )
        else:
            self.aux_dyn_head = None

        # Action-chunk DiT decoder with cross-attention directly over P16 coupled-pair relational tokens!
        self.tau_emb = _SinusoidalTimeEmbed(d_model)
        self.tau_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.act_in = nn.Linear(act_dim, d_model)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)

        self.sa_blocks = nn.ModuleList([_AdaLNRelationalBlock(d_model, n_heads=4, mlp_ratio=2.0) for _ in range(depth)])
        self.ca_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(depth)])
        self.ca_blocks = nn.ModuleList([nn.MultiheadAttention(d_model, 4, dropout=0.0, batch_first=True) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, act_dim)

    def _split_slots(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        s0 = z[:, :self.d_scene]
        se = z[:, self.d_scene:self.d_scene + self.d_eff]
        so = z[:, self.d_scene + self.d_eff:].reshape(B, self.n_obj_slots, self.d_obj)
        return s0, se, so

    def _encode_relational_context(self, cond_z: torch.Tensor, p_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zp, zc, _, zg = cond_z.chunk(4, dim=-1)
        s0_p, se_p, so_p = self._split_slots(zp)
        s0_c, se_c, so_c = self._split_slots(zc)
        s0_g, se_g, so_g = self._split_slots(zg)
        B, M, D = so_c.shape

        # Compute exact P16 pairwise relational embeddings `h_i` (coupled `(z_i, g_i)` pairs!)
        # For `M = 1`, `sum_{j != i}` is zero; for `M >= 2`, exact pairwise `psi(z_j - z_i, g_j - g_i, p_emb)`.
        if M > 1:
            dz_ij = so_c[:, None, :, :] - so_c[:, :, None, :]  # (B, M, M, D): j - i
            dg_ij = so_g[:, None, :, :] - so_g[:, :, None, :]  # (B, M, M, D): j - i
            p_ij = p_emb[:, None, None, :].expand(B, M, M, -1)
            msg = self.p16_psi(torch.cat([dz_ij, dg_ij, p_ij], dim=-1))  # (B, M, M, d_model)
            eye = torch.eye(M, device=so_c.device, dtype=torch.bool)[None, :, :, None]
            msg_sum = msg.masked_fill(eye, 0.0).sum(dim=2)  # (B, M, d_model)
        else:
            msg_sum = p_emb.new_zeros((B, 1, self.d_model))

        p_m = p_emb[:, None, :].expand(B, M, -1)
        h_obj = self.p16_phi(torch.cat([so_c, so_g - so_c, so_c - so_p, p_m, msg_sum], dim=-1)) + self.role_obj_pair

        if self.object_only_route:
            # Proposition P26 Strict Object-Only Routing: 0.00e+00 leakage from s0_scene / s_eff OOD drift!
            matched = self.rel_norm(self.rel_matcher(h_obj))
            c_vis = self.cond_proj(matched.mean(dim=1))
            return matched, c_vis

        t_s0 = self.enc_scene(torch.cat([s0_c, s0_c - s0_p, s0_g], dim=-1))[:, None, :] + self.role_scene
        t_se = self.enc_eff(torch.cat([se_c, se_c - se_p, se_g], dim=-1))[:, None, :] + self.role_eff

        toks = torch.cat([t_s0, t_se, h_obj], dim=1)  # (B, 2 + M, d_model)
        matched = self.rel_norm(self.rel_matcher(toks))

        # Permutation-invariant sum/mean over coupled `(z_i, g_i)` pairs -> invariant to pair swap, SENSITIVE to goal-only swap!
        c_vis = self.cond_proj(torch.cat([matched[:, 0], matched[:, 1], matched[:, 2:].mean(dim=1)], dim=-1))
        return matched, c_vis

    def forward(
        self,
        a_tau: torch.Tensor,
        tau: torch.Tensor,
        cond_z: torch.Tensor,
        cond_p: Optional[torch.Tensor] = None,
        return_ctx: bool = False,
    ):
        p_emb = self.prop_enc(cond_p.float()) if (self.prop_enc is not None and cond_p is not None) else cond_z.new_zeros((cond_z.shape[0], self.d_model))
        mem, c_vis = self._encode_relational_context(cond_z.float(), p_emb)
        c = self.tau_mlp(self.tau_emb(tau)) + c_vis + p_emb
        h = self.act_in(a_tau.float()) + self.act_pos
        for sa, cn, ca in zip(self.sa_blocks, self.ca_norms, self.ca_blocks):
            h = sa(h, c)
            ca_out, _ = ca(cn(h), mem, mem, need_weights=False)
            h = h + ca_out
        out = self.out_head(self.out_norm(h))
        if return_ctx:
            return out, c_vis, p_emb
        return out

    @torch.no_grad()
    def sample(
        self,
        cond_z: torch.Tensor,
        cond_p: Optional[torch.Tensor] = None,
        n_steps: int = 6,
        g: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        B = cond_z.shape[0]
        dev = cond_z.device
        p_emb = self.prop_enc(cond_p.float()) if (self.prop_enc is not None and cond_p is not None) else torch.zeros((B, self.d_model), device=dev)
        mem, c_vis = self._encode_relational_context(cond_z.float(), p_emb)
        c_base = c_vis + p_emb
        a = torch.randn((B, self.horizon, self.act_dim), generator=g, device=dev, dtype=torch.float32)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            tau_t = torch.full((B,), i * dt, device=dev, dtype=torch.float32)
            c = self.tau_mlp(self.tau_emb(tau_t)) + c_base
            h = self.act_in(a) + self.act_pos
            for sa, cn, ca in zip(self.sa_blocks, self.ca_norms, self.ca_blocks):
                h = sa(h, c)
                ca_out, _ = ca(cn(h), mem, mem, need_weights=False)
                h = h + ca_out
            a = a + dt * self.out_head(self.out_norm(h))
        return a.clamp(-1.0, 1.0)


def train_relational_slot_flow_policy(
    z_tr: torch.Tensor,
    z_tr_cf: Optional[torch.Tensor],
    prop_tr: Optional[torch.Tensor],
    act_tr: torch.Tensor,
    ep_tr: np.ndarray,
    seed: int,
    dev: torch.device,
    n_obj_slots: int = 1,
    steps: int = 4000,
    horizon: int = 8,
    is_retract_tr: Optional[np.ndarray] = None,
    w_paired_flow: float = 0.35,
    term_goal_prob: float = 0.80,
    already_tracked: bool = False,
    object_only_route: bool = False,
    aux_dyn_weight: float = 0.0,
    dyn_horizon: int = 4,
) -> RelationalSlotGCFlowPolicy:
    """
    Trains `RelationalSlotGCFlowPolicy` with coupled-noise `P15` paired view consistency + HER goal sampling
    + REAL Proposition P16 causal episode identity tracking + optional P26 `object_only_route` (0.00% s0/s_eff OOD leak)
    + optional P25 ordinary unprojected joint object-slot dynamics head (`aux_dyn_weight > 0`).
    """
    import copy
    import scg_v75_core as core

    # Enforce causal episode-level P16 identity consistency BEFORE sampling `(prev, cur, goal)` triples!
    if n_obj_slots == 2 and (not already_tracked):
        z_tr, _, z_tr_cf, _ = p16_causal_track_z_episodes(z_tr, ep_tr, z_cf=z_tr_cf, min_pair_px=2.0)

    use_proprio = prop_tr is not None
    use_aux_dyn = bool(aux_dyn_weight > 0.0)
    s_pol = core.derive_seed(seed, purpose_id=158 + int(n_obj_slots))
    torch.manual_seed(s_pol)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_pol)

    prev_i, cur_i, fut_i, ep_end_i, tgt_c = [], [], [], [], []
    act_cpu = act_tr.cpu().numpy()
    for e_id in np.unique(ep_tr):
        ix = np.where(ep_tr == e_id)[0]
        L = len(ix)
        last_idx = ix[-1]
        if is_retract_tr is not None:
            L_act = int((is_retract_tr[ix] == 0).sum())
            if L_act < 4:
                L_act = L
        else:
            L_act = L
        for t in range(L_act):
            prev_i.append(ix[max(0, t - 1)])
            cur_i.append(ix[t])
            fut_i.append(ix[min(L - 1, t + dyn_horizon)])
            ep_end_i.append(last_idx)
            tgt_c.append(np.stack([act_cpu[ix[min(L - 1, t + j)]] for j in range(horizon)], axis=0))

    prev_t = torch.tensor(prev_i, device=dev, dtype=torch.long)
    cur_t = torch.tensor(cur_i, device=dev, dtype=torch.long)
    fut_t = torch.tensor(fut_i, device=dev, dtype=torch.long)
    end_t = torch.tensor(ep_end_i, device=dev, dtype=torch.long)
    tgt_t = torch.from_numpy(np.stack(tgt_c)).to(dev)
    N = len(prev_t)
    bs = min(256, max(16, N))

    pol = RelationalSlotGCFlowPolicy(
        n_obj_slots=n_obj_slots, use_proprio=use_proprio, act_dim=5, d_model=192, depth=4, horizon=horizon,
        object_only_route=object_only_route, use_aux_dyn=use_aux_dyn,
    ).to(dev)
    ema = copy.deepcopy(pol).to(dev)
    opt = torch.optim.AdamW(pol.parameters(), lr=5e-4, weight_decay=1e-3, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=2e-5)
    g = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=168))
    use_amp = (dev.type == "cuda")
    use_cf = (z_tr_cf is not None and w_paired_flow > 0.0)

    def _maybe_swap_coupled_pairs(zp: torch.Tensor, zc: torch.Tensor, zg: torch.Tensor, sw_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact P16 simultaneous `(track_0, goal_0) <-> (track_1, goal_1)` symmetry augmentation."""
        if n_obj_slots != 2:
            return zp, zc, zg
        def _sw(z: torch.Tensor) -> torch.Tensor:
            return torch.where(sw_mask, torch.cat([z[:, :32], z[:, 64:96], z[:, 32:64]], dim=-1), z)
        return _sw(zp), _sw(zc), _sw(zg)

    pol.train()
    for _ in range(steps):
        bi = torch.randint(0, N, (bs,), generator=g, device=dev)
        c_idx = cur_t[bi]
        e_idx = end_t[bi]
        rem = (e_idx - c_idx).clamp(min=0)
        u_term = torch.rand(bs, generator=g, device=dev) < term_goal_prob
        off_rand = (torch.rand(bs, generator=g, device=dev) * rem.float()).long().clamp(min=0)
        off_end = (rem - torch.randint(0, 4, (bs,), generator=g, device=dev)).clamp(min=0)
        g_idx = c_idx + torch.where(u_term, off_end, off_rand)

        sw_m = (torch.rand((bs, 1), generator=g, device=dev) < 0.5) if n_obj_slots == 2 else None
        zp0, zc0, zg0 = z_tr[prev_t[bi]], z_tr[c_idx], z_tr[g_idx]
        if sw_m is not None:
            zp0, zc0, zg0 = _maybe_swap_coupled_pairs(zp0, zc0, zg0, sw_m)
        cond_z0 = torch.cat([zp0, zc0, zc0 - zp0, zg0], dim=-1)
        # P15c Residual-over-Proprioception slot noise calibration: under distracting OOD, mildly jitter
        # global scene & effector visual slots (since exact 0-drift proprioception `cond_p` is present!)
        # while keeping object slots crisp -> protects OOD-v1 sharp-edge generalization without hurting Seen/Clean!
        if use_proprio and use_cf:
            d_z_i = zc0.shape[-1]
            sig_v = torch.full((1, d_z_i), 0.03, device=dev, dtype=cond_z0.dtype)
            sig_v[:, :32] = 0.11  # s_scene(16) + s_eff(16)
            sig_full = torch.cat([sig_v, sig_v, sig_v, sig_v], dim=-1)
            cond_z0 = cond_z0 + sig_full * torch.randn(cond_z0.shape, generator=g, device=dev, dtype=cond_z0.dtype)
        else:
            cond_z0 = cond_z0 + 0.03 * torch.randn(cond_z0.shape, generator=g, device=dev, dtype=cond_z0.dtype)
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
        v_tgt = a1 - a0

        if use_cf:
            zp1, zc1, zg1 = z_tr_cf[prev_t[bi]], z_tr_cf[c_idx], z_tr_cf[g_idx]
            if sw_m is not None:
                zp1, zc1, zg1 = _maybe_swap_coupled_pairs(zp1, zc1, zg1, sw_m)
            cond_z1 = torch.cat([zp1, zc1, zc1 - zp1, zg1], dim=-1)
            if use_proprio:
                cond_z1 = cond_z1 + sig_full * torch.randn(cond_z1.shape, generator=g, device=dev, dtype=cond_z1.dtype)
            else:
                cond_z1 = cond_z1 + 0.03 * torch.randn(cond_z1.shape, generator=g, device=dev, dtype=cond_z1.dtype)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                v_both, cv_both, pe_both = pol(
                    torch.cat([a_tau, a_tau], dim=0),
                    torch.cat([tau, tau], dim=0),
                    torch.cat([cond_z0, cond_z1], dim=0),
                    torch.cat([cond_p, cond_p], dim=0) if cond_p is not None else None,
                    return_ctx=True,
                )
            v0, v1 = v_both.float().chunk(2, dim=0)
            loss = 0.65 * F.mse_loss(v0, v_tgt) + 0.35 * F.mse_loss(v1, v_tgt) + w_paired_flow * F.mse_loss(v1, v0.detach())
            if use_aux_dyn and pol.aux_dyn_head is not None:
                z_f0 = z_tr[fut_t[bi]]
                if sw_m is not None:
                    z_f0 = torch.where(sw_m, torch.cat([z_f0[:, :32], z_f0[:, 64:96], z_f0[:, 32:64]], dim=-1), z_f0)
                d_so_tgt = (z_f0[:, 32:] - zc0[:, 32:]).float().detach()
                a4 = a1[:, :4].reshape(bs, -1).float()
                cv0, cv1 = cv_both.float().chunk(2, dim=0)
                pe0, pe1 = pe_both.float().chunk(2, dim=0)
                pred_d0 = pol.aux_dyn_head(torch.cat([cv0, pe0, a4], dim=-1))
                pred_d1 = pol.aux_dyn_head(torch.cat([cv1, pe1, a4], dim=-1))
                loss = loss + float(aux_dyn_weight) * (0.65 * F.mse_loss(pred_d0, d_so_tgt) + 0.35 * F.mse_loss(pred_d1, d_so_tgt))
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                v0, cv0, pe0 = pol(a_tau, tau, cond_z0, cond_p, return_ctx=True)
            loss = F.mse_loss(v0.float(), v_tgt)
            if use_aux_dyn and pol.aux_dyn_head is not None:
                z_f0 = z_tr[fut_t[bi]]
                if sw_m is not None:
                    z_f0 = torch.where(sw_m, torch.cat([z_f0[:, :32], z_f0[:, 64:96], z_f0[:, 32:64]], dim=-1), z_f0)
                d_so_tgt = (z_f0[:, 32:] - zc0[:, 32:]).float().detach()
                a4 = a1[:, :4].reshape(bs, -1).float()
                pred_d0 = pol.aux_dyn_head(torch.cat([cv0.float(), pe0.float(), a4], dim=-1))
                loss = loss + float(aux_dyn_weight) * F.mse_loss(pred_d0, d_so_tgt)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 2.0)
        opt.step()
        sched.step()
        core.ema_update(pol, ema, tau=0.995)

    ema.eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    return ema

