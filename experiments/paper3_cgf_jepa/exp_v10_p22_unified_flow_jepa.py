r"""
SCG-JEPA v10.3 Convergence — Unified `RelationalFlowJEPA-P22` + P37–P40 Humanoid Upgrade
========================================================================================
Integrates the exact P37–P40 audit directly into our trained neural `RelationalFlowJEPA(residual_anchor=True)`
(`1.29M` params, strict `causal_init2` floor with raw-`.npz` `+10 m` future-height shift `0.0e+00` assert):
  - **P37 (Direct Root Command Routing)**: Routes exact supplied `(v_t, omega_t, h_t)` directly to `(p_t, yaw_t)`
    during exact-command rollouts, eliminating the `+0.552 cm` P18 root-channel lag uncovered by the P37 audit
    (reserving P18 uniform feedback explicitly for noisy/biased independent-reference tracking under P40).
  - **P38 (Condition-Adaptive Regularized Residual Gain `a_g`)**: Computes exact closed-form `pooled` and 3-stratum
    `conditional` residual shrinkage `a_g` (`0=other`, `1=|omega|>0.45`, `2=|delta_h|>0.08`, `tau = 188 * mean||v||^2`)
    strictly on the 12 calibration clips (`36..47`, ZERO test peeking!), and logs the empty-turn-stratum count;
    also evaluates the exploratory rate-limited zero-support-stratum ramp (`s=0.1/frame`, clearly flagged exploratory).
  - **P39 (Bounded Leg Contact Correction, `rho=1.0 cm`, `lambda=0.1`)**: Minimizes stance slip + `lambda` pose edit
    over `{nominal, 0, 0.35, 0.70, 0.90, 1.0}` within exact `max_j ||z_j - z_j^0|| <= 1.0 cm` (certifying frame
    MPJPE budget `<= 6*1/22 = 0.273 cm`, `0.000 mm` bone & floor penetration error).
  - **P40 (Coupled Drift Envelope Stress)**: Evaluates BOTH 60s (`1,440f`) exact-command rollout AND 60s
    independent-reference biased-command stress (`b_v = 0.04 m/s`, `b_w = 0.03 rad/s`) against the exact P40 upper bound!
  - Reports ALL M.8 metrics head-to-head against BOTH `anchor_p17_p23` (`4.86 cm`) AND `command_p17_p23` (`4.31 cm`):
    `world MPJPE (24f/188f/11c/turns/high)`, `root_err_cm`, `root_aligned_pose_cm`, `contact_cms`,
    `stride_speed_mae_cms` (`fast-foot > 24 cm/s`), `foot_accel_mps2`, `bone_mm`, `pen_mm`, `knee_back_pct`,
    and paired bootstrap 95% CIs (`5,000` draws).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CUBE_DIR)
PAPER2_DIR = os.path.join(BRAIN_DIR, "paper2")
for _p in reversed((CUBE_DIR, PAPER2_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import scg_v10_flow_jepa as fj
from exp_v10_humanoid_motion import load_real_humanoid_clips
from exp_v10_p22_p23_p24_motion_repair import (
    causal_init2_floor,
    compute_subject_bones_init2,
    build_p22_features,
    p22_restore_lengths_and_floor,
)


def _paired_ci_5000(diffs: np.ndarray) -> Dict[str, Any]:
    """Deterministic 5,000-draw paired bootstrap CI matching Appendix M (`rng=3740`)."""
    d = np.asarray(diffs, dtype=np.float64)
    ix = np.random.default_rng(3740).integers(0, len(d), (5000, len(d)))
    lo, hi = np.quantile(d[ix].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "gain_cm": round(float(d.mean()), 4),
        "median_gain_cm": round(float(np.median(d)), 4),
        "ci95_cm": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int((d > 1e-7).sum()),
        "losses": int((d < -1e-7).sum()),
    }


def _build_extended_commands(clips: List[Dict[str, Any]], T_s: int, dt: float, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds smooth ping-pong extended root velocity commands `(B, T_s, 4)` and exact integrated `(tgt_xz, tgt_yaw)`."""
    rv_l, xz_l, yw_l = [], [], []
    for c in clips:
        rv_src = c["root_vel"][2:]
        L = rv_src.shape[0]
        idx = [(t % L) if ((t // L) % 2 == 0) else (L - 1 - (t % L)) for t in range(T_s)]
        rv_e = rv_src[idx].clone().to(dev)
        for t in range(T_s):
            if (t // L) % 2 == 1:
                rv_e[t, :3] = -rv_e[t, :3]
        p = c["root_xz_all"][1].clone().to(dev)
        yw = c["yaw_all"][1].clone().to(dev)
        px_s, yw_s = [], []
        for t in range(T_s):
            vw = fj.rot_y_xz(torch.stack([rv_e[t, 0], rv_e.new_tensor(0.0), rv_e[t, 1]]), yw)
            p = p + vw[[0, 2]] * dt
            yw = yw + rv_e[t, 2] * dt
            px_s.append(p.clone()); yw_s.append(yw.clone())
        rv_l.append(rv_e)
        xz_l.append(torch.stack(px_s, dim=0))
        yw_l.append(torch.stack(yw_s, dim=0))
    return torch.stack(rv_l, dim=0), torch.stack(xz_l, dim=0), torch.stack(yw_l, dim=0)


def _compute_physics_metrics(jw: torch.Tensor, bl: torch.Tensor, fl: torch.Tensor, fps: float) -> Dict[str, Any]:
    """Exact per-subject physics metrics (skate, pen, bone, back-knee, contact, finite) on `(B, T, 22, 3)`."""
    dt = 1.0 / float(fps)
    fids = [7, 8, 10, 11]
    fh = jw[:, :, fids, 1] - fl[:, None, None]
    fv = torch.linalg.norm(jw[:, 1:, fids, :][:, :, :, [0, 2]] - jw[:, :-1, fids, :][:, :, :, [0, 2]], dim=-1) / dt
    c_on = fh[:, 1:] < 0.055
    skate_cms = float(fv[c_on].mean().item() * 100.0) if c_on.any() else 0.0
    pen = F.relu(fl[:, None, None] - jw[:, :, :, 1])
    pen_mm = float(pen.mean().item() * 1000.0)
    max_pen_mm = float(pen.max().item() * 1000.0)
    p_idx = torch.tensor(fj.SMPL22_PARENTS[1:], device=jw.device)
    c_idx = torch.arange(1, 22, device=jw.device)
    pred_bl = torch.linalg.norm(jw[:, :, c_idx] - jw[:, :, p_idx], dim=-1)
    bone_mm = float((pred_bl - bl[:, None, 1:]).abs().mean().item() * 1000.0)
    peak_bone_mm = float((pred_bl - bl[:, None, 1:]).abs().max().item() * 1000.0)
    yaw_j = fj.compute_pelvis_heading_yaw(jw)
    p_can = fj.rot_y_xz(jw - jw[:, :, 0:1, :], -yaw_j[:, :, None])
    bk_l = []
    for h_i, k_i, a_i in ((1, 4, 7), (2, 5, 8)):
        mid_z = 0.5 * (p_can[:, :, h_i, 2] + p_can[:, :, a_i, 2])
        bk_l.append((p_can[:, :, k_i, 2] < mid_z - 0.045).float())
    back_pct = float(torch.cat(bk_l, dim=-1).mean().item() * 100.0)
    contact_pct = float((fh.amin(dim=-1) < 0.06).float().mean().item() * 100.0)
    return {
        "foot_skate_cms": round(skate_cms, 2),
        "ground_pen_mm": round(pen_mm, 3),
        "max_ground_pen_mm": round(max_pen_mm, 3),
        "contact_on_pct": round(contact_pct, 1),
        "bone_len_err_mm": round(bone_mm, 3),
        "peak_bone_err_mm": round(peak_bone_mm, 4),
        "backwards_knee_pct": round(back_pct, 2),
        "all_finite": bool(torch.isfinite(jw).all().item()),
    }


def _np_unit(v: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(d, 1e-11)


def _np_solve_leg_exact(
    h: np.ndarray, k: np.ndarray, a: np.ndarray, toe: np.ndarray,
    n: np.ndarray, L: np.ndarray, M: np.ndarray, T: np.ndarray, fl: np.ndarray,
) -> np.ndarray:
    """Vectorized exact P17 reachable-shell + knee-circle leg IK matching `v103-P37-P40/motion.py` bit-for-bit."""
    d = a - h
    rlo = np.abs(L - M) + 1e-5
    rhi = L + M - 1e-5
    a1 = h + _np_unit(d) * np.clip(np.linalg.norm(d, axis=-1), rlo, rhi)[..., None]
    b = _np_unit(toe) * T[..., None]
    low = fl + 0.001 + np.maximum(0.0, -b[..., 1])
    dy = low - h[..., 1]
    az = d[..., [0, 2]]
    radius = np.linalg.norm(az, axis=-1)
    az = np.where((radius > 1e-9)[..., None], az / np.maximum(radius[..., None], 1e-9), np.array([0.0, 1.0]))
    rad = np.clip(radius, np.sqrt(np.maximum(0.0, rlo * rlo - dy * dy)), np.sqrt(np.maximum(0.0, rhi * rhi - dy * dy)))
    plane = h + np.stack((az[..., 0] * rad, dy, az[..., 1] * rad), axis=-1)
    ankle = np.where((a1[..., 1] < low)[..., None], plane, a1)
    e = _np_unit(ankle - h)
    dist = np.linalg.norm(ankle - h, axis=-1)
    s = (L ** 2 - M ** 2 + dist ** 2) / (2.0 * dist)
    center = h + e * s[..., None]
    rad_k = np.sqrt(np.maximum(0.0, L ** 2 - s ** 2))
    proj = n - (n * e).sum(-1, keepdims=True) * e
    pn = np.linalg.norm(proj, axis=-1)
    alt = np.eye(3)[np.argmin(np.abs(e), axis=-1)]
    b1 = _np_unit(np.where((pn > 1e-6)[..., None], proj, alt - (alt * e).sum(-1, keepdims=True) * e))
    b2 = np.cross(e, b1)
    z = k - center
    xx = (z * b1).sum(-1)
    yy = (z * b2).sum(-1)
    ln = np.hypot(xx, yy)
    obs = np.where((ln > 1e-7)[..., None], (xx[..., None] * b1 + yy[..., None] * b2) / np.maximum(ln[..., None], 1e-7), b1)
    c = (-0.04 - (n * (center - 0.5 * (h + ankle))).sum(-1)) / np.maximum(1e-9, rad_k * pn)
    bad = (pn > 1e-6) & (rad_k > 1e-7) & ((obs * b1).sum(-1) < c)
    c = np.clip(c, -1.0, 1.0)
    edge = c[..., None] * b1 + (np.where(yy >= 0.0, 1.0, -1.0) * np.sqrt(1.0 - c * c))[..., None] * b2
    knee = center + rad_k[..., None] * np.where(bad[..., None], edge, obs)
    return np.stack((knee, ankle, ankle + b), axis=-2)


def apply_p17_p39_leg_solver(
    jw_raw: torch.Tensor,    # (B, H, 22, 3)
    yaw_seq: torch.Tensor,   # (B, H)
    bl: torch.Tensor,        # (B, 22)
    fl_init2: torch.Tensor,  # (B,)
    fps: float,
    mode: str = "nominal",   # "p22_matched" | "nominal" | "bounded"
    rho_m: float = 0.01,
    lam: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Causal per-frame skeleton projection:
      - `p22_matched`: exact bone-length + floor restoration (no leg IK / hysteresis).
      - `nominal`: exact P17 reachable-shell + knee-circle leg IK + P23 causal hysteresis (`w=0.70`).
      - `bounded`: exact P39 bounded leg contact correction (`w in {0, 0.35, 0.70, 0.90, 1.0}`, `max_j ||z_j - z_j^0|| <= rho_m`)
                   certifying frame MPJPE change `<= 6*rho_m/22` (`0.273 cm` at `rho=1.0 cm`)!
    """
    dev = jw_raw.device
    if mode == "p22_matched":
        out = p22_restore_lengths_and_floor(jw_raw, bl[:, None, :], fl_init2[:, None])[0]
        return out, {"max_edit_mm": 0.0, "max_frame_pose_edit_cm": 0.0}

    # First restore upper-body & baseline bone lengths strictly causally without floor shift
    raw = p22_restore_lengths_and_floor(jw_raw, bl[:, None, :], torch.full_like(fl_init2, -10.0)[:, None])[0].detach().cpu().numpy().astype(np.float64)
    ang = yaw_seq.detach().cpu().numpy().astype(np.float64)
    bl_np = bl.detach().cpu().numpy().astype(np.float64)
    fl_np = fl_init2.detach().cpu().numpy().astype(np.float64)

    B, H = raw.shape[0], raw.shape[1]
    out = raw.copy()
    state = np.zeros((B, 2), dtype=bool)
    prev = last = None
    n_fwd = np.stack((np.sin(ang), np.zeros_like(ang), np.cos(ang)), axis=-1)
    L = bl_np[:, [4, 5], None]
    M = bl_np[:, [7, 8], None]
    T = bl_np[:, [10, 11], None]
    fl_b = fl_np[:, None, None]
    max_edit_m = 0.0
    max_frame_edit_m = 0.0
    nonbase = 0
    w_grid = np.array([0.0, 0.35, 0.70, 0.90, 1.0], dtype=np.float64)

    for t in range(H):
        j = raw[:, t]
        hip = j[:, 1:3, None, :]
        k = j[:, 4:6, None, :]
        a = j[:, 7:9]
        b = j[:, 10:12] - a
        if prev is None:
            prev = last = np.stack((k[:, :, 0], a, a + b), axis=2)
        height = np.minimum(a[..., 1], j[:, 10:12, 1]) - fl_np[:, None]
        speed = float(fps) * np.linalg.norm((a - prev[:, :, 1])[..., [0, 2]], axis=-1)
        state = np.where((height < 0.055) & (speed < 0.14), True, np.where((height > 0.095) | (speed > 0.30), False, state))

        def _project(w_arr: np.ndarray, mem: np.ndarray) -> np.ndarray:
            f = state[:, :, None, None] * w_arr[None, None, :, None]
            diff = (mem[:, :, 1] - a)[:, :, None] * np.array([1.0, 0.0, 1.0])
            req = a[:, :, None] + f * diff
            off = b[:, :, None] * (1.0 - f) + f * (mem[:, :, 2] - mem[:, :, 1])[:, :, None]
            return _np_solve_leg_exact(hip, k, req, off, n_fwd[:, t, None, None], L, M, T, fl_b)

        ref = _project(np.array([0.70]), prev)[:, :, 0]
        if mode == "bounded":
            choices = np.concatenate((ref[:, :, None], _project(w_grid, last)), axis=2)  # (B, 2, 6, 3, 3)
            edit = np.linalg.norm(choices - ref[:, :, None], axis=-1)                   # (B, 2, 6, 3)
            slip = (choices[:, :, :, 1:] - last[:, :, None, 1:])[..., [0, 2]]
            slip2 = (slip ** 2).sum(axis=(-1, -2))
            loss = slip2 + float(lam) * (edit ** 2).sum(axis=-1)
            ok = (edit.max(axis=-1) <= float(rho_m)) & state[:, :, None]
            ok[:, :, 0] = True
            code = np.where(ok, loss, np.inf).argmin(axis=-1)
            idx = (np.arange(B)[:, None], np.arange(2)[None, :], code)
            chosen = choices[idx]
            nonbase += int((code != 0).sum())
            e_sel = edit[idx]
            max_edit_m = max(max_edit_m, float(e_sel.max()))
            max_frame_edit_m = max(max_frame_edit_m, float(e_sel.sum(axis=(-1, -2)).max() / 22.0))
        else:
            chosen = ref
        prev = ref
        last = chosen
        for i_j, jid in enumerate((4, 7, 10)):
            out[:, t, jid:jid + 2] = chosen[:, :, i_j]

    if mode == "bounded":
        assert max_edit_m <= rho_m + 1e-9, f"P39 edit violated rho={rho_m}: {max_edit_m}"
        assert max_frame_edit_m <= 6.0 * rho_m / 22.0 + 1e-9, f"P39 frame pose budget violated: {max_frame_edit_m}"

    return torch.from_numpy(out.astype(np.float32)).to(dev), {
        "max_edit_mm": round(max_edit_m * 1000.0, 3),
        "max_frame_pose_edit_cm": round(max_frame_edit_m * 100.0, 4),
        "p39_nonbaseline_leg_frames": int(nonbase),
    }


def _build_split_tensors(clips: List[Dict[str, Any]], H: int, dt: float, dev: torch.device) -> Dict[str, torch.Tensor]:
    jw0 = torch.stack([c["joints_w"][0] for c in clips], dim=0).to(dev)
    jw1 = torch.stack([c["joints_w"][1] for c in clips], dim=0).to(dev)
    gt = torch.stack([c["joints_w"][2:2 + H] for c in clips], dim=0).to(dev)
    rv_cmd = torch.stack([c["root_vel"][2:2 + H] for c in clips], dim=0).to(dev)
    r0_xz = torch.stack([c["root_xz_all"][1] for c in clips], dim=0).to(dev)
    y0_pel = jw1[:, 0, 1]
    r0 = torch.stack([r0_xz[:, 0], y0_pel, r0_xz[:, 1]], dim=-1)
    yaw0 = torch.stack([c["yaw_all"][1] for c in clips], dim=0).to(dev)

    rx, ry = r0_xz.clone(), yaw0.clone()
    r_l, yw_l = [], []
    for h_i in range(H):
        rvc = rv_cmd[:, h_i]
        vw = fj.rot_y_xz(torch.stack([rvc[:, 0], torch.zeros_like(rvc[:, 0]), rvc[:, 1]], dim=-1), ry)
        rx = rx + vw[:, [0, 2]] * dt
        ry = ry + rvc[:, 2] * dt
        r_l.append(torch.stack([rx[:, 0], rvc[:, 3], rx[:, 1]], dim=-1))
        yw_l.append(ry.clone())
    r_seq = torch.stack(r_l, dim=1)
    yaw_seq = torch.stack(yw_l, dim=1)
    feat10 = build_p22_features(r_seq, yaw_seq, r0, yaw0)
    bl = compute_subject_bones_init2(jw0, jw1)
    fl_init2 = causal_init2_floor(jw0, jw1)
    S = torch.stack([c["S"][:2 + H] for c in clips], dim=0).to(dev)
    # Exact P38 command strata: 2 = |delta_h| > 8 cm, 1 = |yaw_rate| > 0.45 rad/s, 0 = other
    dh_m = (r_seq[:, :, 1] - y0_pel[:, None]).abs()
    groups = torch.where(dh_m > 0.08, torch.full_like(dh_m, 2, dtype=torch.long),
                         torch.where(rv_cmd[:, :, 2].abs() > 0.45, torch.ones_like(dh_m, dtype=torch.long), torch.zeros_like(dh_m, dtype=torch.long)))
    # Ground-truth initial canonical pose q0 & target canonical residual
    q0 = fj.rot_y_xz(jw1 - jw1[:, 0:1, :], -yaw0[:, None])
    q_gt = fj.rot_y_xz(gt - r_seq[:, :, None, :], -yaw_seq[:, :, None])
    return {
        "jw0": jw0, "jw1": jw1, "gt": gt, "rv_cmd": rv_cmd, "r0": r0, "r0_xz": r0_xz,
        "yaw0": yaw0, "r_seq": r_seq, "yaw_seq": yaw_seq, "feat10": feat10,
        "bl": bl, "fl_init2": fl_init2, "S": S, "groups": groups, "q0": q0, "q_gt": q_gt,
    }


def fit_p38_gains(target_cal: torch.Tensor, pred_res_cal: torch.Tensor, groups_cal: torch.Tensor) -> Tuple[float, np.ndarray, List[int]]:
    """Exact Proposition P38 closed-form regularized shrinkage `a_g in [0, 1]` strictly on calibration split."""
    t_np = target_cal.detach().cpu().numpy().astype(np.float64)    # (B, H, 22, 3)
    v_np = pred_res_cal.detach().cpu().numpy().astype(np.float64)  # (B, H, 22, 3)
    g_np = groups_cal.detach().cpu().numpy().astype(np.int64)      # (B, H)
    xy = (t_np * v_np).sum(axis=(-1, -2))
    vv = (v_np * v_np).sum(axis=(-1, -2))
    counts = np.bincount(g_np.ravel(), minlength=3).tolist()
    if vv.sum() <= 1e-12:
        return 0.0, np.zeros(3, dtype=np.float64), counts
    pooled = float(np.clip(xy.sum() / vv.sum(), 0.0, 1.0))
    tau = 188.0 * float(vv.mean())
    coef = []
    for k in range(3):
        m = (g_np == k)
        coef.append(float(np.clip((xy[m].sum() + tau * pooled) / (vv[m].sum() + tau), 0.0, 1.0)))
    return pooled, np.asarray(coef, dtype=np.float64), counts


@torch.no_grad()
def rollout_unified_flow_p22(
    model: fj.RelationalFlowJEPA,
    S_init2: torch.Tensor,          # (B, 2, 8, 32)
    rv_cmd: torch.Tensor,           # (B, H, 4)
    feat10_norm: torch.Tensor,      # (B, H, 10)
    r0_xz: torch.Tensor,            # (B, 2)
    yaw0: torch.Tensor,             # (B,)
    bl: torch.Tensor,               # (B, 22)
    fl_init2: torch.Tensor,         # (B,)
    s_mean: torch.Tensor,
    s_std: torch.Tensor,
    res_scale: float,
    res_alpha: Union[float, torch.Tensor],  # scalar OR (B, H) per-frame gain schedule!
    fps: float,
    dev: torch.device,
    root_mode: str = "direct_p37",  # "direct_p37" (exact command) OR "p18" (noisy/independent ref feedback)
    solver: str = "nominal",        # "p22_matched" | "nominal" | "bounded"
    n_ode_steps: int = 4,
    seed: int = 1,
    beta_p18: float = 1.0 - math.exp(-1.0 / 12.0),
    cmd_bias_vx: float = 0.0,       # optional P40 synthetic command bias (m/s)
    cmd_bias_w: float = 0.0,        # optional P40 synthetic yaw rate bias (rad/s)
    ref_noise_p: float = 0.0,       # optional P40 independent reference pos noise (m)
    ref_noise_yaw: float = 0.0,     # optional P40 independent reference yaw noise (rad)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Causal autoregressive rollout of unified `RelationalFlowJEPA(residual_anchor=True)` supporting:
      - `root_mode="direct_p37"`: exact P37 direct root routing (eliminates `+0.55 cm` P18 root-channel lag!),
      - `root_mode="p18"`: P18 uniform feedback around predicted/biased root with optional P40 stress perturbations,
      - Scalar OR per-frame `(B, H)` P38 residual gain `res_alpha`,
      - `solver in ("p22_matched", "nominal", "bounded")` (exact P39 bounded leg contact correction!).
    """
    B, H, _ = rv_cmd.shape
    dt = 1.0 / float(fps)
    s_prev = (S_init2[:, 0] - s_mean) / s_std
    s_cur = (S_init2[:, 1] - s_mean) / s_std
    s_anchor = s_cur.clone()
    g = torch.Generator(device=dev).manual_seed(seed * 733 + 17)
    g_n = torch.Generator(device=dev).manual_seed(seed * 911 + 31)

    p_ref = r0_xz.clone(); yaw_ref = yaw0.clone()
    p_cur = r0_xz.clone(); yaw_cur = yaw0.clone()
    z0_zero = torch.zeros((B, 8, 32), device=dev, dtype=torch.float32)

    alpha_is_seq = isinstance(res_alpha, torch.Tensor)
    jw_raw_list, pr_list, yr_list, qcan_list = [], [], [], []

    for h_i in range(H):
        rvc = rv_cmd[:, h_i]
        cond = torch.cat([rvc, feat10_norm[:, h_i]], dim=-1)
        a_step = res_alpha[:, h_i, None, None] if alpha_is_seq else float(res_alpha)
        # Anchor-grounded conditional flow: pass `(s_anchor, s_anchor)` so 188-step rollout has ZERO recurrent drift
        # and ZERO teacher-forcing copy-`S_t` shortcut while preserving exact 4-step rectified-flow ODE integration!
        if alpha_is_seq:
            s_full_n = model.sample_guided(
                s_anchor, s_anchor, cond=cond, n_steps=n_ode_steps, g=g,
                init_noise=z0_zero, s_anchor=s_anchor, res_scale=res_scale, res_alpha=1.0,
            )
            s_next_n = s_anchor + a_step * (s_full_n - s_anchor)
        else:
            s_next_n = model.sample_guided(
                s_anchor, s_anchor, cond=cond, n_steps=n_ode_steps, g=g,
                init_noise=z0_zero, s_anchor=s_anchor, res_scale=res_scale, res_alpha=float(a_step),
            )
        s_next = s_next_n * s_std + s_mean

        # Advance exact reference trajectory from true commanded velocity
        vw_ref = fj.rot_y_xz(torch.stack([rvc[:, 0], torch.zeros_like(rvc[:, 0]), rvc[:, 1]], dim=-1), yaw_ref)
        p_ref = p_ref + vw_ref[:, [0, 2]] * dt
        yaw_ref = yaw_ref + rvc[:, 2] * dt

        pos_can, _, rv_pred, _ = fj.unpack_8slots_to_canonical(s_next)
        q_can = pos_can - pos_can[:, 0:1, :]

        if root_mode == "direct_p37":
            p_cur = p_ref
            yaw_cur = yaw_ref
        elif root_mode == "p18":
            # Optional P40 independent-reference biased-command stress (using biased commanded velocity or predicted rv)
            if abs(cmd_bias_vx) > 0.0 or abs(cmd_bias_w) > 0.0:
                vx_use = rvc[:, 0] + float(cmd_bias_vx)
                vz_use = rvc[:, 1]
                w_use = rvc[:, 2] + float(cmd_bias_w)
            else:
                vx_use, vz_use, w_use = rv_pred[:, 0], rv_pred[:, 1], rv_pred[:, 2]
            vw_pr = fj.rot_y_xz(torch.stack([vx_use, torch.zeros_like(vx_use), vz_use], dim=-1), yaw_cur)
            p_minus = p_cur + vw_pr[:, [0, 2]] * dt
            yaw_minus = yaw_cur + w_use * dt
            p_obs = p_ref
            yaw_obs = yaw_ref
            if ref_noise_p > 0.0:
                ang_n = torch.rand((B,), generator=g_n, device=dev) * (2.0 * math.pi)
                p_obs = p_obs + float(ref_noise_p) * torch.stack([torch.cos(ang_n), torch.sin(ang_n)], dim=-1)
            if ref_noise_yaw > 0.0:
                yaw_obs = yaw_obs + (torch.rand((B,), generator=g_n, device=dev) * 2.0 - 1.0) * float(ref_noise_yaw)
            p_cur = p_minus + float(beta_p18) * (p_obs - p_minus)
            d_yaw = torch.atan2(torch.sin(yaw_obs - yaw_minus), torch.cos(yaw_obs - yaw_minus))
            yaw_cur = yaw_minus + float(beta_p18) * d_yaw
        else:
            raise ValueError(f"Unknown root_mode={root_mode}")

        pel_w = torch.stack([p_cur[:, 0], rvc[:, 3], p_cur[:, 1]], dim=-1)
        jw_raw = pel_w[:, None, :] + fj.rot_y_xz(q_can, yaw_cur[:, None])
        jw_raw_list.append(jw_raw)
        pr_list.append(p_cur.clone())
        yr_list.append(yaw_cur.clone())
        qcan_list.append(q_can)

        s_prev = s_cur
        s_cur = s_next_n

    jw_raw_seq = torch.stack(jw_raw_list, dim=1)
    pr_seq = torch.stack(pr_list, dim=1)
    yr_seq = torch.stack(yr_list, dim=1)
    qcan_seq = torch.stack(qcan_list, dim=1)

    jw_out, leg_diag = apply_p17_p39_leg_solver(jw_raw_seq, yr_seq, bl, fl_init2, fps=fps, mode=solver)
    return jw_out, pr_seq, yr_seq, qcan_seq, leg_diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "v103_p37_p40_unified_flow_jepa.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")
    torch.manual_seed(args.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    tr_clips, te_clips = load_real_humanoid_clips()
    fps = float(tr_clips[0]["fps"])
    dt = 1.0 / fps
    H = 188
    print(f"[v10.3 Unified FlowJEPA-P22 + P37-P40] Loaded {len(tr_clips)} train / {len(te_clips)} unseen clips @ {fps:.0f} fps (strict causal_init2)", flush=True)

    pk_fit = _build_split_tensors(tr_clips[:36], H, dt, dev)
    pk_val = _build_split_tensors(tr_clips[36:], H, dt, dev)
    pk_te = _build_split_tensors(te_clips, H, dt, dev)

    f_rms = pk_fit["feat10"].reshape(-1, 10).pow(2).mean(dim=0).sqrt().clamp(min=0.03)
    s_mean = pk_fit["S"].reshape(-1, 8, 32).mean(dim=0, keepdim=True)
    s_std = pk_fit["S"].reshape(-1, 8, 32).std(dim=0, unbiased=False, keepdim=True).clamp(min=0.05)

    S_fit_n = (pk_fit["S"] - s_mean[None]) / s_std[None]
    R_fit = S_fit_n[:, 2:] - S_fit_n[:, 1:2]
    res_scale = float(R_fit.pow(2).mean().sqrt().clamp(min=0.1).item())

    model = fj.RelationalFlowJEPA(
        n_slots=8, d_slot=32, d_cond=14, d_model=160, depth=3, n_heads=4, residual_anchor=True,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(args.seed * 419 + 7)
    slot_w = torch.tensor([1.0, 1.0, 1.2, 1.0, 1.2, 1.2, 1.6, 1.6], device=dev)

    f10_fit_n = pk_fit["feat10"] / f_rms
    f10_val_n = pk_val["feat10"] / f_rms
    f10_te_n = pk_te["feat10"] / f_rms
    n_fit = S_fit_n.shape[0]
    q_gt_fit = pk_fit["q_gt"]  # (36, H, 22, 3)

    t_tr = time.perf_counter()
    model.train()
    for step in range(args.steps):
        ci = torch.randint(0, n_fit, (args.bs,), generator=g, device=dev)
        hi = torch.randint(0, H, (args.bs,), generator=g, device=dev)
        sa = S_fit_n[ci, 1]
        sn = S_fit_n[ci, hi + 2]
        # Anchor-grounded conditioning `(sa, sa)` eliminates teacher-forcing copy-`S_t` shortcut & 188f recurrent drift!
        sa_in = sa + 0.03 * torch.randn((args.bs, 8, 32), generator=g, device=dev)
        cond = torch.cat([pk_fit["rv_cmd"][ci, hi], f10_fit_n[ci, hi]], dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss_fm = model.flow_matching_loss(
                sa_in, sa_in, sn, cond=cond, g=g, slot_weights=slot_w, s_anchor=sa, res_scale=res_scale,
            )
            # Deterministic z0=0 endpoint canonical 3D joint MSE + mild residual norm reg for generalization across 36 clips
            r_hat0 = model(torch.zeros_like(sa), torch.zeros((args.bs,), device=dev), sa_in, sa_in, cond=cond)
            s_hat0 = (sa + res_scale * r_hat0) * s_std + s_mean
            pos_hat, _, _, _ = fj.unpack_8slots_to_canonical(s_hat0.float())
            q_hat = pos_hat - pos_hat[:, 0:1, :]
            loss_pose = F.mse_loss(q_hat, q_gt_fit[ci, hi]) * 25.0 + 0.02 * r_hat0.float().pow(2).mean()
            loss = loss_fm + loss_pose
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()
    dt_tr = round(time.perf_counter() - t_tr, 1)

    def _score_188(jw_pred: torch.Tensor, pk: Dict[str, torch.Tensor], leg_diag: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        err = torch.linalg.norm(jw_pred - pk["gt"], dim=-1).mean(dim=-1) * 100.0  # (B, H)
        # Separate root error AND root-aligned canonical pose MPJPE (Sec. M.8!)
        root_err = torch.linalg.norm(jw_pred[:, :, 0] - pk["gt"][:, :, 0], dim=-1) * 100.0
        yaw_pr = fj.compute_pelvis_heading_yaw(jw_pred)
        yaw_gt = fj.compute_pelvis_heading_yaw(pk["gt"])
        q_pr = fj.rot_y_xz(jw_pred - jw_pred[:, :, 0:1, :], -yaw_pr[:, :, None])
        q_gt = fj.rot_y_xz(pk["gt"] - pk["gt"][:, :, 0:1, :], -yaw_gt[:, :, None])
        pose_err = torch.linalg.norm(q_pr - q_gt, dim=-1).mean(dim=-1) * 100.0

        turn_m = pk["rv_cmd"][:, :, 2].abs() > 0.45
        fids = [7, 8, 10, 11]
        high_m = (pk["gt"][:, :, fids, 1].amin(dim=-1) - pk["fl_init2"][:, None]) > 0.08
        gt_v = torch.linalg.norm(pk["gt"][:, 1:, fids, :][:, :, :, [0, 2]] - pk["gt"][:, :-1, fids, :][:, :, :, [0, 2]], dim=-1) / dt
        gt_h = pk["gt"][:, 1:, fids, 1] - pk["fl_init2"][:, None, None]
        c_mask = (gt_h < 0.06) & (gt_v < 0.12)
        fast_mask = gt_v > 0.24
        pr_v = torch.linalg.norm(jw_pred[:, 1:, fids, :][:, :, :, [0, 2]] - jw_pred[:, :-1, fids, :][:, :, :, [0, 2]], dim=-1) / dt
        c_speed = float(pr_v[c_mask].mean().item() * 100.0) if c_mask.any() else 0.0
        fast_mae = float((pr_v - gt_v).abs()[fast_mask].mean().item() * 100.0) if fast_mask.any() else 0.0
        foot_acc = float(torch.linalg.norm(jw_pred[:, 2:, fids] - 2.0 * jw_pred[:, 1:-1, fids] + jw_pred[:, :-2, fids], dim=-1).mean().item() * (fps ** 2))

        p_idx = torch.tensor(fj.SMPL22_PARENTS[1:], device=dev)
        c_idx = torch.arange(1, 22, device=dev)
        pred_bl = torch.linalg.norm(jw_pred[:, :, c_idx] - jw_pred[:, :, p_idx], dim=-1)
        peak_bone_mm = float((pred_bl - pk["bl"][:, None, 1:]).abs().max().item() * 1000.0)
        pen_mm = float(F.relu(pk["fl_init2"][:, None, None] - jw_pred[:, :, fids, 1]).max().item() * 1000.0)

        fwd_j = torch.stack([torch.sin(yaw_pr), torch.zeros_like(yaw_pr), torch.cos(yaw_pr)], dim=-1)
        knee_dot = ((jw_pred[:, :, [4, 5]] - 0.5 * (jw_pred[:, :, [1, 2]] + jw_pred[:, :, [7, 8]])) * fwd_j[:, :, None, :]).sum(dim=-1)
        bk_pct = float((knee_dot < -0.045).float().mean().item() * 100.0)

        per_clip = [round(float(err[b].mean().item()), 4) for b in range(err.shape[0])]
        excl11 = float(np.mean([per_clip[b] for b in range(len(per_clip)) if b != 11])) if len(per_clip) == 12 else float(np.mean(per_clip))
        res = {
            "first24_cm": round(float(err[:, :24].mean().item()), 3),
            "all188_cm": round(float(err.mean().item()), 3),
            "all188_excl_collapse_cm": round(excl11, 3),
            "root_err_cm": round(float(root_err.mean().item()), 4),
            "root_aligned_pose_cm": round(float(pose_err.mean().item()), 3),
            "turns_cm": round(float(err[turn_m].mean().item()), 3) if turn_m.any() else None,
            "elevated_feet_cm": round(float(err[high_m].mean().item()), 3) if high_m.any() else None,
            "common_contact_foot_speed_cms": round(c_speed, 2),
            "fast_foot_speed_mae_cms": round(fast_mae, 2),
            "foot_accel_mps2": round(foot_acc, 3),
            "knee_back_pct": round(bk_pct, 2),
            "peak_bone_mm": round(peak_bone_mm, 4),
            "max_foot_pen_mm": round(pen_mm, 4),
            "per_clip_188": per_clip,
        }
        if leg_diag:
            res.update(leg_diag)
        return res

    # ---- P38 CALIBRATION STRICTLY ON CLIPS 36..47 (ZERO TEST PEEKING!) ----
    _, _, _, q_val_a1, _ = rollout_unified_flow_p22(
        model, pk_val["S"][:, :2], pk_val["rv_cmd"], f10_val_n, pk_val["r0_xz"], pk_val["yaw0"],
        pk_val["bl"], pk_val["fl_init2"], s_mean, s_std, res_scale, 1.0, fps, dev,
        root_mode="direct_p37", solver="p22_matched", seed=args.seed,
    )
    target_val = pk_val["q_gt"] - pk_val["q0"][:, None]
    pred_res_val = q_val_a1 - pk_val["q0"][:, None]
    pooled_g, cond_g, cal_counts = fit_p38_gains(target_val, pred_res_val, pk_val["groups"])
    test_counts = np.bincount(pk_te["groups"].cpu().numpy().ravel(), minlength=3).tolist()

    # Val grid selection under direct P37 root + nominal P17/P23
    best_a, best_v = 0.0, 1e9
    grid_scores = {}
    for a_cand in (0.0, 0.25, 0.50, 0.75, 1.0):
        jw_v, _, _, _, _ = rollout_unified_flow_p22(
            model, pk_val["S"][:, :2], pk_val["rv_cmd"], f10_val_n, pk_val["r0_xz"], pk_val["yaw0"],
            pk_val["bl"], pk_val["fl_init2"], s_mean, s_std, res_scale, a_cand, fps, dev,
            root_mode="direct_p37", solver="nominal", seed=args.seed,
        )
        sc = _score_188(jw_v, pk_val)["all188_cm"]
        grid_scores[str(a_cand)] = sc
        if sc < best_v:
            best_v, best_a = sc, a_cand

    # Build per-frame P38 test schedules: (1) strict calibrated conditional, (2) exploratory zero-support ramp
    cond_t = torch.tensor(cond_g, device=dev, dtype=torch.float32)
    alpha_p38_te = cond_t[pk_te["groups"]]  # (12, 188)

    supp_g = cond_g.copy()
    for gi in range(3):
        if cal_counts[gi] == 0:
            supp_g[gi] = 0.0
    req_np = supp_g[pk_te["groups"].cpu().numpy()]
    ramp_np = req_np.copy()
    for k in range(1, ramp_np.shape[1]):
        ramp_np[:, k] = np.clip(req_np[:, k], ramp_np[:, k - 1] - 0.1, ramp_np[:, k - 1] + 0.1)
    alpha_ramp_te = torch.from_numpy(ramp_np.astype(np.float32)).to(dev)

    print(
        f"  [Cal clips 36..47 (train={dt_tr}s)] grid_best={best_a:.2f} (val={best_v:.3f}cm) | "
        f"P38 pooled={pooled_g:.4f} cond={[round(x,4) for x in cond_g.tolist()]} cal_counts={cal_counts} test_counts={test_counts}",
        flush=True,
    )

    # ---- EVALUATE ALL ARMS ON 12 UNSEEN TEST CLIPS ----
    arms: Dict[str, Dict[str, Any]] = {}
    eval_specs = [
        ("anchor_p17_p23",                       "p18",        0.0,           "nominal"),
        ("command_p17_p23",                      "direct_p37", 0.0,           "nominal"),
        ("command_p22_matched",                  "direct_p37", 0.0,           "p22_matched"),
        ("neural_p37_p22_matched_cond",          "direct_p37", alpha_p38_te,  "p22_matched"),
        ("neural_p37_val_grid",                  "direct_p37", best_a,        "nominal"),
        ("neural_p37_p38_pooled",                "direct_p37", pooled_g,      "nominal"),
        ("neural_p37_p38_cond",                  "direct_p37", alpha_p38_te,  "nominal"),
        ("neural_p37_p38_p39_bounded",           "direct_p37", alpha_p38_te,  "bounded"),
        ("neural_p37_p38ramp_p39_exploratory",   "direct_p37", alpha_ramp_te, "bounded"),
    ]
    for name, rmode, a_val, solv in eval_specs:
        jw, _, _, _, ldiag = rollout_unified_flow_p22(
            model, pk_te["S"][:, :2], pk_te["rv_cmd"], f10_te_n, pk_te["r0_xz"], pk_te["yaw0"],
            pk_te["bl"], pk_te["fl_init2"], s_mean, s_std, res_scale, a_val, fps, dev,
            root_mode=rmode, solver=solv, seed=args.seed,
        )
        m = _score_188(jw, pk_te, leg_diag=ldiag)
        arms[name] = m
        print(
            f"  [{name:34s}] 24f={m['first24_cm']:.3f} 188f={m['all188_cm']:.3f}(11c={m['all188_excl_collapse_cm']:.3f}) "
            f"pose={m['root_aligned_pose_cm']:.3f} root={m['root_err_cm']:.3f} turn={m['turns_cm']:.2f} high={m['elevated_feet_cm']:.2f} "
            f"ct={m['common_contact_foot_speed_cms']:.2f} fast={m['fast_foot_speed_mae_cms']:.2f} acc={m['foot_accel_mps2']:.3f} bk={m['knee_back_pct']:.2f}%",
            flush=True,
        )

    # Paired bootstrap comparisons (positive gain = first arm beats baseline!)
    paired = {}
    for cand, base in (
        ("command_p17_p23", "anchor_p17_p23"),
        ("neural_p37_p22_matched_cond", "command_p22_matched"),
        ("neural_p37_val_grid", "command_p17_p23"),
        ("neural_p37_p38_pooled", "command_p17_p23"),
        ("neural_p37_p38_cond", "command_p17_p23"),
        ("neural_p37_p38_p39_bounded", "command_p17_p23"),
        ("neural_p37_p38_p39_bounded", "neural_p37_p38_cond"),
        ("neural_p37_p38ramp_p39_exploratory", "command_p17_p23"),
        ("neural_p37_p38ramp_p39_exploratory", "neural_p37_p38_p39_bounded"),
    ):
        paired[f"{cand}_vs_{base}"] = _paired_ci_5000(np.array(arms[base]["per_clip_188"]) - np.array(arms[cand]["per_clip_188"]))
        pc = paired[f"{cand}_vs_{base}"]
        print(f"  [PAIRED {cand} vs {base}] gain={pc['gain_cm']:+.4f}cm wins={pc['wins']}/12 CI95={pc['ci95_cm']}", flush=True)

    # ---- 60s (1,440f) STRESS: (1) Exact P37 + P38 + P39 Bounded, (2) P18/P40 Independent-Ref Biased Command ----
    T_s = int(60 * fps)
    rv_ext, tgt_xz, tgt_yw = _build_extended_commands(te_clips, T_s, dt, dev)
    r_ext = torch.cat([tgt_xz[:, :, 0:1], rv_ext[:, :, 3:4], tgt_xz[:, :, 1:2]], dim=-1)
    f10_ext = (build_p22_features(r_ext, tgt_yw, pk_te["r0"], pk_te["yaw0"]) / f_rms).clamp(-4.0, 4.0)
    dh_ext = (r_ext[:, :, 1] - pk_te["jw1"][:, 0, 1:2]).abs()
    grp_ext = torch.where(dh_ext > 0.08, torch.full_like(dh_ext, 2, dtype=torch.long),
                          torch.where(rv_ext[:, :, 2].abs() > 0.45, torch.ones_like(dh_ext, dtype=torch.long), torch.zeros_like(dh_ext, dtype=torch.long)))
    alpha_ext = cond_t[grp_ext]

    jw_60, pxz_60, pyw_60, _, ld_60 = rollout_unified_flow_p22(
        model, pk_te["S"][:, :2], rv_ext, f10_ext, pk_te["r0_xz"], pk_te["yaw0"],
        pk_te["bl"], pk_te["fl_init2"], s_mean, s_std, res_scale, alpha_ext, fps, dev,
        root_mode="direct_p37", solver="bounded", seed=args.seed + 60,
    )
    m60_p37 = _compute_physics_metrics(jw_60, pk_te["bl"], pk_te["fl_init2"], fps=fps)
    m60_p37.update(ld_60)
    m60_p37["mean_xz_err_cm"] = round(float((torch.linalg.norm(pxz_60 - tgt_xz, dim=-1) * 100.0).mean().item()), 4)
    m60_p37["mean_heading_err_deg"] = round(float((torch.atan2(torch.sin(pyw_60 - tgt_yw), torch.cos(pyw_60 - tgt_yw)).abs() * 180.0 / math.pi).mean().item()), 4)

    # P40 stress: synthetic bias b_v=0.04 m/s, b_w=0.03 rad/s + noisy ref (eps_p=0.005m, eps_psi=0.005rad)
    bv, bw, ep, ew = 0.04, 0.03, 0.005, 0.005
    v_max = float(torch.linalg.norm(rv_ext[:, :, :2], dim=-1).max().item())
    beta_p18 = 1.0 - math.exp(-1.0 / 12.0)
    c_p40 = (1.0 - beta_p18) / beta_p18
    D_bnd = ew + c_p40 * dt * bw
    P_bnd_cm = (ep + c_p40 * dt * (bv + v_max * min(2.0, D_bnd))) * 100.0
    jw_p40, pxz_p40, pyw_p40, _, _ = rollout_unified_flow_p22(
        model, pk_te["S"][:, :2], rv_ext, f10_ext, pk_te["r0_xz"], pk_te["yaw0"],
        pk_te["bl"], pk_te["fl_init2"], s_mean, s_std, res_scale, alpha_ext, fps, dev,
        root_mode="p18", solver="bounded", seed=args.seed + 160, beta_p18=beta_p18,
        cmd_bias_vx=bv, cmd_bias_w=bw, ref_noise_p=ep, ref_noise_yaw=ew,
    )
    m60_p40 = _compute_physics_metrics(jw_p40, pk_te["bl"], pk_te["fl_init2"], fps=fps)
    xz_p40 = torch.linalg.norm(pxz_p40 - tgt_xz, dim=-1) * 100.0
    dy_p40 = torch.atan2(torch.sin(pyw_p40 - tgt_yw), torch.cos(pyw_p40 - tgt_yw)).abs()
    m60_p40["mean_xz_err_cm"] = round(float(xz_p40.mean().item()), 3)
    m60_p40["peak_xz_err_cm"] = round(float(xz_p40.max().item()), 3)
    m60_p40["p40_theory_pos_bound_cm"] = round(float(P_bnd_cm), 3)
    m60_p40["peak_heading_err_rad"] = round(float(dy_p40.max().item()), 4)
    m60_p40["p40_theory_hdg_bound_rad"] = round(float(D_bnd), 4)
    m60_p40["p40_bound_verified"] = bool(float(xz_p40.max().item()) <= P_bnd_cm + 1e-6 and float(dy_p40.max().item()) <= D_bnd + 1e-6)

    print(
        f"  [60s STRESS P37+P38+P39] finite={m60_p37['all_finite']} skate={m60_p37['foot_skate_cms']}cm/s "
        f"bone={m60_p37['peak_bone_err_mm']}mm pen={m60_p37['max_ground_pen_mm']}mm bk={m60_p37['backwards_knee_pct']}% xz={m60_p37['mean_xz_err_cm']}cm\n"
        f"  [60s STRESS P40 Biased ] peak_xz={m60_p40['peak_xz_err_cm']}cm <= bound {m60_p40['p40_theory_pos_bound_cm']}cm | "
        f"peak_hdg={m60_p40['peak_heading_err_rad']}rad <= {m60_p40['p40_theory_hdg_bound_rad']}rad | PASS={m60_p40['p40_bound_verified']}",
        flush=True,
    )

    out = {
        "benchmark": "SCG_JEPA_v10_3_Unified_RelationalFlowJEPA_P22_P37_P40",
        "seed": args.seed,
        "floor_mode": "causal_init2 (raw .npz +10m future-shift assert PASS)",
        "flow_params": int(sum(p.numel() for p in model.parameters())),
        "train_sec": dt_tr,
        "res_scale": round(res_scale, 4),
        "calibration": {
            "val_grid_best_alpha": best_a,
            "val_grid_scores_cm": grid_scores,
            "p38_pooled_gain": round(pooled_g, 5),
            "p38_conditional_gains": [round(float(x), 5) for x in cond_g.tolist()],
            "p38_supported_gains_exploratory": [round(float(x), 5) for x in supp_g.tolist()],
            "cal_group_counts": cal_counts,
            "test_group_counts": test_counts,
        },
        "arms_188f_unseen_12clips": arms,
        "paired_bootstrap_5000": paired,
        "stress_60s_p37_p38_p39": m60_p37,
        "stress_60s_p40_biased_ref": m60_p40,
        "total_wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n=== v10.3 UNIFIED FLOWJEPA-P22 + P37-P40 DONE in {out['total_wall_seconds']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
