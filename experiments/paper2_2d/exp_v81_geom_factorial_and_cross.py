"""
SCG-JEPA v8.1 Integrated `v8-geometry-theory` Benchmark + Disarming Diagnostics Suite
=====================================================================================
Runs THREE decisive, 100% pure-SSL experiments on RX 9070 (incremental --resume saving):

  Study 1 (Official 96x96 lerobot/pusht Distracting — Exact 4-View Factorial + Live 4-View Control
           + P7* x P8 Paired OOD rho_Z Subspace Decomposition):
    - Arms (64-D latent, 1,800 steps, seeds 0..2):
        1. SCG-v8-NoCF     (v7.5.2 baseline, [z_c(32), z_f(32)] — verifies P7*xP8 20-D coarse_rem OOD amplification)
        2. SCG-JEPA-v8.0   (Coarse-CF + inv1 + bounded [mu(2), z_c(22), z_f(40)] + P9*)
        3. SCG-JEPA-v8.1   (v8.0 + `v8-geometry-theory`: 6-ch [RGB, m_loc, phi_soft, phi_lap] Foveal ViT
                            + Stage-1 chromatic salience CF + Stage-2 4-View Factorial L_geom + P9*)
    - Evaluates IDENTICAL held-out Official Push-T scenes (eps 160..205) on all 4 factorial views:
        v=00 : original blue-gray T-block (143,163,184)/255 + seen distracting bg
        v=10 : recolored RED T-block (188,100,80)/255      + seen distracting bg
        v=01 : original blue-gray T-block (143,163,184)/255 + unseen OOD bg
        v=11 : recolored RED T-block (188,100,80)/255      + unseen OOD bg
      Reports zero-shot 64-D, foveal slice, & geometric readout h_geom R^2, salience centroid px,
      exact factorial drift decomposition (||h_10-h_00||, ||h_01-h_00||, ||h_11-h_00||, ||J||),
      exact paired OOD rho_Z subspace decomposition (64D / coarse_ego / coarse_rem / fov / ego+fov / mu+fov),
      AND live `gym_pusht/PushT-v0` Dual-Branch Flow DiT control on ALL FOUR regimes (00, 10, 01, 11)
      with strict raw `info["coverage"]` and `info["is_success"]` (both 64-D Full and 42-D Geom-Routed `[mu, z_f]`)!

  Study 2 (Zero-Tuning C4-Symmetric Cross Stress Test at FIXED SINGLE zoom=0.43):
    - Exact same isolated pymunk-7.4 monochrome trajectories, rendered as a 100% monochrome C4-symmetric cross
      (exact 90-degree symmetry -> ground-truth orientation target (cos 4*theta, sin 4*theta)!).
    - ZERO hyperparameter changes; single shared zoom=0.43 across all SCG arms!
    - Arms (64-D latent, 1,800 steps, seeds 0..2):
        1. LeWM-Wide
        2. SCG-JEPA-v8.0      (unconditional m=1 P9*)
        3. SCG-v8.1-GeomOnly  (v8.1 6-ch cues + 4-view L_geom, NO m=1 eq_head -> pure symmetry-agnostic!)
        4. SCG-JEPA-v8.1      (v8.1 6-ch cues + 4-view L_geom + m=1 P9*)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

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
import scg_v81_geom_core as v81
from exp_paper2_formal_3seeds import load_or_generate_monochrome_split, train_baseline_arm_v75
from exp_v70_general_vit_benchmark import make_bg_tensor_96, _load_official_96_cache


# =============================================================================
# 1. Exact Evaluation-Only Official Push-T T-Block Recolor Helper (v=10, v=11)
#    (NEVER used during SSL training! Strictly constructs factorial test views.)
# =============================================================================

RED_RGB_TARGET = (188.0 / 255.0, 100.0 / 255.0, 80.0 / 255.0)
ORIG_T_MED_RGB = (143.0 / 255.0, 163.0 / 255.0, 184.0 / 255.0)


def recolor_official_tblock_tensor(im_clean_f32: torch.Tensor) -> torch.Tensor:
    """
    Repaint ONLY the blue-gray Official Push-T T-block pixels (~(143,163,184)/255, outline ~(119,136,153)/255)
    to `RED = (188,100,80)/255` (exact geometry.tex Sec. 1.1 color!), preserving internal outline shading
    while leaving white background, green target, gray arena wall border, and blue agent 100% untouched!
    Input: (N, 3, 96, 96) float32 in [0, 1] (clean Official Push-T image BEFORE distractor compositing).
    """
    r, g, b = im_clean_f32[:, 0], im_clean_f32[:, 1], im_clean_f32[:, 2]
    # Exact verified Official Push-T T-block range: b-r in [10,55]/255, g-r in [5,40]/255, r < 215/255, b < 225/255
    is_t = (
        (b >= r + 10.0 / 255.0)
        & (b <= r + 55.0 / 255.0)
        & (g >= r + 5.0 / 255.0)
        & (g <= b + 5.0 / 255.0)
        & (r < 215.0 / 255.0)
        & (b < 225.0 / 255.0)
    )
    if not is_t.any():
        return im_clean_f32
    lum = (r + g + b) / 3.0
    lum_ref = sum(ORIG_T_MED_RGB) / 3.0
    scale = (lum / lum_ref).clamp(0.65, 1.15)
    out = im_clean_f32.clone()
    out[:, 0] = torch.where(is_t, (RED_RGB_TARGET[0] * scale).clamp(0.0, 1.0), r)
    out[:, 1] = torch.where(is_t, (RED_RGB_TARGET[1] * scale).clamp(0.0, 1.0), g)
    out[:, 2] = torch.where(is_t, (RED_RGB_TARGET[2] * scale).clamp(0.0, 1.0), b)
    return out


# =============================================================================
# 2. Live 4-View Factorial Push-T Evaluator (Supports v=00, 10, 01, 11 + Slice!)
# =============================================================================

@torch.no_grad()
def eval_live_dual_flow_pusht_factorial(
    enc: nn.Module,
    pol: v80.DualBranchFlowActionDiT,
    bg_mode: str,
    recolor_fg: bool,
    use_proprio: bool,
    seed: int,
    n_episodes: int,
    gx: torch.Tensor,
    gy: torch.Tensor,
    dev: torch.device,
    latent_slice_fn=None,
    max_steps: int = 300,
    replan_every: int = 8,
    ode_steps: int = 6,
) -> Dict[str, float]:
    """
    Identical strict raw `info["coverage"]` / `info["is_success"]` live `gym_pusht/PushT-v0` evaluation
    as `scg_v80_core.eval_live_dual_flow_pusht`, extended cleanly to support `recolor_fg` (v=10 / v=11)
    and optional `latent_slice_fn` (e.g., 42-D appearance-invariant geometric slice `[mu_t, z_fov]`)!
    """
    import pymunk
    assert str(getattr(pymunk, "version", "")).startswith("6.11")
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
        if recolor_fg:
            im = recolor_official_tblock_tensor(im)
        if bg_mode == "clean":
            return im
        al_np = np.stack([(p.min(axis=-1) > 240).astype(np.float32) for p in px_list], axis=0)[:, None, :, :]
        al = torch.from_numpy(al_np).to(dev)
        phs = [ph0_list[i] + om_list[i] * step_i for i in idxs]
        et = torch.tensor([[math.cos(ph), math.sin(ph)] for ph in phs], device=dev, dtype=torch.float32)
        bg = make_bg_tensor_96(bg_mode, et, gx, gy, aa)
        return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

    def encode_z(x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if latent_slice_fn is not None and getattr(latent_slice_fn, "takes_enc_x", False):
                return latent_slice_fn(enc, x).float()
            z = enc(x).float()
        return latent_slice_fn(z) if latent_slice_fn is not None else z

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
                zc = encode_z(xc)
                zp = zc
                pp = torch.from_numpy(np.stack(cur_pos_act, axis=0)).to(dev)
                pc = pp
            else:
                x_prev = proc_batch([prev_px[i] for i in act_idx], act_idx, prev_st)  # type: ignore[misc]
                x_cur = proc_batch(cur_px_act, act_idx, st)
                z_both = encode_z(torch.cat([x_prev, x_cur], dim=0))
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
            cov = float(info["coverage"])
            score_n95 = float(rew)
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
        "n_episodes": n_episodes,
    }


# =============================================================================
# 3. P7* x P8 Paired OOD rho_Z Subspace Decomposition & 4-View Probe Utilities
# =============================================================================

def eval_linear_and_mlp_rot_transfer(
    z_tr: torch.Tensor,
    b_tr: torch.Tensor,
    z_eval_dict: Dict[str, torch.Tensor],
    b_eval: torch.Tensor,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Fit ONE Ridge linear probe & ONE 2-layer MLP probe on z_tr (v=00), then zero-shot evaluate across views!"""
    y_tr_rot = torch.stack([torch.cos(b_tr[:, 2]), torch.sin(b_tr[:, 2])], dim=-1).float()
    y_ev_rot = torch.stack([torch.cos(b_eval[:, 2]), torch.sin(b_eval[:, 2])], dim=-1).float()
    y_tr_xy = b_tr[:, :2].float()
    y_ev_xy = b_eval[:, :2].float()

    ztr_f = z_tr.float()
    # Closed-form Ridge on GPU
    def fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xm = X.mean(dim=0, keepdim=True)
        ym = Y.mean(dim=0, keepdim=True)
        Xc = X - xm
        Yc = Y - ym
        D = X.shape[1]
        A = Xc.T @ Xc + lam * torch.eye(D, device=X.device, dtype=X.dtype)
        W = torch.linalg.solve(A, Xc.T @ Yc)
        return xm, ym, W

    def r2_unclipped(yp: torch.Tensor, yt: torch.Tensor) -> float:
        return float(core.r2_score_eqweight(yt, yp))

    xm_r, ym_r, W_r = fit_ridge(ztr_f, y_tr_rot, lam=1e-2)
    xm_xy, ym_xy, W_xy = fit_ridge(ztr_f, y_tr_xy, lam=1e-2)

    # Lightweight deterministic MLP probe (matched to core.eval_full_audit)
    torch.manual_seed(core.derive_seed(seed, purpose_id=145))
    D = ztr_f.shape[1]
    z_std = ztr_f.std(dim=0, keepdim=True).clamp(min=1e-4)
    ztr_n = (ztr_f - xm_r) / z_std
    mlp = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2)).to(z_tr.device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-3)
    N = ztr_n.shape[0]
    g_m = torch.Generator(device=z_tr.device).manual_seed(core.derive_seed(seed, purpose_id=146))
    for _ in range(350):
        bi = torch.randint(0, N, (min(512, N),), generator=g_m, device=z_tr.device)
        loss = F.mse_loss(mlp(ztr_n[bi]), y_tr_rot[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mlp.eval()

    out: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for vname, zv in z_eval_dict.items():
            zvf = zv.float()
            pr_lin = (zvf - xm_r) @ W_r + ym_r
            pxy_lin = (zvf - xm_xy) @ W_xy + ym_xy
            pr_mlp = mlp((zvf - xm_r) / z_std)
            # Angular MAE (deg) from linear probe
            pred_th = torch.atan2(pr_lin[:, 1], pr_lin[:, 0])
            diff = torch.atan2(torch.sin(pred_th - b_eval[:, 2]), torch.cos(pred_th - b_eval[:, 2])).abs()
            out[vname] = {
                "bxy_lin": r2_unclipped(pxy_lin, y_ev_xy),
                "brot_lin": r2_unclipped(pr_lin, y_ev_rot),
                "brot_mlp": r2_unclipped(pr_mlp, y_ev_rot),
                "ang_mae_deg": float(diff.mean().item() * 180.0 / math.pi),
            }
    return out


def compute_p7_p8_paired_rho_decomposition(
    arm: str,
    z_tr: torch.Tensor,
    mu_tr: torch.Tensor,
    z_00: torch.Tensor,
    mu_00: torch.Tensor,
    z_01_paired: torch.Tensor,
    mu_01_paired: torch.Tensor,
    b_tr: torch.Tensor,
    b_te: torch.Tensor,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    """
    Exact P7* x P8 paired-view OOD shift decomposition (Theorem P10 / Prop 4):
      `z_00` and `z_01_paired` share the EXACT same episode frames and distractor phase `et_te`,
      changing ONLY the background texture family (`train_distract` -> `unseen_ood_distract`).
    """
    if arm == "SCG-v8-NoCF":
        # v7.5.2 layout: z_c = [:, :32] (ego=[:12], rem=[12:32]), z_f = [:, 32:64]
        def mk_slices(Z: torch.Tensor, mu: torch.Tensor) -> Dict[str, torch.Tensor]:
            return {
                "64D_full": Z,
                "12D_coarse_ego": Z[:, :12],
                "20D_coarse_rem": Z[:, 12:32],
                "32D_fov": Z[:, 32:64],
                "44D_ego_fov": torch.cat([Z[:, :12], Z[:, 32:64]], dim=-1),
                "34D_mu_fov": torch.cat([mu, Z[:, 32:64]], dim=-1),
                "46D_ego_mu_fov": torch.cat([Z[:, :12], mu, Z[:, 32:64]], dim=-1),
            }
    else:
        # v8.0 / v8.1 layout: [mu(2), z_c(22) (ego=[2:12], rem=[12:24]), z_f(40)=[24:64]]
        def mk_slices(Z: torch.Tensor, mu: torch.Tensor) -> Dict[str, torch.Tensor]:
            return {
                "64D_full": Z,
                "10D_coarse_ego": Z[:, 2:12],
                "12D_coarse_rem": Z[:, 12:24],
                "40D_fov": Z[:, 24:64],
                "52D_mu_ego_fov": torch.cat([Z[:, :12], Z[:, 24:64]], dim=-1),
                "42D_mu_fov": torch.cat([Z[:, :2], Z[:, 24:64]], dim=-1),
            }

    s_tr = mk_slices(z_tr, mu_tr)
    s_00 = mk_slices(z_00, mu_00)
    s_01 = mk_slices(z_01_paired, mu_01_paired)
    out: Dict[str, Dict[str, float]] = {}
    for sname in s_tr:
        diff = (s_01[sname] - s_00[sname]).float()
        D = s_00[sname].shape[1]
        rho_rms = float(torch.sqrt(diff.pow(2).sum(dim=-1).mean()).item())
        per_dim = float(rho_rms / math.sqrt(float(D)))
        pr = eval_linear_and_mlp_rot_transfer(s_tr[sname], b_tr, {"id": s_00[sname], "ood": s_01[sname]}, b_te, seed=seed)
        out[sname] = {
            "dim": int(D),
            "paired_ood_rho_rms": rho_rms,
            "per_dim_rho_rms": per_dim,
            "id_bxy_lin": pr["id"]["bxy_lin"],
            "id_brot_lin": pr["id"]["brot_lin"],
            "ood_bxy_lin": pr["ood"]["bxy_lin"],
            "ood_brot_lin": pr["ood"]["brot_lin"],
            "ood_brot_mlp": pr["ood"]["brot_mlp"],
        }
    return out


# =============================================================================
# 4. Study 2 Renderer & Evaluator: 100% Monochrome C4-Symmetric Cross (Fixed zoom=0.43!)
# =============================================================================

def render_monochrome_c4_cross_96(p: torch.Tensor, b: torch.Tensor, eta: torch.Tensor, bg_mode: str, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
    """
    Native 96x96 100% MONOCHROME C4-symmetric Cross renderer (exact 90-degree symmetry, ZERO tint!),
    matched in scale & color to `render_monochrome_t_96`!
    """
    aa = 0.75 / 96.0
    with torch.no_grad():
        img = make_bg_tensor_96(bg_mode, eta, gx, gy, aa) if bg_mode != "clean" else torch.full((p.shape[0], 3, 96, 96), 0.10, device=p.device)
        bx, by, bth = b[:, 0:1, None], b[:, 1:2, None], b[:, 2:3, None]
        ct, st = torch.cos(bth), torch.sin(bth)
        dx, dy = gx - bx, gy - by
        lx = dx * ct + dy * st
        ly = -dx * st + dy * ct
        # Exact C4-symmetric cross: two perpendicular bars of half-length 84/512, half-width 22/512
        hl, hw = 84.0 / 512.0, 22.0 / 512.0
        bar_h = torch.maximum(lx.abs() - hl, ly.abs() - hw)
        bar_v = torch.maximum(lx.abs() - hw, ly.abs() - hl)
        c_mask = torch.sigmoid(-torch.minimum(bar_h, bar_v) / aa)
        img[:, 0] = img[:, 0] * (1.0 - c_mask) + 0.14 * c_mask
        img[:, 1] = img[:, 1] * (1.0 - c_mask) + 0.78 * c_mask
        img[:, 2] = img[:, 2] * (1.0 - c_mask) + 0.56 * c_mask
        # Same agent disc
        ar = (26.0 * 1.15) / 512.0
        ax, ay = p[:, 0:1, None], p[:, 1:2, None]
        a_mask = torch.sigmoid((ar - torch.sqrt((gx - ax) ** 2 + (gy - ay) ** 2 + 1e-8)) / aa)
        img[:, 0] = img[:, 0] * (1.0 - a_mask) + 0.98 * a_mask
        img[:, 1] = img[:, 1] * (1.0 - a_mask) + 0.22 * a_mask
        img[:, 2] = img[:, 2] * (1.0 - a_mask) + 0.12 * a_mask
        return img.clamp(0.0, 1.0)


def eval_c4_cross_orientation_probes(
    z_tr: torch.Tensor,
    b_tr: torch.Tensor,
    z_te: torch.Tensor,
    b_te: torch.Tensor,
    z_oo: torch.Tensor,
    b_oo: torch.Tensor,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate C4-invariant (cos 4*theta, sin 4*theta) orientation & bxy on ID + zero-shot Unseen OOD!"""
    # Map theta -> 4*theta in b_pose clone so we reuse exact Ridge + MLP helper!
    b_tr4 = b_tr.clone(); b_tr4[:, 2] = 4.0 * b_tr[:, 2]
    b_te4 = b_te.clone(); b_te4[:, 2] = 4.0 * b_te[:, 2]
    b_oo4 = b_oo.clone(); b_oo4[:, 2] = 4.0 * b_oo[:, 2]
    id_res = eval_linear_and_mlp_rot_transfer(z_tr, b_tr4, {"id": z_te}, b_te4, seed=seed)["id"]
    oo_res = eval_linear_and_mlp_rot_transfer(z_tr, b_tr4, {"ood": z_oo}, b_oo4, seed=seed)["ood"]
    return {
        "id_bxy": id_res["bxy_lin"],
        "id_rot4_lin": id_res["brot_lin"],
        "id_rot4_mlp": id_res["brot_mlp"],
        "id_ang_mae_deg_mod90": id_res["ang_mae_deg"] / 4.0,
        "ood_bxy": oo_res["bxy_lin"],
        "ood_rot4_lin": oo_res["brot_lin"],
        "ood_rot4_mlp": oo_res["brot_mlp"],
        "ood_ang_mae_deg_mod90": oo_res["ang_mae_deg"] / 4.0,
    }


# =============================================================================
# 5. Summary Aggregator & Main Runner
# =============================================================================

def _agg_nested(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not dicts:
        return {}
    out: Dict[str, Any] = {}
    for k, v in dicts[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [float(d[k]) for d in dicts if k in d]
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": vals,
            }
        elif isinstance(v, dict):
            out[k] = _agg_nested([d[k] for d in dicts if k in d and isinstance(d[k], dict)])
    return out


def summarize_study(seed_records: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arms": {}}
    for arm in arms:
        rows = [r["arms"][arm] for r in seed_records if arm in r["arms"]]
        if rows:
            out["arms"][arm] = _agg_nested(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--study", choices=["all", "factorial", "cross"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps_base", type=int, default=1800)
    ap.add_argument("--steps_c", type=int, default=900)
    ap.add_argument("--steps_f", type=int, default=900)
    ap.add_argument("--pol_steps", type=int, default=4000)
    ap.add_argument("--n_live_eps", type=int, default=16)
    ap.add_argument("--ode_steps", type=int, default=6)
    ap.add_argument("--out", type=str, default=os.path.join(CTRL_DIR, "results", "v81_geom_factorial_and_cross.json"))
    args = ap.parse_args()

    seeds = [0] if args.smoke else list(args.seeds)
    steps_base = 8 if args.smoke else args.steps_base
    steps_c = 4 if args.smoke else args.steps_c
    steps_f = 4 if args.smoke else args.steps_f
    pol_steps = 20 if args.smoke else args.pol_steps
    n_live_eps = 2 if args.smoke else args.n_live_eps
    live_max_steps = 16 if args.smoke else 300
    ode_steps = 4 if args.smoke else args.ode_steps

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")

    # Quick micro-benchmark of soft_border_whitened_map on GPU to guarantee zero ROCm eigh stall!
    x_bench = torch.rand(288, 3, 32, 32, device=dev)
    _ = v81.soft_border_whitened_map(x_bench)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_b0 = time.perf_counter()
    for _ in range(10):
        _ = v81.soft_border_whitened_map(x_bench)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms_soft = (time.perf_counter() - t_b0) * 100.0
    print(f"[Profile] soft_border_whitened_map(N=288, 32x32, float64 eigh) on {dev}: {ms_soft:.2f} ms/call", flush=True)
    del x_bench

    ys = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=dev)
    xs = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx, gy = gx[None], gy[None]
    K, bs, b_pair = 4, (8 if args.smoke else 48), (8 if args.smoke else 64)
    ar_s = torch.arange(K + 2, device=dev)[None]
    ar_a = torch.arange(K + 1, device=dev)[None]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dig_path = out_path.with_name(out_path.stem + "_digest.json")

    if args.resume and out_path.is_file():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Resuming {out_path} (studies: {list(results.get('studies', {}).keys())})", flush=True)
    else:
        results = {
            "benchmark": "SCG-JEPA_v8.1_GeometryTheory_4ViewFactorial_RhoZ_and_C4Cross",
            "device": str(dev),
            "profile_soft_whitening_ms_n288": round(ms_soft, 3),
            "protocol": {
                "seeds": seeds,
                "steps_base": steps_base,
                "steps_c": steps_c,
                "steps_f": steps_f,
                "pol_steps": pol_steps,
                "n_live_eps": n_live_eps,
                "live_max_steps": live_max_steps,
                "ode_steps": ode_steps,
                "c4_cross_fixed_zoom": 0.43,
                "factorial_recolor_target_rgb255": [188, 100, 80],
                "strict_raw_info_coverage": True,
            },
            "studies": {},
        }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        dig = {k: v for k, v in results.items() if k != "studies"}
        dig["studies"] = {sk: sv["summary"] for sk, sv in results["studies"].items()}
        dig_path.write_text(json.dumps(dig, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def get_seed_rec(study_key: str, sid: int) -> Dict[str, Any]:
        sd = results["studies"].setdefault(study_key, {"summary": {}, "seeds": []})
        for r in sd["seeds"]:
            if r["seed_id"] == sid:
                return r
        r = {"seed_id": sid, "arms": {}}
        sd["seeds"].append(r)
        return r

    # =========================================================================
    # STUDY 1: Official 96x96 Distracting 4-View Factorial + rho_Z + Live 4-View
    # =========================================================================
    if args.study in ("all", "factorial"):
        import pyarrow.parquet as pq

        study_key = "official_4view_factorial_and_rhoz"
        arms_s1 = ["SCG-v8-NoCF", "SCG-JEPA-v8.0", "SCG-JEPA-v8.1"]
        print(f"\n=== STUDY 1: OFFICIAL 96x96 4-VIEW FACTORIAL (00/10/01/11) + P7*xP8 rho_Z | Seeds={seeds} ===", flush=True)

        hf_dir = os.path.join(SCRATCH, "hf_pusht_official")
        data = _load_official_96_cache(hf_dir)
        t_img = pq.read_table(os.path.join(hf_dir, "pusht_image", "data", "chunk-000", "file-000.parquet"), columns=["action"])
        act_m11 = (2.0 * (np.stack(t_img["action"].to_numpy()).astype(np.float32) / 512.0).clip(0.0, 1.0) - 1.0)

        eps = data["episode_index"]
        tr_m, te_m = eps < 160, eps >= 160
        im_tr, bg_tr = torch.from_numpy(data["img96"][tr_m]).to(dev), torch.from_numpy(data["bg_mask96"][tr_m]).to(dev)
        po_tr, bo_tr, ao_tr = [torch.from_numpy(data[k][tr_m]).to(dev) for k in ("p_norm", "b_pose", "a_rel")]
        p_m11_tr = (2.0 * po_tr.float() - 1.0)
        act_m11_tr = torch.from_numpy(act_m11[tr_m]).to(dev)
        im_te, bg_te = torch.from_numpy(data["img96"][te_m]).to(dev), torch.from_numpy(data["bg_mask96"][te_m]).to(dev)
        po_te, bo_te = [torch.from_numpy(data[k][te_m]).to(dev) for k in ("p_norm", "b_pose")]
        ep_tr, ep_te = eps[tr_m], eps[te_m]
        core.assert_disjoint_episodes(ep_tr, ep_te, "s1:train", "s1:test")
        tr_starts = torch.tensor([np.where(ep_tr == e)[0][0] for e in range(160)], device=dev)
        tr_lens = torch.tensor([np.sum(ep_tr == e) for e in range(160)], device=dev)
        aa = 0.75 / 96.0

        def mk_eta(ep_arr: np.ndarray, sd: int) -> torch.Tensor:
            rng = np.random.default_rng(sd)
            et = np.empty((len(ep_arr), 2), dtype=np.float32)
            for e_id in np.unique(ep_arr):
                ix = np.where(ep_arr == e_id)[0]
                ph = rng.uniform(-math.pi, math.pi) + rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55) * np.arange(len(ix))
                et[ix, 0], et[ix, 1] = np.cos(ph), np.sin(ph)
            return torch.from_numpy(et).to(dev)

        def comp_fact(iu: torch.Tensor, bu: torch.Tensor, et: torch.Tensor, bm: str, recolor: bool = False) -> torch.Tensor:
            im = iu.float().mul_(1.0 / 255.0)
            if recolor:
                im = recolor_official_tblock_tensor(im)
            if bm == "clean":
                return im
            al = bu.float().mul_(1.0 / 255.0)
            return (im * (1.0 - al) + make_bg_tensor_96(bm, et, gx, gy, aa) * al).clamp(0.0, 1.0)

        def encode_view(enc_m, iu, bu, et, bm, recolor=False, has_geom=False):
            zl, ml, hl = [], [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for i in range(0, len(iu), 256):
                    xi = comp_fact(iu[i:i + 256], bu[i:i + 256], et[i:i + 256], bm, recolor=recolor)
                    if has_geom:
                        z, mu, _, hg = enc_m.forward_with_geom(xi)
                        zl.append(z.float()); ml.append(mu.float()); hl.append(hg.float())
                    else:
                        z, mu, _ = enc_m.forward_with_aux(xi)
                        zl.append(z.float()); ml.append(mu.float())
                        # Unit-normalized foveal readout for apples-to-apples factorial drift comparison
                        zf_slice = z[:, 32:64] if z.shape[1] == 64 and isinstance(enc_m, core.SCGv75FullEncoder) else z[:, 24:64]
                        hl.append(F.normalize(zf_slice.float(), dim=-1, eps=1e-6))
            return torch.cat(zl), torch.cat(ml), torch.cat(hl)

        for sid in seeds:
            rec = get_seed_rec(study_key, sid)
            if args.resume and all(a in rec["arms"] for a in arms_s1):
                print(f"  [Study 1 Seed {sid}] SKIPPED", flush=True)
                continue
            t_s = time.perf_counter()
            et_tr = mk_eta(ep_tr, int(core.derive_seed(sid, purpose_id=80) & 0xFFFFFFFF))
            et_te = mk_eta(ep_te, int(core.derive_seed(sid, purpose_id=81) & 0xFFFFFFFF))

            def s_seq_o(g, _et=et_tr):
                eids = torch.randperm(160, generator=g, device=dev)[:bs]
                max_off = (tr_lens[eids] - (K + 2)).clamp(min=1)
                off = (torch.rand(bs, generator=g, device=dev) * max_off.float()).long()
                st = tr_starts[eids] + off
                fidx = (st[:, None] + ar_s).reshape(-1)
                return comp_fact(im_tr[fidx], bg_tr[fidx], _et[fidx], "train_distract", False).reshape(bs, K + 2, 3, 96, 96), ao_tr[st[:, None] + ar_a]

            def s_pair_o(g, _et=et_tr):
                eids = torch.randperm(160, generator=g, device=dev)[:b_pair]
                lag = torch.randint(8, 18, (b_pair,), generator=g, device=dev).minimum((tr_lens[eids] - 1).clamp(min=1))
                mx = (tr_lens[eids] - lag).clamp(min=1)
                o1 = (torch.rand(b_pair, generator=g, device=dev) * mx.float()).long()
                i1, i2 = tr_starts[eids] + o1, tr_starts[eids] + o1 + lag
                return comp_fact(im_tr[i1], bg_tr[i1], _et[i1], "train_distract", False), comp_fact(im_tr[i2], bg_tr[i2], _et[i2], "train_distract", False)

            for arm in arms_s1:
                if args.resume and arm in rec["arms"]:
                    print(f"    {arm:16s} [SKIPPED]", flush=True)
                    continue
                t_arm = time.perf_counter()
                has_geom = False
                if arm == "SCG-v8-NoCF":
                    c75, dt_c = core.train_stage1_v75(sid, s_seq_o, s_pair_o, steps_c=steps_c, dev=dev, K=K)
                    f75, eq75, dt_f, _ = core.train_stage2_v75(sid, True, c75, s_seq_o, zoom=0.40, steps_f=steps_f, dev=dev, K=K)
                    enc = core.SCGv75FullEncoder(c75, f75, eq75, zoom=0.40, bg_floor_eval=0.04).eval()
                    dt, fov_sl = round(dt_c + dt_f, 1), slice(32, 64)
                elif arm == "SCG-JEPA-v8.0":
                    c80, dt_c = v80.train_stage1_v80(sid, s_seq_o, s_pair_o, steps_c=steps_c, dev=dev, d_c=22, K=K)
                    f80, eq80, dt_f, _ = core.train_stage2_v75(sid, True, c80, s_seq_o, zoom=0.40, steps_f=steps_f, dev=dev, d_f=40, d_ego=10, K=K)
                    enc = v80.SCGv80FullEncoder(c80, f80, eq80, zoom=0.40, bg_floor_eval=0.04, bound=3.0).eval()
                    dt, fov_sl = round(dt_c + dt_f, 1), slice(24, 64)
                else:  # SCG-JEPA-v8.1
                    c81, dt_c = v81.train_stage1_v81(sid, s_seq_o, s_pair_o, steps_c=steps_c, dev=dev, d_c=22, K=K)
                    f81, eq81, gp81, dt_f, _ = v81.train_stage2_v81(sid, True, c81, s_seq_o, zoom=0.40, steps_f=steps_f, dev=dev, d_f=40, d_ego=10, d_geom=16, K=K)
                    enc = v81.SCGv81FullEncoder(c81, f81, eq81, gp81, zoom=0.40, bg_floor_eval=0.04, bound=3.0).eval()
                    dt, fov_sl, has_geom = round(dt_c + dt_f, 1), slice(24, 64), True

                # Encode training set (v=00) + ALL FOUR matched factorial test views (exact same et_te for exact pairing!)
                ztr, mutr, htr = encode_view(enc, im_tr, bg_tr, et_tr, "train_distract", False, has_geom)
                z00, mu00, h00 = encode_view(enc, im_te, bg_te, et_te, "train_distract", False, has_geom)
                z10, mu10, h10 = encode_view(enc, im_te, bg_te, et_te, "train_distract", True, has_geom)
                z01, mu01, h01 = encode_view(enc, im_te, bg_te, et_te, "unseen_ood_distract", False, has_geom)
                z11, mu11, h11 = encode_view(enc, im_te, bg_te, et_te, "unseen_ood_distract", True, has_geom)

                # 1) 4-View representation probes (64-D full, foveal slice, AND unit geometric readout h!)
                p64 = eval_linear_and_mlp_rot_transfer(ztr, bo_tr, {"v00": z00, "v10": z10, "v01": z01, "v11": z11}, bo_te, seed=sid)
                pfov = eval_linear_and_mlp_rot_transfer(
                    ztr[:, fov_sl], bo_tr,
                    {"v00": z00[:, fov_sl], "v10": z10[:, fov_sl], "v01": z01[:, fov_sl], "v11": z11[:, fov_sl]},
                    bo_te, seed=sid,
                )
                ph = eval_linear_and_mlp_rot_transfer(htr, bo_tr, {"v00": h00, "v10": h10, "v01": h01, "v11": h11}, bo_te, seed=sid)

                # 2) Exact geometry.tex Sec. 1.1 Factorial Drift & Interaction J = h11 - h10 - h01 + h00
                d10 = torch.linalg.norm(h10 - h00, dim=-1)
                d01 = torch.linalg.norm(h01 - h00, dim=-1)
                d11 = torch.linalg.norm(h11 - h00, dim=-1)
                j_int = torch.linalg.norm(h11 - h10 - h01 + h00, dim=-1)
                # Verify triangle inequality holds per sample: ||h11 - h00|| <= ||h10 - h00|| + ||h01 - h00|| + ||J||
                tri_viol = float((d11 - (d10 + d01 + j_int)).clamp(min=0.0).max().item())
                assert tri_viol < 1e-4, f"Factorial triangle inequality violated: {tri_viol}"

                # Salience centroid error (px96) on all 4 views (official T-block centroid is bo_te[:, :2] in [0,1]!)
                # Wait: compute exact salience centroid error via core.compute_official_centroid_px96
                def sal_cent_px(mu_v: torch.Tensor) -> float:
                    _, c_px = core.center_errors_px96(mu_v, bo_te, regime="official")
                    return float(c_px)

                sal_4v = {
                    "v00_px": sal_cent_px(mu00),
                    "v10_px": sal_cent_px(mu10),
                    "v01_px": sal_cent_px(mu01),
                    "v11_px": sal_cent_px(mu11),
                }

                # 3) Exact P7* x P8 Paired OOD rho_Z Subspace Decomposition!
                rho_decomp = compute_p7_p8_paired_rho_decomposition(
                    arm, ztr, mutr, z00, mu00, z01, mu01, bo_tr, bo_te, seed=sid
                )

                m: Dict[str, Any] = {
                    "train_sec": dt,
                    "n_params": int(sum(p.numel() for p in enc.parameters())),
                    "probes_64d": p64,
                    "probes_fov": pfov,
                    "probes_h_geom": ph,
                    "factorial_drift_h": {
                        "d10_color_mean": float(d10.mean().item()),
                        "d01_bg_mean": float(d01.mean().item()),
                        "d11_joint_mean": float(d11.mean().item()),
                        "j_interaction_mean": float(j_int.mean().item()),
                        "tri_ineq_max_viol": tri_viol,
                    },
                    "salience_cent_px96": sal_4v,
                    "p7_p8_paired_rho_decomp": rho_decomp,
                }

                # 4) Live 4-View Factorial Closed-Loop Control (for v8.0 & v8.1: 64-D Full + 42-D Geom-Routed `[mu, z_f]`)
                if arm in ("SCG-JEPA-v8.0", "SCG-JEPA-v8.1"):
                    pol64 = v80.train_dual_branch_flow_policy(ztr, p_m11_tr, act_m11_tr, ep_tr, sid, dev, steps=pol_steps)
                    live64: Dict[str, Any] = {}
                    for vtag, vbg, vrec in [
                        ("v00_seen_orig", "train_distract", False),
                        ("v10_seen_red", "train_distract", True),
                        ("v01_ood_orig", "unseen_ood_distract", False),
                        ("v11_ood_red", "unseen_ood_distract", True),
                    ]:
                        live64[vtag] = eval_live_dual_flow_pusht_factorial(
                            enc, pol64, vbg, vrec, True, sid, n_live_eps, gx, gy, dev,
                            latent_slice_fn=None, max_steps=live_max_steps, ode_steps=ode_steps,
                        )
                    m["live_pixpos_64d"] = live64
                    del pol64

                    # Also evaluate Geometry-Routed 42-D `[mu_t(2), z_f(40)]` policy (exact geometry.tex appearance-free readout!)
                    sl42 = lambda z_: torch.cat([z_[:, :2], z_[:, 24:64]], dim=-1)
                    pol42 = v80.train_dual_branch_flow_policy(sl42(ztr), p_m11_tr, act_m11_tr, ep_tr, sid, dev, steps=pol_steps)
                    live42: Dict[str, Any] = {}
                    for vtag, vbg, vrec in [
                        ("v00_seen_orig", "train_distract", False),
                        ("v10_seen_red", "train_distract", True),
                        ("v01_ood_orig", "unseen_ood_distract", False),
                        ("v11_ood_red", "unseen_ood_distract", True),
                    ]:
                        live42[vtag] = eval_live_dual_flow_pusht_factorial(
                            enc, pol42, vbg, vrec, True, sid, n_live_eps, gx, gy, dev,
                            latent_slice_fn=sl42, max_steps=live_max_steps, ode_steps=ode_steps,
                        )
                    m["live_pixpos_42d_geom"] = live42
                    del pol42

                    # For v8.1: ALSO evaluate pure 18-D `[mu_t(2), h_geom(16)]` readout from geometry.tex Sec. 1.3!
                    if has_geom:
                        def sl18_fn(enc_m, x_in):
                            _, mu_o, _, hg_o = enc_m.forward_with_geom(x_in)
                            return torch.cat([mu_o.float(), hg_o.float()], dim=-1)
                        sl18_fn.takes_enc_x = True  # type: ignore[attr-defined]
                        ztr_18 = torch.cat([mutr.float(), htr.float()], dim=-1)
                        pol18 = v80.train_dual_branch_flow_policy(ztr_18, p_m11_tr, act_m11_tr, ep_tr, sid, dev, steps=pol_steps)
                        live18: Dict[str, Any] = {}
                        for vtag, vbg, vrec in [
                            ("v00_seen_orig", "train_distract", False),
                            ("v10_seen_red", "train_distract", True),
                            ("v01_ood_orig", "unseen_ood_distract", False),
                            ("v11_ood_red", "unseen_ood_distract", True),
                        ]:
                            live18[vtag] = eval_live_dual_flow_pusht_factorial(
                                enc, pol18, vbg, vrec, True, sid, n_live_eps, gx, gy, dev,
                                latent_slice_fn=sl18_fn, max_steps=live_max_steps, ode_steps=ode_steps,
                            )
                        m["live_pixpos_18d_hgeom"] = live18
                        del pol18

                rec["arms"][arm] = m
                results["studies"][study_key]["summary"] = summarize_study(results["studies"][study_key]["seeds"], arms_s1)
                save_now()

                fd = m["factorial_drift_h"]
                print(
                    f"    {arm:14s} ({time.perf_counter()-t_arm:.0f}s) | cent(px) 00={sal_4v['v00_px']:.2f} 10={sal_4v['v10_px']:.2f} 01={sal_4v['v01_px']:.2f} 11={sal_4v['v11_px']:.2f}\n"
                    f"      64D bRot(lin/mlp): 00={p64['v00']['brot_lin']:+.3f}/{p64['v00']['brot_mlp']:+.3f} "
                    f"10={p64['v10']['brot_lin']:+.3f}/{p64['v10']['brot_mlp']:+.3f} "
                    f"01={p64['v01']['brot_lin']:+.3f}/{p64['v01']['brot_mlp']:+.3f} "
                    f"11={p64['v11']['brot_lin']:+.3f}/{p64['v11']['brot_mlp']:+.3f}\n"
                    f"      h_geom bRot(lin/mlp): 00={ph['v00']['brot_lin']:+.3f}/{ph['v00']['brot_mlp']:+.3f} "
                    f"10={ph['v10']['brot_lin']:+.3f}/{ph['v10']['brot_mlp']:+.3f} "
                    f"01={ph['v01']['brot_lin']:+.3f}/{ph['v01']['brot_mlp']:+.3f} "
                    f"11={ph['v11']['brot_lin']:+.3f}/{ph['v11']['brot_mlp']:+.3f} | "
                    f"drift d10={fd['d10_color_mean']:.3f} d01={fd['d01_bg_mean']:.3f} d11={fd['d11_joint_mean']:.3f} J={fd['j_interaction_mean']:.3f}",
                    flush=True,
                )
                if "live_pixpos_64d" in m:
                    l64, l42 = m["live_pixpos_64d"], m["live_pixpos_42d_geom"]
                    print(
                        f"      Live64 cov(SR75): 00={l64['v00_seen_orig']['mean_max_cov']:.3f}({l64['v00_seen_orig']['sr_75']*100:.0f}%) "
                        f"10={l64['v10_seen_red']['mean_max_cov']:.3f}({l64['v10_seen_red']['sr_75']*100:.0f}%) "
                        f"01={l64['v01_ood_orig']['mean_max_cov']:.3f}({l64['v01_ood_orig']['sr_75']*100:.0f}%) "
                        f"11={l64['v11_ood_red']['mean_max_cov']:.3f}({l64['v11_ood_red']['sr_75']*100:.0f}%)\n"
                        f"      Live42 cov(SR75): 00={l42['v00_seen_orig']['mean_max_cov']:.3f}({l42['v00_seen_orig']['sr_75']*100:.0f}%) "
                        f"10={l42['v10_seen_red']['mean_max_cov']:.3f}({l42['v10_seen_red']['sr_75']*100:.0f}%) "
                        f"01={l42['v01_ood_orig']['mean_max_cov']:.3f}({l42['v01_ood_orig']['sr_75']*100:.0f}%) "
                        f"11={l42['v11_ood_red']['mean_max_cov']:.3f}({l42['v11_ood_red']['sr_75']*100:.0f}%)",
                        flush=True,
                    )
                    if "live_pixpos_18d_hgeom" in m:
                        l18 = m["live_pixpos_18d_hgeom"]
                        print(
                            f"      Live18h cov(SR75): 00={l18['v00_seen_orig']['mean_max_cov']:.3f}({l18['v00_seen_orig']['sr_75']*100:.0f}%) "
                            f"10={l18['v10_seen_red']['mean_max_cov']:.3f}({l18['v10_seen_red']['sr_75']*100:.0f}%) "
                            f"01={l18['v01_ood_orig']['mean_max_cov']:.3f}({l18['v01_ood_orig']['sr_75']*100:.0f}%) "
                            f"11={l18['v11_ood_red']['mean_max_cov']:.3f}({l18['v11_ood_red']['sr_75']*100:.0f}%)",
                            flush=True,
                        )
                del enc
            print(f"  [Study 1 Seed {sid} complete in {time.perf_counter()-t_s:.1f}s]", flush=True)

    # =========================================================================
    # STUDY 2: Zero-Tuning C4-Symmetric Cross at FIXED SINGLE zoom=0.43!
    # =========================================================================
    if args.study in ("all", "cross"):
        study_key = "c4_cross_fixed_zoom_043"
        arms_s2 = ["LeWM-Wide", "SCG-JEPA-v8.0", "SCG-v8.1-GeomOnly", "SCG-JEPA-v8.1"]
        FIXED_ZOOM = 0.43
        print(f"\n=== STUDY 2: ZERO-TUNING C4-SYMMETRIC CROSS (FIXED zoom={FIXED_ZOOM}) | Seeds={seeds} ===", flush=True)

        n_tr_m = 40 if args.smoke else 1600
        n_ev_m = 20 if args.smoke else 220
        n_tr_ev_m = 20 if args.smoke else 400
        mono_cache = pathlib.Path(PAPER2_DIR) / "results" / "_mono_cache"

        for sid in seeds:
            rec = get_seed_rec(study_key, sid)
            if args.resume and all(a in rec["arms"] for a in arms_s2):
                print(f"  [Study 2 Seed {sid}] SKIPPED", flush=True)
                continue
            t_s = time.perf_counter()
            tr, te, oo = load_or_generate_monochrome_split(mono_cache, sid, n_tr_m, n_ev_m)
            p_tr, b_tr, a_tr, e_tr = [torch.from_numpy(tr[k]).to(dev) for k in ("p", "b", "a", "eta")]
            p_te, b_te, e_te = [torch.from_numpy(te[k]).to(dev) for k in ("p", "b", "eta")]
            p_oo, b_oo, e_oo = [torch.from_numpy(oo[k]).to(dev) for k in ("p", "b", "eta")]

            def s_seq_c(g):
                idx = torch.randperm(n_tr_m, generator=g, device=dev)[:bs]
                t0 = torch.randint(0, 24 - (K + 1), (bs, 1), generator=g, device=dev)
                xi = render_monochrome_c4_cross_96(
                    p_tr[idx[:, None], t0 + ar_s].reshape(-1, 2),
                    b_tr[idx[:, None], t0 + ar_s].reshape(-1, 3),
                    e_tr[idx[:, None], t0 + ar_s].reshape(-1, 2), "train_distract", gx, gy,
                ).reshape(bs, K + 2, 3, 96, 96)
                return xi, a_tr[idx[:, None], t0 + ar_a]

            def s_pair_c(g):
                idx = torch.randperm(n_tr_m, generator=g, device=dev)[:b_pair]
                ta = torch.randint(0, 10, (b_pair,), generator=g, device=dev)
                tb = ta + torch.randint(8, 15, (b_pair,), generator=g, device=dev)
                return (
                    render_monochrome_c4_cross_96(p_tr[idx, ta], b_tr[idx, ta], e_tr[idx, ta], "train_distract", gx, gy),
                    render_monochrome_c4_cross_96(p_tr[idx, tb], b_tr[idx, tb], e_tr[idx, tb], "train_distract", gx, gy),
                )

            def enc_cross(enc_m, pf, bf, ef, bm, has_geom=False):
                zl, hl = [], []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    for i in range(0, len(pf), 256):
                        xi = render_monochrome_c4_cross_96(pf[i:i + 256], bf[i:i + 256], ef[i:i + 256], bm, gx, gy)
                        if has_geom:
                            z, _, _, hg = enc_m.forward_with_geom(xi)
                            zl.append(z.float()); hl.append(hg.float())
                        else:
                            zl.append(enc_m(xi).float())
                return torch.cat(zl), (torch.cat(hl) if hl else None)

            p_tr_f, b_tr_f, e_tr_f = p_tr[:n_tr_ev_m].reshape(-1, 2), b_tr[:n_tr_ev_m].reshape(-1, 3), e_tr[:n_tr_ev_m].reshape(-1, 2)
            p_te_f, b_te_f, e_te_f = p_te.reshape(-1, 2), b_te.reshape(-1, 3), e_te.reshape(-1, 2)
            p_oo_f, b_oo_f, e_oo_f = p_oo.reshape(-1, 2), b_oo.reshape(-1, 3), e_oo.reshape(-1, 2)

            shared_c81, dt_c81 = None, 0.0
            for arm in arms_s2:
                if args.resume and arm in rec["arms"]:
                    print(f"    {arm:18s} [SKIPPED]", flush=True)
                    continue
                t_arm = time.perf_counter()
                has_geom = False
                if arm == "LeWM-Wide":
                    enc, dt = train_baseline_arm_v75("LeWM-Wide", sid, s_seq_c, steps=steps_base, K=K, dev=dev)
                elif arm == "SCG-JEPA-v8.0":
                    c80, dt_c = v80.train_stage1_v80(sid, s_seq_c, s_pair_c, steps_c=steps_c, dev=dev, d_c=22, K=K)
                    f80, eq80, dt_f, _ = core.train_stage2_v75(sid, True, c80, s_seq_c, zoom=FIXED_ZOOM, steps_f=steps_f, dev=dev, d_f=40, d_ego=10, K=K)
                    enc = v80.SCGv80FullEncoder(c80, f80, eq80, zoom=FIXED_ZOOM, bg_floor_eval=0.04, bound=3.0).eval()
                    dt = round(dt_c + dt_f, 1)
                else:  # SCG-v8.1-GeomOnly or SCG-JEPA-v8.1 (share Stage-1!)
                    if shared_c81 is None:
                        shared_c81, dt_c81 = v81.train_stage1_v81(sid, s_seq_c, s_pair_c, steps_c=steps_c, dev=dev, d_c=22, K=K)
                    use_p9 = (arm == "SCG-JEPA-v8.1")
                    f81, eq81, gp81, dt_f, _ = v81.train_stage2_v81(
                        sid, use_p9, shared_c81, s_seq_c, zoom=FIXED_ZOOM, steps_f=steps_f, dev=dev, d_f=40, d_ego=10, d_geom=16, K=K
                    )
                    enc = v81.SCGv81FullEncoder(shared_c81, f81, eq81, gp81, zoom=FIXED_ZOOM, bg_floor_eval=0.04, bound=3.0).eval()
                    dt, has_geom = round(dt_c81 + dt_f, 1), True

                ztr, htr = enc_cross(enc, p_tr_f, b_tr_f, e_tr_f, "train_distract", has_geom)
                zte, hte = enc_cross(enc, p_te_f, b_te_f, e_te_f, "train_distract", has_geom)
                zoo, hoo = enc_cross(enc, p_oo_f, b_oo_f, e_oo_f, "unseen_ood_distract", has_geom)

                m = eval_c4_cross_orientation_probes(ztr, b_tr_f, zte, b_te_f, zoo, b_oo_f, seed=sid)
                m["train_sec"] = dt
                m["n_params"] = int(sum(p.numel() for p in enc.parameters()))
                if has_geom and htr is not None and hte is not None and hoo is not None:
                    m["h_geom_c4"] = eval_c4_cross_orientation_probes(htr, b_tr_f, hte, b_te_f, hoo, b_oo_f, seed=sid)
                rec["arms"][arm] = m
                results["studies"][study_key]["summary"] = summarize_study(results["studies"][study_key]["seeds"], arms_s2)
                save_now()

                hs = f" | h_geom OOD rot4={m['h_geom_c4']['ood_rot4_lin']:+.3f}/{m['h_geom_c4']['ood_rot4_mlp']:+.3f}" if "h_geom_c4" in m else ""
                print(
                    f"    {arm:18s} ({time.perf_counter()-t_arm:.0f}s): ID bxy={m['id_bxy']:.3f} rot4(lin={m['id_rot4_lin']:+.3f},mlp={m['id_rot4_mlp']:+.3f},mae={m['id_ang_mae_deg_mod90']:.1f}deg) "
                    f"| OOD bxy={m['ood_bxy']:.3f} rot4(lin={m['ood_rot4_lin']:+.3f},mlp={m['ood_rot4_mlp']:+.3f},mae={m['ood_ang_mae_deg_mod90']:.1f}deg){hs}",
                    flush=True,
                )
                del enc
            del shared_c81
            print(f"  [Study 2 Seed {sid} complete in {time.perf_counter()-t_s:.1f}s]", flush=True)

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    save_now()
    print(f"\n=== ALL SCG-JEPA v8.1 STUDIES DONE in {results['total_wall_seconds']:.1f}s -> {dig_path} ===", flush=True)


if __name__ == "__main__":
    main()
