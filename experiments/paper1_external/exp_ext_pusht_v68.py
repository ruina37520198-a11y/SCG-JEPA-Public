"""
SCG-JEPA v6.8 External Benchmark 2: Zero-Overlap Cartan Moving-Frame SE(2) Push-T & Distracting Push-T
======================================================================================================
Remediates ALL THREE known Push-T v6.7 methodological / physics defects simultaneously:
  1. Zero Geometric Overlap (P0 Physics Fix):
     Exact Shapely rejection sampling across ALL training, test, and blind planning scenes
     enforcing strict clearance >= 4.0 workspace units between:
       - T-block polygon and all 4 inner boundary walls ([28, 484]^2 inside [24, 488]^2 inner wall)
       - Pusher circle (R=26) and T-block polygon (dist >= R + 4.0) + walls
       - Goal T-block polygon and walls, AND goal pusher circle and goal T-block (dist >= R + 4.0)
     Startup unit test verifies 0/128 overlaps AND zero-action 1-step pymunk ejection < 1e-6 px / 1e-7 rad!
  2. Factory-Seeded Shared Initialization (RNG Independence Fix):
     `make_shared_sd_factory(seed, factory_fn)` seeds CPU + GPU BEFORE instantiating nn.Module,
     eliminating v6.7's ambient cross-seed init RNG coupling. Startup unit test verifies 0.0 diff!
  3. Paired Isotropic Irrep RMS Scaling (Packaged C4 Equivariance Fix):
     Each 2D harmonic pair (x_k, y_k) shares one scalar RMS sqrt(0.5 * E[x_k^2 + y_k^2]),
     preserving exact discrete C4 equivariance even AFTER Stage-2 rot_rms packaging!

Matches v6.7 training/eval budgets identically (enc=1200, frame=900, rot=600, dyn=1000, n_test_eps=64)
and leads with the primary alpha < 0.01 Holm-Bonferroni threshold (two m=8 families).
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
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRATCH = os.path.dirname(os.path.abspath(__file__))
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")
for _p in (EXT_PKGS, SCRATCH):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from shapely.geometry import Point, Polygon
from shapely.affinity import rotate as shp_rotate, translate as shp_translate

import exp_ext_pusht as base
import exp_ext_pusht_v67 as v67


# ==============================================================================
# Strict Zero-Overlap Geometric Rejection Sampling (Pusher / T-Block / Walls)
# ==============================================================================

CLEAR_MARGIN = 4.0  # workspace units (WS = 512.0); inner wall face is at [24.0, 488.0]^2
INNER_WALL_LO = 24.0
INNER_WALL_HI = base.WS - 24.0
WALL_BOX_SAFE = Polygon([
    (INNER_WALL_LO + CLEAR_MARGIN, INNER_WALL_LO + CLEAR_MARGIN),
    (INNER_WALL_HI - CLEAR_MARGIN, INNER_WALL_LO + CLEAR_MARGIN),
    (INNER_WALL_HI - CLEAR_MARGIN, INNER_WALL_HI - CLEAR_MARGIN),
    (INNER_WALL_LO + CLEAR_MARGIN, INNER_WALL_HI - CLEAR_MARGIN),
])
AGENT_MIN_NORM = (INNER_WALL_LO + base.AGENT_R + CLEAR_MARGIN) / base.WS
AGENT_MAX_NORM = (INNER_WALL_HI - base.AGENT_R - CLEAR_MARGIN) / base.WS


# Exact analytical 2-box geometry of T-block (mathematically identical to Shapely union, ~500x faster!)
_T_CORNERS_X = (-base.T_BAR_W / 2.0, base.T_BAR_W / 2.0, base.T_BAR_W / 2.0, -base.T_BAR_W / 2.0, -base.T_STEM_W / 2.0, base.T_STEM_W / 2.0)
_T_CORNERS_Y = (0.0, 0.0, base.T_BAR_H, base.T_BAR_H, -base.T_STEM_H, -base.T_STEM_H)
_SAFE_LO = INNER_WALL_LO + CLEAR_MARGIN
_SAFE_HI = INNER_WALL_HI - CLEAR_MARGIN
_HALF_BAR_W = base.T_BAR_W / 2.0
_HALF_STEM_W = base.T_STEM_W / 2.0


def _t_poly_ws(bx: float, by: float, bth: float) -> Polygon:
    return shp_translate(
        shp_rotate(base._T_POLY_LOCAL, math.degrees(bth), origin=(0.0, 0.0)),
        xoff=bx * base.WS,
        yoff=by * base.WS,
    )


def _t_inside_safe_wall(bx: float, by: float, bth: float) -> bool:
    cx, cy = bx * base.WS, by * base.WS
    c, s = math.cos(bth), math.sin(bth)
    for lx, ly in zip(_T_CORNERS_X, _T_CORNERS_Y):
        wx = cx + c * lx - s * ly
        wy = cy + s * lx + c * ly
        if not (_SAFE_LO <= wx <= _SAFE_HI and _SAFE_LO <= wy <= _SAFE_HI):
            return False
    return True


def _pusher_clear_of_t_analytical(ax: float, ay: float, bx: float, by: float, bth: float, margin: float = CLEAR_MARGIN) -> bool:
    if not (AGENT_MIN_NORM <= ax <= AGENT_MAX_NORM and AGENT_MIN_NORM <= ay <= AGENT_MAX_NORM):
        return False
    dx = (ax - bx) * base.WS
    dy = (ay - by) * base.WS
    c, s = math.cos(bth), math.sin(bth)
    # Transform pusher center into T-block local frame via R_{-bth}
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    # Distance to bar [-96, 96] x [0, 48]
    dbx = max(-_HALF_BAR_W - lx, 0.0, lx - _HALF_BAR_W)
    dby = max(0.0 - ly, 0.0, ly - base.T_BAR_H)
    d_bar = math.hypot(dbx, dby)
    # Distance to stem [-24, 24] x [-144, 0]
    dsx = max(-_HALF_STEM_W - lx, 0.0, lx - _HALF_STEM_W)
    dsy = max(-base.T_STEM_H - ly, 0.0, ly - 0.0)
    d_stem = math.hypot(dsx, dsy)
    return min(d_bar, d_stem) >= (base.AGENT_R + margin)


def _pusher_clear_of_poly(ax: float, ay: float, poly: Polygon, margin: float = CLEAR_MARGIN) -> bool:
    """Independent Shapely verifier used in startup unit tests."""
    if not (AGENT_MIN_NORM <= ax <= AGENT_MAX_NORM and AGENT_MIN_NORM <= ay <= AGENT_MAX_NORM):
        return False
    pt = Point(ax * base.WS, ay * base.WS)
    if poly.contains(pt):
        return False
    return float(poly.distance(pt)) >= (base.AGENT_R + margin)


def _sample_valid_t_pose(rng: np.random.Generator, lo: float, hi: float) -> Tuple[float, float, float]:
    for _ in range(500):
        bx = float(rng.uniform(lo, hi))
        by = float(rng.uniform(lo, hi))
        bth = float(rng.uniform(-math.pi, math.pi))
        if _t_inside_safe_wall(bx, by, bth):
            return bx, by, bth
    raise RuntimeError("Failed to sample wall-clear T-block pose.")


def _sample_valid_pusher_near(
    rng: np.random.Generator,
    bx: float,
    by: float,
    bth: float,
    r_lo: float,
    r_hi: float,
    near_prob: float = 1.0,
) -> Tuple[float, float]:
    for attempt in range(400):
        use_near = (attempt < 250) and (rng.random() < near_prob)
        if use_near:
            ang = float(rng.uniform(-math.pi, math.pi))
            rad = float(rng.uniform(r_lo, r_hi + (0.08 if attempt >= 120 else 0.0)))
            ax = float(np.clip(bx + rad * math.cos(ang), AGENT_MIN_NORM, AGENT_MAX_NORM))
            ay = float(np.clip(by + rad * math.sin(ang), AGENT_MIN_NORM, AGENT_MAX_NORM))
        else:
            ax = float(rng.uniform(AGENT_MIN_NORM, AGENT_MAX_NORM))
            ay = float(rng.uniform(AGENT_MIN_NORM, AGENT_MAX_NORM))
        if _pusher_clear_of_t_analytical(ax, ay, bx, by, bth):
            return ax, ay
    raise RuntimeError("Failed to sample non-overlapping pusher position.")


def _sim_worker_chunk_v68(args: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
    """Worker generating genuine pymunk Push-T trajectories with STRICT zero initial overlap."""
    n_traj, T, seed = args
    rng = np.random.default_rng(seed)
    sim = base.PymunkPushTSim()

    p_arr = np.empty((n_traj, T, 2), dtype=np.float32)
    b_arr = np.empty((n_traj, T, 3), dtype=np.float32)
    a_arr = np.empty((n_traj, T - 1, 2), dtype=np.float32)
    eta_arr = np.empty((n_traj, T, 2), dtype=np.float32)

    for i in range(n_traj):
        bx, by, bth = _sample_valid_t_pose(rng, 0.28, 0.72)
        ax, ay = _sample_valid_pusher_near(rng, bx, by, bth, r_lo=0.16, r_hi=0.34, near_prob=0.65)

        sim.reset(ax, ay, bx, by, bth)
        phi = float(rng.uniform(-math.pi, math.pi))
        omega = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55))

        p_arr[i, 0] = (ax, ay)
        b_arr[i, 0] = (bx, by, bth)
        eta_arr[i, 0] = (math.cos(phi), math.sin(phi))

        dir_vec = np.zeros(2, dtype=np.float32)
        seg_rem = 0
        for t in range(T - 1):
            if seg_rem <= 0:
                seg_rem = int(rng.integers(3, 7))
                if rng.random() < 0.55:
                    off = rng.uniform(-0.10, 0.10, size=2)
                    dv = np.array([b_arr[i, t, 0] + off[0] - p_arr[i, t, 0], b_arr[i, t, 1] + off[1] - p_arr[i, t, 1]])
                    nrm = max(1e-4, float(np.linalg.norm(dv)))
                    dir_vec = (dv / nrm * float(rng.uniform(0.55, 1.0))).astype(np.float32)
                else:
                    ang = float(rng.uniform(-math.pi, math.pi))
                    mag = float(rng.uniform(0.35, 1.0))
                    dir_vec = np.array([mag * math.cos(ang), mag * math.sin(ang)], dtype=np.float32)
            a_t = (dir_vec + rng.normal(0.0, 0.12, size=2)).astype(np.float32)
            an = float(np.linalg.norm(a_t))
            if an > 1.0:
                a_t /= an
            seg_rem -= 1
            a_arr[i, t] = a_t
            px, py, nbx, nby, nbth = sim.step(a_t)
            phi += omega
            p_arr[i, t + 1] = (px, py)
            b_arr[i, t + 1] = (nbx, nby, nbth)
            eta_arr[i, t + 1] = (math.cos(phi), math.sin(phi))

    return {"p": p_arr, "b": b_arr, "a": a_arr, "eta": eta_arr}


def generate_pusht_trajectories_v68_parallel(n_traj: int, T: int, seed: int, n_workers: int = 12) -> Dict[str, np.ndarray]:
    w = min(n_workers, max(1, n_traj // 32))
    chunk = n_traj // w
    rem = n_traj % w
    tasks = []
    for wi in range(w):
        cnt = chunk + (1 if wi < rem else 0)
        if cnt > 0:
            tasks.append((cnt, T, int((seed + wi * 9973) & 0x7FFFFFFF)))
    if w == 1:
        parts = [_sim_worker_chunk_v68(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=w) as ex:
            parts = list(ex.map(_sim_worker_chunk_v68, tasks))
    return {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in ("p", "b", "a", "eta")}


def build_blind_pusht_panel_v68(n_eps: int, seed: int) -> List[Dict[str, float]]:
    """Builds zero-overlap blind closed-loop Push-T evaluation episodes (initial + goal wall- & pusher-clear)."""
    rng = np.random.default_rng(seed)
    panel: List[Dict[str, float]] = []
    for _ in range(n_eps):
        bx, by, bth = _sample_valid_t_pose(rng, 0.32, 0.68)
        # Goal offset: 0.10-0.18 translation + +-0.45 rad rotation, strictly wall-clear!
        gx = gy = gth = 0.0
        found_goal = False
        for _gtry in range(400):
            ang = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(0.10, 0.18))
            cx = float(np.clip(bx + dist * math.cos(ang), 0.28, 0.72))
            cy = float(np.clip(by + dist * math.sin(ang), 0.28, 0.72))
            cth = ((bth + float(rng.uniform(-0.45, 0.45)) + math.pi) % (2.0 * math.pi)) - math.pi
            if _t_inside_safe_wall(cx, cy, cth):
                gx, gy, gth = cx, cy, cth
                found_goal = True
                break
        if not found_goal:
            raise RuntimeError("Failed to sample wall-clear goal T-block pose.")

        # Non-overlapping initial pusher around T-block (0.17..0.34 normalized annulus)
        ax, ay = _sample_valid_pusher_near(rng, bx, by, bth, r_lo=0.17, r_hi=0.34, near_prob=1.0)
        # Non-overlapping independent random goal pusher
        gax, gay = _sample_valid_pusher_near(rng, gx, gy, gth, r_lo=0.22, r_hi=0.42, near_prob=0.0)

        panel.append({
            "ax": ax, "ay": ay, "bx": bx, "by": by, "bth": bth,
            "gx": gx, "gy": gy, "gth": gth,
            "gax": gax, "gay": gay,
            "phi0": float(rng.uniform(-math.pi, math.pi)),
            "omega": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55)),
            "gphi": float(rng.uniform(-math.pi, math.pi)),
        })
    return panel


# ==============================================================================
# Startup Unit Tests (Zero Overlap + Factory RNG + Packaged C4 Equivariance)
# ==============================================================================

def make_shared_sd_factory(
    seed_val: int,
    factory_fn: Callable[[], nn.Module],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Seeds CPU + CUDA BEFORE instantiating nn.Module -> 0.0 ambient cross-seed RNG dependence."""
    torch.manual_seed(seed_val)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed_val)
    m = factory_fn().to(device)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def compute_paired_isotropic_rot_rms(zr_all: torch.Tensor) -> torch.Tensor:
    """
    Computes one isotropic RMS per 2D harmonic pair [(x0,y0), (x1,y1), (x2,y2)]:
      r_k = sqrt(0.5 * E[x_k^2 + y_k^2] + 1e-6), repeated as [r0, r0, r1, r1, r2, r2].
    Guarantees zr / rot_rms commutes EXACTLY with every 2D rotation R_{m*alpha}!
    """
    pairs = zr_all.reshape(-1, 3, 2)
    pair_rms = torch.sqrt(0.5 * pairs.pow(2).sum(dim=-1).mean(dim=0) + 1e-6)  # (3,)
    return pair_rms.repeat_interleave(2)  # (6,)


def verify_all_v68_unit_tests(device: torch.device) -> Dict[str, Any]:
    # 1. Zero-overlap & zero-action pymunk ejection test (128 blind panel + 128 training resets)
    panel = build_blind_pusht_panel_v68(128, seed=20261215)
    tr_check = _sim_worker_chunk_v68((128, 2, 20261216))
    sim = base.PymunkPushTSim()
    max_disp = 0.0
    max_ang = 0.0
    n_ov = 0
    for ep in panel:
        p_init = _t_poly_ws(ep["bx"], ep["by"], ep["bth"])
        p_goal = _t_poly_ws(ep["gx"], ep["gy"], ep["gth"])
        if (
            (not WALL_BOX_SAFE.contains(p_init))
            or (not WALL_BOX_SAFE.contains(p_goal))
            or (not _pusher_clear_of_poly(ep["ax"], ep["ay"], p_init))
            or (not _pusher_clear_of_poly(ep["gax"], ep["gay"], p_goal))
        ):
            n_ov += 1
        sim.reset(ep["ax"], ep["ay"], ep["bx"], ep["by"], ep["bth"])
        _, _, nbx, nby, nbth = sim.step(np.array([0.0, 0.0], dtype=np.float32))
        max_disp = max(max_disp, math.hypot((nbx - ep["bx"]) * base.WS, (nby - ep["by"]) * base.WS))
        max_ang = max(max_ang, abs(v67.wrap_angle_err(nbth, ep["bth"])))
    for i in range(128):
        bx, by, bth = float(tr_check["b"][i, 0, 0]), float(tr_check["b"][i, 0, 1]), float(tr_check["b"][i, 0, 2])
        ax, ay = float(tr_check["p"][i, 0, 0]), float(tr_check["p"][i, 0, 1])
        pt = _t_poly_ws(bx, by, bth)
        if (not WALL_BOX_SAFE.contains(pt)) or (not _pusher_clear_of_poly(ax, ay, pt)):
            n_ov += 1
    if n_ov != 0 or max_disp > 1e-6 or max_ang > 1e-7:
        raise RuntimeError(f"Zero-overlap unit test FAILED: n_ov={n_ov}, max_disp={max_disp}, max_ang={max_ang}")

    # 2. Factory-seeded RNG isolation test (ambient RNG perturbation before call MUST produce 0.0 diff)
    sd1 = make_shared_sd_factory(77777, lambda: base.FusedDynEnsemble(4, 18, 128, 16), device)
    _ = torch.randn(4096, device=device)
    _ = torch.randn(4096)
    sd2 = make_shared_sd_factory(77777, lambda: base.FusedDynEnsemble(4, 18, 128, 16), device)
    rng_diff = max(float((sd1[k] - sd2[k]).abs().max().item()) for k in sd1)
    if rng_diff != 0.0:
        raise RuntimeError(f"Factory RNG isolation FAILED: max_diff={rng_diff}")

    # 3. Raw AND packaged paired-RMS C4 equivariance test on untrained weights
    raw_eq = v67.verify_steerable_equivariance_unit_test(device)
    torch.manual_seed(98765)
    enc = v67.SteerableHarmonicSO2Encoder(n_m1=2, n_m2=1, crop_size=16, h=64).to(device).eval()
    with torch.no_grad():
        g_in = torch.rand(16, 3, 16, 16, device=device)
        z0 = enc(g_in)
        # Deliberately anisotropic training batch so naive per-axis RMS would break C4!
        z_aniso = z0 * torch.tensor([1.0, 5.0, 3.0, 0.4, 2.0, 0.2], device=device)
        pair_rms = compute_paired_isotropic_rot_rms(z_aniso)
        g90 = torch.rot90(g_in, k=1, dims=(-2, -1))
        zp0 = z0 / pair_rms
        zp90 = enc(g90) / pair_rms
        # Under rot90 (angle = -pi/2 in y-down image coords): m=1 rotates by -pi/2 -> (y, -x), m=2 negates!
        rot_m1 = torch.stack([zp0[:, 1], -zp0[:, 0], zp0[:, 3], -zp0[:, 2]], dim=-1)
        rot_m2 = -zp0[:, 4:6]
        pkg_err_m1 = float((zp90[:, :4] - rot_m1).abs().max().item())
        pkg_err_m2 = float((zp90[:, 4:6] - rot_m2).abs().max().item())
    if pkg_err_m1 > 1e-5 or pkg_err_m2 > 1e-5:
        raise RuntimeError(f"Packaged paired-RMS C4 equivariance FAILED: m1={pkg_err_m1}, m2={pkg_err_m2}")

    return {
        "overlap_count_256": n_ov,
        "zero_action_max_disp_px": max_disp,
        "zero_action_max_ang_rad": max_ang,
        "factory_rng_max_diff": rng_diff,
        "raw_c4_equivariance": raw_eq,
        "packaged_pair_rms_c4_err_m1": pkg_err_m1,
        "packaged_pair_rms_c4_err_m2": pkg_err_m2,
    }


# ==============================================================================
# Single-Seed 5-Arm Training & Blind Evaluation (v6.8 Zero-Overlap + Factory RNG)
# ==============================================================================

def run_pusht_v68_seed(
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
    tr_np = generate_pusht_trajectories_v68_parallel(n_traj=1600, T=T, seed=st["tr_data"], n_workers=12)
    p_tr = torch.from_numpy(tr_np["p"]).to(device)
    b_tr = torch.from_numpy(tr_np["b"]).to(device)
    a_tr = torch.from_numpy(tr_np["a"]).to(device)
    eta_tr = torch.from_numpy(tr_np["eta"]).to(device)
    N_tr = p_tr.shape[0]

    x_tr_u8 = renderer.render_uint8(
        p_tr.reshape(-1, 2), b_tr.reshape(-1, 3), eta_tr.reshape(-1, 2)
    ).reshape(N_tr, T, 3, 32, 32)

    # Factory-seeded STRICTLY INDEPENDENT cross-seed & SHARED within-seed initializations!
    shared_dyn_sd = make_shared_sd_factory(st["dyn_init"], lambda: base.FusedDynEnsemble(4, 18, 128, 16), device)
    shared_ego_sd = make_shared_sd_factory(st["init_split_ego"], lambda: base.EqualParamPatchEncoder(8, 40, 20, 144, 96), device)
    shared_inv_sd = make_shared_sd_factory(
        st["init_split_ego"] + 1,
        lambda: nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2)),
        device,
    )
    shared_frame_sd = make_shared_sd_factory(st["init_cartan_frame"], lambda: v67.HellingerC4FrameEncoder(h=80, k=5, temp=0.45), device)
    shared_rot_sd = make_shared_sd_factory(
        st["init_cartan_rot"],
        lambda: v67.SteerableHarmonicSO2Encoder(n_m1=2, n_m2=1, crop_size=16, h=64),
        device,
    )
    shared_nosteer_sd = make_shared_sd_factory(
        st["init_cartan_nosteer"],
        lambda: v67.NonSteerableGlimpseMLP(d_out=6, crop_size=16, h=24),
        device,
    )

    # Train SHARED 8D s_ego ONCE for Cartan arms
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
        cartan_ego.train()
        cartan_inv.train()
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

    # Train SHARED Cartan Moving Frame (Hellinger-C4)
    def train_cartan_frame(ego_decorr: bool) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        fr = v67.HellingerC4FrameEncoder(h=80, k=5, temp=0.45).to(device)
        fr.load_state_dict(shared_frame_sd)
        opt_f = torch.optim.AdamW(fr.parameters(), lr=2e-3, weight_decay=1e-4, foreach=True)
        g_f = torch.Generator(device=device).manual_seed(st["batch_cartan_frame"])
        lbl = torch.arange(bs, device=device)
        for _ in range(frame_steps):
            fr.train()
            if ego_decorr:
                idx, ta, tb = v67.sample_ego_decorrelated_pairs(ego_tr_3d, N_tr, bs, g_f, min_lag=6)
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
            l_hs = 1.0 * v67.hsic_rbf_pair(ego_tr_3d[idx, ta], mu_a)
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

    frozen_models: Dict[str, Tuple[v67.PushTV67Model, torch.Tensor]] = {}
    enc_params_map: Dict[str, int] = {}
    tot_params_map: Dict[str, int] = {}
    lbl_nce = torch.arange(bs, device=device)

    for variant in v67.VARIANTS:
        torch.manual_seed(st["init_mono"] if variant == "Mono-Base" else st["init_split_obj"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(st["init_mono"] if variant == "Mono-Base" else st["init_split_obj"])
        model = v67.PushTV67Model(variant, n_ens=4, zoom=0.58).to(device)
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
                    idx, ta, tb = v67.sample_ego_decorrelated_pairs(ego_tr_3d, N_tr, bs, g_rot, min_lag=6)
                else:
                    idx = torch.randint(0, N_tr, (bs,), generator=g_rot, device=device)
                    ta = torch.randint(0, T - 1, (bs,), generator=g_rot, device=device)
                    tb = ta + 1
                xa, xb = x_tr_u8[idx, ta].float() / 255.0, x_tr_u8[idx, tb].float() / 255.0
                ma = (mu_tr_use[idx, ta] + torch.randn((bs, 2), generator=g_rot, device=device) * 0.03).clamp(-0.95, 0.95)
                mb = (mu_tr_use[idx, tb] + torch.randn((bs, 2), generator=g_rot, device=device) * 0.03).clamp(-0.95, 0.95)
                ga = v67.moving_frame_glimpse(xa, ma, crop_size=16, zoom=model.zoom)
                gb = v67.moving_frame_glimpse(xb, mb, crop_size=16, zoom=model.zoom)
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

            # Calibrate training-only scale buffers using PAIRED ISOTROPIC rot_rms (preserves exact C4!)
            model.eval()
            with torch.no_grad():
                mu_flat = mu_tr_use.reshape(-1, 2)
                model.mu_mean.copy_(mu_flat.mean(dim=0))
                model.mu_std.copy_(mu_flat.std(dim=0, unbiased=False).clamp(min=1e-4))
                zrs = []
                for i in range(0, N_tr, 200):
                    xi = x_tr_u8[i:i + 200].float() / 255.0
                    mi = mu_tr_use[i:i + 200]
                    gi = v67.moving_frame_glimpse(xi, mi, crop_size=16, zoom=model.zoom)
                    zrs.append(model.enc_rot(gi).reshape(-1, 6))
                zr_all = torch.cat(zrs, dim=0)
                if variant == "Split-Cartan-NoSteer":
                    model.rot_rms.copy_(torch.sqrt(zr_all.pow(2).mean(dim=0) + 1e-6))
                else:
                    model.rot_rms.copy_(compute_paired_isotropic_rot_rms(zr_all))

        # Freeze encoder & pre-encode tr once
        model.eval()
        for em in model.encoder_modules():
            for p_ in em.parameters():
                p_.requires_grad_(False)
        with torch.no_grad():
            s_tr = torch.cat([model.enc(x_tr_u8[i:i + 200].float() / 255.0) for i in range(0, N_tr, 200)], dim=0)

        # Stage 2: Fused 4-Member Detached Dynamics Ensemble (factory-seeded shared_dyn_sd!)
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

    # 2. Instantiate Strictly Held-Out Zero-Overlap Blind Test Data ONLY AFTER ALL 5 MODELS ARE FROZEN!
    te_np = generate_pusht_trajectories_v68_parallel(n_traj=260, T=T, seed=st["te_data"], n_workers=8)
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
    test_panel = build_blind_pusht_panel_v68(n_eps=n_test_eps, seed=st["te_panel"])

    def pose4(b_t: torch.Tensor) -> torch.Tensor:
        return torch.stack([b_t[..., 0], b_t[..., 1], torch.cos(b_t[..., 2]), torch.sin(b_t[..., 2])], dim=-1)

    sub_tr = min(500, N_tr)
    y_p_tr, y_b_tr, y_e_tr = p_tr[:sub_tr].reshape(-1, 2), pose4(b_tr[:sub_tr]).reshape(-1, 4), eta_tr[:sub_tr].reshape(-1, 2)
    y_p_te, y_b_te, y_e_te = p_te.reshape(-1, 2), pose4(b_te).reshape(-1, 4), eta_te.reshape(-1, 2)
    pb_tr = torch.cat([y_p_tr, y_b_tr], dim=-1)
    pb_te_3d = torch.cat([p_te, pose4(b_te)], dim=-1)

    out_arms: Dict[str, Any] = {}
    for variant in v67.VARIANTS:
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

        frame_err_px = None
        if model.is_cartan:
            with torch.no_grad():
                mu_te = model.enc_frame(x_te_u8.float() / 255.0)[0].reshape(-1, 2)
                frame_err_px = float(((mu_te + 1.0) * 0.5 - y_b_te[:, :2]).norm(dim=-1).mean().item() * 32.0)

        _, dec_pb = base.ridge_r2(z_tr_f, pb_tr, z_te_f, pb_te_3d.reshape(-1, 6))
        with torch.no_grad():
            sr = s_te[:, 0]
            for k in range(K):
                sr, _ = model.dyn_step_ens(sr, a_te[:, k])
            pb_k = base.apply_ridge(sr, dec_pb)
            rmse_k = float(torch.sqrt(((pb_k - pb_te_3d[:, K]) ** 2).mean()).item())
            rmse_rot_k = float(torch.sqrt(((pb_k[:, 4:] - pb_te_3d[:, K, 4:]) ** 2).mean()).item())

        plan_full = v67.eval_pusht_planning_v67(model, renderer, test_panel, plan_seed=st["plan_shared"], obj_subspace_only=False)
        plan_obj = v67.eval_pusht_planning_v67(model, renderer, test_panel, plan_seed=st["plan_shared"], obj_subspace_only=True) if model.is_split else plan_full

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


def summarize_regime_v68(seed_results: List[Dict[str, Any]], distracting: bool) -> Dict[str, Any]:
    summary = v67.summarize_regime(seed_results, distracting)
    # Add explicit pass_001 (primary alpha < 0.01) alongside pass_005!
    for tname, tinfo in summary["confirmatory_tests_holm"].items():
        tinfo["pass_001"] = bool(tinfo["p_holm"] < 0.01 and tinfo["mean_diff"] > 0.0)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=12)
    ap.add_argument("--enc_steps", type=int, default=1200)
    ap.add_argument("--frame_steps", type=int, default=900)
    ap.add_argument("--rot_steps", type=int, default=600)
    ap.add_argument("--dyn_steps", type=int, default=1000)
    ap.add_argument("--n_test_eps", type=int, default=64)
    ap.add_argument("--out", type=str, default=os.path.join(SCRATCH, "ext_pusht_v68_formal_12seeds.json"))
    ap.add_argument("--namespace", type=str, default="SCG-JEPA-v6.8-PushT-ZeroOverlap-CartanSE2-Formal")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unit_res = verify_all_v68_unit_tests(device)
    script_sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    manifest = v67.build_v67_seed_manifest(args.namespace, args.n_seeds)
    print(f"=== SCG-JEPA v6.8 Zero-Overlap Cartan-SE2 Push-T | device={device} | n_seeds={args.n_seeds} | SHA={script_sha[:16]} ===", flush=True)
    print(f"  [UNIT TESTS PASSED] {json.dumps(unit_res)}", flush=True)

    t_all = time.perf_counter()
    regimes_out = {}
    for reg_name, dist_flag in [("clean", False), ("distracting", True)]:
        print(f"\n>>> Regime: {reg_name} (distracting={dist_flag})", flush=True)
        seed_res = []
        for s_entry in manifest["seeds"]:
            t0 = time.perf_counter()
            r = run_pusht_v68_seed(
                s_entry, dist_flag, args.enc_steps, args.frame_steps, args.rot_steps, args.dyn_steps, args.n_test_eps, device
            )
            seed_res.append(r)
            a_c = r["arms"]["Split-Cartan-SE2"]
            a_n = r["arms"]["Split-NoInnov"]
            a_ns = r["arms"]["Split-Cartan-NoSteer"]
            a_nc = r["arms"]["Split-Cartan-NoCT"]
            print(
                f"  [Seed {s_entry['seed_id']:02d}/{args.n_seeds} | {time.perf_counter() - t0:.1f}s] "
                f"bRot(C/NS/NC/NoIn)={a_c['r2_brot_lin']:.3f}/{a_ns['r2_brot_lin']:.3f}/{a_nc['r2_brot_lin']:.3f}/{a_n['r2_brot_lin']:.3f} | "
                f"finCov={a_c['plan_obj']['final_cov']:.3f} vs {a_n['plan_obj']['final_cov']:.3f} | "
                f"angErr={a_c['plan_obj']['final_ang_err']:.3f} vs {a_n['plan_obj']['final_ang_err']:.3f} | "
                f"frErr={a_c['frame_err_px']:.2f}px",
                flush=True,
            )
        regimes_out[reg_name] = {
            "summary": summarize_regime_v68(seed_res, dist_flag),
            "seeds": seed_res,
        }

    wall_s = time.perf_counter() - t_all
    out_cfg = vars(args).copy()
    out_cfg["out"] = os.path.basename(args.out)  # privacy-safe relative filename only!
    payload = {
        "benchmark": "SCG-JEPA_External_PushT_v6.8_ZeroOverlap_CartanSE2",
        "script_sha256": script_sha,
        "unit_tests_v68": unit_res,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "config": out_cfg,
        "wall_seconds": round(wall_s, 2),
        "seed_manifest": manifest,
        "regimes": regimes_out,
    }
    out_path = pathlib.Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    # Compact digest
    digest = {
        "benchmark": payload["benchmark"],
        "script_sha256": script_sha,
        "unit_tests_v68": unit_res,
        "device": payload["device"],
        "gpu_name": payload["gpu_name"],
        "config": out_cfg,
        "wall_seconds": payload["wall_seconds"],
        "seed_manifest_summary": {
            "namespace": manifest["namespace"],
            "n_seeds": manifest["n_seeds"],
            "total_unique_streams": manifest["total_unique_streams"],
            "collisions": manifest["collisions"],
        },
        "regimes": {k: v["summary"] for k, v in regimes_out.items()},
    }
    dig_path = out_path.with_name(out_path.stem + "_digest.json")
    dig_path.write_text(json.dumps(digest, indent=2, allow_nan=False), encoding="utf-8")

    print(f"\n=== DONE in {wall_s:.1f}s -> {out_path.name} & {dig_path.name} ===", flush=True)
    for rn in ("clean", "distracting"):
        sm = regimes_out[rn]["summary"]
        p01 = sum(1 for t in sm["confirmatory_tests_holm"].values() if t["pass_001"])
        p05 = sum(1 for t in sm["confirmatory_tests_holm"].values() if t["pass_005"])
        ac = sm["arms"]["Split-Cartan-SE2"]
        an = sm["arms"]["Split-NoInnov"]
        print(
            f"  [{rn:11s}] Holm pass: {p01}/8 (<.01), {p05}/8 (<.05) | "
            f"bRot={ac['r2_brot_lin']['mean']:.4f} vs {an['r2_brot_lin']['mean']:.4f} | "
            f"finCov={ac['final_cov_obj']['mean']:.4f} vs {an['final_cov_obj']['mean']:.4f} | "
            f"angErr={ac['final_ang_err_obj']['mean']:.4f} vs {an['final_ang_err_obj']['mean']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
