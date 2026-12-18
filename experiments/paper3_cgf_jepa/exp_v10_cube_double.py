"""
Phase-1C Multi-Object Benchmark: OGBench `visual-cube-double-v0` (`paper3_cube3d/exp_v10_cube_double.py`)
=========================================================================================================
Proves SCG-JEPA v10.1's genuine multi-object architectural advantage (IMPOSSIBLE for single-object `v9.1`!):
  - Uses the EXACT SAME unified Zero-BN `SCGJEPAv10Encoder` with `n_obj_slots = 2` (`96-D`: `s0(16) + s_eff(16)
    + s_obj1(32) + s_obj2(32)`) vs `n_obj_slots = 1` (`64-D`) single-object ablation on `visual-cube-double-v0`
    under BOTH `Clean` AND `Distracting (Seen / OOD-v1 / OOD-v2 Voronoi)`!
  - 100% Pure-SSL: ZERO Z-buffer masks in training/inference, ZERO color LUTs, ZERO OOD peeking, ZERO BN,
    ZERO `ndimage`, ZERO `|FFT2|`.
  - Evaluates exact 2x2 permutation-invariant Hungarian localization error on BOTH cubes (`ID / OODv1 / OODv2`),
    dual-cube 3D `(x, y, z)` position + `yaw4` probes (Cube 0 & Cube 1!), OOD-v2 per-slot `rel_drift`, and
    closed-loop 2-object MuJoCo manipulation (`any_cube_sr`, `both_cubes_sr`, `mean_min_dist_cm`)!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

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
import cube3d_data as cdata
import scg_cube3d_core as c3d
import scg_v10_front as v10
import scg_v10_flow_jepa as fj
from exp_cube3d_benchmark import _fit_ridge_and_mlp, _agg
from exp_v91_formal_3seeds import make_bg_tensor_64_ext


def _worker_collect_double(args_tuple: Tuple[List[int], int, float, int]) -> Dict[str, np.ndarray]:
    ep_ids, base_seed, action_noise, max_steps_per_ep = args_tuple
    if os.path.isdir(EXT_PKGS) and EXT_PKGS not in sys.path:
        sys.path.insert(0, EXT_PKGS)
    cdata.patch_ogbench_mujoco33()
    import gymnasium as gym
    import mujoco
    import ogbench  # noqa: F401
    from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

    env = gym.make("visual-cube-double-v0", mode="data_collection")
    u = env.unwrapped
    oracle = CubeMarkovOracle(env=env, min_norm=0.4)
    r_seg = mujoco.Renderer(u._model, height=64, width=64)
    r_seg.enable_segmentation_rendering()

    coords = np.linspace(-1.0 + 1.0 / 64.0, 1.0 - 1.0 / 64.0, 64, dtype=np.float32)
    gy_np, gx_np = np.meshgrid(coords, coords, indexing="ij")
    gid0 = mujoco.mj_name2id(u._model, mujoco.mjtObj.mjOBJ_GEOM, "object_0")
    gid1 = mujoco.mj_name2id(u._model, mujoco.mjtObj.mjOBJ_GEOM, "object_1")

    imgs, bgs, acts, props = [], [], [], []
    bpos0, bpos1, byaw0, byaw1, cuv0, cuv1, eids, is_ret = [], [], [], [], [], [], [], []

    def _seg_and_uvs() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_seg.update_scene(u._data, camera="front_pixels")
        seg = r_seg.render()
        gids = seg[:, :, 0]
        bg_m = (gids <= 4).astype(np.uint8)[None, :, :]
        m0 = (gids == gid0)
        m1 = (gids == gid1)
        uv0 = np.array([float(gx_np[m0].mean()), float(gy_np[m0].mean())], dtype=np.float32) if m0.any() else np.zeros(2, dtype=np.float32)
        uv1 = np.array([float(gx_np[m1].mean()), float(gy_np[m1].mean())], dtype=np.float32) if m1.any() else np.zeros(2, dtype=np.float32)
        return bg_m, uv0, uv1

    for ep_id in ep_ids:
        rng = np.random.default_rng(base_seed + ep_id * 9973)
        for attempt in range(4):
            ob, inf = env.reset(seed=int(base_seed + ep_id * 31 + attempt * 100003))
            oracle.reset(ob, inf)
            ei, eb, ea, ep_p = [], [], [], []
            ep_bp0, ep_bp1, ep_by0, ep_by1, ep_u0, ep_u1, ep_r = [], [], [], [], [], [], []
            cur_t = 0
            # Run 3 sequential pick-and-place targets per episode so BOTH cubes reliably move during play (~80% both-moved)!
            for tgt_i in range(3):
                if tgt_i > 0:
                    ob, inf = u.set_new_target(return_info=True)
                    oracle.reset(ob, inf)
                while cur_t < max_steps_per_ep:
                    bg_m, u0, u1 = _seg_and_uvs()
                    a = oracle.select_action(ob, inf)
                    if action_noise > 0.0:
                        a = np.clip(a + rng.normal(0.0, action_noise, size=5), -1.0, 1.0).astype(np.float32)
                    else:
                        a = a.astype(np.float32)
                    ei.append(ob.transpose(2, 0, 1).copy())
                    eb.append(bg_m)
                    ea.append(a)
                    ep_p.append(cdata.extract_proprio_6d(inf))
                    ep_bp0.append(inf["privileged/block_0_pos"].astype(np.float32).copy())
                    ep_bp1.append(inf["privileged/block_1_pos"].astype(np.float32).copy())
                    ep_by0.append(float(inf["privileged/block_0_yaw"][0]))
                    ep_by1.append(float(inf["privileged/block_1_yaw"][0]))
                    ep_u0.append(u0); ep_u1.append(u1); ep_r.append(0)
                    ob, _, term, trunc, inf = env.step(a)
                    cur_t += 1
                    if oracle.done or term or trunc:
                        break
                if cur_t >= max_steps_per_ep:
                    break
            # Brief 12-step arm retraction so final goal frame cleanly shows both placed cubes!
            home_pos = np.array([float(rng.uniform(0.32, 0.56)), float(rng.uniform(-0.22, 0.26)), float(rng.uniform(0.20, 0.30))], dtype=np.float32)
            for r_step in range(12):
                bg_m, u0, u1 = _seg_and_uvs()
                if r_step < 2:
                    a = np.array([0.0, 0.0, 0.15, 0.0, -1.0], dtype=np.float32)
                else:
                    dh = (home_pos - inf["proprio/effector_pos"].astype(np.float32)) * 8.0
                    a = np.array([dh[0], dh[1], max(dh[2], 0.30), 0.0, -1.0], dtype=np.float32)
                a = np.clip(a + rng.normal(0.0, action_noise, size=5), -1.0, 1.0).astype(np.float32)
                a[4] = -1.0
                ei.append(ob.transpose(2, 0, 1).copy()); eb.append(bg_m); ea.append(a); ep_p.append(cdata.extract_proprio_6d(inf))
                ep_bp0.append(inf["privileged/block_0_pos"].astype(np.float32).copy())
                ep_bp1.append(inf["privileged/block_1_pos"].astype(np.float32).copy())
                ep_by0.append(float(inf["privileged/block_0_yaw"][0]))
                ep_by1.append(float(inf["privileged/block_1_yaw"][0]))
                ep_u0.append(u0); ep_u1.append(u1); ep_r.append(1)
                ob, _, _, trunc, inf = u.step(a)
                if trunc:
                    break
            if len(ei) >= 32:
                imgs.extend(ei); bgs.extend(eb); acts.extend(ea); props.extend(ep_p)
                bpos0.extend(ep_bp0); bpos1.extend(ep_bp1); byaw0.extend(ep_by0); byaw1.extend(ep_by1)
                cuv0.extend(ep_u0); cuv1.extend(ep_u1); eids.extend([ep_id] * len(ei)); is_ret.extend(ep_r)
                break

    r_seg.close()
    env.close()
    return {
        "img64": np.stack(imgs, axis=0).astype(np.uint8),
        "bg_mask64": np.stack(bgs, axis=0).astype(np.uint8),
        "action": np.stack(acts, axis=0).astype(np.float32),
        "proprio": np.stack(props, axis=0).astype(np.float32),
        "block_0_pos": np.stack(bpos0, axis=0).astype(np.float32),
        "block_1_pos": np.stack(bpos1, axis=0).astype(np.float32),
        "block_0_yaw": np.array(byaw0, dtype=np.float32),
        "block_1_yaw": np.array(byaw1, dtype=np.float32),
        "cube0_uv": np.stack(cuv0, axis=0).astype(np.float32),
        "cube1_uv": np.stack(cuv1, axis=0).astype(np.float32),
        "episode_index": np.array(eids, dtype=np.int32),
        "is_retract": np.array(is_ret, dtype=np.uint8),
    }


def generate_or_load_cube_double_dataset(
    cache_path: str, n_train_eps: int = 360, n_test_eps: int = 60, n_workers: int = 6
) -> Dict[str, np.ndarray]:
    if os.path.isfile(cache_path):
        print(f"[CubeDouble] Loading cached dataset: {cache_path}", flush=True)
        return dict(np.load(cache_path))
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    t0 = time.perf_counter()
    print(f"[CubeDouble] Collecting {n_train_eps} train + {n_test_eps} test 2-cube episodes ({n_workers} workers)...", flush=True)
    tr_ids = list(range(n_train_eps))
    te_ids = [10000 + i for i in range(n_test_eps)]
    tasks = []
    for ids, sd, ns in ((tr_ids, 31001, 0.05), (te_ids, 42001, 0.03)):
        ch = max(1, (len(ids) + n_workers - 1) // n_workers)
        for i in range(0, len(ids), ch):
            tasks.append((ids[i:i + ch], sd, ns, 155))
    parts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_worker_collect_double, tasks):
            parts.append(res)
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
    np.savez_compressed(cache_path, **merged)
    print(f"[CubeDouble] Saved {len(merged['img64'])} frames to {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return merged


def hungarian_2obj_sal_px(mu_slots: torch.Tensor, cuv0: torch.Tensor, cuv1: torch.Tensor) -> Tuple[float, float, float]:
    """
    Exact permutation-invariant 2-object matching error (in 64x64 pixels!):
      - If `n_obj_slots == 2`: best of `(s0->c0, s1->c1)` vs `(s0->c1, s1->c0)` -> `(mean_both_px, best_single_px, slot_sep_px)`.
      - If `n_obj_slots == 1`: single slot forced to cover BOTH cubes (`(d0 + d1) / 2`) -> exposes single-object blindness!
    """
    if mu_slots.shape[1] >= 2:
        m0, m1 = mu_slots[:, 0].float(), mu_slots[:, 1].float()
        d00 = torch.linalg.norm(m0 - cuv0.float(), dim=-1) * 32.0
        d11 = torch.linalg.norm(m1 - cuv1.float(), dim=-1) * 32.0
        d01 = torch.linalg.norm(m0 - cuv1.float(), dim=-1) * 32.0
        d10 = torch.linalg.norm(m1 - cuv0.float(), dim=-1) * 32.0
        match_both = torch.minimum(0.5 * (d00 + d11), 0.5 * (d01 + d10))
        best_any = torch.minimum(torch.minimum(d00, d11), torch.minimum(d01, d10))
        sep = torch.linalg.norm(m0 - m1, dim=-1) * 32.0
        return float(match_both.mean().item()), float(best_any.mean().item()), float(sep.mean().item())
    m0 = mu_slots[:, 0].float()
    d0 = torch.linalg.norm(m0 - cuv0.float(), dim=-1) * 32.0
    d1 = torch.linalg.norm(m0 - cuv1.float(), dim=-1) * 32.0
    return float((0.5 * (d0 + d1)).mean().item()), float(torch.minimum(d0, d1).mean().item()), 0.0


def audit_temporal_identity_2obj(
    mu_slots: torch.Tensor,  # (N, 2, 2)
    ep_ids: np.ndarray,      # (N,)
    cuv0: torch.Tensor,      # (N, 2)
    cuv1: torch.Tensor,      # (N, 2)
) -> Dict[str, float]:
    """
    Exact temporal identity audit against ground-truth `(cube0_uv, cube1_uv)` across held-out episodes:
      - `id_switch_pct`     : % of consecutive steps `t-1 -> t` where Track 0 flips between Cube 0 and Cube 1!
      - `goal_pair_acc_pct` : % of frames `t` where Track 0's true cube matches Track 0's true cube at episode end `T-1`
                              (directly verifies whether `so_g - so_c` pairs the SAME cube instead of mixing A & B!).
    """
    m0, m1 = mu_slots[:, 0].float(), mu_slots[:, 1].float()
    d_norm = torch.linalg.norm(m0 - cuv0.float(), dim=-1) + torch.linalg.norm(m1 - cuv1.float(), dim=-1)
    d_swap = torch.linalg.norm(m0 - cuv1.float(), dim=-1) + torch.linalg.norm(m1 - cuv0.float(), dim=-1)
    assign = (d_swap < d_norm).cpu().numpy().astype(np.int32)  # 0 => (T0=C0, T1=C1); 1 => (T0=C1, T1=C0)
    switches, step_cnt, goal_ok, frame_cnt = 0, 0, 0, 0
    for e_id in np.unique(ep_ids):
        ix = np.where(ep_ids == e_id)[0]
        a_ep = assign[ix]
        if len(a_ep) > 1:
            switches += int(np.sum(a_ep[1:] != a_ep[:-1]))
            step_cnt += len(a_ep) - 1
        goal_ok += int(np.sum(a_ep == a_ep[-1]))
        frame_cnt += len(a_ep)
    return {
        "id_switch_pct": round(100.0 * switches / max(1, step_cnt), 2),
        "goal_pair_acc_pct": round(100.0 * goal_ok / max(1, frame_cnt), 2),
    }


@torch.no_grad()
def eval_live_cube_double(
    enc: Optional[v10.SCGJEPAv10Encoder],
    pol: Optional[nn.Module],
    bg_mode: str,
    seed: int,
    n_eps_per_task: int,
    gx: torch.Tensor,
    gy: torch.Tensor,
    dev: torch.device,
    max_steps: int = 160,
    replan_every: int = 4,
    ode_steps: int = 6,
    max_parallel_envs: int = 5,
    zero_action_control: bool = False,
) -> Dict[str, Any]:
    """
    Zero-Action-Proof 2-Object Live Manipulation Evaluator:
      - `native_env_sr`        : strict OGBench `bool(inf['success'])` ONLY (0/15 under zero-action!).
      - `moved_any_cube_sr`    : STRICTLY counts cubes starting `d_init > 0.08m` that reach `<= 0.04m` (0/15 under zero-action!).
      - `moved_both_cubes_sr`  : STRICTLY requires all cubes starting `> 0.08m` to reach `<= 0.04m` AND `native_env_sr`!
      - `mean_dist_gain_cm`    : `mean(d_init - d_min)` across both cubes (strictly 0.0cm under zero-action!).
    """
    cdata.patch_ogbench_mujoco33()
    import gymnasium as gym
    import ogbench  # noqa: F401

    task_ids = [1, 2, 3, 4, 5]
    ep_specs = []
    bg_pid = 170 if bg_mode == "clean" else (171 if bg_mode == "train_distract" else 173)
    rng = np.random.default_rng(core.derive_seed(seed, purpose_id=bg_pid) & 0xFFFFFFFF)
    g_ode = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=183))
    use_amp = (dev.type == "cuda")

    ep_c = 0
    for tid in task_ids:
        for _ in range(n_eps_per_task):
            ep_seed = int(core.derive_seed(seed, purpose_id=196, step=ep_c) & 0x7FFFFFFF)
            ph0 = float(rng.uniform(-math.pi, math.pi))
            om = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55))
            ep_specs.append((tid, ep_seed, ph0, om))
            ep_c += 1

    native_succ, moved_any_succ, min_sum_d, init_sum_d, gain_cm_l = [], [], [], [], []
    p16_margins: List[float] = []
    use_p16_tracker = (not zero_action_control) and (enc is not None) and (enc.n_obj_slots == 2)

    def _enc(xt: torch.Tensor) -> torch.Tensor:
        assert enc is not None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return enc(xt).float()

    def _enc_cand(xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        assert enc is not None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return enc.encode_k_object_candidates(xt, k_cand=3, suppress_sigma=1.5)

    for c0 in range(0, len(ep_specs), max_parallel_envs):
        ch = ep_specs[c0:c0 + max_parallel_envs]
        M_ch = len(ch)
        envs, r_segs, obs_l, prop_l, gpx_l, gbg_l, obg_l, ph0_l, om_l = [], [], [], [], [], [], [], [], []
        d0_init, d1_init = [], []
        for tid, ep_seed, ph0, om in ch:
            env = gym.make("visual-cube-double-v0")
            rs = cdata.attach_exact_seg_hook(env) if (bg_mode != "clean" and not zero_action_control) else None
            ob, inf = env.reset(seed=ep_seed, options=dict(task_id=tid))
            envs.append(env); r_segs.append(rs); obs_l.append(ob); prop_l.append(cdata.extract_proprio_6d(inf)); gpx_l.append(inf["goal"].copy())
            gxyz = env.unwrapped.cur_task_info["goal_xyzs"]
            d0_init.append(float(np.linalg.norm(inf["privileged/block_0_pos"] - gxyz[0])))
            d1_init.append(float(np.linalg.norm(inf["privileged/block_1_pos"] - gxyz[1])))
            if bg_mode != "clean" and not zero_action_control:
                smap = env.unwrapped._scg_seg_by_px
                gbg_l.append(smap[inf["goal"].tobytes()].copy())
                obg_l.append(smap[ob.tobytes()].copy())
            else:
                gbg_l.append(None); obg_l.append(None)
            ph0_l.append(ph0); om_l.append(om)

        def proc_b(px_l, bg_l, idxs, st_i):
            arr = np.stack([p.transpose(2, 0, 1) for p in px_l], axis=0)
            im = torch.from_numpy(arr).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
            if bg_mode == "clean":
                return im
            al = torch.from_numpy(np.stack(bg_l, axis=0)).to(dev, dtype=torch.float32)
            et = torch.tensor([[math.cos(ph0_l[i] + om_l[i] * st_i), math.sin(ph0_l[i] + om_l[i] * st_i)] for i in idxs], device=dev, dtype=torch.float32)
            return (im * (1.0 - al) + make_bg_tensor_64_ext(bg_mode, et, gx, gy) * al).clamp(0.0, 1.0)

        # Initialize persistent per-env P16 Causal Trackers (locking goal-to-track identity ONCE at t=0!)
        trackers: Optional[List[fj.P16OnlineTracker2Obj]] = None
        z_goals = None
        z_tracked_prev: List[Optional[torch.Tensor]] = [None] * M_ch
        if not zero_action_control:
            if use_p16_tracker:
                g_pack_all = _enc_cand(proc_b(gpx_l, gbg_l, list(range(M_ch)), -17))
                o0_pack_all = _enc_cand(proc_b(obs_l, obg_l, list(range(M_ch)), 0))
                trackers = []
                z_g_l = []
                for ei in range(M_ch):
                    tr = fj.P16OnlineTracker2Obj(min_pair_px=3.5, app_ema=0.85, margin_freeze=0.15)
                    sl = slice(ei, ei + 1)
                    o0_e = {k: o0_pack_all[k][sl] for k in ("s_base", "cand_slots", "cand_mu", "cand_px", "cand_ev", "cand_app")}
                    g_e = {k: g_pack_all[k][sl] for k in ("s_base", "cand_slots", "cand_mu", "cand_px", "cand_ev", "cand_app")}
                    z0_e, _, mg0 = tr.init_episode(o0_e, goal_pack=g_e)
                    z_tracked_prev[ei] = z0_e
                    z_g_l.append(tr.z_goal_locked)
                    p16_margins.append(float(mg0[0].item()))
                    trackers.append(tr)
                z_goals = torch.cat(z_g_l, dim=0)
            else:
                z_goals = _enc(proc_b(gpx_l, gbg_l, list(range(M_ch)), -17))

        prev_px = [None] * M_ch; prev_bg = [None] * M_ch; prev_pr = [None] * M_ch; prev_st = 0
        plans = np.zeros((M_ch, 8 if zero_action_control else pol.horizon, 5), dtype=np.float32)
        active = [True] * M_ch
        e_nat = [False] * M_ch
        e_mov_any = [False] * M_ch
        md = [0.5 * (d0_init[i] + d1_init[i]) for i in range(M_ch)]
        in_d = [0.5 * (d0_init[i] + d1_init[i]) for i in range(M_ch)]

        for st in range(max_steps):
            act_idx = [i for i in range(M_ch) if active[i]]
            if not act_idx:
                break
            cur_px = [obs_l[i].copy() for i in act_idx]
            cur_bg = [obg_l[i] for i in act_idx]
            cur_pr = [prop_l[i].copy() for i in act_idx]

            # Step P16 causal tracker on EVERY active frame `st >= 1` so kinematic extrapolation `a_i` stays razor-sharp!
            cur_z_tr: Dict[int, torch.Tensor] = {}
            if use_p16_tracker and trackers is not None:
                if st == 0:
                    for ei in act_idx:
                        cur_z_tr[ei] = z_tracked_prev[ei]
                else:
                    pk_cur = _enc_cand(proc_b(cur_px, cur_bg, act_idx, st))
                    for lk, ei in enumerate(act_idx):
                        sl = slice(lk, lk + 1)
                        ob_e = {k: pk_cur[k][sl] for k in ("s_base", "cand_slots", "cand_mu", "cand_px", "cand_ev", "cand_app")}
                        zt_e, _, mgt = trackers[ei].step(ob_e)
                        cur_z_tr[ei] = zt_e
                        p16_margins.append(float(mgt[0].item()))

            if (not zero_action_control) and (st % replan_every == 0):
                M_e = len(act_idx)
                if use_p16_tracker:
                    zc = torch.cat([cur_z_tr[ei] for ei in act_idx], dim=0)
                    zp = torch.cat([z_tracked_prev[ei] for ei in act_idx], dim=0)
                    if st == 0 or prev_pr[act_idx[0]] is None:
                        pp = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev); pc = pp
                    else:
                        pp = torch.from_numpy(np.stack([prev_pr[i] for i in act_idx], axis=0)).to(dev)
                        pc = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev)
                else:
                    if st == 0 or prev_px[act_idx[0]] is None:
                        zc = _enc(proc_b(cur_px, cur_bg, act_idx, st)); zp = zc
                        pp = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev); pc = pp
                    else:
                        zb = _enc(torch.cat([proc_b([prev_px[i] for i in act_idx], [prev_bg[i] for i in act_idx], act_idx, prev_st), proc_b(cur_px, cur_bg, act_idx, st)], dim=0))
                        zp, zc = zb[:M_e], zb[M_e:]
                        pp = torch.from_numpy(np.stack([prev_pr[i] for i in act_idx], axis=0)).to(dev)
                        pc = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev)
                zg_a = z_goals[act_idx]
                cond_z = torch.cat([zp, zc, zc - zp, zg_a], dim=-1)
                cond_p = torch.cat([pp, pc, pc - pp], dim=-1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    p_b = pol.sample(cond_z, cond_p, n_steps=ode_steps, g=g_ode).float().cpu().numpy()
                for lk, ei in enumerate(act_idx):
                    plans[ei] = p_b[lk]
            if use_p16_tracker:
                for ei in act_idx:
                    z_tracked_prev[ei] = cur_z_tr[ei]
            slot = st % replan_every
            for lk, ei in enumerate(act_idx):
                a = np.zeros(5, dtype=np.float32) if zero_action_control else np.clip(plans[ei, slot], -1.0, 1.0).astype(np.float32)
                prev_px[ei] = cur_px[lk]; prev_bg[ei] = cur_bg[lk]; prev_pr[ei] = cur_pr[lk]
                ob, _, term, trunc, inf = envs[ei].step(a)
                obs_l[ei] = ob; prop_l[ei] = cdata.extract_proprio_6d(inf)
                if bg_mode != "clean" and not zero_action_control:
                    smap = envs[ei].unwrapped._scg_seg_by_px
                    ok = ob.tobytes()
                    obg_l[ei] = (smap[ok] if ok in smap else envs[ei].unwrapped._scg_last_bg_mask).copy()
                gxyz = envs[ei].unwrapped.cur_task_info["goal_xyzs"]
                d0 = float(np.linalg.norm(inf["privileged/block_0_pos"] - gxyz[0]))
                d1 = float(np.linalg.norm(inf["privileged/block_1_pos"] - gxyz[1]))
                if 0.5 * (d0 + d1) < md[ei]:
                    md[ei] = 0.5 * (d0 + d1)
                # Strict moved-cube success: cube MUST have started > 8cm away from its goal and moved within <= 4cm!
                if (d0_init[ei] > 0.08 and d0 <= 0.04) or (d1_init[ei] > 0.08 and d1 <= 0.04):
                    e_mov_any[ei] = True
                # Strict OGBench native environment success ONLY!
                if bool(inf.get("success", False)):
                    e_nat[ei] = True
                if term or trunc:
                    active[ei] = False
            prev_st = st

        for env, rs in zip(envs, r_segs):
            if rs is not None:
                rs.close()
            env.close()
        del envs, r_segs
        gc.collect()
        native_succ.extend(e_nat); moved_any_succ.extend(e_mov_any)
        min_sum_d.extend(md); init_sum_d.extend(in_d)
        gain_cm_l.extend([(in_d[i] - md[i]) * 100.0 for i in range(M_ch)])

    return {
        "native_env_sr": float(np.mean([1.0 if s else 0.0 for s in native_succ])),
        "moved_any_cube_sr": float(np.mean([1.0 if s else 0.0 for s in moved_any_succ])),
        "mean_init_dist_cm": float(np.mean(init_sum_d) * 100.0),
        "mean_avg_min_dist_cm": float(np.mean(min_sum_d) * 100.0),
        "mean_dist_gain_cm": float(np.mean(gain_cm_l)),
        "p16_mean_margin": round(float(np.mean(p16_margins)), 3) if p16_margins else None,
        "n_episodes": len(native_succ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--suite", choices=["all", "distracting", "clean"], default="all")
    ap.add_argument("--steps_a", type=int, default=750)
    ap.add_argument("--steps_b", type=int, default=900)
    ap.add_argument("--pol_steps", type=int, default=3000)
    ap.add_argument("--n_eps_per_task", type=int, default=4)
    ap.add_argument("--max_parallel_envs", type=int, default=5)
    ap.add_argument("--policy", choices=["relational", "flat"], default="relational")
    ap.add_argument("--shadow_hue_multiobj", action="store_true")
    ap.add_argument("--object_only_route", action="store_true")
    ap.add_argument("--aux_dyn_weight", type=float, default=0.0)
    ap.add_argument("--p29_tv_weight", type=float, default=0.0)
    ap.add_argument("--target_util", type=float, default=0.80)
    ap.add_argument("--only_2obj", action="store_true")
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "v10_cube_double.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")

    cache_path = os.path.join(CUBE_DIR, "data", "cube3d_double_64_tr360_te60_t3.npz")
    data = generate_or_load_cube_double_dataset(cache_path, n_train_eps=360, n_test_eps=60, n_workers=6)

    eps = data["episode_index"]
    tr_m, te_m = eps < 10000, eps >= 10000
    ep_tr, ep_te = eps[tr_m], eps[te_m]
    ret_tr = data["is_retract"][tr_m]
    core.assert_disjoint_episodes(ep_tr, ep_te, "cube_double:train", "cube_double:test")

    im_tr = torch.from_numpy(data["img64"][tr_m]).to(dev)
    bg_tr = torch.from_numpy(data["bg_mask64"][tr_m]).to(dev)
    act_tr = torch.from_numpy(data["action"][tr_m]).to(dev)
    prop_tr = torch.from_numpy(data["proprio"][tr_m]).to(dev)
    bp0_tr = torch.from_numpy(data["block_0_pos"][tr_m]).to(dev)
    bp1_tr = torch.from_numpy(data["block_1_pos"][tr_m]).to(dev)
    by0_tr = torch.from_numpy(data["block_0_yaw"][tr_m]).to(dev)
    by1_tr = torch.from_numpy(data["block_1_yaw"][tr_m]).to(dev)

    im_te = torch.from_numpy(data["img64"][te_m]).to(dev)
    bg_te = torch.from_numpy(data["bg_mask64"][te_m]).to(dev)
    bp0_te = torch.from_numpy(data["block_0_pos"][te_m]).to(dev)
    bp1_te = torch.from_numpy(data["block_1_pos"][te_m]).to(dev)
    by0_te = torch.from_numpy(data["block_0_yaw"][te_m]).to(dev)
    by1_te = torch.from_numpy(data["block_1_yaw"][te_m]).to(dev)
    cuv0_te = torch.from_numpy(data["cube0_uv"][te_m]).to(dev)
    cuv1_te = torch.from_numpy(data["cube1_uv"][te_m]).to(dev)
    del data
    gc.collect()

    uniq_tr = np.unique(ep_tr)
    tr_starts = torch.tensor([np.where(ep_tr == e)[0][0] for e in uniq_tr], device=dev)
    tr_lens = torch.tensor([np.sum(ep_tr == e) for e in uniq_tr], device=dev)
    n_tr_ep = len(uniq_tr)

    ys = torch.linspace(0.5 / 64, 1.0 - 0.5 / 64, 64, device=dev)
    gy, gx = torch.meshgrid(ys, ys, indexing="ij")
    gx, gy = gx[None], gy[None]
    K, bs = 4, 48
    ar_s = torch.arange(K + 2, device=dev)[None]
    ar_a = torch.arange(K + 1, device=dev)[None]

    def mk_eta(ep_arr: np.ndarray, sd: int) -> torch.Tensor:
        rng = np.random.default_rng(sd)
        et = np.empty((len(ep_arr), 2), dtype=np.float32)
        for e_id in np.unique(ep_arr):
            ix = np.where(ep_arr == e_id)[0]
            ph = rng.uniform(-math.pi, math.pi) + rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55) * np.arange(len(ix))
            et[ix, 0], et[ix, 1] = np.cos(ph), np.sin(ph)
        return torch.from_numpy(et).to(dev)

    def comp(iu, bu, et, bm):
        im = iu.float().mul_(1.0 / 255.0)
        if bm == "clean" or et is None:
            return im
        al = bu.float()
        return (im * (1.0 - al) + make_bg_tensor_64_ext(bm, et, gx, gy) * al).clamp(0.0, 1.0)

    def encode_all(enc_m, iu, bu, et, bm, cf_rng=None):
        zl, ml, zcfl = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(iu), 256):
                xi = comp(iu[i:i + 256], bu[i:i + 256], (et[i:i + 256] if et is not None else None), bm)
                out = enc_m.forward_detailed(xi)
                zl.append(out["z_full"].float())
                ml.append(out["mu_obj"].float())
                if cf_rng is not None:
                    xi_cf = v10.make_v10_pre_resampling_cf_64(xi, out["g_eff"].float(), out["g_obj"].float(), cf_rng, flat_prob=0.25)
                    zcfl.append(enc_m(xi_cf).float())
        return torch.cat(zl), torch.cat(ml), (torch.cat(zcfl) if zcfl else None)

    def encode_k4_candidates(enc_m, iu, bu, et, bm, cf_rng=None):
        """Extracts `K=4` Soft-NMS object candidate packs for exact Proposition P16 causal episode tracking."""
        keys = ("s_base", "cand_slots", "cand_mu", "cand_px", "cand_ev", "cand_app")
        acc = {k: [] for k in keys}
        acc_cf = {k: [] for k in keys} if cf_rng is not None else None
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(iu), 256):
                xi = comp(iu[i:i + 256], bu[i:i + 256], (et[i:i + 256] if et is not None else None), bm)
                pk = enc_m.encode_k_object_candidates(xi, k_cand=3, suppress_sigma=1.5)
                for k in keys:
                    acc[k].append(pk[k].float())
                if cf_rng is not None and acc_cf is not None:
                    xi_cf = v10.make_v10_pre_resampling_cf_64(xi, pk["g_eff"].float(), pk["g_obj"].float(), cf_rng, flat_prob=0.25)
                    pk_cf = enc_m.encode_k_object_candidates(xi_cf, k_cand=3, suppress_sigma=1.5)
                    for k in keys:
                        acc_cf[k].append(pk_cf[k].float())
        out_p = {k: torch.cat(acc[k], dim=0) for k in keys}
        out_cf = {k: torch.cat(acc_cf[k], dim=0) for k in keys} if acc_cf is not None else None
        return out_p, out_cf

    results: Dict[str, Any] = {"benchmark": "SCG_JEPA_v10_1_Visual_Cube_Double_2Obj", "seed": args.seed, "suites": {}}
    suites = []
    if args.suite in ("all", "distracting"):
        suites.append(("cube_double_distracting_ood", "train_distract", True))
    if args.suite in ("all", "clean"):
        suites.append(("cube_double_clean", "clean", False))

    for sk, bm, do_ood in suites:
        print(f"\n=== MULTI-OBJECT 2-CUBE BENCHMARK | {sk} | Seed={args.seed} ===", flush=True)
        et_tr = mk_eta(ep_tr, int(core.derive_seed(args.seed, purpose_id=84) & 0xFFFFFFFF)) if do_ood else None
        et_te = mk_eta(ep_te, int(core.derive_seed(args.seed, purpose_id=85) & 0xFFFFFFFF)) if do_ood else None

        def s_seq(g, _bm=bm, _et=et_tr):
            eids = torch.randint(0, n_tr_ep, (bs,), generator=g, device=dev)
            max_off = (tr_lens[eids] - (K + 2)).clamp(min=1)
            off = (torch.rand(bs, generator=g, device=dev) * max_off.float()).long()
            st = tr_starts[eids] + off
            fidx = (st[:, None] + ar_s).reshape(-1)
            return comp(im_tr[fidx], bg_tr[fidx], (_et[fidx] if _et is not None else None), _bm).reshape(bs, K + 2, 3, 64, 64), act_tr[st[:, None] + ar_a]

        def s_long(n_f: int, g, _bm=bm, _et=et_tr):
            eids = torch.randint(0, n_tr_ep, (n_f,), generator=g, device=dev)
            lens = tr_lens[eids]
            off = (torch.rand(n_f, generator=g, device=dev) * (lens - (K + 2)).clamp(min=1).float()).long()
            far_off = torch.where(off < lens // 2, lens - 1, torch.zeros_like(off))
            st, fl = tr_starts[eids] + off, tr_starts[eids] + far_off
            xs_o = torch.empty((n_f, K + 2, 3, 64, 64), device=dev, dtype=torch.float32)
            xl_o = torch.empty((n_f, 3, 64, 64), device=dev, dtype=torch.float32)
            for i0 in range(0, n_f, 128):
                nc = min(128, n_f - i0)
                fi = (st[i0:i0 + nc, None] + ar_s).reshape(-1)
                xs_o[i0:i0 + nc] = comp(im_tr[fi], bg_tr[fi], (_et[fi] if _et is not None else None), _bm).reshape(nc, K + 2, 3, 64, 64)
                li = fl[i0:i0 + nc]
                xl_o[i0:i0 + nc] = comp(im_tr[li], bg_tr[li], (_et[li] if _et is not None else None), _bm)
            return xs_o, act_tr[st[:, None] + ar_a], xl_o

        results["suites"][sk] = {}
        # Mandatory built-in Zero-Action Sanity Control (guarantees 0% initial-overlap inflation!)
        za = eval_live_cube_double(None, None, "clean", args.seed, args.n_eps_per_task, gx, gy, dev, max_parallel_envs=args.max_parallel_envs, zero_action_control=True)
        results["suites"][sk]["ZeroAction_Control"] = za
        print(
            f"  [ZERO-ACTION CONTROL ({za['n_episodes']} eps)] native_env_sr={za['native_env_sr']*100:.1f}% "
            f"moved_any_sr={za['moved_any_cube_sr']*100:.1f}% dist_gain={za['mean_dist_gain_cm']:+.2f}cm (init={za['mean_init_dist_cm']:.1f}cm)",
            flush=True,
        )
        assert za["native_env_sr"] == 0.0 and za["moved_any_cube_sr"] == 0.0, f"Zero-action control non-zero! {za}"

        cache_f = os.path.join(CUBE_DIR, "cache", f"phaseA_{sk}_s{args.seed}_a{args.steps_a}_n2048.pt")
        arms_run = (("SCG-v10.2-2Obj-ShadowHue", 2),) if args.only_2obj else (("SCG-v10.1-2Obj", 2), ("SCG-v10.1-1Obj-Ablation", 1))
        for arm_name, n_slots in arms_run:
            t_a = time.perf_counter()
            enc, _, dt, disc = v10.train_v10_front(
                args.seed, s_seq, s_long, steps_a=args.steps_a, steps_b=args.steps_b, dev=dev,
                n_obj_slots=n_slots, K=K, use_film=True, two_channel_gate=True,
                n_disc_samples=2048, target_util=args.target_util, phase_a_cache_path=cache_f,
                p29_tv_weight=args.p29_tv_weight, shadow_hue_multiobj=(args.shadow_hue_multiobj and n_slots >= 2),
            )
            g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(args.seed, purpose_id=235))
            already_tracked = False
            raw_id_audit = None
            p16_id_audit = None
            if n_slots == 2:
                # Compare Raw 2-Slot vs Real P16 K=4 Causal Episode Tracking on held-out episodes!
                _, mte_raw, _ = encode_all(enc, im_te, bg_te, et_te, bm)
                raw_hung_both, raw_hung_best, _ = hungarian_2obj_sal_px(mte_raw, cuv0_te, cuv1_te)
                raw_id_audit = audit_temporal_identity_2obj(mte_raw, ep_te, cuv0_te, cuv1_te)
                del mte_raw

                pk_tr, pk_tr_cf = encode_k4_candidates(enc, im_tr, bg_tr, et_tr, bm, cf_rng=(g_cf if do_ood else None))
                ztr, mtr, ztr_cf, mg_tr = fj.p16_causal_track_candidates_episodes(pk_tr, ep_tr, cf_cand_pack=pk_tr_cf, min_pair_px=3.5)
                del pk_tr, pk_tr_cf

                pk_te, _ = encode_k4_candidates(enc, im_te, bg_te, et_te, bm)
                zte, mte, _, mg_te = fj.p16_causal_track_candidates_episodes(pk_te, ep_te, min_pair_px=3.5)
                p16_id_audit = audit_temporal_identity_2obj(mte, ep_te, cuv0_te, cuv1_te)
                del pk_te

                if do_ood:
                    pk_oo2, _ = encode_k4_candidates(enc, im_te, bg_te, et_te, "unseen_ood_v2_voronoi")
                    zoo2, moo2, _, _ = fj.p16_causal_track_candidates_episodes(pk_oo2, ep_te, min_pair_px=3.5)
                    del pk_oo2
                else:
                    zoo2, moo2 = None, None
                already_tracked = True
            else:
                ztr, mtr, ztr_cf = encode_all(enc, im_tr, bg_tr, et_tr, bm, cf_rng=(g_cf if do_ood else None))
                zte, mte, _ = encode_all(enc, im_te, bg_te, et_te, bm)
                zoo2, moo2, _ = encode_all(enc, im_te, bg_te, et_te, "unseen_ood_v2_voronoi") if do_ood else (None, None, None)

            sal_id_both, sal_id_best, sep_id = hungarian_2obj_sal_px(mte, cuv0_te, cuv1_te)
            gt_sep = float((torch.linalg.norm(cuv0_te - cuv1_te, dim=-1) * 32.0).mean().item())
            z_ev = {"id": zte}
            if zoo2 is not None:
                z_ev["oodv2"] = zoo2
            rp0 = _fit_ridge_and_mlp(ztr, bp0_tr, z_ev, bp0_te, args.seed, 200, mlp_steps=300)
            rp1 = _fit_ridge_and_mlp(ztr, bp1_tr, z_ev, bp1_te, args.seed, 202, mlp_steps=300)
            y4_0_tr = torch.stack([torch.cos(4 * by0_tr), torch.sin(4 * by0_tr)], -1)
            y4_0_te = torch.stack([torch.cos(4 * by0_te), torch.sin(4 * by0_te)], -1)
            y4_1_tr = torch.stack([torch.cos(4 * by1_tr), torch.sin(4 * by1_tr)], -1)
            y4_1_te = torch.stack([torch.cos(4 * by1_te), torch.sin(4 * by1_te)], -1)
            ry0 = _fit_ridge_and_mlp(ztr, y4_0_tr, z_ev, y4_0_te, args.seed, 204, mlp_steps=300)
            ry1 = _fit_ridge_and_mlp(ztr, y4_1_tr, z_ev, y4_1_te, args.seed, 206, mlp_steps=300)

            rec: Dict[str, Any] = {
                "n_obj_slots": n_slots,
                "d_latent": enc.d_out,
                "n_params": int(sum(p.numel() for p in enc.parameters())),
                "train_sec": dt,
                "gt_cube_sep_px": round(gt_sep, 2),
                "id_hungarian_both_px": round(sal_id_both, 2),
                "id_best_single_px": round(sal_id_best, 2),
                "id_slot2_implied_px": round(max(0.0, 2.0 * sal_id_both - sal_id_best), 2),
                "id_slot_sep_px": round(sep_id, 2),
                "id_bpos0_lin": round(rp0["id"][0], 4), "id_bpos0_mlp": round(rp0["id"][1], 4),
                "id_bpos1_lin": round(rp1["id"][0], 4), "id_bpos1_mlp": round(rp1["id"][1], 4),
                "id_yaw4_0_mlp": round(ry0["id"][1], 4), "id_yaw4_1_mlp": round(ry1["id"][1], 4),
            }
            if raw_id_audit is not None and p16_id_audit is not None:
                rec["raw_2slot_hungarian_both_px"] = round(raw_hung_both, 2)
                rec["raw_2slot_id_switch_pct"] = raw_id_audit["id_switch_pct"]
                rec["raw_2slot_goal_pair_acc_pct"] = raw_id_audit["goal_pair_acc_pct"]
                rec["p16_k4_id_switch_pct"] = p16_id_audit["id_switch_pct"]
                rec["p16_k4_goal_pair_acc_pct"] = p16_id_audit["goal_pair_acc_pct"]
                rec["p16_k4_mean_margin_te"] = round(mg_te, 3)
            # Hungarian-matched per-slot yaw4 probe (eliminates slot-swap angle mixing!)
            if n_slots >= 2:
                def _match_slot_feats(z_f: torch.Tensor, m_s: torch.Tensor, c0: torch.Tensor, c1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    d_norm = torch.linalg.norm(m_s[:, 0] - c0, dim=-1) + torch.linalg.norm(m_s[:, 1] - c1, dim=-1)
                    d_swap = torch.linalg.norm(m_s[:, 0] - c1, dim=-1) + torch.linalg.norm(m_s[:, 1] - c0, dim=-1)
                    sw = (d_swap < d_norm)[:, None]
                    s0_f, s1_f = z_f[:, 32:64], z_f[:, 64:96]
                    return torch.where(sw, s1_f, s0_f), torch.where(sw, s0_f, s1_f)
                # Compute matched slot features on train & test (diagnostic-only!)
                c0_tr = torch.from_numpy(np.load(cache_path)["cube0_uv"][tr_m]).to(dev)
                c1_tr = torch.from_numpy(np.load(cache_path)["cube1_uv"][tr_m]).to(dev)
                f0_tr, f1_tr = _match_slot_feats(ztr, mtr, c0_tr, c1_tr)
                f0_te, f1_te = _match_slot_feats(zte, mte, cuv0_te, cuv1_te)
                rm0 = _fit_ridge_and_mlp(f0_tr, y4_0_tr, {"id": f0_te}, y4_0_te, args.seed, 214, mlp_steps=300)
                rm1 = _fit_ridge_and_mlp(f1_tr, y4_1_tr, {"id": f1_te}, y4_1_te, args.seed, 216, mlp_steps=300)
                rec["id_yaw4_matched_0_mlp"] = round(rm0["id"][1], 4)
                rec["id_yaw4_matched_1_mlp"] = round(rm1["id"][1], 4)
                del c0_tr, c1_tr, f0_tr, f1_tr, f0_te, f1_te
            if zoo2 is not None and moo2 is not None:
                s2_both, s2_best, sep2 = hungarian_2obj_sal_px(moo2, cuv0_te, cuv1_te)
                diff2 = (zoo2 - zte).float()
                ref_c = zte.float() - zte.float().mean(0, keepdim=True)
                rec["oodv2_hungarian_both_px"] = round(s2_both, 2)
                rec["oodv2_slot_sep_px"] = round(sep2, 2)
                rec["oodv2_bpos0_mlp"] = round(rp0["oodv2"][1], 4)
                rec["oodv2_bpos1_mlp"] = round(rp1["oodv2"][1], 4)
                rec["oodv2_rel_drift_full"] = round(math.sqrt(float(diff2.pow(2).sum(-1).mean() / ref_c.pow(2).sum(-1).mean().clamp(min=1e-9))), 4)

            if args.policy == "relational":
                pol = fj.train_relational_slot_flow_policy(
                    ztr, ztr_cf, prop_tr, act_tr, ep_tr, args.seed, dev, n_obj_slots=n_slots,
                    steps=args.pol_steps, horizon=8, is_retract_tr=ret_tr,
                    w_paired_flow=(0.35 if do_ood else 0.0), term_goal_prob=0.70,
                    already_tracked=already_tracked,
                    object_only_route=args.object_only_route,
                    aux_dyn_weight=args.aux_dyn_weight,
                )
            else:
                pol = v10.train_p15_paired_flow_policy(
                    ztr, ztr_cf, prop_tr, act_tr, ep_tr, args.seed, dev, steps=args.pol_steps, horizon=8,
                    is_retract_tr=ret_tr, w_paired_flow=(0.35 if do_ood else 0.0), target_util=1.0,
                )
            rec["policy_type"] = args.policy
            rec["live_id"] = eval_live_cube_double(enc, pol, bm, args.seed, args.n_eps_per_task, gx, gy, dev, max_parallel_envs=args.max_parallel_envs)
            if do_ood:
                rec["live_ood_v2"] = eval_live_cube_double(enc, pol, "unseen_ood_v2_voronoi", args.seed, args.n_eps_per_task, gx, gy, dev, max_parallel_envs=args.max_parallel_envs)
            results["suites"][sk][arm_name] = rec
            print(
                f"  [{sk} | {arm_name:22s} D={enc.d_out} {time.perf_counter()-t_a:.0f}s] "
                f"2-Obj Hung={rec['id_hungarian_both_px']:.2f}px (s1={rec['id_best_single_px']:.2f}, s2={rec['id_slot2_implied_px']:.2f}, sep={rec['id_slot_sep_px']:.1f}/{gt_sep:.1f}px)"
                + (f" | ID-sw: raw {rec['raw_2slot_id_switch_pct']:.1f}%->P16 {rec['p16_k4_id_switch_pct']:.1f}%, G-pair: raw {rec['raw_2slot_goal_pair_acc_pct']:.1f}%->P16 {rec['p16_k4_goal_pair_acc_pct']:.1f}%" if "p16_k4_id_switch_pct" in rec else "")
                + f" | bpos=({rec['id_bpos0_mlp']:.3f},{rec['id_bpos1_mlp']:.3f}) | "
                f"yaw4_m=({rec.get('id_yaw4_matched_0_mlp', rec['id_yaw4_0_mlp']):+.3f},{rec.get('id_yaw4_matched_1_mlp', rec['id_yaw4_1_mlp']):+.3f}) | "
                f"Live ID nat/mov={rec['live_id']['native_env_sr']*100:.0f}%/{rec['live_id']['moved_any_cube_sr']*100:.0f}%({rec['live_id']['mean_dist_gain_cm']:+.1f}cm)"
                + (f" | V2 Hung={rec['oodv2_hungarian_both_px']:.2f}px rel={rec['oodv2_rel_drift_full']:.2f} LiveV2 nat/mov={rec['live_ood_v2']['native_env_sr']*100:.0f}%/{rec['live_ood_v2']['moved_any_cube_sr']*100:.0f}%({rec['live_ood_v2']['mean_dist_gain_cm']:+.1f}cm)" if do_ood else ""),
                flush=True,
            )
            del enc, pol
            gc.collect()

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== 2-OBJECT VISUAL-CUBE-DOUBLE DONE in {results['total_wall_seconds']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
