"""
Phase-1B GPU Hard Go/No-Go Gate (`paper3_cube3d/exp_v10_phase1_gate.py`)
========================================================================
Evaluates unified Zero-BN `SCG-JEPA v10.1` Layer-1A front-end (`~2.2M-2.5M` params, ZERO `ndimage`,
ZERO `d_side`, ZERO `5x5` ring, ZERO hardcoded `zoom=0.25`, ZERO `|FFT2|`, ZERO BatchNorm!) on held-out
Seed 1 (and extendable to Seeds 1, 2, 3) across BOTH `cube3d_distracting_ood` (`Seen / OOD-v1 / OOD-v2`)
and `cube3d_clean`, plus Carbon High's 2 micro-ablations (`FiLM-off`, `1ch-gate`) and `P15` coupled-noise
paired Flow policy!

Carbon High Go/No-Go Gate Targets:
  1. OOD-v2 Drift  : all slot blocks `rel_drift < 0.15` (vs v9.1 BN `fov16` = 1.103)
  2. Frozen Probes : Clean `bpos >= 0.985`, no-FFT2 `yaw4 >= 0.88` (<= 4 deg), OOD-v2 lin `yaw4 > +0.30`
  3. Live Control  : Clean `>= 72%` (beats CALI-SV 71.1%) AND Seen / OOD-v1 / OOD-v2 `>= 68% / 65% / 58%`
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
from typing import Any, Dict, List, Optional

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
from exp_v91_formal_3seeds import make_bg_tensor_64_ext, eval_live_cube3d_ext


def eval_3d_probes_multi_ood(
    z_tr: torch.Tensor,
    bpos_tr: torch.Tensor,
    byaw_tr: torch.Tensor,
    epos_tr: torch.Tensor,
    eyaw_tr: torch.Tensor,
    eta_tr: Optional[torch.Tensor],
    z_te: torch.Tensor,
    bpos_te: torch.Tensor,
    byaw_te: torch.Tensor,
    epos_te: torch.Tensor,
    eyaw_te: torch.Tensor,
    eta_te: Optional[torch.Tensor],
    z_oo1: Optional[torch.Tensor] = None,
    z_oo2: Optional[torch.Tensor] = None,
    mu_te: Optional[torch.Tensor] = None,
    mu_oo1: Optional[torch.Tensor] = None,
    mu_oo2: Optional[torch.Tensor] = None,
    cuv_te: Optional[torch.Tensor] = None,
    seed: int = 0,
    mlp_steps: int = 400,
) -> Dict[str, float]:
    """Fits ID Ridge + MLP probes ONCE and evaluates ID, OODv1, OODv2 simultaneously (2x faster, 100% bit-identical!)."""
    z_evals: Dict[str, torch.Tensor] = {"id": z_te}
    if z_oo1 is not None:
        z_evals["ood"] = z_oo1
    if z_oo2 is not None:
        z_evals["oodv2"] = z_oo2

    rp_b = _fit_ridge_and_mlp(z_tr, bpos_tr, z_evals, bpos_te, seed, 200, mlp_steps=mlp_steps)
    y4_tr = torch.stack([torch.cos(4.0 * byaw_tr), torch.sin(4.0 * byaw_tr)], dim=-1)
    y4_te = torch.stack([torch.cos(4.0 * byaw_te), torch.sin(4.0 * byaw_te)], dim=-1)
    rp_y4 = _fit_ridge_and_mlp(z_tr, y4_tr, z_evals, y4_te, seed, 202, mlp_steps=mlp_steps)
    ym_tr = (((byaw_tr + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0).unsqueeze(-1)
    ym_te = (((byaw_te + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0).unsqueeze(-1)
    rp_ym = _fit_ridge_and_mlp(z_tr, ym_tr, z_evals, ym_te, seed, 204, mlp_steps=mlp_steps)
    y1_tr = torch.stack([torch.cos(byaw_tr), torch.sin(byaw_tr)], dim=-1)
    y1_te = torch.stack([torch.cos(byaw_te), torch.sin(byaw_te)], dim=-1)
    rp_y1 = _fit_ridge_and_mlp(z_tr, y1_tr, z_evals, y1_te, seed, 206, mlp_steps=mlp_steps)
    rp_ep = _fit_ridge_and_mlp(z_tr, epos_tr, z_evals, epos_te, seed, 208, mlp_steps=mlp_steps)
    ey_tr = torch.stack([torch.cos(eyaw_tr), torch.sin(eyaw_tr)], dim=-1)
    ey_te = torch.stack([torch.cos(eyaw_te), torch.sin(eyaw_te)], dim=-1)
    rp_ey = _fit_ridge_and_mlp(z_tr, ey_tr, z_evals, ey_te, seed, 210, mlp_steps=mlp_steps)

    def _ang4_mae(pred_cs: torch.Tensor) -> float:
        pth = torch.atan2(pred_cs[:, 1], pred_cs[:, 0])
        diff = torch.atan2(torch.sin(pth - 4.0 * byaw_te), torch.cos(pth - 4.0 * byaw_te)).abs()
        return float((diff.mean().item() * 180.0 / math.pi) / 4.0)

    out: Dict[str, float] = {
        "id_bpos_lin": rp_b["id"][0], "id_bpos_mlp": rp_b["id"][1],
        "id_byaw4_lin": rp_y4["id"][0], "id_byaw4_mlp": rp_y4["id"][1],
        "id_byaw4_mae_lin_deg": _ang4_mae(rp_y4["id"][2]), "id_byaw4_mae_mlp_deg": _ang4_mae(rp_y4["id"][3]),
        "id_byaw_mod90_lin": rp_ym["id"][0], "id_byaw_mod90_mlp": rp_ym["id"][1],
        "id_byaw1_lin": rp_y1["id"][0], "id_byaw1_mlp": rp_y1["id"][1],
        "id_epos_lin": rp_ep["id"][0], "id_eyaw_lin": rp_ey["id"][0],
        "erank": float(core.compute_erank(z_te)),
    }
    if eta_tr is not None and eta_te is not None:
        rp_et = _fit_ridge_and_mlp(z_tr, eta_tr, {"id": z_te}, eta_te, seed, 212, mlp_steps=min(200, mlp_steps))
        out["id_eta_lin"] = rp_et["id"][0]
    if mu_te is not None and cuv_te is not None:
        out["salience_id_px64"] = float((torch.linalg.norm(mu_te.float() - cuv_te.float(), dim=-1) * 32.0).mean().item())

    for key, mu_o, sal_k in (("ood", mu_oo1, "salience_ood_px64"), ("oodv2", mu_oo2, "salience_oodv2_px64")):
        if key in z_evals:
            out[f"{key}_bpos_lin"] = rp_b[key][0]
            out[f"{key}_bpos_mlp"] = rp_b[key][1]
            out[f"{key}_byaw4_lin"] = rp_y4[key][0]
            out[f"{key}_byaw4_mlp"] = rp_y4[key][1]
            out[f"{key}_byaw4_mae_lin_deg"] = _ang4_mae(rp_y4[key][2])
            out[f"{key}_byaw4_mae_mlp_deg"] = _ang4_mae(rp_y4[key][3])
            out[f"{key}_byaw_mod90_lin"] = rp_ym[key][0]
            out[f"{key}_byaw_mod90_mlp"] = rp_ym[key][1]
            out[f"{key}_byaw1_lin"] = rp_y1[key][0]
            out[f"{key}_epos_lin"] = rp_ep[key][0]
            out[f"{key}_eyaw_lin"] = rp_ey[key][0]
            if mu_o is not None and cuv_te is not None:
                out[sal_k] = float((torch.linalg.norm(mu_o.float() - cuv_te.float(), dim=-1) * 32.0).mean().item())
    return out


def _v10_slot_shift_breakdown(z_ref: torch.Tensor, z_ood: torch.Tensor) -> Dict[str, float]:
    """Exact per-slot shift breakdown for v10.1 64-D (`s0:0..16`, `s_eff:16..32`, `s_obj:32..64`)."""
    blocks = [("s0_scene16", 0, 16), ("s_eff16", 16, 32), ("s_obj_coord10", 32, 42), ("s_obj_app22", 42, 64), ("s_obj32", 32, 64)]
    diff = (z_ood - z_ref).float()
    total_sq = float(diff.pow(2).sum(dim=-1).mean().item())
    out: Dict[str, float] = {
        "rms_full64": float(torch.sqrt(diff.pow(2).mean()).item()),
        "total_sq": total_sq,
    }
    z_ref_c = z_ref.float() - z_ref.float().mean(dim=0, keepdim=True)
    for name, a, b in blocks:
        d_blk = diff[:, a:b]
        r_blk = float(torch.sqrt(d_blk.pow(2).mean()).item())
        sq_blk = float(d_blk.pow(2).sum(dim=-1).mean().item())
        sc_blk = float(z_ref_c[:, a:b].pow(2).sum(dim=-1).mean().item())
        out[f"rms_{name}"] = r_blk
        out[f"share_{name}_pct"] = 100.0 * sq_blk / max(1e-12, total_sq)
        out[f"rel_{name}"] = float(math.sqrt(sq_blk / max(1e-12, sc_blk)))
    return out


@torch.no_grad()
def eval_live_v10_wm(
    enc: v10.SCGJEPAv10Encoder,
    pol: c3d.DualBranchGCFlowDiT,
    dyn_z: Optional[nn.Module],
    bg_mode: str,
    seed: int,
    n_eps_per_task: int,
    gx: torch.Tensor,
    gy: torch.Tensor,
    dev: torch.device,
    max_steps: int = 120,
    replan_every: int = 4,
    ode_steps: int = 6,
    n_cand: int = 1,
    target_util: float = 0.65,
    max_parallel_envs: int = 5,
) -> Dict[str, Any]:
    """
    Low-RAM Chunked MuJoCo Evaluator (< 1.5 GB RAM vs 8+ GB for 30 simultaneous envs!):
      - Runs AT MOST `max_parallel_envs` (default 5) MuJoCo environments + OpenGL contexts concurrently,
        closing and garbage-collecting each chunk immediately before opening the next!
      - Preserves EXACT per-episode seeds and background phases for 100% reproducible results.
    """
    cdata.patch_ogbench_mujoco33()
    import gymnasium as gym
    import ogbench  # noqa: F401

    task_ids = [1, 2, 3, 4, 5]
    ep_specs: List[Tuple[int, int, float, float]] = []
    bg_pid = 170 if bg_mode == "clean" else (171 if bg_mode == "train_distract" else (172 if bg_mode == "unseen_ood_distract" else 173))
    rng = np.random.default_rng(core.derive_seed(seed, purpose_id=bg_pid) & 0xFFFFFFFF)
    g_ode = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=181))
    use_amp = (dev.type == "cuda")

    ep_counter = 0
    for tid in task_ids:
        for _ in range(n_eps_per_task):
            ep_seed = int(core.derive_seed(seed, purpose_id=192, step=ep_counter) & 0x7FFFFFFF)
            ph0 = float(rng.uniform(-math.pi, math.pi))
            om = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55))
            ep_specs.append((tid, ep_seed, ph0, om))
            ep_counter += 1

    n_total = len(ep_specs)
    all_succ: List[bool] = []
    all_nat_succ: List[bool] = []
    all_min_dist: List[float] = []
    all_final_dist: List[float] = []
    all_tids: List[int] = []
    duty = v10.DutyCycleThrottler(target_util=target_util, dev=dev)

    def _enc(xt: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return enc(xt).float()

    for c0 in range(0, n_total, max_parallel_envs):
        chunk_specs = ep_specs[c0:c0 + max_parallel_envs]
        M_ch = len(chunk_specs)
        envs, r_segs = [], []
        obs_list, prop_list, goal_px_list, goal_bg_list, obs_bg_list = [], [], [], [], []
        ph0_l, om_l = [], []
        for tid, ep_seed, ph0, om in chunk_specs:
            env = gym.make("visual-cube-single-v0")
            r_seg = cdata.attach_exact_seg_hook(env) if bg_mode != "clean" else None
            ob, inf = env.reset(seed=ep_seed, options=dict(task_id=tid))
            envs.append(env); r_segs.append(r_seg)
            obs_list.append(ob); prop_list.append(cdata.extract_proprio_6d(inf)); goal_px_list.append(inf["goal"].copy())
            if bg_mode != "clean":
                smap = env.unwrapped._scg_seg_by_px
                goal_bg_list.append(smap[inf["goal"].tobytes()].copy())
                obs_bg_list.append(smap[ob.tobytes()].copy())
            else:
                goal_bg_list.append(None); obs_bg_list.append(None)
            ph0_l.append(ph0); om_l.append(om)
            all_tids.append(tid)

        def proc_batch(px_l, bg_l, idxs, step_i):
            arr = np.stack([p.transpose(2, 0, 1) for p in px_l], axis=0)
            im = torch.from_numpy(arr).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
            if bg_mode == "clean":
                return im
            al = torch.from_numpy(np.stack(bg_l, axis=0)).to(dev, dtype=torch.float32)
            phs = [ph0_l[i] + om_l[i] * step_i for i in idxs]
            et = torch.tensor([[math.cos(ph), math.sin(ph)] for ph in phs], device=dev, dtype=torch.float32)
            bg = make_bg_tensor_64_ext(bg_mode, et, gx, gy)
            return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

        z_goals = _enc(proc_batch(goal_px_list, goal_bg_list, list(range(M_ch)), step_i=-17))
        prev_px = [None] * M_ch; prev_bg = [None] * M_ch; prev_prop = [None] * M_ch; prev_st = 0
        plans = np.zeros((M_ch, pol.horizon, 5), dtype=np.float32)
        active = [True] * M_ch; ever_succ = [False] * M_ch; ever_nat = [False] * M_ch; final_dist = [1.0] * M_ch; min_dist = [1.0] * M_ch

        for st in range(max_steps):
            act_idx = [i for i in range(M_ch) if active[i]]
            if not act_idx:
                break
            duty.start()
            cur_px = [obs_list[i].copy() for i in act_idx]
            cur_bg = [obs_bg_list[i] for i in act_idx]
            cur_pr = [prop_list[i].copy() for i in act_idx]

            if st % replan_every == 0:
                M_env = len(act_idx)
                if st == 0 or prev_px[act_idx[0]] is None:
                    zc = _enc(proc_batch(cur_px, cur_bg, act_idx, st)); zp = zc
                    pp = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev); pc = pp
                else:
                    xp = proc_batch([prev_px[i] for i in act_idx], [prev_bg[i] for i in act_idx], act_idx, prev_st)
                    xc = proc_batch(cur_px, cur_bg, act_idx, st)
                    zb = _enc(torch.cat([xp, xc], dim=0))
                    zp, zc = zb[:M_env], zb[M_env:]
                    pp = torch.from_numpy(np.stack([prev_prop[i] for i in act_idx], axis=0)).to(dev)
                    pc = torch.from_numpy(np.stack(cur_pr, axis=0)).to(dev)

                zg = z_goals[act_idx]
                cond_z = torch.cat([zp, zc, zc - zp, zg], dim=-1)
                cond_p = torch.cat([pp, pc, pc - pp], dim=-1)
                if dyn_z is None or n_cand <= 1:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        p_batch = pol.sample(cond_z, cond_p, n_steps=ode_steps, g=g_ode).float().cpu().numpy()
                else:
                    cz_rep = cond_z.repeat_interleave(n_cand, dim=0)
                    cp_rep = cond_p.repeat_interleave(n_cand, dim=0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        a_cand = pol.sample(cz_rep, cp_rep, n_steps=ode_steps, g=g_ode).float()
                    zp_r = zp.repeat_interleave(n_cand, dim=0); zc_r = zc.repeat_interleave(n_cand, dim=0)
                    for k in range(replan_every):
                        zn_r = zc_r + dyn_z(torch.cat([zp_r, zc_r, a_cand[:, k]], dim=-1))
                        zp_r, zc_r = zc_r, zn_r
                    z_fut = zc_r.reshape(M_env, n_cand, -1)
                    best_c = torch.cdist(z_fut, z_fut, p=2.0).mean(dim=-1).argmin(dim=-1)
                    p_batch = a_cand.reshape(M_env, n_cand, pol.horizon, 5)[torch.arange(M_env, device=dev), best_c].cpu().numpy()
                for loc_k, ei in enumerate(act_idx):
                    plans[ei] = p_batch[loc_k]

            slot = st % replan_every
            for loc_k, ei in enumerate(act_idx):
                a = np.clip(plans[ei, slot], -1.0, 1.0).astype(np.float32)
                prev_px[ei] = cur_px[loc_k]; prev_bg[ei] = cur_bg[loc_k]; prev_prop[ei] = cur_pr[loc_k]
                ob, _, term, trunc, inf = envs[ei].step(a)
                obs_list[ei] = ob; prop_list[ei] = cdata.extract_proprio_6d(inf)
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
                if bool(inf.get("success", False)):
                    ever_nat[ei] = True
                if bool(inf.get("success", False)) or dist <= 0.04:
                    ever_succ[ei] = True
                if term or trunc:
                    active[ei] = False
            prev_st = st
            duty.end()

        for env, rs in zip(envs, r_segs):
            if rs is not None:
                rs.close()
            env.close()
        del envs, r_segs, obs_list, prop_list, goal_px_list, goal_bg_list, obs_bg_list
        gc.collect()
        all_succ.extend(ever_succ); all_nat_succ.extend(ever_nat); all_min_dist.extend(min_dist); all_final_dist.extend(final_dist)

    per_task = {f"task{tid}_sr": float(np.mean([1.0 if all_succ[i] else 0.0 for i in range(n_total) if all_tids[i] == tid])) for tid in task_ids}
    return {
        "success_rate": float(np.mean([1.0 if s else 0.0 for s in all_succ])),
        "native_env_sr": float(np.mean([1.0 if s else 0.0 for s in all_nat_succ])),
        "mean_min_dist_cm": float(np.mean(all_min_dist) * 100.0),
        "mean_final_dist_cm": float(np.mean(all_final_dist) * 100.0),
        "n_episodes": n_total,
        **per_task,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--suite", choices=["all", "distracting", "clean"], default="all")
    ap.add_argument("--arms", type=str, nargs="+", default=["SCG-v10.1-Full"])
    ap.add_argument("--mode", choices=["fast", "formal"], default="formal")
    ap.add_argument("--policy", choices=["flat", "relational"], default="relational")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--steps_a", type=int, default=850)
    ap.add_argument("--steps_b", type=int, default=1300)
    ap.add_argument("--pol_steps", type=int, default=4500)
    ap.add_argument("--n_eps_per_task", type=int, default=6)
    ap.add_argument("--n_disc", type=int, default=2048)
    ap.add_argument("--max_parallel_envs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--low_load", action="store_true", default=True)
    ap.add_argument("--no_low_load", dest="low_load", action="store_false")
    ap.add_argument("--target_util", type=float, default=0.65)
    ap.add_argument("--throttle_ms", type=float, default=0.0)
    ap.add_argument("--gate_sal_abort_px", type=float, default=4.5)
    ap.add_argument("--p29_tv_weight", type=float, default=0.0)
    ap.add_argument("--suppress_static_fixtures", action="store_true")
    ap.add_argument("--phase_a_max_retries", type=int, default=1)
    ap.add_argument("--glimpse_res", action="store_true")
    ap.add_argument("--save_ckpt_dir", type=str, default=os.path.join(CUBE_DIR, "cache"))
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "v10_phase1_gate.json"))
    args = ap.parse_args()

    if args.mode == "fast":
        # Fast ~80-95s dev iteration mode (reuses Phase-A cache, 650 B2 steps, 1800 pol steps, 10 M1 eps, skips WM8!)
        args.steps_b = min(args.steps_b, 650)
        args.pol_steps = min(args.pol_steps, 1800)
        args.n_eps_per_task = min(args.n_eps_per_task, 2)
        if args.out.endswith("v10_phase1_gate.json"):
            args.out = os.path.join(CUBE_DIR, "results", "v10_phase1_fast.json")
    run_wm8 = (args.mode == "formal")
    mlp_steps = 250 if args.mode == "fast" else 400

    if args.low_load:
        v10.set_low_load_mode(True, n_cpu_threads=2)
    eff_throttle = args.throttle_ms if args.low_load else 0.0
    eff_util = args.target_util if args.low_load else 1.0

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")

    cache_path = os.path.join(CUBE_DIR, "data", "cube3d_play_openretract_64_tr500_te80_nt1.npz")
    data = cdata.generate_or_load_cube3d_dataset(cache_path, n_train_eps=500, n_test_eps=80, n_targets=1)

    eps = data["episode_index"]
    tr_m, te_m = eps < 10000, eps >= 10000
    ep_tr, ep_te = eps[tr_m], eps[te_m]
    ret_tr = data["is_retract"][tr_m] if "is_retract" in data else None
    core.assert_disjoint_episodes(ep_tr, ep_te, "cube3d:train", "cube3d:test")

    im_tr = torch.from_numpy(data["img64"][tr_m]).to(dev)
    bg_tr = torch.from_numpy(data["bg_mask64"][tr_m]).to(dev)
    act_tr = torch.from_numpy(data["action"][tr_m]).to(dev)
    prop_tr = torch.from_numpy(data["proprio"][tr_m]).to(dev)
    bpos_tr = torch.from_numpy(data["block_pos"][tr_m]).to(dev)
    byaw_tr = torch.from_numpy(data["block_yaw"][tr_m]).to(dev)
    epos_tr = torch.from_numpy(data["eff_pos"][tr_m]).to(dev)
    eyaw_tr = torch.from_numpy(data["eff_yaw"][tr_m]).to(dev)

    im_te = torch.from_numpy(data["img64"][te_m]).to(dev)
    bg_te = torch.from_numpy(data["bg_mask64"][te_m]).to(dev)
    bpos_te = torch.from_numpy(data["block_pos"][te_m]).to(dev)
    byaw_te = torch.from_numpy(data["block_yaw"][te_m]).to(dev)
    epos_te = torch.from_numpy(data["eff_pos"][te_m]).to(dev)
    eyaw_te = torch.from_numpy(data["eff_yaw"][te_m]).to(dev)
    cuv_te = torch.from_numpy(data["cube_uv"][te_m]).to(dev)
    # Immediately free raw NPZ dict from host RAM (~1.5-2 GB saved!)
    del data
    gc.collect()

    uniq_tr = np.unique(ep_tr)
    tr_starts = torch.tensor([np.where(ep_tr == e)[0][0] for e in uniq_tr], device=dev)
    tr_lens = torch.tensor([np.sum(ep_tr == e) for e in uniq_tr], device=dev)
    n_tr_ep = len(uniq_tr)

    ys = torch.linspace(0.5 / 64, 1.0 - 0.5 / 64, 64, device=dev)
    xs = torch.linspace(0.5 / 64, 1.0 - 0.5 / 64, 64, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx, gy = gx[None], gy[None]
    K, bs = 4, int(args.bs)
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

    def comp(iu: torch.Tensor, bu: torch.Tensor, et: Optional[torch.Tensor], bm: str) -> torch.Tensor:
        im = iu.float().mul_(1.0 / 255.0)
        if bm == "clean" or et is None:
            return im
        al = bu.float()
        return (im * (1.0 - al) + make_bg_tensor_64_ext(bm, et, gx, gy) * al).clamp(0.0, 1.0)

    def encode_all(enc_m: v10.SCGJEPAv10Encoder, iu: torch.Tensor, bu: torch.Tensor, et: Optional[torch.Tensor], bm: str, cf_rng: Optional[torch.Generator] = None):
        zl, ml, zcfl = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(iu), 256):
                xi = comp(iu[i:i + 256], bu[i:i + 256], (et[i:i + 256] if et is not None else None), bm)
                out = enc_m.forward_detailed(xi)
                zl.append(out["z_full"].float())
                ml.append(out["mu_obj"][:, 0].float())
                if cf_rng is not None:
                    xi_cf = v10.make_v10_pre_resampling_cf_64(xi, out["g_eff"].float(), out["g_obj"].float(), cf_rng, flat_prob=0.50, apply_color_jitter=False)
                    zcfl.append(enc_m(xi_cf).float())
        return torch.cat(zl), torch.cat(ml), (torch.cat(zcfl) if zcfl else None)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dig_path = out_path.with_name(out_path.stem + "_digest.json")

    if args.resume and out_path.is_file():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Resuming {out_path}", flush=True)
    else:
        results: Dict[str, Any] = {
            "benchmark": "SCG_JEPA_v10_1_Phase1B_Hard_GoNoGo_Gate",
            "version": "SCG-JEPA-v10.1",
            "device": str(dev),
            "protocol": {
                "seeds": list(args.seeds),
                "arms": list(args.arms),
                "zero_bn": True,
                "zero_ndimage": True,
                "zero_d_side_heuristic": True,
                "zero_5x5_ring": True,
                "zero_hardcoded_zoom": True,
                "zero_fft2": True,
                "p15_coupled_noise_paired_policy": True,
                "use_glimpse_res": bool(args.glimpse_res),
                "steps_a": args.steps_a,
                "steps_b": args.steps_b,
                "pol_steps": args.pol_steps,
            },
            "suites": {},
        }

    def save_now() -> None:
        results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
        out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        dig = {k: v for k, v in results.items() if k != "suites"}
        dig["suites"] = {sk: sv["summary"] for sk, sv in results["suites"].items()}
        dig_path.write_text(json.dumps(dig, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def get_seed_rec(suite_key: str, sid: int) -> Dict[str, Any]:
        sd = results["suites"].setdefault(suite_key, {"summary": {}, "seeds": []})
        for r in sd["seeds"]:
            if r["seed_id"] == sid:
                return r
        r = {"seed_id": sid, "arms": {}}
        sd["seeds"].append(r)
        sd["seeds"].sort(key=lambda x: x["seed_id"])
        return r

    arm_cfg = {
        "SCG-v10.1-Full": dict(use_film=True, two_channel_gate=True),
        "SCG-v10.1-NoFiLM": dict(use_film=False, two_channel_gate=True),
        "SCG-v10.1-1ChGate": dict(use_film=True, two_channel_gate=False),
    }

    suites = []
    if args.suite in ("all", "distracting"):
        suites.append(("cube3d_distracting_ood", "train_distract", True))
    if args.suite in ("all", "clean"):
        suites.append(("cube3d_clean", "clean", False))

    for suite_key, bm, do_ood in suites:
        print(f"\n=== PHASE-1B v10.1 GATE | {suite_key} | Seeds={args.seeds} | Arms={args.arms} ===", flush=True)
        for sid in args.seeds:
            rec = get_seed_rec(suite_key, sid)
            et_tr = mk_eta(ep_tr, int(core.derive_seed(sid, purpose_id=80) & 0xFFFFFFFF)) if do_ood else None
            et_te = mk_eta(ep_te, int(core.derive_seed(sid, purpose_id=81) & 0xFFFFFFFF)) if do_ood else None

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
                max_off = (lens - (K + 2)).clamp(min=1)
                off = (torch.rand(n_f, generator=g, device=dev) * max_off.float()).long()
                # Same-episode distant frame `t + Delta` (or end-of-episode / early-of-episode swap)
                far_off = torch.where(off < lens // 2, lens - 1, torch.zeros_like(off))
                st = tr_starts[eids] + off
                fl = tr_starts[eids] + far_off
                xs_out = torch.empty((n_f, K + 2, 3, 64, 64), device=dev, dtype=torch.float32)
                xl_out = torch.empty((n_f, 3, 64, 64), device=dev, dtype=torch.float32)
                for i0 in range(0, n_f, 128):
                    n_c = min(128, n_f - i0)
                    fi = (st[i0:i0 + n_c, None] + ar_s).reshape(-1)
                    xs_out[i0:i0 + n_c] = comp(im_tr[fi], bg_tr[fi], (_et[fi] if _et is not None else None), _bm).reshape(n_c, K + 2, 3, 64, 64)
                    li = fl[i0:i0 + n_c]
                    xl_out[i0:i0 + n_c] = comp(im_tr[li], bg_tr[li], (_et[li] if _et is not None else None), _bm)
                return xs_out, act_tr[st[:, None] + ar_a], xl_out

            for arm in args.arms:
                if args.resume and arm in rec["arms"]:
                    print(f"  [{suite_key} Seed {sid} | {arm}] SKIPPED", flush=True)
                    continue
                t_a = time.perf_counter()
                cfg = arm_cfg[arm]
                def _check_gate_sal(e_cur: v10.SCGJEPAv10Encoder) -> bool:
                    _, mu_id_g, _ = encode_all(e_cur, im_te[:512], bg_te[:512], (et_te[:512] if et_te is not None else None), bm)
                    d_id = torch.linalg.norm(mu_id_g - cuv_te[:512], dim=-1) * 32.0
                    sal_id_g = float(d_id.mean().item())
                    worst = sal_id_g
                    o1_s = ""
                    if do_ood:
                        _, mu_o1_g, _ = encode_all(e_cur, im_te[:512], bg_te[:512], et_te[:512], "unseen_ood_distract")
                        _, mu_o2_g, _ = encode_all(e_cur, im_te[:512], bg_te[:512], et_te[:512], "unseen_ood_v2_voronoi")
                        d1 = torch.linalg.norm(mu_o1_g - cuv_te[:512], dim=-1) * 32.0
                        d2 = torch.linalg.norm(mu_o2_g - cuv_te[:512], dim=-1) * 32.0
                        s1, m1, p90_1 = float(d1.mean().item()), float(d1.median().item()), float(torch.quantile(d1, 0.90).item())
                        s2, m2, p90_2 = float(d2.mean().item()), float(d2.median().item()), float(torch.quantile(d2, 0.90).item())
                        worst = max(worst, s1, s2)
                        o1_s = f" | OODv1={s1:.2f}(med={m1:.2f},p90={p90_1:.2f})px OODv2={s2:.2f}(med={m2:.2f},p90={p90_2:.2f})px"
                    print(
                        f"  [GATE CHECK {suite_key} S{sid} | {arm}] sal_ID={sal_id_g:.2f}(med={float(d_id.median().item()):.2f})px{o1_s} "
                        f"(abort if worst>{args.gate_sal_abort_px:.1f}px)",
                        flush=True,
                    )
                    return worst <= args.gate_sal_abort_px

                cache_tag = ("p29sfix_" if (args.suppress_static_fixtures and do_ood) else "") + (f"r{args.phase_a_max_retries}_" if args.phase_a_max_retries > 1 else "")
                cache_file = None if args.no_cache else os.path.join(CUBE_DIR, "cache", f"phaseA_{suite_key}_{cache_tag}s{sid}_a{args.steps_a}_n{args.n_disc}.pt")
                enc, dyn_z, dt, disc_stats = v10.train_v10_front(
                    sid, s_seq, s_long, steps_a=args.steps_a, steps_b=args.steps_b, dev=dev,
                    n_obj_slots=1, K=K, use_film=cfg["use_film"], two_channel_gate=cfg["two_channel_gate"],
                    n_disc_samples=args.n_disc, throttle_ms=eff_throttle, target_util=eff_util,
                    post_gate_cb=_check_gate_sal, phase_a_cache_path=cache_file,
                    suppress_static_fixtures=(args.suppress_static_fixtures and do_ood),
                    p29_tv_weight=args.p29_tv_weight,
                    phase_a_max_retries=args.phase_a_max_retries,
                    use_glimpse_res=bool(args.glimpse_res),
                )
                if disc_stats.get("early_stopped_after_gate", 0.0) > 0.5:
                    print(f"  [EARLY ABORT] Gate localization missed threshold -> skipping Phase B2 & MuJoCo!", flush=True)
                    del enc, dyn_z
                    continue

                g_pol_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(sid, purpose_id=235))
                ztr, _, ztr_cf = encode_all(enc, im_tr, bg_tr, et_tr, bm, cf_rng=(g_pol_cf if do_ood else None))
                zte, mute, _ = encode_all(enc, im_te, bg_te, et_te, bm)
                zoo1, muoo1, _ = encode_all(enc, im_te, bg_te, et_te, "unseen_ood_distract") if do_ood else (None, None, None)
                zoo2, muoo2, _ = encode_all(enc, im_te, bg_te, et_te, "unseen_ood_v2_voronoi") if do_ood else (None, None, None)

                m = eval_3d_probes_multi_ood(
                    ztr, bpos_tr, byaw_tr, epos_tr, eyaw_tr, et_tr,
                    zte, bpos_te, byaw_te, epos_te, eyaw_te, et_te,
                    z_oo1=zoo1, z_oo2=zoo2, mu_te=mute, mu_oo1=muoo1, mu_oo2=muoo2, cuv_te=cuv_te, seed=sid, mlp_steps=mlp_steps,
                )
                if do_ood and zoo1 is not None and zoo2 is not None:
                    m["shift_v1"] = _v10_slot_shift_breakdown(zte, zoo1)
                    m["shift_v2"] = _v10_slot_shift_breakdown(zte, zoo2)

                m["train_sec"] = dt
                m["n_params"] = int(sum(p.numel() for p in enc.parameters()))
                m["disc_stats"] = disc_stats
                print(
                    f"  [PROBES READY {suite_key} S{sid} | {arm} {dt:.0f}s] sal={m['salience_id_px64']:.2f}px "
                    f"ID bpos={m['id_bpos_lin']:.3f}/{m['id_bpos_mlp']:.3f} yaw4={m['id_byaw4_lin']:+.3f}/{m['id_byaw4_mlp']:+.3f}({m['id_byaw4_mae_mlp_deg']:.1f}deg)"
                    + (f" | OODv2 yaw4={m['oodv2_byaw4_lin']:+.3f}/{m['oodv2_byaw4_mlp']:+.3f} rel_v2[s0={m['shift_v2']['rel_s0_scene16']:.2f},eff={m['shift_v2']['rel_s_eff16']:.2f},obj={m['shift_v2']['rel_s_obj32']:.2f}]" if do_ood else ""),
                    flush=True,
                )

                # Downstream Policy: Permutation-Equivariant `RelationalSlotGCFlowPolicy` OR legacy flat `DualBranchGCFlowDiT`
                if args.policy == "relational":
                    pol = fj.train_relational_slot_flow_policy(
                        ztr, ztr_cf, prop_tr, act_tr, ep_tr, sid, dev, n_obj_slots=1,
                        steps=args.pol_steps, horizon=8, is_retract_tr=ret_tr,
                        w_paired_flow=(0.55 if do_ood else 0.0), term_goal_prob=0.85,
                    )
                else:
                    pol = v10.train_p15_paired_flow_policy(
                        ztr, ztr_cf, prop_tr, act_tr, ep_tr, sid, dev, steps=args.pol_steps, horizon=8,
                        is_retract_tr=ret_tr, w_paired_flow=(0.55 if do_ood else 0.0),
                        throttle_ms=eff_throttle, target_util=eff_util,
                    )
                if args.save_ckpt_dir and arm == "SCG-v10.1-Full" and sid == 1:
                    os.makedirs(args.save_ckpt_dir, exist_ok=True)
                    ck_p = os.path.join(args.save_ckpt_dir, f"v10_phase1b_ckpt_{suite_key}_s{sid}{'_gres' if args.glimpse_res else ''}.pt")
                    torch.save({"enc": enc.state_dict(), "pol": pol.state_dict(), "policy_type": args.policy, "use_glimpse_res": bool(args.glimpse_res)}, ck_p)
                    print(f"  [CKPT SAVED] {ck_p}", flush=True)
                m["policy_type"] = args.policy
                if not do_ood:
                    m["live_clean"] = eval_live_v10_wm(enc, pol, None, "clean", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                    if run_wm8:
                        m["live_clean_wm8"] = eval_live_v10_wm(enc, pol, dyn_z, "clean", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=8, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                else:
                    m["live_seen"] = eval_live_v10_wm(enc, pol, None, "train_distract", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                    m["live_ood_v1"] = eval_live_v10_wm(enc, pol, None, "unseen_ood_distract", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                    m["live_ood_v2"] = eval_live_v10_wm(enc, pol, None, "unseen_ood_v2_voronoi", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                    if run_wm8:
                        m["live_seen_wm8"] = eval_live_v10_wm(enc, pol, dyn_z, "train_distract", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=8, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                        m["live_ood_v1_wm8"] = eval_live_v10_wm(enc, pol, dyn_z, "unseen_ood_distract", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=8, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)
                        m["live_ood_v2_wm8"] = eval_live_v10_wm(enc, pol, dyn_z, "unseen_ood_v2_voronoi", sid, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=8, target_util=eff_util, max_parallel_envs=args.max_parallel_envs)

                rec["arms"][arm] = m
                results["suites"][suite_key]["summary"] = {
                    "arms": {a: _agg([r["arms"][a] for r in results["suites"][suite_key]["seeds"] if a in r["arms"]]) for a in args.arms}
                }
                save_now()

                if not do_ood:
                    lc = m["live_clean"]
                    wm_s = f" WM8={m['live_clean_wm8']['success_rate']*100:.1f}%" if "live_clean_wm8" in m else ""
                    print(
                        f"  [Clean S{sid} | {arm:18s} {m['n_params']/1e6:.2f}M {time.perf_counter()-t_a:.0f}s] "
                        f"sal={m['salience_id_px64']:.2f}px bpos={m['id_bpos_lin']:.3f}/{m['id_bpos_mlp']:.3f} "
                        f"yaw4={m['id_byaw4_lin']:.3f}/{m['id_byaw4_mlp']:.3f}({m['id_byaw4_mae_mlp_deg']:.1f}deg) | "
                        f"Live M1={lc['success_rate']*100:.1f}%({lc['mean_min_dist_cm']:.1f}cm){wm_s}",
                        flush=True,
                    )
                else:
                    sv1, sv2 = m["shift_v1"], m["shift_v2"]
                    wm_s = f" | WM8 Seen={m['live_seen_wm8']['success_rate']*100:.1f}% V1={m['live_ood_v1_wm8']['success_rate']*100:.1f}% V2={m['live_ood_v2_wm8']['success_rate']*100:.1f}%" if "live_seen_wm8" in m else ""
                    print(
                        f"  [Distr S{sid} | {arm:18s} {m['n_params']/1e6:.2f}M {time.perf_counter()-t_a:.0f}s] "
                        f"sal={m['salience_id_px64']:.2f}/{m['salience_ood_px64']:.2f}/{m['salience_oodv2_px64']:.2f}px eta={m.get('id_eta_lin',0):.3f}\n"
                        f"    ID   : bpos={m['id_bpos_lin']:.3f}/{m['id_bpos_mlp']:.3f} yaw4={m['id_byaw4_lin']:+.3f}/{m['id_byaw4_mlp']:+.3f}({m['id_byaw4_mae_mlp_deg']:.1f}deg)\n"
                        f"    OODv1: bpos={m['ood_bpos_lin']:+.3f}/{m['ood_bpos_mlp']:+.3f} yaw4={m['ood_byaw4_lin']:+.3f}/{m['ood_byaw4_mlp']:+.3f}({m['ood_byaw4_mae_mlp_deg']:.1f}deg) "
                        f"rel[s0={sv1['rel_s0_scene16']:.2f},eff={sv1['rel_s_eff16']:.2f},obj={sv1['rel_s_obj32']:.2f}]\n"
                        f"    OODv2: bpos={m['oodv2_bpos_lin']:+.3f}/{m['oodv2_bpos_mlp']:+.3f} yaw4={m['oodv2_byaw4_lin']:+.3f}/{m['oodv2_byaw4_mlp']:+.3f}({m['oodv2_byaw4_mae_mlp_deg']:.1f}deg) "
                        f"rel[s0={sv2['rel_s0_scene16']:.2f},eff={sv2['rel_s_eff16']:.2f},obj={sv2['rel_s_obj32']:.2f}]\n"
                        f"    Live : M1 Seen={m['live_seen']['success_rate']*100:.1f}% V1={m['live_ood_v1']['success_rate']*100:.1f}%({m['live_ood_v1']['mean_min_dist_cm']:.1f}cm) V2={m['live_ood_v2']['success_rate']*100:.1f}%({m['live_ood_v2']['mean_min_dist_cm']:.1f}cm){wm_s}",
                        flush=True,
                    )
                del enc, dyn_z, pol

    print(f"\n=== PHASE-1B v10.1 GATE DONE in {time.perf_counter()-t_all:.1f}s -> {dig_path} ===", flush=True)


if __name__ == "__main__":
    main()
