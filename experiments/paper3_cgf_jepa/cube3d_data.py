"""
OGBench `visual-cube-single-v0` 3D Data Generator & Pixel-Perfect 3D Dynamic Distractor Compositor
==================================================================================================
- Applies non-destructive runtime XML compatibility patch for MuJoCo 3.3+ (`<texture class="...">`).
- Uses OGBench's official `CubeMarkovOracle` in `mode="data_collection"` to generate authentic 64x64
  3D perspective UR5e pick-and-place play trajectories with:
    * `img64`      : (N, 3, 64, 64) uint8 native 3D perspective camera frames
    * `bg_mask64`  : (N, 1, 64, 64) uint8 EXACT MuJoCo Z-buffer segmentation mask (`geom_id <= 4`: floor+walls+skybox)
    * `action`     : (N, 5) float32 UR5e continuous actions
    * `proprio`    : (N, 6) float32 `[eff_pos(3), cos(eff_yaw), sin(eff_yaw), gripper_opening(1)]`
    * `block_pos`  : (N, 3) float32 (diagnostic only — NEVER used in SSL training!)
    * `block_yaw`  : (N,)   float32 (diagnostic only — NEVER used in SSL training!)
    * `eff_pos`    : (N, 3) float32 (diagnostic only)
    * `eff_yaw`    : (N,)   float32 (diagnostic only)
    * `cube_uv`    : (N, 2) float32 exact pixel centroid of `geom 62` in [-1, 1]^2 (diagnostic only!)
    * `episode_index`: (N,) int32
- Provides GPU dynamic background compositor (`make_bg_tensor_64`) matching Paper #2's Seen (`train_distract`)
  and Unseen-OOD (`unseen_ood_distract`) families, plus an exact live MuJoCo Z-buffer segmentation helper
  for both live observations and visual goal images!
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CUBE_DIR)
SCRATCH = os.path.join(BRAIN_DIR, "scratch")
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")
if os.path.isdir(EXT_PKGS) and EXT_PKGS not in sys.path:
    sys.path.insert(0, EXT_PKGS)


def patch_ogbench_mujoco33() -> None:
    """Non-destructive runtime patch: MuJoCo 3.3+ rejects dm_control's injected `class=...` on `<texture>`."""
    from ogbench.manipspace import mjcf_utils

    if getattr(mjcf_utils, "_scg_patched_mjc33", False):
        return
    _orig = mjcf_utils.to_string

    def _patched(mjcf_model):
        xml = _orig(mjcf_model)
        return re.sub(r'(<texture\b[^>]*?)\s+class="[^"]*"', r"\1", xml)

    mjcf_utils.to_string = _patched
    mjcf_utils._scg_patched_mjc33 = True  # type: ignore[attr-defined]


def make_bg_tensor_64(mode: str, eta: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
    """
    Native 64x64 GPU dynamic background generator matching SCG-JEPA Paper #2:
      - `train_distract`      : rotating sinusoidal stripes + 2 orbiting discs
      - `unseen_ood_distract` : rotating high-freq checkerboard + concentric rings + orbiting square & blob
    """
    aa = 0.75 / 64.0
    cphi, sphi = eta[:, 0:1, None], eta[:, 1:2, None]
    B = eta.shape[0]
    bg = torch.empty((B, 3, 64, 64), device=eta.device, dtype=torch.float32)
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


def extract_proprio_6d(info: Dict[str, Any]) -> np.ndarray:
    """Standard robot proprioception (6-D): normalized eff_pos(3), cos/sin(eff_yaw)(2), gripper_opening(1)."""
    ep = (info["proprio/effector_pos"].astype(np.float32) - np.array([0.425, 0.0, 0.15], dtype=np.float32)) / np.array([0.15, 0.25, 0.18], dtype=np.float32)
    ey = float(info["proprio/effector_yaw"][0])
    go = float(info["proprio/gripper_opening"][0]) * 2.0 - 1.0
    return np.array([ep[0], ep[1], ep[2], math.cos(ey), math.sin(ey), go], dtype=np.float32)


def _worker_collect_episodes(args_tuple: Tuple[List[int], int, float, int, int]) -> Dict[str, np.ndarray]:
    ep_ids, base_seed, action_noise, max_steps_per_ep, n_targets = args_tuple
    if os.path.isdir(EXT_PKGS) and EXT_PKGS not in sys.path:
        sys.path.insert(0, EXT_PKGS)
    patch_ogbench_mujoco33()
    import gymnasium as gym
    import mujoco
    import ogbench  # noqa: F401
    from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

    env = gym.make("visual-cube-single-v0", mode="data_collection")
    u = env.unwrapped
    oracle = CubeMarkovOracle(env=env, min_norm=0.4)
    r_seg = mujoco.Renderer(u._model, height=64, width=64)
    r_seg.enable_segmentation_rendering()

    # Precompute [-1, 1] pixel grid matching F.grid_sample(align_corners=False)
    coords = np.linspace(-1.0 + 1.0 / 64.0, 1.0 - 1.0 / 64.0, 64, dtype=np.float32)
    gy_np, gx_np = np.meshgrid(coords, coords, indexing="ij")

    imgs, bgs, acts, props, bpos, byaw, epos, eyaw, cuv, eids, is_retract = [], [], [], [], [], [], [], [], [], [], []
    cube_gid = mujoco.mj_name2id(u._model, mujoco.mjtObj.mjOBJ_GEOM, "object_0")

    def _seg_and_cube_uv() -> Tuple[np.ndarray, np.ndarray]:
        r_seg.update_scene(u._data, camera="front_pixels")
        seg = r_seg.render()
        gids = seg[:, :, 0]
        bg_m = (gids <= 4).astype(np.uint8)[None, :, :]  # skybox(-1), floor(0), walls(1..4)
        cm = (gids == cube_gid)
        if cm.any():
            uv = np.array([float(gx_np[cm].mean()), float(gy_np[cm].mean())], dtype=np.float32)
        else:
            uv = np.array([0.0, 0.0], dtype=np.float32)
        return bg_m, uv

    for ep_id in ep_ids:
        rng = np.random.default_rng(base_seed + ep_id * 9973)
        # Retry reset if target spawns trivially right on top of initial cube (< 16 steps)
        for attempt in range(5):
            ob, inf = env.reset(seed=int(base_seed + ep_id * 31 + attempt * 100003))
            oracle.reset(ob, inf)
            ep_imgs, ep_bgs, ep_acts, ep_props = [], [], [], []
            ep_bpos, ep_byaw, ep_epos, ep_eyaw, ep_cuv, ep_ret = [], [], [], [], [], []
            # Run `n_targets` pick-and-place targets per episode (`n_targets=1` gives clean causal HER terminal goals!)
            cur_t = 0
            placed_ok = False
            for tgt_i in range(n_targets):
                if tgt_i > 0:
                    ob, inf = u.set_new_target(return_info=True)
                    oracle.reset(ob, inf)
                while cur_t < max_steps_per_ep:
                    bg_m, uv = _seg_and_cube_uv()
                    a = oracle.select_action(ob, inf)
                    if action_noise > 0.0:
                        a = np.clip(a + rng.normal(0.0, action_noise, size=5), -1.0, 1.0).astype(np.float32)
                    else:
                        a = a.astype(np.float32)
                    ep_imgs.append(ob.transpose(2, 0, 1).copy())
                    ep_bgs.append(bg_m)
                    ep_acts.append(a)
                    ep_props.append(extract_proprio_6d(inf))
                    ep_bpos.append(inf["privileged/block_0_pos"].astype(np.float32).copy())
                    ep_byaw.append(float(inf["privileged/block_0_yaw"][0]))
                    ep_epos.append(inf["proprio/effector_pos"].astype(np.float32).copy())
                    ep_eyaw.append(float(inf["proprio/effector_yaw"][0]))
                    ep_cuv.append(uv)
                    ep_ret.append(0)
                    ob, _, term, trunc, inf = env.step(a)
                    cur_t += 1
                    if oracle.done or term or trunc:
                        placed_ok = bool(oracle.done or term)
                        break
                if cur_t >= max_steps_per_ep:
                    break
            # Natural post-place arm retraction: open gripper (`a[4] = -1.0`!) for 2 steps, then retract 14 steps
            # to a random upper pose matching `CubeEnv.initialize_arm()` so the cube stays resting on the table
            # (`z = 0.02 m`) while the arm clears the camera view — 100% fair across ALL 4 models!
            if placed_ok and n_targets == 1:
                home_pos = np.array([
                    float(rng.uniform(0.32, 0.56)),
                    float(rng.uniform(-0.22, 0.26)),
                    float(rng.uniform(0.20, 0.30)),
                ], dtype=np.float32)
                for r_step in range(16):
                    bg_m, uv = _seg_and_cube_uv()
                    if r_step < 2:
                        # Open gripper cleanly in place first so cube settles on table!
                        a = np.array([0.0, 0.0, 0.15, 0.0, -1.0], dtype=np.float32)
                    else:
                        diff_h = (home_pos - inf["proprio/effector_pos"].astype(np.float32)) * 8.0
                        a = np.array([diff_h[0], diff_h[1], max(diff_h[2], 0.30), 0.0, -1.0], dtype=np.float32)
                    a = np.clip(a + rng.normal(0.0, action_noise, size=5), -1.0, 1.0).astype(np.float32)
                    a[4] = -1.0  # keep gripper strictly open during retraction!
                    ep_imgs.append(ob.transpose(2, 0, 1).copy())
                    ep_bgs.append(bg_m)
                    ep_acts.append(a)
                    ep_props.append(extract_proprio_6d(inf))
                    ep_bpos.append(inf["privileged/block_0_pos"].astype(np.float32).copy())
                    ep_byaw.append(float(inf["privileged/block_0_yaw"][0]))
                    ep_epos.append(inf["proprio/effector_pos"].astype(np.float32).copy())
                    ep_eyaw.append(float(inf["proprio/effector_yaw"][0]))
                    ep_cuv.append(uv)
                    ep_ret.append(1)
                    ob, _, _, trunc, inf = u.step(a)
                    if trunc:
                        break
            min_ep_len = 28 if n_targets == 1 else 24
            if len(ep_imgs) >= min_ep_len and (placed_ok or n_targets > 1):
                imgs.extend(ep_imgs); bgs.extend(ep_bgs); acts.extend(ep_acts); props.extend(ep_props)
                bpos.extend(ep_bpos); byaw.extend(ep_byaw); epos.extend(ep_epos); eyaw.extend(ep_eyaw)
                cuv.extend(ep_cuv); eids.extend([ep_id] * len(ep_imgs)); is_retract.extend(ep_ret)
                break

    r_seg.close()
    env.close()
    return {
        "img64": np.stack(imgs, axis=0).astype(np.uint8),
        "bg_mask64": np.stack(bgs, axis=0).astype(np.uint8),
        "action": np.stack(acts, axis=0).astype(np.float32),
        "proprio": np.stack(props, axis=0).astype(np.float32),
        "block_pos": np.stack(bpos, axis=0).astype(np.float32),
        "block_yaw": np.array(byaw, dtype=np.float32),
        "eff_pos": np.stack(epos, axis=0).astype(np.float32),
        "eff_yaw": np.array(eyaw, dtype=np.float32),
        "cube_uv": np.stack(cuv, axis=0).astype(np.float32),
        "episode_index": np.array(eids, dtype=np.int32),
        "is_retract": np.array(is_retract, dtype=np.uint8),
    }


def generate_or_load_cube3d_dataset(
    cache_path: str | pathlib.Path,
    n_train_eps: int = 500,
    n_test_eps: int = 80,
    action_noise: float = 0.05,
    max_steps_per_ep: int = 85,
    n_targets: int = 1,
    n_workers: int = 6,
) -> Dict[str, np.ndarray]:
    """Generate (or load cached) disjoint train/test OGBench visual-cube-single 3D play dataset."""
    cache_p = pathlib.Path(cache_path)
    if cache_p.is_file():
        z = np.load(cache_p)
        return {k: z[k] for k in z.files}

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    train_ids = list(range(0, n_train_eps))
    test_ids = list(range(10000, 10000 + n_test_eps))
    all_ids = train_ids + test_ids

    chunks = [all_ids[i::n_workers] for i in range(n_workers)]
    tasks = [(ch, 202612, action_noise, max_steps_per_ep, n_targets) for ch in chunks if ch]
    parts: List[Dict[str, np.ndarray]] = []
    if len(tasks) == 1 or n_workers <= 1:
        for tk in tasks:
            parts.append(_worker_collect_episodes(tk))
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for res in ex.map(_worker_collect_episodes, tasks):
                parts.append(res)

    merged: Dict[str, np.ndarray] = {}
    for k in parts[0].keys():
        merged[k] = np.concatenate([p[k] for p in parts], axis=0)
    # Sort deterministically by episode_index (preserving within-episode step order via stable mergesort)
    order = np.argsort(merged["episode_index"], kind="mergesort")
    for k in merged:
        merged[k] = merged[k][order]

    np.savez(cache_p, **merged)
    n_tr = int((merged["episode_index"] < 10000).sum())
    n_te = int((merged["episode_index"] >= 10000).sum())
    print(
        f"[Cube3D Data] Generated {n_train_eps} train ({n_tr} frames) + {n_test_eps} held-out test ({n_te} frames) "
        f"in {time.perf_counter()-t0:.1f}s -> {cache_p}",
        flush=True,
    )
    return merged


def attach_exact_seg_hook(env: Any) -> Any:
    """
    Attach a lightweight MuJoCo Z-buffer segmentation renderer onto `env.unwrapped` so EVERY call
    to `get_pixel_observation()` records its 100% bit-exact 3D Z-buffer background mask (`geom_id <= 4`)
    indexed directly by `px.tobytes()` (content-hashed -> ZERO off-by-one frame mismatch possible!).
    """
    import mujoco

    u = env.unwrapped
    r_seg = mujoco.Renderer(u._model, height=64, width=64)
    r_seg.enable_segmentation_rendering()
    u._scg_r_seg = r_seg
    u._scg_seg_by_px: Dict[bytes, np.ndarray] = {}
    u._scg_last_bg_mask: Optional[np.ndarray] = None

    orig_get_pix = u.get_pixel_observation

    def _hooked_get_pix(*args, **kwargs):
        px = orig_get_pix(*args, **kwargs)
        r_seg.update_scene(u._data, camera="front_pixels")
        seg = r_seg.render()
        bg_m = (seg[:, :, 0] <= 4).astype(np.float32)[None, :, :]
        u._scg_last_bg_mask = bg_m
        u._scg_seg_by_px[px.tobytes()] = bg_m
        if len(u._scg_seg_by_px) > 16:
            # Drop oldest entry (Python 3.7+ dict preserves insertion order)
            u._scg_seg_by_px.pop(next(iter(u._scg_seg_by_px)))
        return px

    u.get_pixel_observation = _hooked_get_pix
    return r_seg
