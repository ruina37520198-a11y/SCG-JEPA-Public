"""
SCG-JEPA Paper #2 Formal 3-Seed Head-to-Head Benchmark + Live Official gym_pusht/PushT-v0 Control
=================================================================================================
100% PURE SELF-SUPERVISED & DOMAIN-AGNOSTIC MAIN ARMS (ZERO 2D harmonics, ZERO C4, ZERO pixel
decoder, ZERO palette rules, ZERO pretraining!). Exact 64-D latent parity & 1800-step budget parity:

  1. LeWM               (64-D, d_model=192, ~1.78M, 1800 steps)
  2. LeWM-Wide          (64-D, d_model=232, ~2.49M, 1800 steps — CAPACITY-MATCHED baseline >= SCG-v7.5!)
  3. CALI-SV            (64-D, d_model=192, ~1.78M, 1800 steps — LeWM + single-view Delta-z ID)
  4. SCG-JEPA-v7.5-NoP9 (64-D, ~2.5M, 900+900=1800 steps — P7* + 3-hop 24x24 Salience + CF-MJEPA + SADL)
  5. SCG-JEPA-v7.5-Full (64-D, ~2.5M, 900+900=1800 steps — adds Theorem P9* + periphery counterfactual)

Suites across 3 Independent Seeds (0, 1, 2):
  - Suite A  : 96x96 100% Monochrome Distracting (+ Unseen OOD, isolated pymunk 7.4 subprocess cache!)
  - Suite B1 : Official 96x96 lerobot/pusht Clean + Live gym_pusht/PushT-v0 Clean (exact dt=1 controller, 16 eps/seed = 48/arm)
  - Suite B2 : Official 96x96 lerobot/pusht Distracting (+ Unseen OOD) + Live gym_pusht/PushT-v0
               Seen-Distracting & Unseen-OOD (exact dt=1 controller, 16 eps/seed = 48/arm/regime)
             + Explicitly Separated Weakly-Supervised Palette-Teacher Upper-Bound Diagnostic Audit
               (`orientation_sources/direction_loss.py` transfer_audit, NEVER used in pure-SSL training!).

Saves incremental JSON + summary digest (`mean +/- std` + paired seed win counts) to:
  `paper2/results/formal_3seeds.json` and `paper2/results/formal_3seeds_digest.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAPER2_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(PAPER2_DIR)
SCRATCH = os.path.join(BRAIN_DIR, "scratch")
EXT_OFFICIAL = os.path.join(SCRATCH, "ext_pkgs_official_pusht")
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")
ORIENT_DIR = os.path.join(SCRATCH, "orientation_sources")

# Put PAPER2_DIR & EXT_OFFICIAL FIRST so parent process strictly loads pymunk 6.11.1 for gym_pusht;
# append EXT_PKGS AFTER EXT_OFFICIAL so gymnasium/pygame/shapely resolve cleanly without shadowing pymunk 6.11.1!
for _p in reversed((PAPER2_DIR, EXT_OFFICIAL, SCRATCH, ORIENT_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
if os.path.isdir(EXT_PKGS) and EXT_PKGS not in sys.path:
    sys.path.append(EXT_PKGS)

import scg_v75_core as core
from exp_v70_general_vit_benchmark import make_bg_tensor_96, render_monochrome_t_96, _load_official_96_cache


ARMS = ["LeWM", "LeWM-Wide", "CALI-SV", "SCG-JEPA-v7.5-NoP9", "SCG-JEPA-v7.5-Full"]


# =============================================================================
# 1. Isolated Subprocess Monochrome Trajectory Generator (Zero PyMunk Clash!)
# =============================================================================

def load_or_generate_monochrome_split(
    cache_dir: pathlib.Path,
    seed_id: int,
    n_tr: int,
    n_ev: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Generate or load cached Monochrome Push-T trajectories in an isolated subprocess with EXT_PKGS
    (pymunk 7.4) so the parent process stays strictly on EXT_OFFICIAL (pymunk 6.11.1) for gym_pusht!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    f_tr = cache_dir / f"mono_tr_s{seed_id}_n{n_tr}.npz"
    f_te = cache_dir / f"mono_te_s{seed_id}_n{n_ev}.npz"
    f_oo = cache_dir / f"mono_oo_s{seed_id}_n{n_ev}.npz"
    if not (f_tr.is_file() and f_te.is_file() and f_oo.is_file()):
        helper = (
            "import os, sys, numpy as np; "
            f"sys.path.insert(0, {EXT_PKGS!r}); sys.path.insert(0, {SCRATCH!r}); "
            "import exp_ext_pusht_v69_fast as f69; "
            f"np.savez({str(f_tr)!r}, **f69.generate_pusht_trajectories_v69_fast({n_tr}, 24, {12345 + seed_id * 1000}, n_workers=4)); "
            f"np.savez({str(f_te)!r}, **f69.generate_pusht_trajectories_v69_fast({n_ev}, 24, {99999 + seed_id * 1000}, n_workers=4)); "
            f"np.savez({str(f_oo)!r}, **f69.generate_pusht_trajectories_v69_fast({n_ev}, 24, {88888 + seed_id * 1000}, n_workers=4))"
        )
        subprocess.run([sys.executable, "-c", helper], check=True)
    return (
        {k: v for k, v in np.load(f_tr).items()},
        {k: v for k, v in np.load(f_te).items()},
        {k: v for k, v in np.load(f_oo).items()},
    )


# =============================================================================
# 2. Matched-Budget Baseline Trainer (LeWM, LeWM-Wide, CALI-SV)
# =============================================================================

def train_baseline_arm_v75(
    arm: str,
    seed: int,
    sample_seq_fn: Callable[[torch.Generator], Tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    K: int,
    dev: torch.device,
) -> Tuple[nn.Module, float]:
    """Train 64-D GeneralViT96 baseline (`LeWM`, capacity-matched `LeWM-Wide`, or `CALI-SV`)."""
    s_init = core.derive_seed(seed, purpose_id=40)
    torch.manual_seed(s_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_init)
    d_z = 64
    d_model = 232 if arm == "LeWM-Wide" else 192
    enc = core.GeneralViT96(d_model=d_model, depth=4, heads=4, d_z=d_z, drop=0.0).to(dev)
    dyn = nn.Sequential(
        nn.Linear(2 * d_z + 2, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, d_z),
    ).to(dev)
    inv1 = nn.Sequential(nn.Linear(2 * d_z, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 2)).to(dev)
    params = list(enc.parameters()) + list(dyn.parameters()) + (list(inv1.parameters()) if arm == "CALI-SV" else [])
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    g_data = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=41))
    g_sig = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=42))
    use_amp = (dev.type == "cuda")

    t0 = time.perf_counter()
    for step in range(steps):
        enc.train(); dyn.train(); inv1.train()
        lr = 5e-4 * (step + 1) / 100.0 if step < 100 else 5e-5 + 0.5 * (5e-4 - 5e-5) * (1 + math.cos(math.pi * (step - 100) / max(1, steps - 100)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        x_seq, a_seq = sample_seq_fn(g_data)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z = enc(x_seq)
        z = z.float()
        zp, zc = z[:, 0], z[:, 1]
        lf = z.new_tensor(0.0)
        for k in range(K):
            zn = zc + dyn(torch.cat([zp, zc, a_seq[:, 1 + k]], dim=-1))
            lf = lf + (0.92 ** k) * F.mse_loss(zn, z[:, 2 + k])
            zp, zc = zc, zn
        loss = (lf / K) + 0.09 * core.sigreg_epps_pulley(z, g_sig)
        if arm == "CALI-SV":
            a_hat = inv1(torch.cat([z[:, 1:-1], z[:, 2:] - z[:, 1:-1]], dim=-1))
            loss = loss + 0.5 * F.mse_loss(a_hat, a_seq[:, 1:])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()

    enc.eval()
    for p_ in enc.parameters():
        p_.requires_grad_(False)
    return enc, round(time.perf_counter() - t0, 1)


# =============================================================================
# 3. Frozen Zero-Search Action-Chunk Actor + Fixed dt=1 Live Push-T Rollouts
# =============================================================================

def train_frozen_chunk_actor(
    z_tr: torch.Tensor,
    act_abs_norm_tr: torch.Tensor,
    ep_tr: np.ndarray,
    seed: int,
    dev: torch.device,
    chunk_k: int = 8,
    steps: int = 1400,
) -> core.ZeroSearchChunkActor:
    """Train identical pure-visual Zero-Search Action-Chunk readout on FROZEN z_tr."""
    s_act = core.derive_seed(seed, purpose_id=60)
    torch.manual_seed(s_act)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_act)
    d_z = z_tr.shape[-1]

    prev_idx, cur_idx, prev_chunks, tgt_chunks = [], [], [], []
    act_cpu = act_abs_norm_tr.cpu().numpy()
    for e_id in np.unique(ep_tr):
        ix = np.where(ep_tr == e_id)[0]
        L = len(ix)
        for t in range(L):
            tp = max(0, t - 1)
            prev_idx.append(ix[tp])
            cur_idx.append(ix[t])
            pc = np.zeros((chunk_k, 2), dtype=np.float32)
            for j in range(chunk_k):
                src = t - chunk_k + j
                if src >= 0:
                    pc[j] = act_cpu[ix[src]]
            prev_chunks.append(pc.reshape(-1))
            tc = np.stack([act_cpu[ix[min(L - 1, t + j)]] for j in range(chunk_k)], axis=0)
            tgt_chunks.append(tc)

    prev_idx_t = torch.tensor(prev_idx, device=dev, dtype=torch.long)
    cur_idx_t = torch.tensor(cur_idx, device=dev, dtype=torch.long)
    prev_c_t = torch.from_numpy(np.stack(prev_chunks)).to(dev)
    tgt_c_t = torch.from_numpy(np.stack(tgt_chunks)).to(dev)
    N = len(prev_idx_t)

    actor = core.ZeroSearchChunkActor(d_z=d_z, chunk_k=chunk_k).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=5e-5)
    g = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=61))
    bs = min(128, max(16, N))

    actor.train()
    for _ in range(steps):
        bi = torch.randint(0, N, (bs,), generator=g, device=dev)
        pred = actor(z_tr[prev_idx_t[bi]], z_tr[cur_idx_t[bi]], prev_c_t[bi])
        loss = F.smooth_l1_loss(pred, tgt_c_t[bi], beta=0.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
        opt.step()
        sched.step()
    actor.eval()
    return actor


@torch.no_grad()
def eval_live_pusht_control_dt1(
    enc: nn.Module,
    actor: core.ZeroSearchChunkActor,
    bg_mode: str,
    seed: int,
    n_episodes: int,
    gx: torch.Tensor,
    gy: torch.Tensor,
    dev: torch.device,
    max_steps: int = 200,
    replan_every: int = 4,
) -> Dict[str, float]:
    """
    Live 100% pure-pixel closed-loop rollouts in official `gym_pusht/PushT-v0` using
    `core.OnlineChunkController` (EXACT dt=1 latent velocity alignment at every replan!).
    """
    import pymunk
    assert str(getattr(pymunk, "version", "")).startswith("6.11"), (
        f"Expected pymunk 6.11.x for official gym_pusht, got {getattr(pymunk, 'version', None)}"
    )
    import gymnasium as gym
    import gym_pusht  # noqa: F401

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    aa = 0.75 / 96.0
    bg_pid = 70 if bg_mode == "clean" else (71 if bg_mode == "train_distract" else 72)
    rng = np.random.default_rng(core.derive_seed(seed, purpose_id=bg_pid) & 0xFFFFFFFF)
    ctrl = core.OnlineChunkController(enc, actor, replan_every=replan_every, dev=dev)

    max_covs, final_covs, sr75, sr95, lats = [], [], [], [], []
    for ep in range(n_episodes):
        ep_seed = int(core.derive_seed(seed, purpose_id=75, step=ep) & 0x7FFFFFFF)
        obs, info = env.reset(seed=ep_seed)
        ph0 = float(rng.uniform(-math.pi, math.pi))
        omega = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.55))
        ctrl.reset()

        def proc_obs(px_u8: np.ndarray, step_i: int) -> torch.Tensor:
            im = torch.from_numpy(px_u8.transpose(2, 0, 1).copy()).to(dev, dtype=torch.float32).unsqueeze(0).mul_(1.0 / 255.0)
            if bg_mode == "clean":
                return im
            al = torch.from_numpy((px_u8.min(axis=-1) > 240).astype(np.float32)).to(dev).view(1, 1, 96, 96)
            ph = ph0 + omega * step_i
            et = torch.tensor([[math.cos(ph), math.sin(ph)]], device=dev, dtype=torch.float32)
            bg = make_bg_tensor_96(bg_mode, et, gx, gy, aa)
            return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

        best_cov = float(info.get("coverage", 0.0))
        last_cov = best_cov
        solved = False

        for st in range(max_steps):
            a_norm, lat_ms = ctrl.act(obs["pixels"].copy(), st, proc_obs)
            if lat_ms is not None:
                lats.append(lat_ms)
            obs, rew, term, trunc, info = env.step((a_norm * 512.0).astype(np.float32))
            cov = float(info.get("coverage", rew))
            last_cov = cov
            if cov > best_cov:
                best_cov = cov
            if bool(info.get("is_success", False)) or cov >= 0.95:
                solved = True
            if term or trunc:
                break

        max_covs.append(best_cov)
        final_covs.append(last_cov)
        sr75.append(1.0 if best_cov >= 0.75 else 0.0)
        sr95.append(1.0 if solved else 0.0)

    env.close()
    return {
        "mean_max_cov": float(np.mean(max_covs)),
        "mean_final_cov": float(np.mean(final_covs)),
        "sr_75": float(np.mean(sr75)),
        "sr_95": float(np.mean(sr95)),
        "latency_ms": float(np.mean(lats)) if lats else 0.0,
        "n_episodes": n_episodes,
    }


# =============================================================================
# 4. Isolated Weakly-Supervised Palette-Teacher Upper-Bound Diagnostic Audit
# =============================================================================

@torch.no_grad()
def run_isolated_palette_teacher_audit(
    im_te_u8: torch.Tensor,
    bo_te: torch.Tensor,
    ztr: torch.Tensor,
    bo_tr: torch.Tensor,
    z_te_clean: torch.Tensor,
    z_te_ood: torch.Tensor,
) -> Dict[str, Any]:
    """
    EXPLICITLY SEPARATED Weakly-Supervised Upper-Bound Diagnostic (`orientation_sources/direction_loss.py`).
    NEVER used during pure-SSL training! Evaluates the Prop. 4 paired-view error budget
    (delta, epsilon, rho, lower_bound, measured_r2) on held-out Official test episodes 160..205.
    """
    import direction_loss as dloss

    y_tr = torch.stack([torch.cos(bo_tr[:, 2]), torch.sin(bo_tr[:, 2])], dim=-1).float()
    y_te = torch.stack([torch.cos(bo_te[:, 2]), torch.sin(bo_te[:, 2])], dim=-1).float()
    t_clean = dloss.clean_t_teacher(im_te_u8).to(y_te.device)
    _, dec_r = core.ridge_r2(ztr, y_tr, z_te_clean, y_te)
    pred_clean = core.apply_ridge(z_te_clean, dec_r)
    pred_ood = core.apply_ridge(z_te_ood, dec_r)
    audit = dloss.transfer_audit(pred_clean, pred_ood, t_clean, y_te)
    audit["teacher_clean_r2_unclipped"] = core.r2_score_unclipped(y_te, t_clean)
    audit["diagnostic_only_never_in_ssl_training"] = True
    return audit


# =============================================================================
# 5. Multi-Seed Summary & Paired Win-Count Aggregation
# =============================================================================

def summarize_seeds(seed_records: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arms": {}, "paired_win_counts_full_vs_baselines": {}}
    for arm in arms:
        rows = [r["arms"][arm] for r in seed_records]
        agg: Dict[str, Any] = {}
        keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float))]
        for k in keys:
            vals = [float(x[k]) for x in rows if k in x]
            agg[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": vals,
            }
        for subk in ("live_clean", "live_seen_dist", "live_ood_dist", "fov32", "isolated_palette_teacher_audit"):
            if subk in rows[0] and isinstance(rows[0][subk], dict):
                sagg = {}
                for mk, mv in rows[0][subk].items():
                    if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                        vals = [float(x[subk][mk]) for x in rows if mk in x[subk]]
                        sagg[mk] = {
                            "mean": float(np.mean(vals)),
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            "per_seed": vals,
                        }
                agg[subk] = sagg
        out["arms"][arm] = agg

    # Paired seed win counts for SCG-JEPA-v7.5-Full vs every baseline on core headline metrics
    full_name = "SCG-JEPA-v7.5-Full"
    if full_name in arms:
        for base_arm in ("LeWM", "LeWM-Wide", "CALI-SV", "SCG-JEPA-v7.5-NoP9"):
            if base_arm not in arms:
                continue
            wins: Dict[str, str] = {}
            for mk in ("r2_bxy", "r2_brot_lin", "r2_brot_quad", "r2_brot_mlp", "ood_zs_bxy", "ood_zs_brot_lin"):
                if mk in seed_records[0]["arms"][full_name]:
                    w = sum(1 for r in seed_records if r["arms"][full_name][mk] > r["arms"][base_arm][mk])
                    wins[mk] = f"{w}/{len(seed_records)}"
            for subk in ("live_clean", "live_seen_dist", "live_ood_dist"):
                if subk in seed_records[0]["arms"][full_name]:
                    w = sum(
                        1 for r in seed_records
                        if r["arms"][full_name][subk]["mean_max_cov"] > r["arms"][base_arm][subk]["mean_max_cov"]
                    )
                    wins[f"{subk}.mean_max_cov"] = f"{w}/{len(seed_records)}"
            out["paired_win_counts_full_vs_baselines"][base_arm] = wins
    return out


# =============================================================================
# 6. Main 3-Seed Formal Runner
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast minimal sanity run")
    ap.add_argument("--suite", choices=["all", "monochrome", "official"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps_base", type=int, default=1800)
    ap.add_argument("--steps_c", type=int, default=900)
    ap.add_argument("--steps_f", type=int, default=900)
    ap.add_argument("--n_live_eps", type=int, default=16)
    ap.add_argument("--out", type=str, default=os.path.join(PAPER2_DIR, "results", "formal_3seeds.json"))
    args = ap.parse_args()

    seeds = [0] if args.smoke else list(args.seeds)
    steps_base = 6 if args.smoke else args.steps_base
    steps_c = 3 if args.smoke else args.steps_c
    steps_f = 3 if args.smoke else args.steps_f
    actor_steps = 20 if args.smoke else 1400
    n_live_eps = 2 if args.smoke else args.n_live_eps
    live_max_steps = 12 if args.smoke else 200

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")
    ys = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=dev)
    xs = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx, gy = gx[None], gy[None]

    K, bs = 4, (8 if args.smoke else 48)
    b_pair = 8 if args.smoke else 64
    ar_s = torch.arange(K + 2, device=dev)[None]
    ar_a = torch.arange(K + 1, device=dev)[None]

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dig_path = out_path.with_name(out_path.stem + "_digest.json")

    results: Dict[str, Any] = {
        "benchmark": "SCG-JEPA_Paper2_v7.5_Formal_3Seeds_and_Live_PushT_Control",
        "device": str(dev),
        "protocol": {
            "seeds": seeds,
            "arms": ARMS,
            "latent_dim": 64,
            "pure_ssl": True,
            "zero_2d_harmonics": True,
            "zero_c4": True,
            "zero_pixel_decoder": True,
            "zero_palette_rules": True,
            "zero_pretraining": True,
            "unclipped_r2": True,
            "exact_dt1_live_velocity": True,
            "steps_baseline": steps_base,
            "steps_scg_coarse": steps_c,
            "steps_scg_fine": steps_f,
            "live_eval_episodes_per_seed": n_live_eps,
        },
        "suites": {},
    }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        digest = {k: v for k, v in results.items() if k != "suites"}
        digest["suites"] = {sk: sv["summary"] for sk, sv in results["suites"].items()}
        dig_path.write_text(json.dumps(digest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # SUITE A: 96x96 100% MONOCHROME T-Block DISTRACTING (+ Unseen OOD)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "monochrome"):
        print(f"=== SUITE A: 96x96 100% MONOCHROME DISTRACTING (+ Unseen OOD) | Seeds={seeds} ===", flush=True)
        n_tr_m = 40 if args.smoke else 1600
        n_ev_m = 20 if args.smoke else 220
        n_tr_ev_m = 20 if args.smoke else 400
        suite_a_seeds: List[Dict[str, Any]] = []

        for sid in seeds:
            t_s = time.perf_counter()
            tr, te, oo = load_or_generate_monochrome_split(out_path.parent / "_mono_cache", sid, n_tr_m, n_ev_m)
            p_tr, b_tr, a_tr, e_tr = [torch.from_numpy(tr[k]).to(dev) for k in ("p", "b", "a", "eta")]
            p_te, b_te, e_te = [torch.from_numpy(te[k]).to(dev) for k in ("p", "b", "eta")]
            p_oo, b_oo, e_oo = [torch.from_numpy(oo[k]).to(dev) for k in ("p", "b", "eta")]

            ep_tr_m = np.repeat(np.arange(0, n_tr_ev_m), 24)
            ep_te_m = np.repeat(np.arange(10000, 10000 + n_ev_m), 24)
            ep_oo_m = np.repeat(np.arange(20000, 20000 + n_ev_m), 24)
            core.assert_disjoint_episodes(ep_tr_m, ep_te_m, "mono:train", "mono:id_test")
            core.assert_disjoint_episodes(ep_tr_m, ep_oo_m, "mono:train", "mono:ood_test")

            def s_seq_m(g):
                idx = torch.randperm(n_tr_m, generator=g, device=dev)[:bs]
                t0 = torch.randint(0, 24 - (K + 1), (bs, 1), generator=g, device=dev)
                xi = render_monochrome_t_96(
                    p_tr[idx[:, None], t0 + ar_s].reshape(-1, 2),
                    b_tr[idx[:, None], t0 + ar_s].reshape(-1, 3),
                    e_tr[idx[:, None], t0 + ar_s].reshape(-1, 2), "train_distract", gx, gy
                ).reshape(bs, K + 2, 3, 96, 96)
                return xi, a_tr[idx[:, None], t0 + ar_a]

            def s_pair_m(g):
                idx = torch.randperm(n_tr_m, generator=g, device=dev)[:b_pair]
                ta = torch.randint(0, 10, (b_pair,), generator=g, device=dev)
                tb = ta + torch.randint(8, 15, (b_pair,), generator=g, device=dev)
                return (
                    render_monochrome_t_96(p_tr[idx, ta], b_tr[idx, ta], e_tr[idx, ta], "train_distract", gx, gy),
                    render_monochrome_t_96(p_tr[idx, tb], b_tr[idx, tb], e_tr[idx, tb], "train_distract", gx, gy),
                )

            def enc_mono(enc_m, pf, bf, ef, bm, is_scg=False):
                zl, ml, gl = [], [], []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    for i in range(0, len(pf), 256):
                        xi = render_monochrome_t_96(pf[i:i + 256], bf[i:i + 256], ef[i:i + 256], bm, gx, gy)
                        if is_scg:
                            z, mu, geq = enc_m.forward_with_aux(xi)
                            zl.append(z.float()); ml.append(mu.float())
                            if geq is not None:
                                gl.append(geq.float())
                        else:
                            zl.append(enc_m(xi).float())
                return torch.cat(zl), (torch.cat(ml) if ml else None), (torch.cat(gl) if gl else None)

            p_tr_f, b_tr_f, e_tr_f = p_tr[:n_tr_ev_m].reshape(-1, 2), b_tr[:n_tr_ev_m].reshape(-1, 3), e_tr[:n_tr_ev_m].reshape(-1, 2)
            p_te_f, b_te_f, e_te_f = p_te.reshape(-1, 2), b_te.reshape(-1, 3), e_te.reshape(-1, 2)
            p_oo_f, b_oo_f, e_oo_f = p_oo.reshape(-1, 2), b_oo.reshape(-1, 3), e_oo.reshape(-1, 2)

            arm_out: Dict[str, Any] = {}
            shared_coarse, t_c_shared = None, 0.0
            for arm in ARMS:
                s2_stats = None
                if arm.startswith("SCG-JEPA-v7.5"):
                    if shared_coarse is None:
                        shared_coarse, t_c_shared = core.train_stage1_v75(sid, s_seq_m, s_pair_m, steps_c=steps_c, dev=dev, K=K)
                    use_p9 = (arm == "SCG-JEPA-v7.5-Full")
                    fov, eq_h, dt_f, s2_stats = core.train_stage2_v75(
                        sid, use_p9_star=use_p9, coarse=shared_coarse, sample_seq_fn=s_seq_m, zoom=0.46, steps_f=steps_f, dev=dev, K=K
                    )
                    enc = core.SCGv75FullEncoder(shared_coarse, fov, eq_h, zoom=0.46, bg_floor_eval=0.04).eval()
                    dt = round(t_c_shared + dt_f, 1)
                    is_scg = True
                else:
                    enc, dt = train_baseline_arm_v75(arm, sid, s_seq_m, steps=steps_base, K=K, dev=dev)
                    is_scg = False

                ztr, _, gtr = enc_mono(enc, p_tr_f, b_tr_f, e_tr_f, "train_distract", is_scg)
                zte, mute, gte = enc_mono(enc, p_te_f, b_te_f, e_te_f, "train_distract", is_scg)
                zoo, muoo, goo = enc_mono(enc, p_oo_f, b_oo_f, e_oo_f, "unseen_ood_distract", is_scg)
                m = core.eval_full_audit(
                    ztr, p_tr_f, b_tr_f, e_tr_f, zte, p_te_f, b_te_f, e_te_f,
                    zoo=zoo, b_ood=b_oo_f, ep_tr=ep_tr_m, ep_ood=ep_oo_m,
                    mu_te=mute, mu_oo=muoo, g_tr=gtr, g_te=gte, g_oo=goo,
                    regime="monochrome", dist=True, seed=sid,
                )
                m["train_sec"] = dt
                m["n_params"] = sum(p.numel() for p in enc.parameters())
                if is_scg:
                    m["fov32"] = core.eval_full_audit(
                        ztr[:, 32:], p_tr_f, b_tr_f, e_tr_f, zte[:, 32:], p_te_f, b_te_f, e_te_f,
                        zoo=zoo[:, 32:], b_ood=b_oo_f, ep_tr=ep_tr_m, ep_ood=ep_oo_m,
                        regime="monochrome", dist=True, seed=sid,
                    )
                if s2_stats is not None:
                    m["stage2_stats"] = s2_stats
                arm_out[arm] = m
                del enc
            del shared_coarse

            print(
                f"  [Suite A Seed {sid} | {time.perf_counter()-t_s:.1f}s]\n    "
                + "\n    ".join(
                    f"{a:18s} ({arm_out[a]['n_params']/1e6:.2f}M): bxy={arm_out[a]['r2_bxy']:.3f}, "
                    f"bRot(lin={arm_out[a]['r2_brot_lin']:.3f},quad={arm_out[a]['r2_brot_quad']:.3f},mlp={arm_out[a]['r2_brot_mlp']:.3f}), "
                    f"eta={arm_out[a]['r2_eta']:.3f}, eR={arm_out[a]['erank']:.1f}, "
                    f"OOD(bxy={arm_out[a]['ood_zs_bxy']:.3f},rot={arm_out[a]['ood_zs_brot_lin']:.3f},refit={arm_out[a]['ood_refit_brot_epclean']:.3f})"
                    for a in ARMS
                ),
                flush=True,
            )
            suite_a_seeds.append({"seed_id": sid, "arms": arm_out})
            results["suites"]["monochrome_96_distracting"] = {
                "summary": summarize_seeds(suite_a_seeds, ARMS),
                "seeds": suite_a_seeds,
            }
            save_now()

    # -------------------------------------------------------------------------
    # SUITE B1 & B2: OFFICIAL 96x96 lerobot/pusht + LIVE gym_pusht/PushT-v0
    # -------------------------------------------------------------------------
    if args.suite in ("all", "official"):
        import pyarrow.parquet as pq

        hf_dir = os.path.join(SCRATCH, "hf_pusht_official")
        data = _load_official_96_cache(hf_dir)
        t_img = pq.read_table(os.path.join(hf_dir, "pusht_image", "data", "chunk-000", "file-000.parquet"), columns=["action"])
        act_abs_norm = (np.stack(t_img["action"].to_numpy()).astype(np.float32) / 512.0).clip(0.0, 1.0)

        eps = data["episode_index"]
        tr_m, te_m = eps < 160, eps >= 160
        im_tr, bg_tr = torch.from_numpy(data["img96"][tr_m]).to(dev), torch.from_numpy(data["bg_mask96"][tr_m]).to(dev)
        po_tr, bo_tr, ao_tr = [torch.from_numpy(data[k][tr_m]).to(dev) for k in ("p_norm", "b_pose", "a_rel")]
        act_abs_tr = torch.from_numpy(act_abs_norm[tr_m]).to(dev)
        im_te, bg_te = torch.from_numpy(data["img96"][te_m]).to(dev), torch.from_numpy(data["bg_mask96"][te_m]).to(dev)
        po_te, bo_te = [torch.from_numpy(data[k][te_m]).to(dev) for k in ("p_norm", "b_pose")]
        ep_tr, ep_te = eps[tr_m], eps[te_m]
        core.assert_disjoint_episodes(ep_tr, ep_te, "official:train", "official:test")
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

        def comp(iu, bu, et, bm):
            im = iu.float().mul_(1.0 / 255.0)
            if bm == "clean":
                return im
            al = bu.float().mul_(1.0 / 255.0)
            return (im * (1.0 - al) + make_bg_tensor_96(bm, et, gx, gy, aa) * al).clamp(0.0, 1.0)

        def enc_off(enc_m, iu, bu, et, bm, is_scg=False):
            zl, ml, gl = [], [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for i in range(0, len(iu), 256):
                    xi = comp(iu[i:i + 256], bu[i:i + 256], et[i:i + 256], bm)
                    if is_scg:
                        z, mu, geq = enc_m.forward_with_aux(xi)
                        zl.append(z.float()); ml.append(mu.float())
                        if geq is not None:
                            gl.append(geq.float())
                    else:
                        zl.append(enc_m(xi).float())
            return torch.cat(zl), (torch.cat(ml) if ml else None), (torch.cat(gl) if gl else None)

        for suite_key, suite_title, bm, do_ood in [
            ("official_pusht_96_clean", "SUITE B1: OFFICIAL 96x96 CLEAN + LIVE gym_pusht/PushT-v0", "clean", False),
            ("official_pusht_96_distracting", "SUITE B2: OFFICIAL 96x96 DISTRACTING (+ Unseen OOD) + LIVE gym_pusht/PushT-v0", "train_distract", True),
        ]:
            print(f"\n=== {suite_title} | Seeds={seeds} ===", flush=True)
            s_list: List[Dict[str, Any]] = []
            for sid in seeds:
                t_s = time.perf_counter()
                et_tr = mk_eta(ep_tr, int(core.derive_seed(sid, purpose_id=80) & 0xFFFFFFFF))
                et_te = mk_eta(ep_te, int(core.derive_seed(sid, purpose_id=81) & 0xFFFFFFFF))
                et_oo = mk_eta(ep_te, int(core.derive_seed(sid, purpose_id=82) & 0xFFFFFFFF))

                def s_seq_o(g, _bm=bm, _et=et_tr):
                    eids = torch.randperm(160, generator=g, device=dev)[:bs]
                    max_off = (tr_lens[eids] - (K + 2)).clamp(min=1)
                    off = (torch.rand(bs, generator=g, device=dev) * max_off.float()).long()
                    st = tr_starts[eids] + off
                    fidx = (st[:, None] + ar_s).reshape(-1)
                    return comp(im_tr[fidx], bg_tr[fidx], _et[fidx], _bm).reshape(bs, K + 2, 3, 96, 96), ao_tr[st[:, None] + ar_a]

                def s_pair_o(g, _bm=bm, _et=et_tr):
                    eids = torch.randperm(160, generator=g, device=dev)[:b_pair]
                    lag = torch.randint(8, 18, (b_pair,), generator=g, device=dev).minimum((tr_lens[eids] - 1).clamp(min=1))
                    mx = (tr_lens[eids] - lag).clamp(min=1)
                    o1 = (torch.rand(b_pair, generator=g, device=dev) * mx.float()).long()
                    i1, i2 = tr_starts[eids] + o1, tr_starts[eids] + o1 + lag
                    return comp(im_tr[i1], bg_tr[i1], _et[i1], _bm), comp(im_tr[i2], bg_tr[i2], _et[i2], _bm)

                arm_out = {}
                shared_coarse, t_c_shared = None, 0.0
                for arm in ARMS:
                    s2_stats = None
                    if arm.startswith("SCG-JEPA-v7.5"):
                        if shared_coarse is None:
                            shared_coarse, t_c_shared = core.train_stage1_v75(sid, s_seq_o, s_pair_o, steps_c=steps_c, dev=dev, K=K)
                        use_p9 = (arm == "SCG-JEPA-v7.5-Full")
                        fov, eq_h, dt_f, s2_stats = core.train_stage2_v75(
                            sid, use_p9_star=use_p9, coarse=shared_coarse, sample_seq_fn=s_seq_o, zoom=0.40, steps_f=steps_f, dev=dev, K=K
                        )
                        enc = core.SCGv75FullEncoder(shared_coarse, fov, eq_h, zoom=0.40, bg_floor_eval=0.04).eval()
                        dt = round(t_c_shared + dt_f, 1)
                        is_scg = True
                    else:
                        enc, dt = train_baseline_arm_v75(arm, sid, s_seq_o, steps=steps_base, K=K, dev=dev)
                        is_scg = False

                    ztr, _, gtr = enc_off(enc, im_tr, bg_tr, et_tr, bm, is_scg)
                    zte, mute, gte = enc_off(enc, im_te, bg_te, et_te, bm, is_scg)
                    zoo, muoo, goo = enc_off(enc, im_te, bg_te, et_oo, "unseen_ood_distract", is_scg) if do_ood else (None, None, None)

                    m = core.eval_full_audit(
                        ztr, po_tr, bo_tr, et_tr, zte, po_te, bo_te, et_te,
                        zoo=zoo, b_ood=bo_te if do_ood else None,
                        ep_tr=ep_tr, ep_ood=ep_te if do_ood else None,
                        mu_te=mute, mu_oo=muoo, g_tr=gtr, g_te=gte, g_oo=goo,
                        regime="official", dist=(bm != "clean"), seed=sid,
                    )
                    m["train_sec"] = dt
                    m["n_params"] = sum(p.numel() for p in enc.parameters())
                    if is_scg:
                        m["fov32"] = core.eval_full_audit(
                            ztr[:, 32:], po_tr, bo_tr, et_tr, zte[:, 32:], po_te, bo_te, et_te,
                            zoo=zoo[:, 32:] if do_ood and zoo is not None else None,
                            b_ood=bo_te if do_ood else None,
                            ep_tr=ep_tr, ep_ood=ep_te if do_ood else None,
                            regime="official", dist=(bm != "clean"), seed=sid,
                        )
                    if s2_stats is not None:
                        m["stage2_stats"] = s2_stats

                    # Isolated Weakly-Supervised Palette-Teacher Upper-Bound Diagnostic (B2 only, NEVER in SSL!)
                    if do_ood and zoo is not None:
                        zte_clean, _, _ = enc_off(enc, im_te, bg_te, et_te, "clean", is_scg)
                        m["isolated_palette_teacher_audit"] = run_isolated_palette_teacher_audit(
                            im_te, bo_te, ztr, bo_tr, zte_clean, zoo
                        )

                    # Train identical Zero-Search Action-Chunk head on FROZEN ztr & run LIVE dt=1 gym_pusht!
                    actor = train_frozen_chunk_actor(ztr, act_abs_tr, ep_tr, sid, dev, steps=actor_steps)
                    if bm == "clean":
                        m["live_clean"] = eval_live_pusht_control_dt1(
                            enc, actor, "clean", sid, n_live_eps, gx, gy, dev, max_steps=live_max_steps
                        )
                    else:
                        m["live_seen_dist"] = eval_live_pusht_control_dt1(
                            enc, actor, "train_distract", sid, n_live_eps, gx, gy, dev, max_steps=live_max_steps
                        )
                        m["live_ood_dist"] = eval_live_pusht_control_dt1(
                            enc, actor, "unseen_ood_distract", sid, n_live_eps, gx, gy, dev, max_steps=live_max_steps
                        )
                    arm_out[arm] = m
                    del enc, actor
                del shared_coarse

                parts = []
                for a in ARMS:
                    r = arm_out[a]
                    if bm == "clean":
                        lc = r["live_clean"]
                        ctl = f"LiveClean(cov={lc['mean_max_cov']:.3f},sr75={lc['sr_75']:.2f},ms={lc['latency_ms']:.1f})"
                    else:
                        lsd, lod = r["live_seen_dist"], r["live_ood_dist"]
                        ctl = (
                            f"OOD(bxy={r['ood_zs_bxy']:.3f},rot={r['ood_zs_brot_lin']:.3f}) "
                            f"LiveSeen={lsd['mean_max_cov']:.3f}(sr75={lsd['sr_75']:.2f}) "
                            f"LiveOOD={lod['mean_max_cov']:.3f}(sr75={lod['sr_75']:.2f})"
                        )
                    parts.append(
                        f"{a:18s} ({r['n_params']/1e6:.2f}M): bxy={r['r2_bxy']:.3f}, "
                        f"bRot(lin={r['r2_brot_lin']:.3f},quad={r['r2_brot_quad']:.3f},mlp={r['r2_brot_mlp']:.3f}), "
                        f"eta={r['r2_eta']:.3f}, eR={r['erank']:.1f}, {ctl}"
                    )
                print(f"  [{suite_key} Seed {sid} | {time.perf_counter()-t_s:.1f}s]\n    " + "\n    ".join(parts), flush=True)
                s_list.append({"seed_id": sid, "arms": arm_out})
                results["suites"][suite_key] = {"summary": summarize_seeds(s_list, ARMS), "seeds": s_list}
                save_now()

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    save_now()
    print(f"\n=== ALL PAPER #2 FORMAL SUITES + LIVE dt=1 PUSHT CONTROL DONE in {results['total_wall_seconds']:.1f}s -> {dig_path} ===", flush=True)


if __name__ == "__main__":
    main()
