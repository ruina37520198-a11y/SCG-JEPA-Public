"""
SCG-JEPA v8.0 Formal 5-Arm 3-Seed Benchmark + Live Official gym_pusht/PushT-v0 Dual-Branch Flow Control
========================================================================================================
100% PURE SELF-SUPERVISED & DOMAIN-AGNOSTIC (ZERO 2D harmonics, ZERO C4, ZERO pixel decoder, ZERO palette
rules, ZERO pretraining, ZERO test-OOD peeking!). Exact 64-D latent, 1,800-step encoder budget, drop=0.0:

  1. LeWM-Wide          (64-D, d_model=232, 2.49M, 1800 steps — capacity-matched >= SCG baseline)
  2. CALI-SV            (64-D, d_model=192, 1.75M, 1800 steps — single-view inverse-dynamics ablation)
  3. SCG-v8-NoCF        (64-D, 2.42M, 900+900 steps — exact v7.5.2 w/ P9*, WITHOUT Coarse-CF/inv1/[mu,22,40])
  4. SCG-v8-NoP9        (64-D, 2.42M, 900+900 steps — shares Stage-1 v8.0 Coarse-CF, Stage-2 WITHOUT P9*)
  5. SCG-JEPA-v8.0      (64-D, 2.42M, 900+900 steps — FULL: P7* + LocalSal24 + Coarse-CF + inv1 + CF-MJEPA
                         + SADL + P9* + Bounded [mu_t(2), z_c(22), z_f(40)])

Suites across 3 Independent Seeds (0, 1, 2):
  - Suite A  : 96x96 100% Monochrome Distracting (+ Unseen OOD, isolated pymunk 7.4 subprocess cache)
  - Suite B1 : Official 96x96 lerobot/pusht Clean + Live gym_pusht/PushT-v0 Dual-Branch Flow DiT
               (Pure-Pixel AND Pixels+agent_pos, 300 steps, 24 eps/seed = 72 live eps/arm)
  - Suite B2 : Official 96x96 lerobot/pusht Distracting (+ Unseen OOD) + Live gym_pusht/PushT-v0
               Seen-Distracting & Unseen-OOD (Pure-Pixel AND Pixels+agent_pos, 72 live eps/arm/regime)
             + Explicitly Isolated Weakly-Supervised Palette-Teacher Upper-Bound Diagnostic Audit.

Saves incrementally after EVERY arm & seed (with full --resume support) to:
  `paper3_control/results/v80_formal_3seeds.json` and `v80_formal_3seeds_digest.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import torch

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
from exp_paper2_formal_3seeds import (
    load_or_generate_monochrome_split,
    run_isolated_palette_teacher_audit,
    train_baseline_arm_v75,
)
from exp_v70_general_vit_benchmark import make_bg_tensor_96, render_monochrome_t_96, _load_official_96_cache


DEFAULT_ARMS = ["LeWM-Wide", "CALI-SV", "SCG-v8-NoCF", "SCG-v8-NoP9", "SCG-JEPA-v8.0"]
SUB_DICT_KEYS = (
    "fov_slice",
    "isolated_palette_teacher_audit",
    "flow_purepx_clean",
    "flow_pixpos_clean",
    "flow_purepx_seen_dist",
    "flow_purepx_ood_dist",
    "flow_pixpos_seen_dist",
    "flow_pixpos_ood_dist",
)


def summarize_v80_seeds(seed_records: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arms": {}, "paired_win_counts_v80_vs_baselines": {}}
    present_arms = [a for a in arms if all(a in r["arms"] for r in seed_records)]
    for arm in present_arms:
        rows = [r["arms"][arm] for r in seed_records]
        agg: Dict[str, Any] = {}
        for k, v in rows[0].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals = [float(x[k]) for x in rows if k in x]
                agg[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "per_seed": vals,
                }
        for subk in SUB_DICT_KEYS:
            if subk in rows[0] and isinstance(rows[0][subk], dict):
                sagg: Dict[str, Any] = {}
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

    full_name = "SCG-JEPA-v8.0"
    if full_name in present_arms:
        for base_arm in present_arms:
            if base_arm == full_name:
                continue
            wins: Dict[str, str] = {}
            for mk in ("r2_bxy", "r2_brot_lin", "r2_brot_quad", "r2_brot_mlp", "ood_zs_bxy", "ood_zs_brot_lin", "ood_zs_brot_mlp"):
                if mk in seed_records[0]["arms"][full_name] and mk in seed_records[0]["arms"][base_arm]:
                    w = sum(1 for r in seed_records if r["arms"][full_name][mk] > r["arms"][base_arm][mk])
                    wins[mk] = f"{w}/{len(seed_records)}"
            for subk in ("flow_purepx_clean", "flow_pixpos_clean", "flow_purepx_seen_dist", "flow_purepx_ood_dist", "flow_pixpos_seen_dist", "flow_pixpos_ood_dist"):
                if subk in seed_records[0]["arms"][full_name] and subk in seed_records[0]["arms"][base_arm]:
                    for cm in ("mean_max_cov", "sr_75", "sr_95"):
                        w = sum(1 for r in seed_records if r["arms"][full_name][subk][cm] > r["arms"][base_arm][subk][cm])
                        wins[f"{subk}.{cm}"] = f"{w}/{len(seed_records)}"
            out["paired_win_counts_v80_vs_baselines"][base_arm] = wins
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--suite", choices=["all", "monochrome", "official"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", type=str, nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--steps_base", type=int, default=1800)
    ap.add_argument("--steps_c", type=int, default=900)
    ap.add_argument("--steps_f", type=int, default=900)
    ap.add_argument("--pol_steps", type=int, default=4000)
    ap.add_argument("--n_live_eps", type=int, default=16)
    ap.add_argument("--ode_steps", type=int, default=6)
    ap.add_argument("--out", type=str, default=os.path.join(CTRL_DIR, "results", "v80_formal_3seeds.json"))
    args = ap.parse_args()

    seeds = [0] if args.smoke else list(args.seeds)
    arms = list(args.arms)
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
        results["protocol"]["seeds"] = seeds
        results["protocol"]["arms"] = arms
        results["protocol"]["pol_steps"] = pol_steps
        results["protocol"]["live_eval_episodes_per_seed"] = n_live_eps
        results["protocol"]["ode_steps_rk2"] = ode_steps
        results["protocol"]["batched_live_eval"] = True
        print(f"Resuming {out_path} (loaded suites: {list(results.get('suites', {}).keys())})", flush=True)
    else:
        results = {
            "benchmark": "SCG-JEPA_v8.0_Formal_5Arm_3Seeds_and_DualBranch_Flow_PushT",
            "device": str(dev),
            "protocol": {
                "seeds": seeds,
                "arms": arms,
                "latent_dim": 64,
                "pure_ssl": True,
                "zero_2d_harmonics": True,
                "zero_c4": True,
                "zero_pixel_decoder": True,
                "zero_palette_rules": True,
                "zero_pretraining": True,
                "unclipped_r2": True,
                "exact_dt1_live_velocity": True,
                "dual_branch_layernorm_flow_dit": True,
                "cf_max_alpha": 0.28,
                "inv_weight": 0.45,
                "steps_baseline": steps_base,
                "steps_scg_coarse": steps_c,
                "steps_scg_fine": steps_f,
                "pol_steps": pol_steps,
                "live_eval_episodes_per_seed": n_live_eps,
                "live_max_steps": live_max_steps,
                "ode_steps_rk2": ode_steps,
            },
            "suites": {},
        }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        digest = {k: v for k, v in results.items() if k != "suites"}
        digest["suites"] = {sk: sv["summary"] for sk, sv in results["suites"].items()}
        dig_path.write_text(json.dumps(digest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def get_or_create_seed_record(suite_key: str, sid: int) -> Dict[str, Any]:
        s_dict = results["suites"].setdefault(suite_key, {"summary": {}, "seeds": []})
        for rec in s_dict["seeds"]:
            if rec["seed_id"] == sid:
                return rec
        rec = {"seed_id": sid, "arms": {}}
        s_dict["seeds"].append(rec)
        return rec

    # -------------------------------------------------------------------------
    # SUITE A: 96x96 100% MONOCHROME DISTRACTING (+ Unseen OOD)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "monochrome"):
        suite_key = "monochrome_96_distracting"
        print(f"\n=== SUITE A: 96x96 100% MONOCHROME DISTRACTING (+ Unseen OOD) | Seeds={seeds} | Arms={arms} ===", flush=True)
        n_tr_m = 40 if args.smoke else 1600
        n_ev_m = 20 if args.smoke else 220
        n_tr_ev_m = 20 if args.smoke else 400
        mono_cache = pathlib.Path(PAPER2_DIR) / "results" / "_mono_cache"

        for sid in seeds:
            rec = get_or_create_seed_record(suite_key, sid)
            if args.resume and all(a in rec["arms"] for a in arms):
                print(f"  [Suite A Seed {sid}] SKIPPED (all arms complete)", flush=True)
                continue
            t_s = time.perf_counter()
            tr, te, oo = load_or_generate_monochrome_split(mono_cache, sid, n_tr_m, n_ev_m)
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

            shared_c80, dt_c80 = None, 0.0
            for arm in arms:
                if args.resume and arm in rec["arms"]:
                    print(f"    {arm:16s} [SKIPPED]", flush=True)
                    continue
                s2_stats = None
                if arm == "SCG-v8-NoCF":
                    c75, dt_c = core.train_stage1_v75(sid, s_seq_m, s_pair_m, steps_c=steps_c, dev=dev, K=K)
                    f75, eq75, dt_f, s2_stats = core.train_stage2_v75(sid, True, c75, s_seq_m, zoom=0.46, steps_f=steps_f, dev=dev, K=K)
                    enc = core.SCGv75FullEncoder(c75, f75, eq75, zoom=0.46, bg_floor_eval=0.04).eval()
                    dt, is_scg, fov_slice = round(dt_c + dt_f, 1), True, slice(32, 64)
                elif arm in ("SCG-v8-NoP9", "SCG-JEPA-v8.0"):
                    if shared_c80 is None:
                        shared_c80, dt_c80 = v80.train_stage1_v80(sid, s_seq_m, s_pair_m, steps_c=steps_c, dev=dev, d_c=22, K=K)
                    use_p9 = (arm == "SCG-JEPA-v8.0")
                    f80, eq80, dt_f, s2_stats = core.train_stage2_v75(
                        sid, use_p9, shared_c80, s_seq_m, zoom=0.46, steps_f=steps_f, dev=dev, d_f=40, d_ego=10, K=K
                    )
                    enc = v80.SCGv80FullEncoder(shared_c80, f80, eq80, zoom=0.46, bg_floor_eval=0.04, bound=3.0).eval()
                    dt, is_scg, fov_slice = round(dt_c80 + dt_f, 1), True, slice(24, 64)
                else:
                    enc, dt = train_baseline_arm_v75(arm, sid, s_seq_m, steps=steps_base, K=K, dev=dev)
                    is_scg, fov_slice = False, None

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
                if is_scg and fov_slice is not None:
                    m["fov_slice"] = core.eval_full_audit(
                        ztr[:, fov_slice], p_tr_f, b_tr_f, e_tr_f, zte[:, fov_slice], p_te_f, b_te_f, e_te_f,
                        zoo=zoo[:, fov_slice], b_ood=b_oo_f, ep_tr=ep_tr_m, ep_ood=ep_oo_m,
                        regime="monochrome", dist=True, seed=sid,
                    )
                if s2_stats is not None:
                    m["stage2_stats"] = s2_stats
                rec["arms"][arm] = m
                results["suites"][suite_key]["summary"] = summarize_v80_seeds(results["suites"][suite_key]["seeds"], arms)
                save_now()
                print(
                    f"    {arm:16s} ({m['n_params']/1e6:.2f}M, {dt:.0f}s): p={m['r2_p']:.3f} bxy={m['r2_bxy']:.3f} "
                    f"rot(lin={m['r2_brot_lin']:.3f},quad={m['r2_brot_quad']:.3f},mlp={m['r2_brot_mlp']:.3f}) "
                    f"eta={m['r2_eta']:.3f} OOD(bxy={m['ood_zs_bxy']:.3f},rot={m['ood_zs_brot_lin']:+.3f},mlp={m['ood_zs_brot_mlp']:+.3f})",
                    flush=True,
                )
                del enc
            del shared_c80
            print(f"  [Suite A Seed {sid} complete in {time.perf_counter()-t_s:.1f}s]", flush=True)

    # -------------------------------------------------------------------------
    # SUITE B1 & B2: OFFICIAL 96x96 lerobot/pusht + LIVE Dual-Branch Flow PushT
    # -------------------------------------------------------------------------
    if args.suite in ("all", "official"):
        import pyarrow.parquet as pq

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
            ("official_pusht_96_clean", "SUITE B1: OFFICIAL 96x96 CLEAN + LIVE DUAL-BRANCH FLOW", "clean", False),
            ("official_pusht_96_distracting", "SUITE B2: OFFICIAL 96x96 DISTRACTING (+ OOD) + LIVE DUAL-BRANCH FLOW", "train_distract", True),
        ]:
            print(f"\n=== {suite_title} | Seeds={seeds} | Arms={arms} ===", flush=True)
            for sid in seeds:
                rec = get_or_create_seed_record(suite_key, sid)
                if args.resume and all(a in rec["arms"] for a in arms):
                    print(f"  [{suite_key} Seed {sid}] SKIPPED (all arms complete)", flush=True)
                    continue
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

                shared_c80, dt_c80 = None, 0.0
                for arm in arms:
                    if args.resume and arm in rec["arms"]:
                        print(f"    {arm:16s} [SKIPPED]", flush=True)
                        continue
                    t_arm = time.perf_counter()
                    s2_stats = None
                    if arm == "SCG-v8-NoCF":
                        c75, dt_c = core.train_stage1_v75(sid, s_seq_o, s_pair_o, steps_c=steps_c, dev=dev, K=K)
                        f75, eq75, dt_f, s2_stats = core.train_stage2_v75(sid, True, c75, s_seq_o, zoom=0.40, steps_f=steps_f, dev=dev, K=K)
                        enc = core.SCGv75FullEncoder(c75, f75, eq75, zoom=0.40, bg_floor_eval=0.04).eval()
                        dt, is_scg, fov_slice = round(dt_c + dt_f, 1), True, slice(32, 64)
                    elif arm in ("SCG-v8-NoP9", "SCG-JEPA-v8.0"):
                        if shared_c80 is None:
                            shared_c80, dt_c80 = v80.train_stage1_v80(sid, s_seq_o, s_pair_o, steps_c=steps_c, dev=dev, d_c=22, K=K)
                        use_p9 = (arm == "SCG-JEPA-v8.0")
                        f80, eq80, dt_f, s2_stats = core.train_stage2_v75(
                            sid, use_p9, shared_c80, s_seq_o, zoom=0.40, steps_f=steps_f, dev=dev, d_f=40, d_ego=10, K=K
                        )
                        enc = v80.SCGv80FullEncoder(shared_c80, f80, eq80, zoom=0.40, bg_floor_eval=0.04, bound=3.0).eval()
                        dt, is_scg, fov_slice = round(dt_c80 + dt_f, 1), True, slice(24, 64)
                    else:
                        enc, dt = train_baseline_arm_v75(arm, sid, s_seq_o, steps=steps_base, K=K, dev=dev)
                        is_scg, fov_slice = False, None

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
                    if is_scg and fov_slice is not None:
                        m["fov_slice"] = core.eval_full_audit(
                            ztr[:, fov_slice], po_tr, bo_tr, et_tr, zte[:, fov_slice], po_te, bo_te, et_te,
                            zoo=zoo[:, fov_slice] if do_ood and zoo is not None else None,
                            b_ood=bo_te if do_ood else None,
                            ep_tr=ep_tr, ep_ood=ep_te if do_ood else None,
                            regime="official", dist=(bm != "clean"), seed=sid,
                        )
                    if s2_stats is not None:
                        m["stage2_stats"] = s2_stats

                    if do_ood and zoo is not None:
                        zte_clean, _, _ = enc_off(enc, im_te, bg_te, et_te, "clean", is_scg)
                        m["isolated_palette_teacher_audit"] = run_isolated_palette_teacher_audit(
                            im_te, bo_te, ztr, bo_tr, zte_clean, zoo
                        )

                    # Train identical Dual-Branch LayerNorm Flow DiT policies on frozen ztr!
                    pol_px = v80.train_dual_branch_flow_policy(ztr, None, act_m11_tr, ep_tr, sid, dev, steps=pol_steps)
                    pol_pp = v80.train_dual_branch_flow_policy(ztr, p_m11_tr, act_m11_tr, ep_tr, sid, dev, steps=pol_steps)
                    regimes = [("clean", "clean")] if bm == "clean" else [("seen_dist", "train_distract"), ("ood_dist", "unseen_ood_distract")]
                    for r_tag, r_bg in regimes:
                        m[f"flow_purepx_{r_tag}"] = v80.eval_live_dual_flow_pusht(
                            enc, pol_px, r_bg, False, sid, n_live_eps, gx, gy, dev, max_steps=live_max_steps, ode_steps=ode_steps
                        )
                        m[f"flow_pixpos_{r_tag}"] = v80.eval_live_dual_flow_pusht(
                            enc, pol_pp, r_bg, True, sid, n_live_eps, gx, gy, dev, max_steps=live_max_steps, ode_steps=ode_steps
                        )

                    rec["arms"][arm] = m
                    results["suites"][suite_key]["summary"] = summarize_v80_seeds(results["suites"][suite_key]["seeds"], arms)
                    save_now()

                    ood_s = f" OOD64(bxy={m['ood_zs_bxy']:.3f},rot={m['ood_zs_brot_lin']:+.3f},mlp={m['ood_zs_brot_mlp']:+.3f})" if do_ood else ""
                    if bm == "clean":
                        pxr, ppr = m["flow_purepx_clean"], m["flow_pixpos_clean"]
                        ctl = f"PurePx(cov={pxr['mean_max_cov']:.3f},sr75={pxr['sr_75']*100:.0f}%,sr95={pxr['sr_95']*100:.0f}%) PixPos(cov={ppr['mean_max_cov']:.3f},fin={ppr['mean_final_cov']:.3f},sr75={ppr['sr_75']*100:.0f}%,sr95={ppr['sr_95']*100:.0f}%)"
                    else:
                        s_px, o_px = m["flow_purepx_seen_dist"], m["flow_purepx_ood_dist"]
                        s_pp, o_pp = m["flow_pixpos_seen_dist"], m["flow_pixpos_ood_dist"]
                        ctl = (
                            f"PurePx[Seen={s_px['mean_max_cov']:.3f},OOD={o_px['mean_max_cov']:.3f}] "
                            f"PixPos[Seen={s_pp['mean_max_cov']:.3f}(sr75={s_pp['sr_75']*100:.0f}%,sr95={s_pp['sr_95']*100:.0f}%), "
                            f"OOD={o_pp['mean_max_cov']:.3f}(fin={o_pp['mean_final_cov']:.3f},sr75={o_pp['sr_75']*100:.0f}%,sr95={o_pp['sr_95']*100:.0f}%)]"
                        )
                    sal_s = f" cent={m['salience_id_cent_px96']:.2f}px" + (f"/{m['salience_ood_cent_px96']:.2f}px" if "salience_ood_cent_px96" in m else "") if "salience_id_cent_px96" in m else ""
                    print(
                        f"    {arm:16s} ({m['n_params']/1e6:.2f}M, {time.perf_counter()-t_arm:.0f}s): p={m['r2_p']:.3f} bxy={m['r2_bxy']:.3f} "
                        f"rot(lin={m['r2_brot_lin']:.3f},mlp={m['r2_brot_mlp']:.3f}){sal_s}{ood_s}\n"
                        f"      {ctl}",
                        flush=True,
                    )
                    del enc, pol_px, pol_pp
                del shared_c80
                print(f"  [{suite_key} Seed {sid} complete in {time.perf_counter()-t_s:.1f}s]", flush=True)

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    save_now()
    print(f"\n=== ALL SCG-JEPA v8.0 FORMAL SUITES + LIVE DUAL-BRANCH FLOW DONE in {results['total_wall_seconds']:.1f}s -> {dig_path} ===", flush=True)


if __name__ == "__main__":
    main()
