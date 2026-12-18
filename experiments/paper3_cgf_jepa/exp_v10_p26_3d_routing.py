r"""
SCG-JEPA v10.2 (`P25/P26/P30` Optimization Suite 1):
3D Visual Robotics (`OGBench visual-cube-single`) — Matched Frozen-Encoder Policy & World-Model A/B
====================================================================================================
Applies the positive empirical findings of Propositions P25, P26, and P30 (while honoring P25's negative control!)
on the EXACT frozen Seed-1 formal `SCG-JEPA v10.1` checkpoints (`v10_phase1b_ckpt_cube3d_distracting_ood_s1.pt`
and `v10_phase1b_ckpt_cube3d_clean_s1.pt`) under 100% matched 30-episode live MuJoCo rollouts:
  1. **P26 + P30 Closed-Form Ridge Audit** on held-out `Seen / OOD-v1 / OOD-v2`:
     Measures conditional prediction credit `Q` beyond proprioception AND worst direction `Q_min` (P30) for
     `Full-64D`, `Object-Only 32D`, and `Scene+Eff 32D`.
  2. **Matched 30-Episode Live MuJoCo A/B** (`Seen / OOD-v1 / OOD-v2` + `Clean`, 30 eps/regime):
     - `A_Full64_Baseline`        : existing `RelationalSlotGCFlowPolicy(object_only_route=False, aux_dyn_weight=0.0)`
     - `B_P26_ObjOnly`            : `object_only_route=True` (BIT-EXACT 0.00% s0/s_eff OOD drift leak!)
     - `C_P26_ObjOnly_P25Joint`   : `object_only_route=True + aux_dyn_weight=0.25` (P25 ordinary unprojected joint dynamics head!)
  3. **Unified `RelationalFlowJEPA` WM-8 Reranking** on top of the best policy arm (object-slot consensus & goal progress).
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CUBE_DIR)
PAPER2_DIR = os.path.join(BRAIN_DIR, "paper2")
EXT_PKGS = os.path.join(BRAIN_DIR, "scratch", "ext_pkgs")
for _p in reversed((CUBE_DIR, PAPER2_DIR, EXT_PKGS)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import cube3d_data as cdata
import scg_v75_core as core
import scg_v10_front as v10
import scg_v10_flow_jepa as fj
from exp_v10_phase1_gate import make_bg_tensor_64_ext, eval_live_v10_wm
from exp_v10_phase2a_robotics_flow_jepa import z64_to_3slots, eval_live_cube3d_wm_compare


def _ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    """Exact closed-form ridge regression with unpenalized intercept (last column)."""
    N, D = X.shape
    Xa = np.concatenate([X, np.ones((N, 1), dtype=np.float64)], axis=1)
    reg = np.eye(D + 1, dtype=np.float64) * float(lam)
    reg[-1, -1] = 0.0
    return np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)


def _ridge_pred(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    Xa = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
    return Xa @ W


def compute_p26_p30_audit(
    z_tr: np.ndarray, p_tr: np.ndarray, y_tr: np.ndarray,
    z_evals: Dict[str, np.ndarray], p_te: np.ndarray, y_te: np.ndarray, ep_te: np.ndarray,
    lam: float = 1e-3,
) -> Dict[str, Any]:
    """
    Exact Proposition P26 Conditional Credit `Q` & Proposition P30 Worst Direction `Q_min`:
      - Fits linear nuisance baseline on proprioception `p_tr` ONLY.
      - Fits residual predictor on `Full-64D`, `ObjOnly-32D (32:64)`, and `SceneEff-32D (0:32)`.
      - Evaluates `Q = 1 - ||F||^2 / ||T||^2`, per-episode win rate, and `Q_min = 1 - lam_max(B^{-1/2} A B^{-1/2})`.
    """
    W_base = _ridge_fit(p_tr, y_tr, lam=lam)
    T_tr = y_tr - _ridge_pred(p_tr, W_base)
    T_te = y_te - _ridge_pred(p_te, W_base)
    B_mat = T_te.T @ T_te
    eigvals_b, eigvecs_b = np.linalg.eigh(B_mat)
    keep = eigvals_b > 1e-8 * max(1.0, float(eigvals_b.max()))
    B_inv_sqrt = (eigvecs_b[:, keep] * (1.0 / np.sqrt(eigvals_b[keep])[None, :])) @ eigvecs_b[:, keep].T

    slices = {
        "full64": slice(0, 64),
        "obj32": slice(32, 64),
        "scene_eff32": slice(0, 32),
    }
    W_sl = {k: _ridge_fit(np.concatenate([p_tr, z_tr[:, sl]], axis=1), T_tr, lam=lam) for k, sl in slices.items()}

    out: Dict[str, Any] = {}
    uniq_eps = np.unique(ep_te)
    for reg_name, z_ev in z_evals.items():
        reg_res: Dict[str, Any] = {}
        ep_err: Dict[str, np.ndarray] = {}
        for k, sl in slices.items():
            F_ev = T_te - _ridge_pred(np.concatenate([p_te, z_ev[:, sl]], axis=1), W_sl[k])
            num = float(np.sum(F_ev ** 2))
            den = max(1e-12, float(np.sum(T_te ** 2)))
            Q = 1.0 - num / den
            A_mat = F_ev.T @ F_ev
            M_mat = B_inv_sqrt @ A_mat @ B_inv_sqrt
            q_min = 1.0 - float(np.linalg.eigvalsh(0.5 * (M_mat + M_mat.T)).max())
            reg_res[k] = {"Q": round(Q, 4), "Q_min": round(q_min, 4)}
            ep_err[k] = np.array([float(np.mean(F_ev[ep_te == e] ** 2)) for e in uniq_eps], dtype=np.float64)
        wins = int(np.sum(ep_err["obj32"] < ep_err["full64"]))
        reg_res["obj32_beats_full64_eps"] = f"{wins}/{len(uniq_eps)}"
        out[reg_name] = reg_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pol_steps", type=int, default=4500)
    ap.add_argument("--wm_steps", type=int, default=2600)
    ap.add_argument("--n_eps_per_task", type=int, default=6)
    ap.add_argument("--max_parallel_envs", type=int, default=5)
    ap.add_argument("--target_util", type=float, default=0.80)
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "v10_p26_3d_routing_opt.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")

    cache_path = os.path.join(CUBE_DIR, "data", "cube3d_play_openretract_64_tr500_te80_nt1.npz")
    raw = cdata.generate_or_load_cube3d_dataset(cache_path, n_train_eps=500, n_test_eps=80, n_targets=1)
    ep = raw["episode_index"]
    tr_m, te_m = ep < 10000, ep >= 10000
    core.assert_disjoint_episodes(ep[tr_m], ep[te_m], "cube3d:train", "cube3d:test")

    im_tr = torch.from_numpy(raw["img64"][tr_m]).to(dev)
    bg_tr = torch.from_numpy(raw["bg_mask64"][tr_m]).to(dev)
    act_tr = torch.from_numpy(raw["action"][tr_m]).to(dev)
    prop_tr = torch.from_numpy(raw["proprio"][tr_m]).to(dev)
    ret_tr = raw["is_retract"][tr_m] if "is_retract" in raw else None
    ep_tr = ep[tr_m]

    im_te = torch.from_numpy(raw["img64"][te_m]).to(dev)
    bg_te = torch.from_numpy(raw["bg_mask64"][te_m]).to(dev)
    act_te = torch.from_numpy(raw["action"][te_m]).to(dev)
    prop_te = torch.from_numpy(raw["proprio"][te_m]).to(dev)
    bpos_te = raw["block_pos"][te_m].astype(np.float64)
    bpos_tr = raw["block_pos"][tr_m].astype(np.float64)
    ep_te = ep[te_m]
    del raw; gc.collect()

    ys = torch.linspace(0.5 / 64, 1.0 - 0.5 / 64, 64, device=dev)
    gy, gx = torch.meshgrid(ys, ys, indexing="ij")
    gx, gy = gx[None], gy[None]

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
        if al.max().item() > 1.5:
            al = al.mul_(1.0 / 255.0)
        bg = make_bg_tensor_64_ext(bm, et, gx, gy)
        return (im * (1.0 - al) + bg * al).clamp(0.0, 1.0)

    @torch.no_grad()
    def encode_all(enc: v10.SCGJEPAv10Encoder, iu, bu, et, bm: str, cf_rng=None):
        zl, zcfl = [], []
        for i in range(0, len(iu), 256):
            xi = comp(iu[i:i + 256], bu[i:i + 256], (et[i:i + 256] if et is not None else None), bm)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = enc.forward_detailed(xi)
            zl.append(out["z_full"].float())
            if cf_rng is not None:
                xi_cf = v10.make_v10_pre_resampling_cf_64(xi, out["g_eff"].float(), out["g_obj"].float(), cf_rng, flat_prob=0.35)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    zcfl.append(enc(xi_cf).float())
        return torch.cat(zl, dim=0), (torch.cat(zcfl, dim=0) if zcfl else None)

    def build_act_chunk4(act_arr: np.ndarray, ep_arr: np.ndarray) -> np.ndarray:
        out_c = np.zeros((len(act_arr), 20), dtype=np.float64)
        for e_id in np.unique(ep_arr):
            ix = np.where(ep_arr == e_id)[0]
            L = len(ix)
            for t in range(L):
                ch = [act_arr[ix[min(L - 1, t + j)]] for j in range(4)]
                out_c[ix[t]] = np.concatenate(ch, axis=0)
        return out_c

    results: Dict[str, Any] = {
        "benchmark": "SCG_JEPA_v10_2_P25_P26_P30_3D_Routing_Optimization",
        "seed": args.seed,
        "pol_steps": args.pol_steps,
        "n_episodes_per_regime": 5 * args.n_eps_per_task,
        "suites": {},
    }

    arms_spec = [
        ("A_Full64_Baseline", dict(object_only_route=False, aux_dyn_weight=0.0)),
        ("B_P26_ObjOnly", dict(object_only_route=True, aux_dyn_weight=0.0)),
        ("C_P26_ObjOnly_P25Joint", dict(object_only_route=True, aux_dyn_weight=0.25)),
    ]

    for suite_key, ck_name, bm, do_ood in (
        ("cube3d_distracting_ood", f"v10_phase1b_ckpt_cube3d_distracting_ood_s{args.seed}.pt", "train_distract", True),
        ("cube3d_clean", f"v10_phase1b_ckpt_cube3d_clean_s{args.seed}.pt", "clean", False),
    ):
        ck_path = os.path.join(CUBE_DIR, "cache", ck_name)
        assert os.path.isfile(ck_path), f"Missing checkpoint: {ck_path}"
        print(f"\n=== 3D P25/P26/P30 ROUTING A/B | {suite_key} | ckpt={ck_name} ===", flush=True)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        enc = v10.SCGJEPAv10Encoder(
            n_obj_slots=1, d_s1=96, d_tok=192, d_scene=16, d_eff_app=10, d_obj_app=22,
            use_film=True, two_channel_gate=True, logit_cap=5.0, val_cap=1.0,
        ).to(dev)
        enc.load_state_dict(ck["enc"])
        enc.eval()
        for p_ in enc.parameters():
            p_.requires_grad_(False)

        et_tr = mk_eta(ep_tr, int(core.derive_seed(args.seed, purpose_id=80) & 0xFFFFFFFF)) if do_ood else None
        et_te = mk_eta(ep_te, int(core.derive_seed(args.seed, purpose_id=81) & 0xFFFFFFFF)) if do_ood else None
        g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(args.seed, purpose_id=235))
        ztr, ztr_cf = encode_all(enc, im_tr, bg_tr, et_tr, bm, cf_rng=(g_cf if do_ood else None))
        zte, _ = encode_all(enc, im_te, bg_te, et_te, bm)
        zoo1 = encode_all(enc, im_te, bg_te, et_te, "unseen_ood_distract")[0] if do_ood else None
        zoo2 = encode_all(enc, im_te, bg_te, et_te, "unseen_ood_v2_voronoi")[0] if do_ood else None

        suite_res: Dict[str, Any] = {"arms": {}}
        if do_ood and zoo1 is not None and zoo2 is not None:
            act4_tr = build_act_chunk4(act_tr.cpu().numpy(), ep_tr)
            act4_te = build_act_chunk4(act_te.cpu().numpy(), ep_te)
            z_ev = {"seen": zte.cpu().numpy().astype(np.float64), "ood_v1": zoo1.cpu().numpy().astype(np.float64), "ood_v2": zoo2.cpu().numpy().astype(np.float64)}
            suite_res["p26_p30_action_audit"] = compute_p26_p30_audit(
                ztr.cpu().numpy().astype(np.float64), prop_tr.cpu().numpy().astype(np.float64), act4_tr,
                z_ev, prop_te.cpu().numpy().astype(np.float64), act4_te, ep_te,
            )
            suite_res["p26_p30_bpos_audit"] = compute_p26_p30_audit(
                ztr.cpu().numpy().astype(np.float64), prop_tr.cpu().numpy().astype(np.float64), bpos_tr,
                z_ev, prop_te.cpu().numpy().astype(np.float64), bpos_te, ep_te,
            )
            a_v1 = suite_res["p26_p30_action_audit"]["ood_v1"]
            print(
                f"  [P26/P30 OOD-v1 Action Audit] Full64 Q={a_v1['full64']['Q']:+.4f} (Qmin={a_v1['full64']['Q_min']:+.4f}) | "
                f"Obj32 Q={a_v1['obj32']['Q']:+.4f} (Qmin={a_v1['obj32']['Q_min']:+.4f}) | Obj32 wins {a_v1['obj32_beats_full64_eps']} eps",
                flush=True,
            )

        best_arm_name, best_score, best_pol = None, -1.0, None
        for arm_name, kw in arms_spec:
            t0 = time.perf_counter()
            pol = fj.train_relational_slot_flow_policy(
                ztr, ztr_cf, prop_tr, act_tr, ep_tr, args.seed, dev, n_obj_slots=1,
                steps=args.pol_steps, horizon=8, is_retract_tr=ret_tr,
                w_paired_flow=(0.55 if do_ood else 0.0), term_goal_prob=0.85, **kw,
            )
            dt_pol = round(time.perf_counter() - t0, 1)
            arm_res: Dict[str, Any] = {"pol_train_sec": dt_pol, **kw}
            if not do_ood:
                arm_res["live_clean"] = eval_live_v10_wm(
                    enc, pol, None, "clean", args.seed, args.n_eps_per_task, gx, gy, dev,
                    max_steps=120, n_cand=1, target_util=args.target_util, max_parallel_envs=args.max_parallel_envs,
                )
                lc = arm_res["live_clean"]
                print(f"  [Clean | {arm_name:24s} ({dt_pol}s)] M1={lc['success_rate']*100:.1f}% ({lc['mean_min_dist_cm']:.2f}cm, final {lc['mean_final_dist_cm']:.2f}cm)", flush=True)
            else:
                arm_res["live_seen"] = eval_live_v10_wm(enc, pol, None, "train_distract", args.seed, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=args.target_util, max_parallel_envs=args.max_parallel_envs)
                arm_res["live_ood_v1"] = eval_live_v10_wm(enc, pol, None, "unseen_ood_distract", args.seed, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=args.target_util, max_parallel_envs=args.max_parallel_envs)
                arm_res["live_ood_v2"] = eval_live_v10_wm(enc, pol, None, "unseen_ood_v2_voronoi", args.seed, args.n_eps_per_task, gx, gy, dev, max_steps=120, n_cand=1, target_util=args.target_util, max_parallel_envs=args.max_parallel_envs)
                ls, l1, l2 = arm_res["live_seen"], arm_res["live_ood_v1"], arm_res["live_ood_v2"]
                sc = (ls["success_rate"] + l1["success_rate"] + l2["success_rate"]) / 3.0
                print(
                    f"  [Distr | {arm_name:24s} ({dt_pol}s)] Seen={ls['success_rate']*100:.1f}%({ls['mean_min_dist_cm']:.1f}cm) "
                    f"OODv1={l1['success_rate']*100:.1f}%({l1['mean_min_dist_cm']:.1f}cm) "
                    f"OODv2={l2['success_rate']*100:.1f}%({l2['mean_min_dist_cm']:.1f}cm) | Mean={sc*100:.1f}%",
                    flush=True,
                )
                if sc > best_score:
                    best_score, best_arm_name, best_pol = sc, arm_name, pol
            suite_res["arms"][arm_name] = arm_res
            if pol is not best_pol:
                del pol

        # Train Unified Layer-2 `RelationalFlowJEPA` WM-8 on top of best Distracting policy arm!
        if do_ood and best_pol is not None:
            print(f"  [WM-8 FlowJEPA] Training RelationalFlowJEPA ({args.wm_steps} steps) for best arm `{best_arm_name}`...", flush=True)
            s_tr = z64_to_3slots(ztr)
            s_mean = s_tr.mean(dim=0, keepdim=True)
            s_std = s_tr.std(dim=0, unbiased=False, keepdim=True).clamp(min=0.05)
            s_trn = (s_tr - s_mean) / s_std
            p_i, c_i, n_i = [], [], []
            for e_id in np.unique(ep_tr):
                ix = np.where(ep_tr == e_id)[0]
                if len(ix) < 4:
                    continue
                p_i.append(ix[:-2]); c_i.append(ix[1:-1]); n_i.append(ix[2:])
            pt = torch.tensor(np.concatenate(p_i), device=dev, dtype=torch.long)
            ct = torch.tensor(np.concatenate(c_i), device=dev, dtype=torch.long)
            nt = torch.tensor(np.concatenate(n_i), device=dev, dtype=torch.long)
            torch.manual_seed(core.derive_seed(args.seed, purpose_id=211))
            flow_wm = fj.RelationalFlowJEPA(n_slots=3, d_slot=32, d_cond=5, d_model=128, depth=3, n_heads=4).to(dev)
            opt_w = torch.optim.AdamW(flow_wm.parameters(), lr=6e-4, weight_decay=1e-4, foreach=(dev.type == "cuda"))
            sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=args.wm_steps, eta_min=3e-5)
            g_w = torch.Generator(device=dev).manual_seed(core.derive_seed(args.seed, purpose_id=212))
            sw = torch.tensor([0.8, 0.9, 1.5], device=dev)
            flow_wm.train()
            for _ in range(args.wm_steps):
                bi = torch.randint(0, len(ct), (128,), generator=g_w, device=dev)
                sp_b = s_trn[pt[bi]] + 0.04 * torch.randn((128, 3, 32), generator=g_w, device=dev)
                sc_b = s_trn[ct[bi]] + 0.04 * torch.randn((128, 3, 32), generator=g_w, device=dev)
                sn_b = s_trn[nt[bi]]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    lw = flow_wm.flow_matching_loss(sp_b, sc_b, sn_b, cond=act_tr[ct[bi]], g=g_w, slot_weights=sw)
                opt_w.zero_grad(set_to_none=True); lw.backward()
                torch.nn.utils.clip_grad_norm_(flow_wm.parameters(), 2.0)
                opt_w.step(); sched_w.step()
            flow_wm.eval()
            wm_res = {"base_policy_arm": best_arm_name}
            for tag, bmode in (("seen", "train_distract"), ("ood_v1", "unseen_ood_distract"), ("ood_v2", "unseen_ood_v2_voronoi")):
                wm_res[f"live_{tag}_wm8"] = eval_live_cube3d_wm_compare(
                    enc, best_pol, "flow_jepa", flow_wm, s_mean, s_std, bmode, args.seed,
                    n_eps_per_task=args.n_eps_per_task, gx=gx, gy=gy, dev=dev,
                    max_steps=120, n_cand=8, max_parallel_envs=args.max_parallel_envs,
                )
            print(
                f"  [Distr | {best_arm_name} + FlowJEPA WM-8] "
                f"Seen={wm_res['live_seen_wm8']['success_rate']*100:.1f}%({wm_res['live_seen_wm8']['mean_min_dist_cm']:.1f}cm) "
                f"OODv1={wm_res['live_ood_v1_wm8']['success_rate']*100:.1f}%({wm_res['live_ood_v1_wm8']['mean_min_dist_cm']:.1f}cm) "
                f"OODv2={wm_res['live_ood_v2_wm8']['success_rate']*100:.1f}%({wm_res['live_ood_v2_wm8']['mean_min_dist_cm']:.1f}cm)",
                flush=True,
            )
            suite_res["best_arm_flow_wm8"] = wm_res
            del flow_wm, best_pol

        results["suites"][suite_key] = suite_res
        del enc, ztr, ztr_cf, zte, zoo1, zoo2
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n=== 3D P25/P26/P30 ROUTING OPTIMIZATION DONE in {results['total_wall_seconds']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
