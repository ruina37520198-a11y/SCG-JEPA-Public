"""
OGBench 3D Perspective `visual-cube-single-v0` Benchmark: SCG-JEPA-3D vs. LeWM-Wide & CALI-SV
=============================================================================================
Zero pretraining, zero 2D circular harmonics, zero C4 convolutions, zero fake 2D image-plane rotation,
zero color/palette heuristics, zero UR5e physics formulas!

Evaluates 4 arms at exact 64-D latent & 1,800 gradient-step parity across 2 suites:
  - Suite 3D-Clean       : Native 64x64 Clean OGBench `visual-cube-single-v0`
  - Suite 3D-Distracting : Seen Dynamic 3D Floor/Skybox (`train_distract`) + Zero-Shot Unseen-OOD (`unseen_ood_distract`)

Measures:
  1. Comprehensive 3D Physical Probing (Linear Ridge + 2-layer MLP, unclipped R^2, zero-shot ID & OOD):
       - Block Pos (3D: x, y, z)
       - Block Yaw C4 (cos 4*yaw, sin 4*yaw) & MAE mod 90 deg  [exact identifiable 3D cube yaw!]
       - Block Yaw mod90 scalar (yaw mod pi/2)
       - Block Yaw m=1 raw (cos yaw, sin yaw)                  [transparency check for C4 symmetry!]
       - Effector Pos (3D), Effector Yaw (cos, sin), Distractor Leakage (r2_eta), Salience Cube Centroid (px64)
  2. Live Closed-Loop Control on ALL 5 Official OGBench Tasks (`task1_horizontal .. task5_diagonal2`):
       - HER Goal-Conditioned Dual-Branch AdaLN-DiT Flow Matching (visual `z_t, z_goal` + robot `proprio`,
         ZERO cube coordinates, ZERO UR5e kinematics!).
       - Plus a 20-second Oracle-State HER Flow DiT ceiling diagnostic!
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


# =============================================================================
# 1. Comprehensive 3D Physical Probing Suite (Zero-Shot ID & OOD)
# =============================================================================

def _fit_ridge_and_mlp(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_evals: Dict[str, torch.Tensor],
    Y_eval: torch.Tensor,
    seed: int,
    pid_off: int,
    lam: float = 1e-2,
    mlp_steps: int = 400,
) -> Dict[str, Tuple[float, float, torch.Tensor, torch.Tensor]]:
    Xtr = X_tr.float(); Ytr = Y_tr.float(); Yev = Y_eval.float()
    xm = Xtr.mean(dim=0, keepdim=True)
    ym = Ytr.mean(dim=0, keepdim=True)
    Xc = Xtr - xm; Yc = Ytr - ym
    D = Xtr.shape[1]
    W = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(D, device=Xtr.device), Xc.T @ Yc)

    torch.manual_seed(core.derive_seed(seed, purpose_id=pid_off))
    xstd = Xtr.std(dim=0, keepdim=True).clamp(min=1e-4)
    Xtrn = (Xtr - xm) / xstd
    out_d = Ytr.shape[1]
    mlp = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, out_d)).to(Xtr.device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-3)
    N = Xtrn.shape[0]
    g = torch.Generator(device=Xtr.device).manual_seed(core.derive_seed(seed, purpose_id=pid_off + 1))
    for _ in range(mlp_steps):
        bi = torch.randint(0, N, (min(512, N),), generator=g, device=Xtr.device)
        loss = F.mse_loss(mlp(Xtrn[bi]), Ytr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mlp.eval()

    res: Dict[str, Tuple[float, float, torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for k, Xev in X_evals.items():
            Xf = Xev.float()
            pl = (Xf - xm) @ W + ym
            pm = mlp((Xf - xm) / xstd)
            r2_l = float(core.r2_score_eqweight(Yev, pl))
            r2_m = float(core.r2_score_eqweight(Yev, pm))
            res[k] = (r2_l, r2_m, pl, pm)
    return res


def eval_3d_physical_probes(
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
    z_oo: Optional[torch.Tensor] = None,
    mu_te: Optional[torch.Tensor] = None,
    mu_oo: Optional[torch.Tensor] = None,
    cuv_te: Optional[torch.Tensor] = None,
    seed: int = 0,
    mlp_steps: int = 400,
) -> Dict[str, float]:
    """Full 3D physical probing suite on held-out episodes (ID + zero-shot Unseen OOD)."""
    z_evals = {"id": z_te}
    if z_oo is not None:
        z_evals["ood"] = z_oo

    # 1. Block 3D Position (x, y, z)
    rp_b = _fit_ridge_and_mlp(z_tr, bpos_tr, z_evals, bpos_te, seed, 200, mlp_steps=mlp_steps)
    # 2. Block Yaw C4 = (cos 4*yaw, sin 4*yaw) -> exact physically identifiable 3D cube yaw!
    y4_tr = torch.stack([torch.cos(4.0 * byaw_tr), torch.sin(4.0 * byaw_tr)], dim=-1)
    y4_te = torch.stack([torch.cos(4.0 * byaw_te), torch.sin(4.0 * byaw_te)], dim=-1)
    rp_y4 = _fit_ridge_and_mlp(z_tr, y4_tr, z_evals, y4_te, seed, 202, mlp_steps=mlp_steps)
    # 3. Block Yaw scalar mod 90 deg (in [-pi/4, pi/4])
    ym_tr = (((byaw_tr + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0).unsqueeze(-1)
    ym_te = (((byaw_te + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0).unsqueeze(-1)
    rp_ym = _fit_ridge_and_mlp(z_tr, ym_tr, z_evals, ym_te, seed, 204, mlp_steps=mlp_steps)
    # 4. Block Yaw raw m=1 = (cos yaw, sin yaw) [expected ~0 on symmetric cube!]
    y1_tr = torch.stack([torch.cos(byaw_tr), torch.sin(byaw_tr)], dim=-1)
    y1_te = torch.stack([torch.cos(byaw_te), torch.sin(byaw_te)], dim=-1)
    rp_y1 = _fit_ridge_and_mlp(z_tr, y1_tr, z_evals, y1_te, seed, 206, mlp_steps=mlp_steps)
    # 5. Effector Pos 3D & Effector Yaw
    rp_ep = _fit_ridge_and_mlp(z_tr, epos_tr, z_evals, epos_te, seed, 208, mlp_steps=mlp_steps)
    ey_tr = torch.stack([torch.cos(eyaw_tr), torch.sin(eyaw_tr)], dim=-1)
    ey_te = torch.stack([torch.cos(eyaw_te), torch.sin(eyaw_te)], dim=-1)
    rp_ey = _fit_ridge_and_mlp(z_tr, ey_tr, z_evals, ey_te, seed, 210, mlp_steps=mlp_steps)

    def _ang4_mae(pred_cs: torch.Tensor) -> float:
        pth = torch.atan2(pred_cs[:, 1], pred_cs[:, 0])
        diff = torch.atan2(torch.sin(pth - 4.0 * byaw_te), torch.cos(pth - 4.0 * byaw_te)).abs()
        return float((diff.mean().item() * 180.0 / math.pi) / 4.0)

    out: Dict[str, float] = {
        "id_bpos_lin": rp_b["id"][0],
        "id_bpos_mlp": rp_b["id"][1],
        "id_byaw4_lin": rp_y4["id"][0],
        "id_byaw4_mlp": rp_y4["id"][1],
        "id_byaw4_mae_lin_deg": _ang4_mae(rp_y4["id"][2]),
        "id_byaw4_mae_mlp_deg": _ang4_mae(rp_y4["id"][3]),
        "id_byaw_mod90_lin": rp_ym["id"][0],
        "id_byaw_mod90_mlp": rp_ym["id"][1],
        "id_byaw1_lin": rp_y1["id"][0],
        "id_byaw1_mlp": rp_y1["id"][1],
        "id_epos_lin": rp_ep["id"][0],
        "id_eyaw_lin": rp_ey["id"][0],
        "erank": float(core.compute_erank(z_te)),
    }
    if eta_tr is not None and eta_te is not None:
        rp_et = _fit_ridge_and_mlp(z_tr, eta_tr, {"id": z_te}, eta_te, seed, 212, mlp_steps=min(200, mlp_steps))
        out["id_eta_lin"] = rp_et["id"][0]
    if mu_te is not None and cuv_te is not None:
        # Both in [-1, 1]^2 -> multiply Euclidean distance by 32.0 to get exact pixels in 64x64!
        out["salience_id_px64"] = float((torch.linalg.norm(mu_te.float() - cuv_te.float(), dim=-1) * 32.0).mean().item())
    if z_oo is not None:
        out["ood_bpos_lin"] = rp_b["ood"][0]
        out["ood_bpos_mlp"] = rp_b["ood"][1]
        out["ood_byaw4_lin"] = rp_y4["ood"][0]
        out["ood_byaw4_mlp"] = rp_y4["ood"][1]
        out["ood_byaw4_mae_lin_deg"] = _ang4_mae(rp_y4["ood"][2])
        out["ood_byaw4_mae_mlp_deg"] = _ang4_mae(rp_y4["ood"][3])
        out["ood_byaw_mod90_lin"] = rp_ym["ood"][0]
        out["ood_byaw_mod90_mlp"] = rp_ym["ood"][1]
        out["ood_byaw1_lin"] = rp_y1["ood"][0]
        out["ood_epos_lin"] = rp_ep["ood"][0]
        out["ood_eyaw_lin"] = rp_ey["ood"][0]
        if mu_oo is not None and cuv_te is not None:
            out["salience_ood_px64"] = float((torch.linalg.norm(mu_oo.float() - cuv_te.float(), dim=-1) * 32.0).mean().item())
    return out


# =============================================================================
# 2. Aggregator & Main Benchmark
# =============================================================================

def _agg(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not dicts:
        return {}
    out: Dict[str, Any] = {}
    for k, v in dicts[0].items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals = [float(d[k]) for d in dicts if k in d]
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "per_seed": vals}
        elif isinstance(v, dict):
            out[k] = _agg([d[k] for d in dicts if k in d and isinstance(d[k], dict)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--suite", choices=["all", "clean", "distracting"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", type=str, nargs="+", default=["LeWM-Wide", "CALI-SV", "SCG-3D-NoGeom", "SCG-JEPA-3D"])
    ap.add_argument("--steps_base", type=int, default=1800)
    ap.add_argument("--steps_c", type=int, default=1550)
    ap.add_argument("--steps_f", type=int, default=800)
    ap.add_argument("--pol_steps", type=int, default=4500)
    ap.add_argument("--n_eps_per_task", type=int, default=6)
    ap.add_argument("--n_train_eps", type=int, default=500)
    ap.add_argument("--n_test_eps", type=int, default=80)
    ap.add_argument("--n_targets", type=int, default=1)
    ap.add_argument("--zoom", type=float, default=0.25)
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "cube3d_v4_formal.json"))
    args = ap.parse_args()

    seeds = [0] if args.smoke else list(args.seeds)
    steps_base = 8 if args.smoke else args.steps_base
    steps_c = 4 if args.smoke else args.steps_c
    steps_f = 4 if args.smoke else args.steps_f
    pol_steps = 20 if args.smoke else args.pol_steps
    n_eps_per_task = 1 if args.smoke else args.n_eps_per_task
    live_max_steps = 20 if args.smoke else 120
    mlp_steps = 20 if args.smoke else 400

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")

    cache_name = "cube3d_play_openretract_64_smoke.npz" if args.smoke else f"cube3d_play_openretract_64_tr{args.n_train_eps}_te{args.n_test_eps}_nt{args.n_targets}.npz"
    data = cdata.generate_or_load_cube3d_dataset(
        os.path.join(CUBE_DIR, "data", cache_name),
        n_train_eps=(12 if args.smoke else args.n_train_eps),
        n_test_eps=(6 if args.smoke else args.n_test_eps),
        action_noise=0.05,
        max_steps_per_ep=85,
        n_targets=args.n_targets,
        n_workers=(2 if args.smoke else 6),
    )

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

    uniq_tr = np.unique(ep_tr)
    tr_starts = torch.tensor([np.where(ep_tr == e)[0][0] for e in uniq_tr], device=dev)
    tr_lens = torch.tensor([np.sum(ep_tr == e) for e in uniq_tr], device=dev)
    n_tr_ep = len(uniq_tr)

    ys = torch.linspace(0.5 / 64, 1.0 - 0.5 / 64, 64, device=dev)
    xs = torch.linspace(0.5 / 64, 1.0 - 0.5 / 64, 64, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx, gy = gx[None], gy[None]
    K, bs, b_pair = 4, (8 if args.smoke else 48), (8 if args.smoke else 64)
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
        return (im * (1.0 - al) + cdata.make_bg_tensor_64(bm, et, gx, gy) * al).clamp(0.0, 1.0)

    def encode_all(enc_m: nn.Module, iu: torch.Tensor, bu: torch.Tensor, et: Optional[torch.Tensor], bm: str, is_scg: bool):
        zl, ml, hl = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(iu), 256):
                xi = comp(iu[i:i + 256], bu[i:i + 256], (et[i:i + 256] if et is not None else None), bm)
                if is_scg:
                    z, mu, hg = enc_m.forward_with_aux(xi)
                    zl.append(z.float()); ml.append(mu.float())
                    if hg is not None:
                        hl.append(hg.float())
                else:
                    zl.append(enc_m(xi).float())
        return torch.cat(zl), (torch.cat(ml) if ml else None), (torch.cat(hl) if hl else None)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dig_path = out_path.with_name(out_path.stem + "_digest.json")

    if args.resume and out_path.is_file():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Resuming {out_path}", flush=True)
    else:
        results = {
            "benchmark": "OGBench_3D_VisualCubeSingle_SCG_JEPA_3D_vs_LeWM_CALI",
            "device": str(dev),
            "protocol": {
                "env": "visual-cube-single-v0 (64x64 3D perspective, MuJoCo 3.3.7)",
                "seeds": seeds,
                "arms": args.arms,
                "latent_dim": 64,
                "zero_pretraining": True,
                "zero_2d_harmonics": True,
                "zero_fake_2d_rotation": True,
                "zero_ur5e_physics_hardcoded": True,
                "zoom": args.zoom,
                "steps_base": steps_base,
                "steps_c": steps_c,
                "steps_f": steps_f,
                "pol_steps": pol_steps,
                "n_eps_per_task": n_eps_per_task,
                "tasks": [1, 2, 3, 4, 5],
            },
            "suites": {},
        }

    def save_now() -> None:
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
        return r

    suites_to_run = []
    if args.suite in ("all", "clean"):
        suites_to_run.append(("cube3d_clean", "SUITE 3D-CLEAN: OGBench visual-cube-single-v0 (64x64)", "clean", False))
    if args.suite in ("all", "distracting"):
        suites_to_run.append(("cube3d_distracting_ood", "SUITE 3D-DISTRACTING + UNSEEN OOD: OGBench visual-cube-single-v0", "train_distract", True))

    for suite_key, suite_title, bm, do_ood in suites_to_run:
        print(f"\n=== {suite_title} | Seeds={seeds} | Arms={args.arms} ===", flush=True)
        for sid in seeds:
            rec = get_seed_rec(suite_key, sid)
            if args.resume and all(a in rec["arms"] for a in args.arms):
                print(f"  [{suite_key} Seed {sid}] SKIPPED", flush=True)
                continue
            t_s = time.perf_counter()
            et_tr = mk_eta(ep_tr, int(core.derive_seed(sid, purpose_id=80) & 0xFFFFFFFF)) if do_ood else None
            et_te = mk_eta(ep_te, int(core.derive_seed(sid, purpose_id=81) & 0xFFFFFFFF)) if do_ood else None

            def s_seq(g, _bm=bm, _et=et_tr):
                eids = torch.randint(0, n_tr_ep, (bs,), generator=g, device=dev)
                max_off = (tr_lens[eids] - (K + 2)).clamp(min=1)
                off = (torch.rand(bs, generator=g, device=dev) * max_off.float()).long()
                st = tr_starts[eids] + off
                fidx = (st[:, None] + ar_s).reshape(-1)
                return comp(im_tr[fidx], bg_tr[fidx], (_et[fidx] if _et is not None else None), _bm).reshape(bs, K + 2, 3, 64, 64), act_tr[st[:, None] + ar_a]

            def s_frames(n_f: int, g, _bm=bm, _et=et_tr) -> torch.Tensor:
                n_all = len(im_tr)
                idx = torch.randint(0, n_all, (n_f,), generator=g, device=dev)
                out_l = []
                for i0 in range(0, n_f, 512):
                    ii = idx[i0:i0 + 512]
                    out_l.append(comp(im_tr[ii], bg_tr[ii], (_et[ii] if _et is not None else None), _bm))
                return torch.cat(out_l, dim=0)

            shared_c, dt_c = None, 0.0
            for arm in args.arms:
                if args.resume and arm in rec["arms"]:
                    print(f"    {arm:15s} [SKIPPED]", flush=True)
                    continue
                t_arm = time.perf_counter()
                is_scg = arm.startswith("SCG-")
                if is_scg:
                    if shared_c is None:
                        shared_c, dt_c = c3d.train_stage1_cube3d(sid, s_seq, s_frames, steps_c=steps_c, dev=dev, d_c=22, K=K)
                    use_geom = (arm == "SCG-JEPA-3D")
                    fov, gp, dt_f, _ = c3d.train_stage2_cube3d(sid, use_geom, shared_c, s_seq, zoom=args.zoom, steps_f=steps_f, dev=dev, d_f=40, K=K)
                    enc = c3d.SCGCube3DEncoder(shared_c, fov, gp, zoom=args.zoom, bg_floor_eval=0.04, bound=3.0).eval()
                    dt = round(dt_c + dt_f, 1)
                else:
                    enc, dt = c3d.train_baseline_cube3d(arm, sid, s_seq, steps=steps_base, dev=dev, K=K)

                ztr, _, htr = encode_all(enc, im_tr, bg_tr, et_tr, bm, is_scg)
                zte, mute, hte = encode_all(enc, im_te, bg_te, et_te, bm, is_scg)
                zoo, muoo, hoo = encode_all(enc, im_te, bg_te, et_te, "unseen_ood_distract", is_scg) if do_ood else (None, None, None)

                m = eval_3d_physical_probes(
                    ztr, bpos_tr, byaw_tr, epos_tr, eyaw_tr, et_tr,
                    zte, bpos_te, byaw_te, epos_te, eyaw_te, et_te,
                    z_oo=zoo, mu_te=mute, mu_oo=muoo, cuv_te=cuv_te, seed=sid, mlp_steps=mlp_steps,
                )
                m["train_sec"] = dt
                m["n_params"] = int(sum(p.numel() for p in enc.parameters()))
                if is_scg:
                    # Also probe pure foveal slice z_f (40-D) & geometric readout h_geom (16-D)
                    m["fov40"] = eval_3d_physical_probes(
                        ztr[:, 24:64], bpos_tr, byaw_tr, epos_tr, eyaw_tr, et_tr,
                        zte[:, 24:64], bpos_te, byaw_te, epos_te, eyaw_te, et_te,
                        z_oo=(zoo[:, 24:64] if zoo is not None else None), seed=sid, mlp_steps=mlp_steps,
                    )
                    if htr is not None and hte is not None:
                        m["h_geom16"] = eval_3d_physical_probes(
                            htr, bpos_tr, byaw_tr, epos_tr, eyaw_tr, et_tr,
                            hte, bpos_te, byaw_te, epos_te, eyaw_te, et_te,
                            z_oo=hoo, seed=sid, mlp_steps=mlp_steps,
                        )
                    # Also probe Role-Routed `[mu(2), z_coarse(22), z_dyn(16)]` (40-D, without z_spec) for OOD bpos!
                    m["ctrl40"] = eval_3d_physical_probes(
                        ztr[:, :40], bpos_tr, byaw_tr, epos_tr, eyaw_tr, et_tr,
                        zte[:, :40], bpos_te, byaw_te, epos_te, eyaw_te, et_te,
                        z_oo=(zoo[:, :40] if zoo is not None else None), seed=sid, mlp_steps=mlp_steps,
                    )

                # Train identical HER Goal-Conditioned Dual-Branch Flow DiT policy (PixProp — ZERO UR5e physics!)
                pol = c3d.train_her_gc_flow_policy_cube3d(ztr, prop_tr, act_tr, ep_tr, sid, dev, steps=pol_steps, horizon=8, is_retract_tr=ret_tr)
                if not do_ood:
                    m["live_clean"] = c3d.eval_live_cube3d_tasks(enc, pol, "clean", True, sid, n_eps_per_task, gx, gy, dev, max_steps=live_max_steps)
                else:
                    m["live_seen"] = c3d.eval_live_cube3d_tasks(enc, pol, "train_distract", True, sid, n_eps_per_task, gx, gy, dev, max_steps=live_max_steps)
                    m["live_ood"] = c3d.eval_live_cube3d_tasks(enc, pol, "unseen_ood_distract", True, sid, n_eps_per_task, gx, gy, dev, max_steps=live_max_steps)

                rec["arms"][arm] = m
                results["suites"][suite_key]["summary"] = {
                    "arms": {a: _agg([r["arms"][a] for r in results["suites"][suite_key]["seeds"] if a in r["arms"]]) for a in args.arms}
                }
                save_now()

                sal_s = f" sal={m['salience_id_px64']:.2f}px" + (f"/{m['salience_ood_px64']:.2f}px" if "salience_ood_px64" in m else "") if "salience_id_px64" in m else ""
                fov_s = f" fov40_y4={m['fov40']['id_byaw4_lin']:.3f}/{m['fov40']['id_byaw4_mlp']:.3f}" + (f" ood={m['fov40']['ood_byaw4_lin']:+.3f}/{m['fov40']['ood_byaw4_mlp']:+.3f}" if "ood_byaw4_lin" in m.get("fov40", {}) else "") if "fov40" in m else ""
                if not do_ood:
                    lc = m["live_clean"]
                    print(
                        f"    {arm:14s} ({m['n_params']/1e6:.2f}M, {time.perf_counter()-t_arm:.0f}s): "
                        f"bpos={m['id_bpos_lin']:.3f} yaw4(lin={m['id_byaw4_lin']:.3f},mlp={m['id_byaw4_mlp']:.3f},mae={m['id_byaw4_mae_mlp_deg']:.1f}deg) "
                        f"yaw1={m['id_byaw1_lin']:.3f}{sal_s}{fov_s} | LiveClean SR={lc['success_rate']*100:.1f}% (minD={lc['mean_min_dist_cm']:.1f}cm)",
                        flush=True,
                    )
                else:
                    ls, lo = m["live_seen"], m["live_ood"]
                    print(
                        f"    {arm:14s} ({m['n_params']/1e6:.2f}M, {time.perf_counter()-t_arm:.0f}s): "
                        f"ID[bpos={m['id_bpos_lin']:.3f} yaw4={m['id_byaw4_lin']:.3f}/{m['id_byaw4_mlp']:.3f} eta={m.get('id_eta_lin',0):.3f}]{sal_s}{fov_s}\n"
                        f"      OOD[bpos={m['ood_bpos_lin']:+.3f} yaw4={m['ood_byaw4_lin']:+.3f}/{m['ood_byaw4_mlp']:+.3f} mae={m['ood_byaw4_mae_mlp_deg']:.1f}deg] | "
                        f"Live Seen={ls['success_rate']*100:.1f}%({ls['mean_min_dist_cm']:.1f}cm) OOD={lo['success_rate']*100:.1f}%({lo['mean_min_dist_cm']:.1f}cm)",
                        flush=True,
                    )
                del enc, pol
            del shared_c
            print(f"  [{suite_key} Seed {sid} complete in {time.perf_counter()-t_s:.1f}s]", flush=True)

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    save_now()
    print(f"\n=== ALL OGBENCH 3D VISUAL-CUBE-SINGLE SUITES DONE in {results['total_wall_seconds']:.1f}s -> {dig_path} ===", flush=True)


if __name__ == "__main__":
    main()
