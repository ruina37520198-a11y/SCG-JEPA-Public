r"""
SCG-JEPA v10.1 Track A — Official Push-T Cross-Domain Benchmark (Exact LeWM / CALI-SV Protocol!)
================================================================================================
Tests the EXACT SAME UNMODIFIED `SCGJEPAv10Encoder` (`1.87M` Zero-BN, Zero `ndimage`, Zero `|FFT2|`,
Zero hardcoded `zoom`, Zero color rules!) from 3D `visual-cube-single` on **Official `lerobot/pusht` +
Live `gym_pusht/PushT-v0` (pymunk 6.11.1)** under the EXACT Paper #2 / LeWM protocol:
  - Dataset   : Official `hf_pusht_official`, episodes 0..159 train / 160..205 unseen test (`assert_disjoint_episodes`).
  - Suites    :
      * **Suite B1 (Official Push-T Clean)**: Probes (`bxy`, `bRot lin/quad/mlp`, `erank`) + Live `gym_pusht/PushT-v0` Clean (`16` eps, `max_steps=200`, exact `dt=1` `OnlineChunkController`).
      * **Suite B2 (Official Push-T Distracting + Unseen OOD)**: ID & Zero-Shot OOD probes (`bxy`, `bRot`, `eta`) + Live `gym_pusht/PushT-v0` Seen-Distracting & Unseen-OOD (`16` eps each, `max_steps=200`) + P15 Coupled-Noise Paired-View Chunk Actor readout ablation!
  - Arms      : `SCG-v10.1-2ChGate` and `SCG-v10.1-1ChGate` (exact same `1.87M` backbone!)
  - Comparison: Automatically attaches the archived 3-seed `LeWM`, `LeWM-Wide`, `CALI-SV`, and `SCG-JEPA-v7.5-Full`
                baselines from `paper2/results/formal_3seeds_digest.json` for direct apples-to-apples comparison!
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

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.dirname(CUBE_DIR)
PAPER2_DIR = os.path.join(BRAIN_DIR, "paper2")
CTRL_DIR = os.path.join(BRAIN_DIR, "paper3_control")
SCRATCH = os.path.join(BRAIN_DIR, "scratch")
EXT_OFFICIAL = os.path.join(SCRATCH, "ext_pkgs_official_pusht")
EXT_PKGS = os.path.join(SCRATCH, "ext_pkgs")

# CRITICAL: Put EXT_OFFICIAL FIRST so pymunk 6.11.1 loads for official gym_pusht/PushT-v0!
for _p in reversed((CUBE_DIR, PAPER2_DIR, EXT_OFFICIAL, CTRL_DIR, SCRATCH)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
if os.path.isdir(EXT_PKGS) and EXT_PKGS not in sys.path:
    sys.path.append(EXT_PKGS)

import scg_v75_core as core
import scg_v10_front as v10
from exp_v70_general_vit_benchmark import make_bg_tensor_96, _load_official_96_cache
from exp_paper2_formal_3seeds import train_frozen_chunk_actor, eval_live_pusht_control_dt1


class Resized64Wrapper(nn.Module):
    """Thin 96x96 -> 64x64 bilinear input adapter around UNMODIFIED `SCGJEPAv10Encoder` (`1.87M`, 0 extra params!)."""

    def __init__(self, enc: v10.SCGJEPAv10Encoder):
        super().__init__()
        self.enc = enc

    def _to64(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 64 and x.shape[-2] == 64:
            return x
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, x.shape[-2], x.shape[-1])
        y = F.interpolate(xf, size=(64, 64), mode="bilinear", align_corners=False)
        return y.reshape(*orig, 3, 64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(self._to64(x))

    def forward_with_aux(self, x: torch.Tensor):
        out = self.enc.forward_detailed(self._to64(x))
        return out["z_full"], out["mu_obj"][..., 0, :], None


def train_p15_paired_chunk_actor(
    z_tr: torch.Tensor,
    z_tr_cf: Optional[torch.Tensor],
    act_abs_norm_tr: torch.Tensor,
    ep_tr: np.ndarray,
    seed: int,
    dev: torch.device,
    chunk_k: int = 8,
    steps: int = 1600,
    w_paired: float = 0.50,
) -> core.ZeroSearchChunkActor:
    """Identical `ZeroSearchChunkActor` architecture trained with `P15` paired-view consistency (`z_tr` vs `z_tr_cf`)!"""
    if z_tr_cf is None or w_paired <= 0.0:
        return train_frozen_chunk_actor(z_tr, act_abs_norm_tr, ep_tr, seed, dev, chunk_k=chunk_k, steps=steps)

    s_act = core.derive_seed(seed, purpose_id=62)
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
            prev_idx.append(ix[tp]); cur_idx.append(ix[t])
            pc = np.zeros((chunk_k, 2), dtype=np.float32)
            for j in range(chunk_k):
                src = t - chunk_k + j
                if src >= 0:
                    pc[j] = act_cpu[ix[src]]
            prev_chunks.append(pc.reshape(-1))
            tgt_chunks.append(np.stack([act_cpu[ix[min(L - 1, t + j)]] for j in range(chunk_k)], axis=0))

    prev_t = torch.tensor(prev_idx, device=dev, dtype=torch.long)
    cur_t = torch.tensor(cur_idx, device=dev, dtype=torch.long)
    pc_t = torch.from_numpy(np.stack(prev_chunks)).to(dev)
    tgt_t = torch.from_numpy(np.stack(tgt_chunks)).to(dev)
    N = len(prev_t)
    bs = min(128, max(16, N))

    actor = core.ZeroSearchChunkActor(d_z=d_z, chunk_k=chunk_k).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=5e-5)
    g = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=63))

    actor.train()
    for _ in range(steps):
        bi = torch.randint(0, N, (bs,), generator=g, device=dev)
        p0 = actor(z_tr[prev_t[bi]], z_tr[cur_t[bi]], pc_t[bi])
        p1 = actor(z_tr_cf[prev_t[bi]], z_tr_cf[cur_t[bi]], pc_t[bi])
        loss = 0.65 * F.smooth_l1_loss(p0, tgt_t[bi], beta=0.02) + 0.35 * F.smooth_l1_loss(p1, tgt_t[bi], beta=0.02) + w_paired * F.mse_loss(p1, p0.detach())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
        opt.step(); sched.step()
    actor.eval()
    return actor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps_a", type=int, default=750)
    ap.add_argument("--steps_b", type=int, default=1100)
    ap.add_argument("--n_live_eps", type=int, default=16)
    ap.add_argument("--target_util", type=float, default=0.80)
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "v10_official_pusht_lewm_protocol.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (dev.type == "cuda")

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
    core.assert_disjoint_episodes(ep_tr, ep_te, "official_pusht:train", "official_pusht:test")
    del data; gc.collect()

    tr_starts = torch.tensor([np.where(ep_tr == e)[0][0] for e in range(160)], device=dev)
    tr_lens = torch.tensor([np.sum(ep_tr == e) for e in range(160)], device=dev)
    ys = torch.linspace(0.5 / 96, 1.0 - 0.5 / 96, 96, device=dev)
    gy, gx = torch.meshgrid(ys, ys, indexing="ij")
    gx, gy = gx[None], gy[None]
    aa = 0.75 / 96.0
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

    def comp64(iu, bu, et, bm):
        im = iu.float().mul_(1.0 / 255.0)
        if bm != "clean":
            al = bu.float().mul_(1.0 / 255.0)
            im = (im * (1.0 - al) + make_bg_tensor_96(bm, et, gx, gy, aa) * al).clamp(0.0, 1.0)
        return F.interpolate(im, size=(64, 64), mode="bilinear", align_corners=False)

    def encode_off(enc_m: v10.SCGJEPAv10Encoder, iu, bu, et, bm, cf_rng=None):
        zl, ml, zcfl = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(iu), 256):
                xi = comp64(iu[i:i + 256], bu[i:i + 256], et[i:i + 256], bm)
                out = enc_m.forward_detailed(xi)
                zl.append(out["z_full"].float()); ml.append(out["mu_obj"][:, 0].float())
                if cf_rng is not None:
                    xi_cf = v10.make_v10_pre_resampling_cf_64(xi, out["g_eff"].float(), out["g_obj"].float(), cf_rng, flat_prob=0.45)
                    zcfl.append(enc_m(xi_cf).float())
        return torch.cat(zl), torch.cat(ml), (torch.cat(zcfl) if zcfl else None)

    # Load archived 3-seed LeWM / CALI-SV / SCG-v7.5 official baselines for side-by-side reporting
    arch_baselines = {}
    arch_p = pathlib.Path(PAPER2_DIR) / "results" / "formal_3seeds_digest.json"
    if arch_p.is_file():
        ad = json.loads(arch_p.read_text(encoding="utf-8"))
        for sk in ("official_pusht_96_clean", "official_pusht_96_distracting"):
            if sk in ad.get("suites", {}):
                arch_baselines[sk] = {}
                for a_n, av in ad["suites"][sk]["arms"].items():
                    row = {
                        "r2_bxy": round(av["r2_bxy"]["mean"], 4),
                        "r2_brot_lin": round(av["r2_brot_lin"]["mean"], 4),
                        "r2_brot_mlp": round(av["r2_brot_mlp"]["mean"], 4),
                    }
                    if "live_clean" in av:
                        row["live_clean_cov"] = round(av["live_clean"]["mean_max_cov"]["mean"], 4)
                        row["live_clean_sr75"] = round(av["live_clean"]["sr_75"]["mean"], 4)
                    else:
                        row["ood_zs_bxy"] = round(av["ood_zs_bxy"]["mean"], 4)
                        row["ood_zs_brot_lin"] = round(av["ood_zs_brot_lin"]["mean"], 4)
                        row["live_seen_cov"] = round(av["live_seen_dist"]["mean_max_cov"]["mean"], 4)
                        row["live_ood_cov"] = round(av["live_ood_dist"]["mean_max_cov"]["mean"], 4)
                    arch_baselines[sk][a_n] = row

    results: Dict[str, Any] = {
        "benchmark": "SCG_JEPA_v10_1_Official_PushT_LeWM_Protocol",
        "seed": args.seed,
        "exact_unmodified_3d_architecture": True,
        "archived_3seed_baselines": arch_baselines,
        "suites": {},
    }

    for suite_key, bm, do_ood in (
        ("official_pusht_96_clean", "clean", False),
        ("official_pusht_96_distracting", "train_distract", True),
    ):
        print(f"\n=== OFFICIAL PUSH-T (LeWM Protocol) | {suite_key} | Seed={args.seed} ===", flush=True)
        et_tr = mk_eta(ep_tr, int(core.derive_seed(args.seed, purpose_id=80) & 0xFFFFFFFF))
        et_te = mk_eta(ep_te, int(core.derive_seed(args.seed, purpose_id=81) & 0xFFFFFFFF))
        et_oo = mk_eta(ep_te, int(core.derive_seed(args.seed, purpose_id=82) & 0xFFFFFFFF))

        def s_seq(g, _bm=bm, _et=et_tr):
            eids = torch.randperm(160, generator=g, device=dev)[:bs]
            max_off = (tr_lens[eids] - (K + 2)).clamp(min=1)
            off = (torch.rand(bs, generator=g, device=dev) * max_off.float()).long()
            st = tr_starts[eids] + off
            fidx = (st[:, None] + ar_s).reshape(-1)
            return comp64(im_tr[fidx], bg_tr[fidx], _et[fidx], _bm).reshape(bs, K + 2, 3, 64, 64), ao_tr[st[:, None] + ar_a]

        def s_long(n_f: int, g, _bm=bm, _et=et_tr):
            eids = torch.randint(0, 160, (n_f,), generator=g, device=dev)
            lens = tr_lens[eids]
            off = (torch.rand(n_f, generator=g, device=dev) * (lens - (K + 2)).clamp(min=1).float()).long()
            far_off = torch.where(off < lens // 2, lens - 1, torch.zeros_like(off))
            st, fl = tr_starts[eids] + off, tr_starts[eids] + far_off
            xs_o = torch.empty((n_f, K + 2, 3, 64, 64), device=dev, dtype=torch.float32)
            xl_o = torch.empty((n_f, 3, 64, 64), device=dev, dtype=torch.float32)
            for i0 in range(0, n_f, 128):
                nc = min(128, n_f - i0)
                fi = (st[i0:i0 + nc, None] + ar_s).reshape(-1)
                xs_o[i0:i0 + nc] = comp64(im_tr[fi], bg_tr[fi], _et[fi], _bm).reshape(nc, K + 2, 3, 64, 64)
                li = fl[i0:i0 + nc]
                xl_o[i0:i0 + nc] = comp64(im_tr[li], bg_tr[li], _et[li], _bm)
            return xs_o, ao_tr[st[:, None] + ar_a], xl_o

        cache_f = os.path.join(CUBE_DIR, "cache", f"phaseA_{suite_key}_s{args.seed}_a{args.steps_a}_n1536.pt")
        results["suites"][suite_key] = {}

        for arm_name, two_ch in (("SCG-v10.1-2ChGate", True), ("SCG-v10.1-1ChGate", False)):
            enc, _, dt, disc = v10.train_v10_front(
                args.seed, s_seq, s_long, steps_a=args.steps_a, steps_b=args.steps_b, dev=dev,
                n_obj_slots=1, K=K, d_a=2, use_film=True, two_channel_gate=two_ch,
                n_disc_samples=1536, target_util=args.target_util, phase_a_cache_path=cache_f,
            )
            g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(args.seed, purpose_id=235))
            ztr, _, ztr_cf = encode_off(enc, im_tr, bg_tr, et_tr, bm, cf_rng=(g_cf if do_ood else None))
            zte, mute, _ = encode_off(enc, im_te, bg_te, et_te, bm)
            zoo, muoo, _ = encode_off(enc, im_te, bg_te, et_oo, "unseen_ood_distract") if do_ood else (None, None, None)

            m = core.eval_full_audit(
                ztr, po_tr, bo_tr, et_tr, zte, po_te, bo_te, et_te,
                zoo=zoo, b_ood=(bo_te if do_ood else None),
                ep_tr=ep_tr, ep_ood=(ep_te if do_ood else None),
                mu_te=mute, mu_oo=muoo, regime="official", dist=do_ood, seed=args.seed,
            )
            m["obj32_slice"] = core.eval_full_audit(
                ztr[:, 32:], po_tr, bo_tr, et_tr, zte[:, 32:], po_te, bo_te, et_te,
                zoo=(zoo[:, 32:] if do_ood and zoo is not None else None),
                b_ood=(bo_te if do_ood else None), ep_tr=ep_tr, ep_ood=(ep_te if do_ood else None),
                regime="official", dist=do_ood, seed=args.seed,
            )
            m["train_sec"] = dt
            m["n_params"] = int(sum(p.numel() for p in enc.parameters()))

            enc_wrap = Resized64Wrapper(enc).eval()
            # 1) Exact Paper #2 / LeWM readout parity (`ZeroSearchChunkActor`)
            actor_std = train_frozen_chunk_actor(ztr, act_abs_tr, ep_tr, args.seed, dev, steps=1400)
            if not do_ood:
                m["live_clean"] = eval_live_pusht_control_dt1(enc_wrap, actor_std, "clean", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
            else:
                m["live_seen_std"] = eval_live_pusht_control_dt1(enc_wrap, actor_std, "train_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                m["live_ood_std"] = eval_live_pusht_control_dt1(enc_wrap, actor_std, "unseen_ood_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                # 2) P15 Coupled-Noise Paired-View Actor on the EXACT same frozen latent!
                actor_p15 = train_p15_paired_chunk_actor(ztr, ztr_cf, act_abs_tr, ep_tr, args.seed, dev, steps=1400, w_paired=0.50)
                m["live_seen_p15"] = eval_live_pusht_control_dt1(enc_wrap, actor_p15, "train_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                m["live_ood_p15"] = eval_live_pusht_control_dt1(enc_wrap, actor_p15, "unseen_ood_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                del actor_p15

            results["suites"][suite_key][arm_name] = m
            if not do_ood:
                lc = m["live_clean"]
                print(
                    f"  [{suite_key} | {arm_name:17s} {m['n_params']/1e6:.2f}M {dt:.0f}s] "
                    f"bxy={m['r2_bxy']:.3f} bRot(lin={m['r2_brot_lin']:.3f},mlp={m['r2_brot_mlp']:.3f}) | "
                    f"LiveClean cov={lc['mean_max_cov']:.3f} (final={lc['mean_final_cov']:.3f}, sr75={lc['sr_75']:.2f}, sr95={lc['sr_95']:.2f})",
                    flush=True,
                )
            else:
                ls, lo = m["live_seen_std"], m["live_ood_std"]
                lsp, lop = m["live_seen_p15"], m["live_ood_p15"]
                print(
                    f"  [{suite_key} | {arm_name:17s} {m['n_params']/1e6:.2f}M {dt:.0f}s] "
                    f"bxy={m['r2_bxy']:.3f} bRot(lin={m['r2_brot_lin']:.3f},mlp={m['r2_brot_mlp']:.3f}) "
                    f"OOD(bxy={m['ood_zs_bxy']:.3f},rot={m['ood_zs_brot_lin']:.3f} | obj32_rot={m['obj32_slice']['ood_zs_brot_lin']:.3f}) | "
                    f"LiveStd Seen/OOD={ls['mean_max_cov']:.3f}/{lo['mean_max_cov']:.3f} | "
                    f"LiveP15 Seen/OOD={lsp['mean_max_cov']:.3f}/{lop['mean_max_cov']:.3f} (sr75={lsp['sr_75']:.2f}/{lop['sr_75']:.2f})",
                    flush=True,
                )
            del enc, enc_wrap, actor_std
            gc.collect()

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== OFFICIAL PUSH-T CROSS-DOMAIN BENCHMARK DONE in {results['total_wall_seconds']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
