r"""
SCG-JEPA v10.2 (`P25/P29/P30` Optimization Suite 2):
Official 2D Push-T (Exact LeWM / `pymunk 6.11.1` Protocol)
==========================================================
Applies the positive empirical findings of Propositions P25, P29, and P30 to the exact unmodified 1.87M
`SCGJEPAv10Encoder` on Official `lerobot/pusht` + live `gym_pusht/PushT-v0`:
  1. **Domain-Agnostic Static-Fixture Exclusion** (`compute_static_fixture_mask` via cross-episode IQR + median)
     prevents immovable landmarks (such as the center green target imprint on Distracting Push-T) from hijacking
     Phase-A persistence `w_pers_c`, with ZERO color rules and automatic disable under moving cameras (`T24h`).
  2. **Proposition P29 Spatial TV Consistency Loss** (`p29_tv_weight=0.60`): directly bounds `||mu(p)-mu(q)|| <= D*TV(p,q)`
     between nominal and counterfactual spatial gate distributions during Phase-B1.
  3. **Proposition P25 Ordinary Unprojected Joint Action + Dynamics Actor** (`P25JointChunkActor`, `aux_dyn_weight=0.35`):
     honors P25's negative control (NO gradient projection!) while testing Action-Only vs. P25-JointDyn side-by-side
     reporting Peak Coverage, Final Coverage, SR@75, Native SR@95, and Fixed-Pusher control (`9.15%`).
  4. **P26 Conditional Credit `Q`, P30 Worst Direction `Q_min`, and Paired P29 Spatial Shift Audit** on held-out eps 160..205.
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
from exp_paper2_formal_3seeds import eval_live_pusht_control_dt1
from exp_v10_official_pusht import Resized64Wrapper


class P25JointChunkActor(nn.Module):
    """
    Drop-in replacement for `core.ZeroSearchChunkActor` (100% identical inference interface & capacity)
    with an optional P25 ordinary unprojected joint 1-step & 4-step latent dynamics head (0 inference cost!).
    """

    def __init__(self, d_z: int = 64, chunk_k: int = 8, d_hid: int = 256, use_aux_dyn: bool = False):
        super().__init__()
        self.d_z = int(d_z)
        self.chunk_k = int(chunk_k)
        self.use_aux_dyn = bool(use_aux_dyn)
        d_in = 3 * d_z + 2 * chunk_k
        self.trunk = nn.Sequential(
            nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.SiLU(),
            nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.SiLU(),
        )
        self.act_head = nn.Linear(d_hid, 2 * chunk_k)
        if self.use_aux_dyn:
            # Predicts [z_{t+1} - z_t, z_{t+4} - z_t] conditioned on trunk + predicted/gt action chunk
            self.dyn_head = nn.Sequential(
                nn.Linear(d_hid + 2 * chunk_k, d_hid), nn.LayerNorm(d_hid), nn.SiLU(),
                nn.Linear(d_hid, 2 * d_z),
            )
        else:
            self.dyn_head = None

    def _feat(self, z_prev: torch.Tensor, z_cur: torch.Tensor, prev_chunk: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_prev, z_cur, z_cur - z_prev, prev_chunk], dim=-1)
        return self.trunk(x)

    def forward(self, z_prev: torch.Tensor, z_cur: torch.Tensor, prev_chunk: torch.Tensor) -> torch.Tensor:
        h = self._feat(z_prev, z_cur, prev_chunk)
        return torch.sigmoid(self.act_head(h)).reshape(-1, self.chunk_k, 2)

    def forward_joint(self, z_prev: torch.Tensor, z_cur: torch.Tensor, prev_chunk: torch.Tensor, act_flat: torch.Tensor):
        h = self._feat(z_prev, z_cur, prev_chunk)
        act_pred = torch.sigmoid(self.act_head(h)).reshape(-1, self.chunk_k, 2)
        dyn_pred = self.dyn_head(torch.cat([h, act_flat], dim=-1)) if self.dyn_head is not None else None
        return act_pred, dyn_pred


def train_pusht_actor(
    z_tr: torch.Tensor,
    z_tr_cf: Optional[torch.Tensor],
    act_abs_norm_tr: torch.Tensor,
    ep_tr: np.ndarray,
    seed: int,
    dev: torch.device,
    chunk_k: int = 8,
    steps: int = 1600,
    w_paired: float = 0.0,
    aux_dyn_weight: float = 0.0,
) -> P25JointChunkActor:
    """Trains matched Action-Only (`aux_dyn_weight=0`) or P25 Ordinary Unprojected Joint Action+Dynamics actor."""
    s_act = core.derive_seed(seed, purpose_id=62)
    torch.manual_seed(s_act)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(s_act)
    d_z = z_tr.shape[-1]
    use_cf = (z_tr_cf is not None and w_paired > 0.0)
    use_dyn = (aux_dyn_weight > 0.0)

    prev_idx, cur_idx, n1_idx, n4_idx, prev_chunks, tgt_chunks = [], [], [], [], [], []
    act_cpu = act_abs_norm_tr.cpu().numpy()
    for e_id in np.unique(ep_tr):
        ix = np.where(ep_tr == e_id)[0]
        L = len(ix)
        for t in range(L):
            prev_idx.append(ix[max(0, t - 1)])
            cur_idx.append(ix[t])
            n1_idx.append(ix[min(L - 1, t + 1)])
            n4_idx.append(ix[min(L - 1, t + 4)])
            pc = np.zeros((chunk_k, 2), dtype=np.float32)
            for j in range(chunk_k):
                src = t - chunk_k + j
                if src >= 0:
                    pc[j] = act_cpu[ix[src]]
            prev_chunks.append(pc.reshape(-1))
            tgt_chunks.append(np.stack([act_cpu[ix[min(L - 1, t + j)]] for j in range(chunk_k)], axis=0))

    prev_t = torch.tensor(prev_idx, device=dev, dtype=torch.long)
    cur_t = torch.tensor(cur_idx, device=dev, dtype=torch.long)
    n1_t = torch.tensor(n1_idx, device=dev, dtype=torch.long)
    n4_t = torch.tensor(n4_idx, device=dev, dtype=torch.long)
    pc_t = torch.from_numpy(np.stack(prev_chunks)).to(dev)
    tgt_t = torch.from_numpy(np.stack(tgt_chunks)).to(dev)
    N = len(prev_t)
    bs = min(128, max(16, N))

    actor = P25JointChunkActor(d_z=d_z, chunk_k=chunk_k, use_aux_dyn=use_dyn).to(dev)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4, foreach=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=5e-5)
    g = torch.Generator(device=dev).manual_seed(core.derive_seed(seed, purpose_id=63))

    actor.train()
    for _ in range(steps):
        bi = torch.randint(0, N, (bs,), generator=g, device=dev)
        a_tgt = tgt_t[bi]
        a_flat = a_tgt.reshape(bs, -1)
        p0, d0 = actor.forward_joint(z_tr[prev_t[bi]], z_tr[cur_t[bi]], pc_t[bi], a_flat)
        if use_cf and z_tr_cf is not None:
            p1, d1 = actor.forward_joint(z_tr_cf[prev_t[bi]], z_tr_cf[cur_t[bi]], pc_t[bi], a_flat)
            loss = 0.65 * F.smooth_l1_loss(p0, a_tgt, beta=0.02) + 0.35 * F.smooth_l1_loss(p1, a_tgt, beta=0.02) + w_paired * F.mse_loss(p1, p0.detach())
        else:
            d1 = None
            loss = F.smooth_l1_loss(p0, a_tgt, beta=0.02)
        if use_dyn and d0 is not None:
            zc_b = z_tr[cur_t[bi]]
            dz_tgt = torch.cat([z_tr[n1_t[bi]] - zc_b, z_tr[n4_t[bi]] - zc_b], dim=-1).detach()
            l_dyn = F.mse_loss(d0, dz_tgt)
            if d1 is not None:
                l_dyn = 0.65 * l_dyn + 0.35 * F.mse_loss(d1, dz_tgt)
            loss = loss + float(aux_dyn_weight) * l_dyn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
        opt.step()
        sched.step()
    actor.eval()
    return actor


def _ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    Xa = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
    reg = np.eye(Xa.shape[1], dtype=np.float64) * float(lam)
    reg[-1, -1] = 0.0
    return np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)


def _ridge_pred(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1) @ W


def compute_pusht_p26_p30(
    z_tr: np.ndarray, p_tr: np.ndarray, b_tr: np.ndarray,
    z_te: np.ndarray, p_te: np.ndarray, b_te: np.ndarray,
    z_oo: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Computes P26 Conditional Credit Q and P30 Worst Direction Q_min beyond linear pusher baseline for bxy and bRot."""
    def _eval_target(Y_tr: np.ndarray, Y_te: np.ndarray) -> Dict[str, Any]:
        Wb = _ridge_fit(p_tr, Y_tr, lam=1e-3)
        T_tr = Y_tr - _ridge_pred(p_tr, Wb)
        T_te = Y_te - _ridge_pred(p_te, Wb)
        B_mat = T_te.T @ T_te
        ev, evec = np.linalg.eigh(B_mat)
        keep = ev > 1e-8 * max(1.0, float(ev.max()))
        B_is = (evec[:, keep] * (1.0 / np.sqrt(ev[keep])[None, :])) @ evec[:, keep].T
        out = {}
        for sl_name, sl in (("full64", slice(0, 64)), ("obj32", slice(32, 64))):
            W = _ridge_fit(np.concatenate([p_tr, z_tr[:, sl]], axis=1), T_tr, lam=1e-3)
            for tag, zev in (("id", z_te),) + ((("ood", z_oo),) if z_oo is not None else ()):
                F_ev = T_te - _ridge_pred(np.concatenate([p_te, zev[:, sl]], axis=1), W)
                Q = 1.0 - float(np.sum(F_ev ** 2)) / max(1e-12, float(np.sum(T_te ** 2)))
                M = B_is @ (F_ev.T @ F_ev) @ B_is
                q_min = 1.0 - float(np.linalg.eigvalsh(0.5 * (M + M.T)).max())
                out[f"{tag}_{sl_name}"] = {"Q": round(Q, 4), "Q_min": round(q_min, 4)}
        return out

    return {
        "bxy": _eval_target(b_tr[:, :2], b_te[:, :2]),
        "brot": _eval_target(b_tr[:, 2:4], b_te[:, 2:4]),
    }


def eval_stationary_pusher_control(seed: int, n_episodes: int, max_steps: int = 200) -> Dict[str, float]:
    """Exact stationary-pusher control (P29 Sec. 1 baseline): holds initial pusher position constant."""
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    max_covs, final_covs = [], []
    for ep in range(n_episodes):
        ep_seed = int(core.derive_seed(seed, purpose_id=75, step=ep) & 0x7FFFFFFF)
        obs, info = env.reset(seed=ep_seed)
        a_hold = np.asarray(obs["agent_pos"], dtype=np.float32)
        best_c = float(info.get("coverage", 0.0))
        last_c = best_c
        for _ in range(max_steps):
            obs, rew, term, trunc, info = env.step(a_hold)
            c = float(info.get("coverage", rew))
            last_c = c
            best_c = max(best_c, c)
            if term or trunc:
                break
        max_covs.append(best_c); final_covs.append(last_c)
    env.close()
    return {"mean_max_cov": float(np.mean(max_covs)), "mean_final_cov": float(np.mean(final_covs)), "n_episodes": n_episodes}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps_a", type=int, default=750)
    ap.add_argument("--steps_b", type=int, default=1100)
    ap.add_argument("--n_live_eps", type=int, default=16)
    ap.add_argument("--p29_tv_weight", type=float, default=0.60)
    ap.add_argument("--aux_dyn_weight", type=float, default=0.35)
    ap.add_argument("--target_util", type=float, default=0.80)
    ap.add_argument("--out", type=str, default=os.path.join(CUBE_DIR, "results", "v10_p29_pusht_opt.json"))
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

    @torch.no_grad()
    def encode_off(enc_m: v10.SCGJEPAv10Encoder, iu, bu, et, bm, cf_rng=None):
        zl, ml, zcfl, pl = [], [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for i in range(0, len(iu), 256):
                xi = comp64(iu[i:i + 256], bu[i:i + 256], et[i:i + 256], bm)
                out = enc_m.forward_detailed(xi)
                zl.append(out["z_full"].float()); ml.append(out["mu_obj"][:, 0].float())
                g_m = out["g_obj"].float().reshape(len(xi), 256)
                pl.append(g_m / g_m.sum(dim=-1, keepdim=True).clamp(min=1e-6))
                if cf_rng is not None:
                    xi_cf = v10.make_v10_pre_resampling_cf_64(xi, out["g_eff"].float(), out["g_obj"].float(), cf_rng, flat_prob=0.45)
                    zcfl.append(enc_m(xi_cf).float())
        return torch.cat(zl), torch.cat(ml), (torch.cat(zcfl) if zcfl else None), torch.cat(pl)

    stat_ctrl = eval_stationary_pusher_control(args.seed, args.n_live_eps, max_steps=200)
    print(f"[Stationary-Pusher Control ({args.n_live_eps} eps)] Peak={stat_ctrl['mean_max_cov']*100:.2f}% Final={stat_ctrl['mean_final_cov']*100:.2f}%", flush=True)

    results: Dict[str, Any] = {
        "benchmark": "SCG_JEPA_v10_2_P25_P29_P30_Official_PushT_Opt",
        "seed": args.seed,
        "p29_tv_weight": args.p29_tv_weight,
        "aux_dyn_weight": args.aux_dyn_weight,
        "stationary_pusher_control": stat_ctrl,
        "suites": {},
    }

    suite_plan = [
        ("official_pusht_96_distracting", "train_distract", True, [("SCG-v10.2-P29-2ChGate", True), ("SCG-v10.2-P29-1ChGate", False)]),
        ("official_pusht_96_clean", "clean", False, [("SCG-v10.2-P29-1ChGate", False)]),
    ]

    for suite_key, bm, do_ood, arms in suite_plan:
        print(f"\n=== OFFICIAL PUSH-T v10.2 (P25+P29+StaticFixture) | {suite_key} | Seed={args.seed} ===", flush=True)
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

        cache_f = os.path.join(
            CUBE_DIR, "cache",
            f"phaseA_{suite_key}_{'p29sfix_' if do_ood else ''}s{args.seed}_a{args.steps_a}_n1536.pt",
        )
        results["suites"][suite_key] = {}

        for arm_name, two_ch in arms:
            enc, _, dt, disc = v10.train_v10_front(
                args.seed, s_seq, s_long, steps_a=args.steps_a, steps_b=args.steps_b, dev=dev,
                n_obj_slots=1, K=K, d_a=2, use_film=True, two_channel_gate=two_ch,
                n_disc_samples=1536, target_util=args.target_util, phase_a_cache_path=cache_f,
                suppress_static_fixtures=do_ood, p29_tv_weight=args.p29_tv_weight,
            )
            g_cf = torch.Generator(device=dev).manual_seed(core.derive_seed(args.seed, purpose_id=235))
            ztr, _, ztr_cf, _ = encode_off(enc, im_tr, bg_tr, et_tr, bm, cf_rng=(g_cf if do_ood else None))
            zte, mute, _, pte = encode_off(enc, im_te, bg_te, et_te, bm)
            zoo, muoo, _, poo = encode_off(enc, im_te, bg_te, et_oo, "unseen_ood_distract") if do_ood else (None, None, None, None)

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
            m["p26_p30_audit"] = compute_pusht_p26_p30(
                ztr.cpu().numpy().astype(np.float64), po_tr.cpu().numpy().astype(np.float64), bo_tr.cpu().numpy().astype(np.float64),
                zte.cpu().numpy().astype(np.float64), po_te.cpu().numpy().astype(np.float64), bo_te.cpu().numpy().astype(np.float64),
                z_oo=(zoo.cpu().numpy().astype(np.float64) if zoo is not None else None),
            )
            if do_ood and muoo is not None and poo is not None:
                m["p29_paired_tv_id_ood"] = float((0.5 * (pte - poo).abs().sum(dim=-1)).mean().item())
                m["p29_center_drift_px96"] = float((torch.linalg.norm(mute - muoo, dim=-1) * 48.0).mean().item())
            m["train_sec"] = dt
            m["n_params"] = int(sum(p.numel() for p in enc.parameters()))

            enc_wrap = Resized64Wrapper(enc).eval()
            # Matched Actor A/B: Action-Only vs P25 Ordinary Unprojected Joint Dynamics (plus P15 paired on distracting!)
            act_only = train_pusht_actor(ztr, (ztr_cf if do_ood else None), act_abs_tr, ep_tr, args.seed, dev, steps=1600, w_paired=(0.50 if do_ood else 0.0), aux_dyn_weight=0.0)
            act_p25 = train_pusht_actor(ztr, (ztr_cf if do_ood else None), act_abs_tr, ep_tr, args.seed, dev, steps=1600, w_paired=(0.50 if do_ood else 0.0), aux_dyn_weight=args.aux_dyn_weight)

            if not do_ood:
                m["live_clean_actonly"] = eval_live_pusht_control_dt1(enc_wrap, act_only, "clean", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                m["live_clean_p25joint"] = eval_live_pusht_control_dt1(enc_wrap, act_p25, "clean", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                la, lp = m["live_clean_actonly"], m["live_clean_p25joint"]
                print(
                    f"  [Clean | {arm_name:22s}] sal={m.get('sal_cent96',0):.2f}px bxy={m['r2_bxy']:.3f} bRot={m['r2_brot_lin']:.3f}/{m['r2_brot_mlp']:.3f}\n"
                    f"    Live ActOnly : Peak={la['mean_max_cov']*100:.1f}% Final={la['mean_final_cov']*100:.1f}% SR75={la['sr_75']*100:.1f}% SR95={la['sr_95']*100:.1f}%\n"
                    f"    Live P25Joint: Peak={lp['mean_max_cov']*100:.1f}% Final={lp['mean_final_cov']*100:.1f}% SR75={lp['sr_75']*100:.1f}% SR95={lp['sr_95']*100:.1f}%",
                    flush=True,
                )
            else:
                m["live_seen_actonly"] = eval_live_pusht_control_dt1(enc_wrap, act_only, "train_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                m["live_ood_actonly"] = eval_live_pusht_control_dt1(enc_wrap, act_only, "unseen_ood_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                m["live_seen_p25joint"] = eval_live_pusht_control_dt1(enc_wrap, act_p25, "train_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                m["live_ood_p25joint"] = eval_live_pusht_control_dt1(enc_wrap, act_p25, "unseen_ood_distract", args.seed, args.n_live_eps, gx, gy, dev, max_steps=200)
                lsa, loa = m["live_seen_actonly"], m["live_ood_actonly"]
                lsp, lop = m["live_seen_p25joint"], m["live_ood_p25joint"]
                print(
                    f"  [Distr | {arm_name:22s}] sal={m.get('sal_cent96',0):.2f}/{m.get('sal_cent96_ood',0):.2f}px "
                    f"TV={m['p29_paired_tv_id_ood']:.3f} drift={m['p29_center_drift_px96']:.2f}px\n"
                    f"    Probes ID : bxy={m['r2_bxy']:.3f} bRot={m['r2_brot_lin']:.3f}/{m['r2_brot_mlp']:.3f} | "
                    f"OOD: bxy={m['ood_zs_bxy']:.3f} bRot64={m['ood_zs_brot_lin']:+.3f} (obj32={m['obj32_slice']['ood_zs_brot_lin']:+.3f})\n"
                    f"    ActOnly   : Seen Peak/Fin={lsa['mean_max_cov']*100:.1f}%/{lsa['mean_final_cov']*100:.1f}% | "
                    f"OOD Peak/Fin={loa['mean_max_cov']*100:.1f}%/{loa['mean_final_cov']*100:.1f}%\n"
                    f"    P25Joint  : Seen Peak/Fin={lsp['mean_max_cov']*100:.1f}%/{lsp['mean_final_cov']*100:.1f}% | "
                    f"OOD Peak/Fin={lop['mean_max_cov']*100:.1f}%/{lop['mean_final_cov']*100:.1f}%",
                    flush=True,
                )

            results["suites"][suite_key][arm_name] = m
            del enc, enc_wrap, act_only, act_p25
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    results["total_wall_seconds"] = round(time.perf_counter() - t_all, 1)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n=== OFFICIAL PUSH-T v10.2 (P25+P29+StaticFixture) DONE in {results['total_wall_seconds']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
