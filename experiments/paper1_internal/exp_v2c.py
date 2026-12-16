"""
SCG-JEPA V2c Confirmatory Experiment (v6.4 Specification, AMD RX 9070, n=12 Sealed Seeds)
========================================================================================
Independently validates the two open SCG-JEPA v6.4 [Hypothesis] closure mechanisms while
eliminating every V2b confounder flagged across Dot PR #6/#11/#20:

  TRACK V2c-1 — Strictly Equal-Parameter 5-Arm Representation & Anti-Shortcut Ablation:
    ALL 4 Split arms share the EXACT SAME dual width-matched Patch-MLP encoder architecture
    (enc_ego(8) + enc_obj(8) = 270,492 params, 0.00% difference across all 4 Split arms,
    -0.60% vs Mono-Base single trunk 272,120 params), identical offline data, identical
    detached dynamics ensemble, and identical post-freeze primal-dual HardCappedIQE:
      1. Mono-Base              : monolithic 16D + 1-step inv_head(s) + ret + smooth + geom
      2. Split-NoInnov          : equal-param dual 8+8 split (s_ego, s_obj) + inv_head(s_ego)
                                  + temporal InfoNCE + slow + time-stratified HSIC_t (NO L_innov)
      3. Split-Innov            : Split-NoInnov + v6.4 L_innov with:
                                    * explicit positive k+ = sg(s_{t+1}^obj) in denominator
                                    * negatives deduplicated & excluded strictly by ABSOLUTE key
                                      (traj_id, obj_id, abs_t + 1) + external pool fallback
                                    * label-free ego-unexplained scalar frame-change residual w_innov
      4. Split-Innov-ActShuffle : identical to Split-Innov except a_t -> randperm(a_t) in h_innov
      5. Split-Innov-ZeroAct    : identical to Split-Innov except a_t -> zeros in h_innov
    Also tests post-freeze primal-dual HardCappedIQE calibration targeting held-out test
    local_viol_test < 0.05 without distorting rho(Q, D_C), MAE, or directional asymmetry.

  TRACK V2c-2 — 5-Planner Ablation on IDENTICAL Frozen Split-Innov Model & Blind Test Panel:
    All 5 planners use identical CEM rollout budget (H_plan=10, N_cand=64, 2 iters, n_elite=10)
    on strictly held-out blind test episodes (generated ONLY AFTER model/calibrator/graph freeze):
      1. CEM-NoBar             : unconstrained CEM directly to g_final (V2b baseline)
      2. CEM-SoftAdd           : soft additive OOD penalty on (u_ens + d_trans) ([Proven P5b] test)
      3. CEM-HardHALT          : Algorithm 2 J_HALT^hard (hard absorbing alive mask on s_raw,
                                 conformal trajectory-max validation-calibrated u_ens + directed
                                 transition support d_trans + step bound delta_max, IEEE-754
                                 same-dtype monotonicity, ALIVE-FIRST top-k elite filtering,
                                 safe fallback when n_alive == 0) directly to g_final
      4. GraphSubgoal-NoBar    : 2nd-order offline De Bruijn (line) real-transition latent Q_omega
                                 graph reachable short subgoal (D_sub=8.5 << C_cap=35, ZERO
                                 privileged physics, eliminates 1st-order boundary vertex-contraction
                                 leakage at zero-thickness gates) + unconstrained CEM
      5. GraphSubgoal-HardHALT : full SCG-JEPA v6.4 stack (2nd-order offline latent Q_omega graph
                                 short subgoal + conformal alive-first Algorithm 2 J_HALT^hard)
    + Oracle-Ref (identical CEM budget) for upper-bound reference.

  Hygiene & Statistical Guarantees:
    - Isolated namespaces (--run_mode smoke vs formal), zero-collision BLAKE2b stream allocator
    - Per-file exclusive open(..., "x") on BOTH pre-run .manifest.json and output .json
    - Strict finiteness assertions (NaN/Inf caught before masking), zero test leakage before freeze
    - Two pre-registered two-sided exact paired sign-flip families (m=8 each, Holm alpha < 0.01)
"""

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr, t as student_t
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRATCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRATCH)
import exp_v1
import exp_v2
import exp_v2b


# ==============================================================================
# Zero-Collision BLAKE2b Stream Allocator & Strict Assertions
# ==============================================================================

def blake2b_seed(namespace: str, seed_id: int, label: str) -> int:
    msg = f"{namespace}|seed={seed_id}|{label}".encode("utf-8")
    digest = hashlib.blake2b(msg, digest_size=8).digest()
    # Keep positive 31-bit integer safe for torch.Generator & numpy
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def build_seed_manifest(namespace: str, n_seeds: int) -> Dict[str, Any]:
    labels = [
        "tr_data", "val_data", "test_traj", "test_pairs",
        "val_panel", "test_panel", "oracle_test_plan",
        "init_Mono-Base", "init_Split-NoInnov", "init_Split-Innov",
        "init_Split-Innov-ActShuffle", "init_Split-Innov-ZeroAct",
        "calibrator_bank", "latent_graph_fps", "eval_plan_shared",
    ]
    all_vals = []
    per_seed = []
    for sid in range(n_seeds):
        smap = {lb: blake2b_seed(namespace, sid, lb) for lb in labels}
        all_vals.extend(smap.values())
        per_seed.append({"seed_id": sid, "streams": smap})
    if len(all_vals) != len(set(all_vals)):
        raise RuntimeError("Seed stream collision detected in BLAKE2b manifest!")
    return {
        "namespace": namespace,
        "n_seeds": n_seeds,
        "streams_per_seed": len(labels),
        "total_unique_streams": len(all_vals),
        "collisions": 0,
        "seeds": per_seed,
    }


def assert_finite_tensor(t: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(t).all().item()):
        raise FloatingPointError(f"Non-finite tensor detected in {name}")


def assert_finite_arr(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in {name}: {arr}")


def exact_paired_sign_flip_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=np.float64)
    assert_finite_arr(d, "paired_diffs")
    n = len(d)
    obs = abs(float(d.mean()))
    if obs <= 1e-15 or n == 0:
        return 1.0
    if n <= 16:
        signs = np.array(
            [[1.0 if ((m >> i) & 1) else -1.0 for i in range(n)] for m in range(1 << n)],
            dtype=np.float64,
        )
        return float(np.mean(np.abs((signs @ d) / n) >= obs - 1e-12))
    rng = np.random.default_rng(12345)
    signs = rng.choice([-1.0, 1.0], size=(100000, n))
    return float((np.sum(np.abs((signs @ d) / n) >= obs - 1e-12) + 1) / (len(signs) + 1))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run_max = 0.0
    for rank, i in enumerate(idx):
        run_max = max(run_max, (m - rank) * pvals[i])
        adj[i] = min(1.0, run_max)
    return adj


def paired_t_ci95(arr: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    assert_finite_arr(a, "paired_t_ci95")
    n = len(a)
    mu = float(a.mean())
    if n <= 1:
        return (mu, mu)
    se = float(a.std(ddof=1)) / math.sqrt(n)
    hw = float(student_t.ppf(0.975, df=n - 1)) * se
    return (mu - hw, mu + hw)


def safe_spearman_strict(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    assert_finite_arr(x, "spearman_x")
    assert_finite_arr(y, "spearman_y")
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    r = float(spearmanr(x, y).statistic)
    return 0.0 if not math.isfinite(r) else r


# ==============================================================================
# Environment Extended with Wall/Gate Hit Instrumentation (Zero Physics Change)
# ==============================================================================

class InstrumentedUMazeEnv(exp_v2b.FixedUMazeEnv):
    @torch.no_grad()
    def step_with_hit(self, p: torch.Tensor, b: torch.Tensor, a: torch.Tensor):
        """Identical physics to AsymmetricUMazeEnv.step, additionally returning boolean wall/gate hit mask."""
        an = a.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        a_clip = a * torch.clamp(self.max_step / an, max=1.0)
        p_try = (p + a_clip).clamp(0.05, 0.95)
        p_mid = 0.5 * (p + p_try)
        hit_wall = self._in_wall_torch(p_try) | self._in_wall_torch(p_mid)
        hit_gate = ((p[:, 1] >= 0.78) | (p_try[:, 1] >= 0.78)) & (p[:, 0] >= 0.50) & (p_try[:, 0] < 0.50)
        blocked = hit_wall | hit_gate
        p_new, b_new = self.step(p, b, a)
        return p_new, b_new, blocked


# ==============================================================================
# Time-Stratified Empirical HSIC_t (Safe Empty-Strata Skip)
# ==============================================================================

def time_stratified_hsic(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    t_strata: torch.Tensor,
    n_min: int = 8,
) -> Tuple[torch.Tensor, bool]:
    """
    Computes weighted average of within-time-step HSIC over strata with n_t >= n_min.
    Returns (loss, skipped_empty_bool).
    """
    uniq_t = torch.unique(t_strata)
    total_w = 0.0
    acc = z_b.new_tensor(0.0)
    for tv in uniq_t:
        mask = t_strata == tv
        cnt = int(mask.sum().item())
        if cnt >= n_min:
            acc = acc + float(cnt) * exp_v1.empirical_hsic(z_a[mask], z_b[mask])
            total_w += float(cnt)
    if total_w <= 0.0:
        return z_b.new_tensor(0.0), True
    return acc / total_w, False


# ==============================================================================
# Absolute-Keyed L_innov Module (v6.4 Axiom A1.5 — Zero Overlapping-Window Leak!)
# ==============================================================================

class InnovationHead(nn.Module):
    """Training-only auxiliary head for L_innov: predicts next-step object key from (s_obj, sg(s_ego), a_norm)."""

    def __init__(self, d_obj: int = 8, d_ego: int = 8, d_a: int = 2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_obj + d_ego + d_a, 96),
            nn.SiLU(),
            nn.Linear(96, d_obj),
        )
        # Label-free scalar predictor of frame-change magnitude ||x_{t+1} - x_t||_2 from (sg(s_ego_t), sg(s_ego_{t+1}), a_t)
        self.dx_from_ego = nn.Sequential(
            nn.Linear(2 * d_ego + d_a, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, s_obj: torch.Tensor, s_ego_det: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(torch.cat([s_obj, s_ego_det, a_norm], dim=-1)), dim=-1)


def compute_absolute_keyed_linnov(
    innov_head: InnovationHead,
    s_obj_win: torch.Tensor,     # (B, K+1, d_obj)
    s_ego_win: torch.Tensor,     # (B, K+1, d_ego)
    a_norm_0: torch.Tensor,      # (B, 2)
    x_win: torch.Tensor,         # (B, K+1, 3, H, W)
    traj_ids: torch.Tensor,      # (B,) exact trajectory IDs (also obj_id in single-block env)
    abs_t0: torch.Tensor,        # (B,) absolute episode start step of window
    ext_pool_keys: torch.Tensor, # (M_ext, d_obj) detached normalized keys from earlier batches
    ext_pool_traj: torch.Tensor, # (M_ext,)
    ext_pool_t: torch.Tensor,    # (M_ext,)
    action_mode: str = "real",   # "real" | "shuffle" | "zero"
    alpha_in: float = 2.0,
    temp: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Computes v6.4 L_innov:
      - Positive key k+ = normalize(sg(s_obj[:, 1])) explicitly enters denominator.
      - Candidate negatives come from ALL window steps (B*(K+1)) + external detached pool.
      - Strictly excludes ANY candidate sharing anchor_traj (automatically excluding the positive
        absolute key (anchor_traj, abs_t0 + 1) AND preventing same-episode static-block false negatives!).
      - Deduplicates identical (traj_id, abs_t) entries across overlapping windows before softmax.
      - Returns (loss_innov, loss_dx_aux, empty_neg_skips).
    """
    B, Kp1, d_obj = s_obj_win.shape
    device = s_obj_win.device

    # 1. Label-free ego-unexplained scalar frame-change residual weight w_innov (ZERO pixel decoder!)
    with torch.no_grad():
        actual_dx = torch.linalg.vector_norm((x_win[:, 1] - x_win[:, 0]).reshape(B, -1), dim=-1)  # (B,)
    pred_dx = innov_head.dx_from_ego(
        torch.cat([s_ego_win[:, 0].detach(), s_ego_win[:, 1].detach(), a_norm_0], dim=-1)
    ).squeeze(-1)
    loss_dx_aux = F.mse_loss(pred_dx, actual_dx)
    with torch.no_grad():
        raw_resid = F.relu(actual_dx - pred_dx.detach())
        scale = raw_resid.median().clamp(min=0.05)
        w_innov = (1.0 + alpha_in * (raw_resid / scale).clamp(max=3.0))  # [1.0, 1 + 3*alpha_in]
        w_innov = w_innov / w_innov.mean().clamp(min=1e-6)

    # 2. Action input (supporting anti-shortcut controls!)
    if action_mode == "real":
        a_in = a_norm_0
    elif action_mode == "shuffle":
        perm = torch.randperm(B, device=device)
        a_in = a_norm_0[perm]
    elif action_mode == "zero":
        a_in = torch.zeros_like(a_norm_0)
    else:
        raise ValueError(f"Unknown action_mode: {action_mode}")

    q = innov_head(s_obj_win[:, 0], s_ego_win[:, 0].detach(), a_in)  # (B, d_obj)
    k_pos = F.normalize(s_obj_win[:, 1].detach(), dim=-1)            # (B, d_obj)

    # 3. Build candidate pool with absolute keys (traj_id, abs_t) & deduplicate!
    win_keys = F.normalize(s_obj_win.detach().reshape(B * Kp1, d_obj), dim=-1)
    win_traj = traj_ids[:, None].expand(B, Kp1).reshape(-1)
    win_t = (abs_t0[:, None] + torch.arange(Kp1, device=device)[None, :]).reshape(-1)

    if ext_pool_keys.numel() > 0:
        cand_keys = torch.cat([win_keys, ext_pool_keys], dim=0)
        cand_traj = torch.cat([win_traj, ext_pool_traj], dim=0)
        cand_t = torch.cat([win_t, ext_pool_t], dim=0)
    else:
        cand_keys, cand_traj, cand_t = win_keys, win_traj, win_t

    # Exact deduplication by composite integer key: key = traj_id * 1024 + abs_t (T=20 << 1024)
    comp_key = cand_traj * 1024 + cand_t
    sorted_key, order = torch.sort(comp_key)
    keep = torch.ones_like(sorted_key, dtype=torch.bool)
    if len(sorted_key) > 1:
        keep[1:] = sorted_key[1:] != sorted_key[:-1]
    uniq_idx = order[keep]
    u_keys = cand_keys[uniq_idx]    # (M_u, d_obj)
    u_traj = cand_traj[uniq_idx]    # (M_u,)

    # Exclude ALL keys from the same trajectory (strictly excludes positive absolute key
    # (anchor_traj, abs_t0 + 1) AND avoids false-negative repulsion against static non-contact
    # frames of the exact same unmoved block in anchor_traj!).
    valid_neg = u_traj[None, :] != traj_ids[:, None]                         # (B, M_u)
    has_neg = valid_neg.any(dim=1)                                           # (B,)
    empty_skips = int((~has_neg).sum().item())

    if not bool(has_neg.any().item()):
        return q.new_tensor(0.0), loss_dx_aux, empty_skips

    # Exact InfoNCE with explicit positive logit + masked valid negatives (zero 0*(-inf) NaN!)
    pos_logit = (q * k_pos).sum(dim=-1, keepdim=True) / temp                 # (B, 1)
    neg_logits = (q @ u_keys.T) / temp                                       # (B, M_u)
    neg_logits = neg_logits.masked_fill(~valid_neg, float("-inf"))
    all_logits = torch.cat([pos_logit, neg_logits], dim=-1)                  # (B, 1 + M_u)
    # Only average over active anchors having >= 1 valid negative
    ce = -(pos_logit.squeeze(-1) - torch.logsumexp(all_logits, dim=-1))      # (B,)
    loss_in = (w_innov[has_neg] * ce[has_neg]).mean()
    assert_finite_tensor(loss_in, "loss_innov")
    return loss_in, loss_dx_aux, empty_skips


# ==============================================================================
# Strictly Equal-Parameter V2c Model (-0.60% vs Mono-Base, 0.00% across Split!)
# ==============================================================================

class EqualParamPatchEncoder(nn.Module):
    """Configurable pure-GEMM Patch-MLP encoder (4x4 patches -> 64 tokens, zero Conv2d)."""

    def __init__(self, d: int, p_mid: int = 48, p_out: int = 24, h1: int = 160, h2: int = 128):
        super().__init__()
        self.p_out = p_out
        self.patch_mlp = nn.Sequential(
            nn.Linear(3 * 4 * 4, p_mid),
            nn.SiLU(),
            nn.Linear(p_mid, p_out),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * p_out, h1),
            nn.SiLU(),
            nn.Linear(h1, h2),
            nn.SiLU(),
            nn.Linear(h2, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-3]
        xf = x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(-1, 64, 48)
        tok = self.patch_mlp(xf).reshape(-1, 64 * self.p_out)
        return self.head(tok).reshape(*orig, -1)


class V2cModel(nn.Module):
    def __init__(self, variant: str, cap_c: float = 35.0, n_ens: int = 5):
        super().__init__()
        self.variant = variant
        self.is_split = variant.startswith("Split-")
        self.use_innov = variant.startswith("Split-Innov")
        if variant == "Split-Innov":
            self.innov_action_mode = "real"
        elif variant == "Split-Innov-ActShuffle":
            self.innov_action_mode = "shuffle"
        elif variant == "Split-Innov-ZeroAct":
            self.innov_action_mode = "zero"
        else:
            self.innov_action_mode = "none"

        self.d = 16
        self.d_ego = 8 if self.is_split else 16
        self.d_obj = 8 if self.is_split else 0
        self.cap_c = cap_c
        self.n_ens = n_ens

        # STRICTLY EQUAL-PARAMETER ENCODER BUDGET (<= +-1.0% vs Mono-Base, 0.00% across all 4 Split arms!)
        #   Mono-Base : 1x (48->48->24, 1536->160->128->16) = 272,120 params
        #   Split-*   : 2x (48->32->16, 1024->118->96->8)   = 270,492 params (-0.60%!), ZERO trunk grad clash!
        if self.is_split:
            self.enc_ego = EqualParamPatchEncoder(self.d_ego, p_mid=32, p_out=16, h1=118, h2=96)
            self.enc_obj = EqualParamPatchEncoder(self.d_obj, p_mid=32, p_out=16, h1=118, h2=96)
            self.encoder = None
        else:
            self.encoder = EqualParamPatchEncoder(self.d, p_mid=48, p_out=24, h1=160, h2=128)
            self.enc_ego = None
            self.enc_obj = None

        self.inv_head = nn.Sequential(nn.Linear(2 * self.d_ego, 96), nn.SiLU(), nn.Linear(96, 2))
        self.innov_head = InnovationHead(self.d_obj, self.d_ego, 2) if self.use_innov else None

        # Identical detached dynamics ensemble & HardCappedIQE head across all 5 variants
        self.dyn_ens = nn.ModuleList([exp_v2b.SharpDetDynamics(self.d, 2) for _ in range(n_ens)])
        self.dist_head = exp_v2b.HardCappedIQEQuasimetric(self.d_ego, cap_c=cap_c)

        # Per-horizon (H_plan = 10) offline validation-calibrated OOD buffers (ZERO test leakage!)
        self.register_buffer("bank_trans", torch.zeros(1, 2 * self.d_ego))
        self.register_buffer("tau_ens_h", torch.ones(10) * 0.2)
        self.register_buffer("iqr_ens_h", torch.ones(10) * 0.1)
        self.register_buffer("tau_trans_h", torch.ones(10) * 0.5)
        self.register_buffer("iqr_trans_h", torch.ones(10) * 0.2)
        self.register_buffer("delta_max_h", torch.ones(10) * 2.0)

        # 2nd-order offline De Bruijn (line) latent Q_omega graph buffers (built from tr ONLY!)
        self.graph_node_start: Optional[torch.Tensor] = None  # (M, d_ego)
        self.graph_node_end: Optional[torch.Tensor] = None    # (M, d_ego)
        self.graph_D: Optional[np.ndarray] = None             # (M, M) shortest path cost
        self.graph_pred: Optional[np.ndarray] = None          # (M, M) predecessor matrix
        self.graph_snap_r: float = 1.0

    def encoder_modules(self) -> List[nn.Module]:
        return [self.enc_ego, self.enc_obj] if self.is_split else [self.encoder]

    def encoder_param_count(self) -> int:
        return sum(p.numel() for m in self.encoder_modules() for p in m.parameters() if p.requires_grad)

    def encode_parts(self, x: torch.Tensor):
        if self.is_split:
            se = self.enc_ego(x)
            so = self.enc_obj(x)
            return torch.cat([se, so], dim=-1), se, so
        s = self.encoder(x)
        return s, s, None

    def enc(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_parts(x)[0]

    def dyn_step_ens(self, s: torch.Tensor, a_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([m.step(s, a_norm, deterministic=True) for m in self.dyn_ens], dim=0)
        mean_s = preds.mean(dim=0)
        u_ens = torch.linalg.vector_norm(preds - mean_s.unsqueeze(0), dim=-1).mean(dim=0)
        return mean_s, u_ens

    def plan_cost(self, s: torch.Tensor, s_goal: torch.Tensor) -> torch.Tensor:
        q_part = self.dist_head(s[..., :self.d_ego], s_goal[..., :self.d_ego])
        if self.is_split:
            obj_part = torch.linalg.vector_norm(s[..., self.d_ego:] - s_goal[..., self.d_ego:], dim=-1)
            return q_part + 0.8 * obj_part
        return q_part

    @torch.no_grad()
    def fit_ood_and_offline_graph(
        self,
        s_tr: torch.Tensor,     # (N_tr, T, 16) pre-encoded frozen tr latents
        a_tr: torch.Tensor,     # (N_tr, T-1, 2)
        s_va: torch.Tensor,     # (N_va, T, 16) pre-encoded frozen val latents
        a_va: torch.Tensor,     # (N_va, T-1, 2)
        max_step: float,
        bank_seed: int,
        graph_seed: int,
        max_bank: int = 4096,
        n_nodes: int = 900,
        conformal_q: float = 0.99,
        conformal_margin: float = 1.05,
    ) -> Dict[str, Any]:
        """
        Strictly offline calibration on frozen (tr, val) latents ONLY (ZERO test leakage, ZERO privileged physics!):
          1. Directed transition bank bank_trans = [s_ego_t, s_ego_{t+1}] (4096 real transitions)
          2. Conformal Trajectory-Max validation calibration (H=10):
               - Per-step median scales (sc_u, sc_dt, sc_sn) on real val rollouts
               - Trajectory max M_i = max_h (metric_{i,h} / sc_h), threshold = sc_h * quantile(M, 0.99) * 1.05
               -> Preserves >= 98% survival on genuine in-distribution H-step trajectories while pruning OOD jumps!
          3. 2nd-Order Offline De Bruijn (Line) Latent Q_omega Graph (900 FPS real 1-step transition vertices,
             directed edges ONLY from real offline 2-step triples (s_t, s_{t+1}, s_{t+2}) with Q_omega consistency):
               -> Eliminates 1st-order boundary vertex-contraction leakage at zero-thickness gates/walls!
        """
        self.eval()
        device = s_tr.device
        N_tr, T, _ = s_tr.shape
        d = self.d_ego

        # 1. Directed transition bank from tr
        tr_1 = torch.cat([s_tr[:, :-1, :d], s_tr[:, 1:, :d]], dim=-1)  # (N_tr, T-1, 2*d)
        tr_pairs = tr_1.reshape(-1, 2 * d)
        g_b = torch.Generator(device=device).manual_seed(bank_seed)
        perm = torch.randperm(len(tr_pairs), generator=g_b, device=device)[:min(max_bank, len(tr_pairs))]
        self.bank_trans = tr_pairs[perm].contiguous()

        # 2. Conformal Trajectory-Max calibration on real 10-step val rollouts!
        sr = s_va[:, 0]
        u_list, dt_list, sn_list = [], [], []
        for h in range(10):
            an = a_va[:, h] / max_step
            s_next, u_v = self.dyn_step_ens(sr, an)
            assert_finite_tensor(s_next, f"cal_s_next_{h}")
            assert_finite_tensor(u_v, f"cal_u_v_{h}")
            sn = torch.linalg.vector_norm(s_next[:, :d] - sr[:, :d], dim=-1)
            va_tr_h = torch.cat([sr[:, :d], s_next[:, :d]], dim=-1)
            dt_v = torch.cdist(va_tr_h, self.bank_trans, p=2).topk(5, dim=-1, largest=False).values.mean(-1)
            u_list.append(u_v)
            dt_list.append(dt_v)
            sn_list.append(sn)
            sr = s_next

        U = torch.stack(u_list, dim=1)    # (N_va, 10)
        DT = torch.stack(dt_list, dim=1)  # (N_va, 10)
        SN = torch.stack(sn_list, dim=1)  # (N_va, 10)

        sc_u = U.median(dim=0).values.clamp(min=1e-3)
        sc_dt = DT.median(dim=0).values.clamp(min=1e-3)
        sc_sn = SN.median(dim=0).values.clamp(min=1e-3)

        max_u = (U / sc_u[None, :]).max(dim=1).values
        max_dt = (DT / sc_dt[None, :]).max(dim=1).values
        max_sn = (SN / sc_sn[None, :]).max(dim=1).values

        q_u = float(torch.quantile(max_u, conformal_q).item()) * conformal_margin
        q_dt = float(torch.quantile(max_dt, conformal_q).item()) * conformal_margin
        q_sn = float(torch.quantile(max_sn, conformal_q).item()) * conformal_margin

        self.tau_ens_h = sc_u * q_u
        self.tau_trans_h = sc_dt * q_dt
        self.delta_max_h = sc_sn * q_sn
        self.iqr_ens_h = (torch.quantile(U, 0.99, dim=0) - torch.quantile(U, 0.50, dim=0)).clamp(min=0.02)
        self.iqr_trans_h = (torch.quantile(DT, 0.99, dim=0) - torch.quantile(DT, 0.50, dim=0)).clamp(min=0.05)

        val_surv = float(
            ((U <= self.tau_ens_h[None, :]) & (DT <= self.tau_trans_h[None, :]) & (SN <= self.delta_max_h[None, :]))
            .all(dim=1).float().mean().item()
        )

        # 3. Build 2nd-Order Offline De Bruijn (Line) Latent Q_omega Graph from tr ONLY!
        g_f = torch.Generator(device=device).manual_seed(graph_seed)
        cand_idx = torch.randperm(len(tr_pairs), generator=g_f, device=device)[:min(10000, len(tr_pairs))]
        pool = tr_pairs[cand_idx]
        M = min(n_nodes, len(pool))
        sel = [0]
        min_d = torch.linalg.vector_norm(pool - pool[0:1], dim=-1)
        for _ in range(1, M):
            nxt = int(torch.argmax(min_d).item())
            sel.append(nxt)
            d_new = torch.linalg.vector_norm(pool - pool[nxt:nxt + 1], dim=-1)
            min_d = torch.minimum(min_d, d_new)
        nodes = pool[sel].contiguous()  # (M, 2*d): [start_ego, end_ego]
        node_start = nodes[:, :d].contiguous()
        node_end = nodes[:, d:].contiguous()
        self.graph_node_start = node_start
        self.graph_node_end = node_end

        # Snap all real 1-step transitions in tr to nearest transition-node in R^{2*d}
        ids_l, dist_l = [], []
        for i in range(0, len(tr_pairs), 2048):
            dd = torch.cdist(tr_pairs[i:i + 2048], nodes, p=2)
            mv, mi = dd.min(dim=-1)
            ids_l.append(mi)
            dist_l.append(mv)
        t_ids = torch.cat(ids_l).reshape(N_tr, T - 1)
        t_dists = torch.cat(dist_l).reshape(N_tr, T - 1)
        snap_r = float(torch.quantile(t_dists, 0.90).item())
        self.graph_snap_r = snap_r
        t_ok = t_dists <= (snap_r * 1.15)

        # Directed edges ONLY from real offline 2-step triples (s_t, s_{t+1}, s_{t+2})!
        u1 = t_ids[:, :-1][t_ok[:, :-1] & t_ok[:, 1:]]
        v1 = t_ids[:, 1:][t_ok[:, :-1] & t_ok[:, 1:]]
        neq = u1 != v1
        u1, v1 = u1[neq], v1[neq]

        edge_code = (u1.long() * M + v1.long()).cpu().numpy()
        uniq_code, counts = np.unique(edge_code, return_counts=True)
        keep_e = counts >= 2
        if int(keep_e.sum()) < M:
            keep_e = counts >= 1
        kept = uniq_code[keep_e]
        eu = kept // M
        ev = kept % M

        eu_t = torch.tensor(eu, dtype=torch.long, device=device)
        ev_t = torch.tensor(ev, dtype=torch.long, device=device)
        q_span2 = self.dist_head(node_start[eu_t], node_end[ev_t]).cpu().numpy()
        q_step = self.dist_head(node_end[eu_t], node_end[ev_t]).cpu().numpy()
        glue_dist = torch.linalg.vector_norm(node_end[eu_t] - node_start[ev_t], dim=-1).cpu().numpy()
        glue_thr = float(np.quantile(glue_dist, 0.90)) if len(glue_dist) > 0 else float("inf")
        ok_e = (q_span2 <= 2.6) & (q_step <= 1.6) & (glue_dist <= glue_thr)
        eu, ev = eu[ok_e], ev[ok_e]
        w_e = np.maximum(q_step[ok_e], 0.35)

        adj = csr_matrix((w_e, (eu, ev)), shape=(M, M))
        D_mat, pred_mat = dijkstra(adj, directed=True, return_predecessors=True)
        self.graph_D = D_mat
        self.graph_pred = pred_mat

        finite_frac = float(np.mean(np.isfinite(D_mat)))
        return {
            "val_traj_survival": val_surv,
            "tau_ens_h0": float(self.tau_ens_h[0].item()),
            "tau_ens_h9": float(self.tau_ens_h[-1].item()),
            "tau_trans_h0": float(self.tau_trans_h[0].item()),
            "tau_trans_h9": float(self.tau_trans_h[-1].item()),
            "delta_max_h0": float(self.delta_max_h[0].item()),
            "n_graph_nodes": M,
            "n_directed_edges": int(len(eu)),
            "graph_connected_pair_frac": finite_frac,
        }

    @torch.no_grad()
    def query_graph_subgoal(
        self,
        s_cur_ego: torch.Tensor,   # (B, d_ego)
        g_fin_ego: torch.Tensor,   # (B, d_ego)
        subgoal_dist: float = 8.5,
    ) -> torch.Tensor:
        """
        Query 2nd-order De Bruijn offline graph: pick best verified entry transition u (near s_cur)
        and exit transition v (near g_fin) minimizing Q(s_cur, u.start) + D[u, v] + Q(v.end, g_fin),
        returning reachable short ego subgoal node_end[chosen] at graph distance <= subgoal_dist.
        """
        B = s_cur_ego.shape[0]
        node_start = self.graph_node_start
        node_end = self.graph_node_end
        D_mat = self.graph_D
        pred_mat = self.graph_pred
        M = node_start.shape[0]
        d = self.d_ego
        q_direct = self.dist_head(s_cur_ego, g_fin_ego)  # (B,)

        K_e = min(8, M)
        u_cands = torch.cdist(s_cur_ego, node_start, p=2).topk(K_e, dim=-1, largest=False).indices
        v_cands = torch.cdist(g_fin_ego, node_end, p=2).topk(K_e, dim=-1, largest=False).indices

        q_in = self.dist_head(
            s_cur_ego[:, None, :].expand(B, K_e, d).reshape(-1, d),
            node_start[u_cands].reshape(-1, d),
        ).reshape(B, K_e).cpu().numpy()
        q_out = self.dist_head(
            node_end[v_cands].reshape(-1, d),
            g_fin_ego[:, None, :].expand(B, K_e, d).reshape(-1, d),
        ).reshape(B, K_e).cpu().numpy()
        u_np = u_cands.cpu().numpy()
        v_np = v_cands.cpu().numpy()

        subgoals = g_fin_ego.clone()
        for i in range(B):
            if float(q_direct[i].item()) <= subgoal_dist:
                continue
            best_tot = float("inf")
            best_uv = None
            for iu in range(K_e):
                if q_in[i, iu] > 1.8:
                    continue
                u = int(u_np[i, iu])
                for iv in range(K_e):
                    if q_out[i, iv] > 1.8:
                        continue
                    v = int(v_np[i, iv])
                    dv = D_mat[u, v]
                    if np.isfinite(dv):
                        tot = q_in[i, iu] + dv + q_out[i, iv]
                        if tot < best_tot:
                            best_tot = tot
                            best_uv = (u, v)
            if best_uv is None:
                continue
            u, v = best_uv
            if u == v:
                subgoals[i] = node_end[v]
                continue
            path = [v]
            cur = v
            guard = 0
            while cur != u and cur >= 0 and guard < 200:
                cur = int(pred_mat[u, cur])
                if cur < 0:
                    break
                path.append(cur)
                guard += 1
            if cur != u or len(path) < 2:
                continue
            path.reverse()
            chosen = path[1]
            for node in path[1:]:
                if D_mat[u, node] <= subgoal_dist:
                    chosen = node
                else:
                    break
            subgoals[i] = node_end[chosen]
        return subgoals


# ==============================================================================
# V2c-2: 5-Planner Evaluation (Algorithm 2 Alive-First J_HALT^hard + Graph)
# ==============================================================================

@torch.no_grad()
def eval_v2c_planner(
    env: InstrumentedUMazeEnv,
    model: Optional[V2cModel],
    panel: dict,
    plan_seed: int,
    planner_mode: str,
    lam_soft: float = 1.0,
    delta_halt: float = 5.0,
    subgoal_dist: float = 8.5,
) -> dict:
    """
    Identical CEM budget across all 5 learned planners + Oracle-Ref:
      H_plan=10, N_cand=64, 2 iters, n_elite=10.
    planner_mode in:
      "Oracle-Ref", "CEM-NoBar", "CEM-SoftAdd", "CEM-HardHALT",
      "GraphSubgoal-NoBar", "GraphSubgoal-HardHALT"
    """
    device = env.device
    n_eps = panel["n_eps"]
    g = torch.Generator(device=device).manual_seed(plan_seed)
    is_oracle = planner_mode == "Oracle-Ref"
    use_graph = planner_mode.startswith("GraphSubgoal-")
    use_soft = planner_mode == "CEM-SoftAdd"
    use_halt = planner_mode.endswith("-HardHALT")

    def run_task(p0, b0, p_goal, b_goal, max_steps: int, check_block: bool) -> dict:
        p, b = p0.clone(), b0.clone()
        s_goal_fin = None if is_oracle else model.enc(env.render(p_goal, b_goal))
        H_plan, N_cand, n_elite = 10, 64, 10
        step_cost = 1.0
        reached = torch.zeros(n_eps, dtype=torch.bool, device=device)

        wall_hits_tot = 0
        steps_tot = 0
        dead_cand_tot = 0
        cand_tot = 0
        all_infeas_steps = 0
        plan_steps_tot = 0

        for _ in range(max_steps):
            s0 = None if is_oracle else model.enc(env.render(p, b))
            if (not is_oracle) and use_graph:
                g_sub_ego = model.query_graph_subgoal(
                    s0[:, :model.d_ego], s_goal_fin[:, :model.d_ego], subgoal_dist=subgoal_dist
                )
                if model.is_split:
                    s_goal_cur = torch.cat([g_sub_ego, s_goal_fin[:, model.d_ego:]], dim=-1)
                else:
                    s_goal_cur = g_sub_ego
            else:
                s_goal_cur = s_goal_fin

            mu = torch.zeros(n_eps, H_plan, 2, device=device)
            std = torch.full((n_eps, H_plan, 2), 0.085, device=device)
            final_a_exec = torch.zeros(n_eps, 2, device=device)

            for it_idx in range(2):
                a_cand = mu[:, None, :, :] + std[:, None, :, :] * torch.randn(
                    n_eps, N_cand, H_plan, 2, generator=g, device=device
                )
                an = a_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                a_cand = a_cand * torch.clamp(env.max_step / an, max=1.0)

                if is_oracle:
                    pr = p[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    br = b[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    for h in range(H_plan):
                        pr, br = env.step(pr, br, a_cand[:, :, h, :].reshape(-1, 2))
                    cost_p = env.oracle_distance(
                        pr, p_goal[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)
                    ).reshape(n_eps, N_cand)
                    if check_block:
                        cost_b = (br - b_goal[:, None, :].expand(n_eps, N_cand, 2).reshape(-1, 2)).norm(dim=-1).reshape(n_eps, N_cand) * 18.0
                        select_cost = cost_p + cost_b
                    else:
                        select_cost = cost_p
                    alive = torch.ones(n_eps, N_cand, dtype=torch.bool, device=device)
                else:
                    s_r = s0[:, None, :].expand(n_eps, N_cand, -1).clone()
                    alive = torch.ones(n_eps, N_cand, dtype=torch.bool, device=device)
                    soft_pen = torch.zeros(n_eps, N_cand, device=device)
                    for h in range(H_plan):
                        ah_norm = a_cand[:, :, h, :] / env.max_step
                        s_raw, u_ens = model.dyn_step_ens(s_r, ah_norm)
                        assert_finite_tensor(s_raw, "planner_s_raw")
                        assert_finite_tensor(u_ens, "planner_u_ens")

                        if use_soft or use_halt:
                            # Directed transition pair distance d_trans((s_ego, s_raw_ego), bank_trans)
                            trans_pair = torch.cat(
                                [s_r[..., :model.d_ego], s_raw[..., :model.d_ego]], dim=-1
                            ).reshape(-1, 2 * model.d_ego)
                            d_tr = torch.cdist(trans_pair, model.bank_trans, p=2).topk(5, dim=-1, largest=False).values.mean(-1).reshape(n_eps, N_cand)
                            assert_finite_tensor(d_tr, "planner_d_trans")

                        if use_soft:
                            soft_pen = soft_pen + lam_soft * (
                                F.relu((u_ens - model.tau_ens_h[h]) / model.iqr_ens_h[h])
                                + F.relu((d_tr - model.tau_trans_h[h]) / model.iqr_trans_h[h])
                            )
                            s_r = s_raw
                        elif use_halt:
                            step_norm = torch.linalg.vector_norm(
                                s_raw[..., :model.d_ego] - s_r[..., :model.d_ego], dim=-1
                            )
                            step_ok = (u_ens <= model.tau_ens_h[h]) & (d_tr <= model.tau_trans_h[h]) & (step_norm <= model.delta_max_h[h])
                            alive = alive & step_ok
                            # Freeze failed rollouts immediately (Algorithm 2 line 5!)
                            s_r = torch.where(alive.unsqueeze(-1), s_raw, s_r)
                        else:
                            s_r = s_raw

                    sg_e = s_goal_cur[:, None, :].expand(n_eps, N_cand, -1)
                    q_tail = model.plan_cost(s_r, sg_e)
                    assert_finite_tensor(q_tail, "planner_q_tail")

                    if use_halt:
                        # Algorithm 2 lines 7-11: IEEE-754 same-dtype addition monotonicity + finite nextafter
                        dtype = q_tail.dtype
                        # Upper cap includes object term bound cleanly: compute exact max over alive or cap
                        hc_t = torch.tensor(float(H_plan) * step_cost, dtype=dtype, device=device)
                        max_q_cap = float(model.cap_c) + (12.0 if model.is_split else 0.0)
                        cap_t = torch.tensor(max_q_cap, dtype=dtype, device=device)
                        delta_t = torch.tensor(float(delta_halt), dtype=dtype, device=device)
                        q_clamped = q_tail.clamp(min=0.0, max=max_q_cap)
                        legal_cost = hc_t + q_clamped
                        max_legal = hc_t + cap_t
                        c_exit = torch.maximum(
                            max_legal + delta_t,
                            torch.nextafter(max_legal, torch.tensor(float("inf"), dtype=dtype, device=device)),
                        )
                        assert bool(torch.isfinite(c_exit).item()) and bool((c_exit > max_legal).item())
                        # Verbatim Algorithm 2 line 11: finite absorbing exit cost c_exit > max_legal (ZERO inf/NaN!)
                        select_cost = torch.where(alive, legal_cost, c_exit.expand_as(legal_cost))
                        assert_finite_tensor(select_cost, "planner_select_cost")
                    else:
                        select_cost = q_tail + soft_pen

                # --- Vectorized GPU Alive-First Elite Selection (Algorithm 2 lines 12-13, ZERO Python syncs!) ---
                if use_halt:
                    dead_cand_tot += int((~alive).sum().item())
                    cand_tot += int(alive.numel())
                    n_al = alive.sum(dim=1)  # (n_eps,)
                    has_al = n_al > 0        # (n_eps,)
                    if it_idx == 1:
                        plan_steps_tot += n_eps
                        all_infeas_steps += int((~has_al).sum().item())

                    # Sort candidates with dead masked to +inf -> alive candidates strictly precede dead!
                    elites_idx = select_cost.topk(n_elite, dim=1, largest=False).indices  # (n_eps, n_elite)
                    # Mask strictly to slots < min(n_elite, n_al) -> ZERO dead elites EVER enter mean/std!
                    slot_rank = torch.arange(n_elite, device=device)[None, :]              # (1, n_elite)
                    k_eff = n_al.clamp(max=n_elite)                                        # (n_eps,)
                    slot_valid = slot_rank < k_eff[:, None]                                # (n_eps, n_elite)
                    elites = torch.gather(
                        a_cand, 1, elites_idx[:, :, None, None].expand(n_eps, n_elite, H_plan, 2)
                    )  # (n_eps, n_elite, H_plan, 2)
                    w = slot_valid.float()[:, :, None, None]
                    denom = k_eff.clamp(min=1).float()[:, None, None, None]
                    mu_al = (elites * w).sum(dim=1) / denom.squeeze(1)
                    var_al = (((elites - mu_al[:, None, :, :]) ** 2) * w).sum(dim=1) / denom.squeeze(1)
                    std_al = torch.where(
                        (k_eff >= 2)[:, None, None],
                        torch.sqrt(var_al.clamp(min=1e-8)).clamp(min=0.015),
                        torch.full_like(mu_al, 0.045),
                    )
                    mu = torch.where(has_al[:, None, None], mu_al, torch.zeros_like(mu))
                    std = torch.where(has_al[:, None, None], std_al, torch.full_like(std, 0.065))
                    if it_idx == 1:
                        best_cand = a_cand[torch.arange(n_eps, device=device), elites_idx[:, 0], 0, :]
                        # Conservative zero-action safe fallback whenever all candidates died!
                        final_a_exec = torch.where(has_al[:, None], best_cand, torch.zeros_like(best_cand))
                else:
                    elites_idx = select_cost.topk(n_elite, dim=1, largest=False).indices
                    elites = torch.gather(a_cand, 1, elites_idx[:, :, None, None].expand(n_eps, n_elite, H_plan, 2))
                    mu = elites.mean(dim=1)
                    std = elites.std(dim=1).clamp(min=0.015)
                    if it_idx == 1:
                        best_idx = select_cost.argmin(dim=1)
                        final_a_exec = a_cand[torch.arange(n_eps, device=device), best_idx, 0, :]

            p, b, blocked = env.step_with_hit(p, b, final_a_exec)
            # Only count wall hits on episodes not yet reached!
            active = ~reached
            wall_hits_tot += int((blocked & active).sum().item())
            steps_tot += int(active.sum().item())

            ok_p = (p - p_goal).norm(dim=-1) < 0.14
            if check_block:
                reached = reached | (ok_p & ((b - b_goal).norm(dim=-1) < 0.16))
            else:
                reached = reached | ok_p

        return {
            "success": float(reached.float().mean().item()),
            "wall_hit_rate": float(wall_hits_tot / max(1, steps_tot)),
            "halt_dead_frac": float(dead_cand_tot / max(1, cand_tot)) if use_halt else 0.0,
            "halt_all_infeasible_rate": float(all_infeas_steps / max(1, plan_steps_tot)) if use_halt else 0.0,
        }

    rd = run_task(panel["p0_a"], panel["b0_a"], panel["pg_a"], panel["b0_a"], max_steps=38, check_block=False)
    rb = run_task(panel["p0_b"], panel["b0_b"], panel["pg_b"], panel["bg_b"], max_steps=34, check_block=True)
    return {
        "detour": rd["success"],
        "block": rb["success"],
        "mean": 0.5 * (rd["success"] + rb["success"]),
        "wall_hit_rate": 0.5 * (rd["wall_hit_rate"] + rb["wall_hit_rate"]),
        "detour_wall_hit_rate": rd["wall_hit_rate"],
        "halt_dead_frac": 0.5 * (rd["halt_dead_frac"] + rb["halt_dead_frac"]),
        "halt_all_infeasible_rate": 0.5 * (rd["halt_all_infeasible_rate"] + rb["halt_all_infeasible_rate"]),
    }


# ==============================================================================
# Strictly Held-Out Representation, Contact-Dynamics & QM Evaluation
# ==============================================================================

@torch.no_grad()
def eval_v2c_repr_and_qm(
    env: InstrumentedUMazeEnv,
    model: V2cModel,
    s_tr: torch.Tensor,
    tr: dict,
    s_te: torch.Tensor,
    te: dict,
    te_pairs: dict,
    K: int = 8,
) -> dict:
    """Evaluates ALL metrics strictly on held-out test trajectories & blind test pairs (ZERO leakage!)."""
    model.eval()
    sub_tr = min(500, len(s_tr))
    pb_tr = torch.cat([tr["p"][:sub_tr], tr["b"][:sub_tr]], dim=-1)
    pb_te = torch.cat([te["p"], te["b"]], dim=-1)
    dec_pb = exp_v2.fit_ridge_decoder(s_tr[:sub_tr].reshape(-1, model.d), pb_tr.reshape(-1, 4))
    dec_p = exp_v2.fit_ridge_decoder(s_tr[:sub_tr].reshape(-1, model.d), tr["p"][:sub_tr].reshape(-1, 2))
    dec_b = exp_v2.fit_ridge_decoder(s_tr[:sub_tr].reshape(-1, model.d), tr["b"][:sub_tr].reshape(-1, 2))

    # 1-step & K-step physical RMSE on held-out test trajectories
    s1_hat, _ = model.dyn_step_ens(s_te[:, 0], te["a"][:, 0] / env.max_step)
    rmse_1 = float(torch.sqrt(((exp_v2.apply_ridge_decoder(s1_hat, dec_pb) - pb_te[:, 1]) ** 2).mean()).item())

    sr = s_te[:, 0]
    for k in range(K):
        sr, _ = model.dyn_step_ens(sr, te["a"][:, k] / env.max_step)
    pb_k = exp_v2.apply_ridge_decoder(sr, dec_pb)
    rmse_k = float(torch.sqrt(((pb_k - pb_te[:, K]) ** 2).mean()).item())
    rmse_kp = float(torch.sqrt(((exp_v2.apply_ridge_decoder(sr, dec_p) - te["p"][:, K]) ** 2).mean()).item())
    rmse_kb = float(torch.sqrt(((exp_v2.apply_ridge_decoder(sr, dec_b) - te["b"][:, K]) ** 2).mean()).item())

    # Ridge R^2(p) & R^2(b) on held-out test trajectories
    pb_pred = exp_v2.apply_ridge_decoder(s_te.reshape(-1, model.d), dec_pb)
    pb_true = pb_te.reshape(-1, 4)
    r2_p = float((1.0 - ((pb_pred[:, :2] - pb_true[:, :2]) ** 2).sum() / ((pb_true[:, :2] - pb_true[:, :2].mean(0)) ** 2).sum().clamp(min=1e-8)).item())
    r2_b_lin = float((1.0 - ((pb_pred[:, 2:] - pb_true[:, 2:]) ** 2).sum() / ((pb_true[:, 2:] - pb_true[:, 2:].mean(0)) ** 2).sum().clamp(min=1e-8)).item())

    # Nonlinear MLP probe R^2(b) on held-out test trajectories
    with torch.enable_grad():
        r2_b_mlp = exp_v1.mlp_probe_r2(
            s_tr[:sub_tr].reshape(-1, model.d).detach(),
            tr["b"][:sub_tr].reshape(-1, 2),
            s_te.reshape(-1, model.d).detach(),
            te["b"].reshape(-1, 2),
        )

    # Contact-transition block displacement R^2 (measures causal contact dynamics fidelity!)
    s0_all = s_te[:, :-1].reshape(-1, model.d)
    a0_all = (te["a"] / env.max_step).reshape(-1, 2)
    s1_all_hat, _ = model.dyn_step_ens(s0_all, a0_all)
    db_true = (te["b"][:, 1:] - te["b"][:, :-1]).reshape(-1, 2)
    contact_mask = torch.linalg.vector_norm(db_true, dim=-1) > 0.01
    n_contact = int(contact_mask.sum().item())
    if n_contact >= 10:
        b0_dec = exp_v2.apply_ridge_decoder(s0_all[contact_mask], dec_b)
        b1_dec = exp_v2.apply_ridge_decoder(s1_all_hat[contact_mask], dec_b)
        db_pred = b1_dec - b0_dec
        db_gt = db_true[contact_mask]
        ss_res = ((db_gt - db_pred) ** 2).sum()
        ss_tot = ((db_gt - db_gt.mean(0, keepdim=True)) ** 2).sum().clamp(min=1e-8)
        contact_db_r2 = float((1.0 - ss_res / ss_tot).clamp(min=-1.0, max=1.0).item())
    else:
        contact_db_r2 = 0.0

    # Held-out Q calibration on blind distance pairs & held-out test transitions!
    s0_t = model.enc(te_pairs["x0"])
    s1_t = model.enc(te_pairs["x1"])
    d_pred = model.dist_head(s0_t[:, :model.d_ego], s1_t[:, :model.d_ego]).cpu().numpy()
    d_or = te_pairs["d_oracle"].cpu().numpy()
    rho_or = safe_spearman_strict(d_pred, d_or)
    mae_or = float(np.mean(np.abs(d_pred - d_or)))

    s_l = model.enc(te_pairs["x_left"])
    s_r = model.enc(te_pairs["x_right"])
    d_lr = model.dist_head(s_l[:, :model.d_ego], s_r[:, :model.d_ego])
    d_rl = model.dist_head(s_r[:, :model.d_ego], s_l[:, :model.d_ego])
    asym_acc = float((d_rl > d_lr + 0.1).float().mean().item())

    q1_te = model.dist_head(
        s_te[:, :-1, :model.d_ego].reshape(-1, model.d_ego),
        s_te[:, 1:, :model.d_ego].reshape(-1, model.d_ego),
    )
    local_viol_test = float(F.relu(q1_te - 1.0).mean().item())

    return {
        "r2_agent": r2_p,
        "r2_block_lin": r2_b_lin,
        "r2_block_mlp": r2_b_mlp,
        "contact_block_delta_r2": contact_db_r2,
        "n_test_contact_steps": n_contact,
        "rmse_1step": rmse_1,
        "rmse_kstep": rmse_k,
        "rmse_kstep_p": rmse_kp,
        "rmse_kstep_b": rmse_kb,
        "rho_oracle_dc": rho_or,
        "mae_oracle_dc": mae_or,
        "asym_acc": asym_acc,
        "local_viol_test": local_viol_test,
    }


# ==============================================================================
# Single-Seed Training & Evaluation Loop
# ==============================================================================

V2C1_VARIANTS = [
    "Mono-Base",
    "Split-NoInnov",
    "Split-Innov",
    "Split-Innov-ActShuffle",
    "Split-Innov-ZeroAct",
]

V2C2_PLANNERS = [
    "CEM-NoBar",
    "CEM-SoftAdd",
    "CEM-HardHALT",
    "GraphSubgoal-NoBar",
    "GraphSubgoal-HardHALT",
]


def run_v2c_seed(
    env: InstrumentedUMazeEnv,
    seed_entry: dict,
    enc_steps: int = 650,
    dyn_steps: int = 600,
    qm_steps: int = 1500,
    n_test_eps: int = 64,
) -> dict:
    device = env.device
    sid = int(seed_entry["seed_id"])
    st = seed_entry["streams"]

    # 1. Offline training & validation data ONLY (test pairs/panels NOT even created yet!)
    tr = env.sample_trajectories(n_traj=2000, T=20, seed=st["tr_data"])
    val = env.sample_trajectories(n_traj=280, T=20, seed=st["val_data"])
    x_tr, a_tr = tr["x"], tr["a"]
    N_tr, T, _, _, _ = x_tr.shape
    K = 8

    out: Dict[str, Any] = {"seed_id": sid, "v2c1": {}, "v2c2": {}}
    enc_param_counts = {}
    frozen_models: Dict[str, Tuple[V2cModel, torch.Tensor]] = {}

    for variant in V2C1_VARIANTS:
        torch.manual_seed(st[f"init_{variant}"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(st[f"init_{variant}"])

        model = V2cModel(variant, cap_c=env.cap_c, n_ens=5).to(device)
        enc_param_counts[variant] = model.encoder_param_count()

        enc_params = [p for m in model.encoder_modules() for p in m.parameters()] + list(model.inv_head.parameters())
        if model.innov_head is not None:
            enc_params = enc_params + list(model.innov_head.parameters())
        opt_enc = torch.optim.AdamW(enc_params, lr=2e-3, weight_decay=1e-4)

        # Rolling external detached pool for absolute-keyed L_innov (holds up to 512 detached keys)
        ext_keys = torch.empty(0, max(1, model.d_obj), device=device)
        ext_traj = torch.empty(0, dtype=torch.long, device=device)
        ext_t = torch.empty(0, dtype=torch.long, device=device)
        hsic_empty_skips = 0
        innov_empty_skips = 0

        # --- Stage 1: Encoder Training (ZERO forward dynamics gradient into encoder!) ---
        bs = 64
        for _step in range(1, enc_steps + 1):
            model.train()
            idx = torch.randint(0, N_tr, (bs,), device=device)
            x_b, a_b = x_tr[idx], a_tr[idx]
            b_ar = torch.arange(bs, device=device)[:, None]
            t0 = torch.randint(0, T - K, (bs, 1), device=device)
            x_win = x_b[b_ar, t0 + torch.arange(K + 1, device=device)]
            aw_norm = a_b[b_ar, t0 + torch.arange(K, device=device)] / env.max_step

            s_win, s_ego, s_obj = model.encode_parts(x_win)
            a_hat = model.inv_head(torch.cat([s_ego[:, :-1], s_ego[:, 1:]], dim=-1))
            loss_inv = 2.0 * F.mse_loss(a_hat, aw_norm)

            if model.is_split:
                sef = s_ego.reshape(-1, model.d_ego)
                sof = s_obj.reshape(-1, model.d_obj)
                loss_ego_g = 0.25 * exp_v2.polar_marginal_reg(sef) + 2.5 * exp_v2.smooth_sliced_var_floor(sef, alpha_sv=0.65)
                u0 = F.normalize(s_obj[:, 0], dim=-1)
                uK = F.normalize(s_obj[:, K], dim=-1)
                logits = (u0 @ uK.T) / 0.14
                labels = torch.arange(bs, device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                loss_obj_g = 0.25 * exp_v2.polar_marginal_reg(sof) + 2.5 * exp_v2.smooth_sliced_var_floor(sof, alpha_sv=0.65)
                loss_obj_slow = 1.5 * F.mse_loss(s_obj[:, 1:], s_obj[:, :-1].detach())

                # Time-stratified HSIC_t over all (bs * (K+1)) window samples with exact absolute episode steps
                t_abs_all = (t0 + torch.arange(K + 1, device=device)[None, :]).reshape(-1)
                loss_hsic, skipped_h = time_stratified_hsic(sef.detach(), sof, t_abs_all, n_min=8)
                if skipped_h:
                    hsic_empty_skips += 1

                if model.use_innov:
                    loss_in, loss_dx_aux, sk_in = compute_absolute_keyed_linnov(
                        model.innov_head,
                        s_obj, s_ego, aw_norm[:, 0], x_win,
                        traj_ids=idx, abs_t0=t0.squeeze(1),
                        ext_pool_keys=ext_keys, ext_pool_traj=ext_traj, ext_pool_t=ext_t,
                        action_mode=model.innov_action_mode,
                        alpha_in=2.0, temp=0.15,
                    )
                    innov_empty_skips += sk_in
                    loss_enc = (
                        loss_inv + loss_ego_g + loss_nce + loss_obj_g + loss_obj_slow
                        + 0.5 * loss_hsic + 0.65 * loss_in + 0.50 * loss_dx_aux
                    )
                    # Update detached external pool (FIFO capped at 512 keys)
                    with torch.no_grad():
                        new_k = F.normalize(s_obj[:, 0].detach(), dim=-1)
                        ext_keys = torch.cat([ext_keys, new_k], dim=0)[-512:]
                        ext_traj = torch.cat([ext_traj, idx], dim=0)[-512:]
                        ext_t = torch.cat([ext_t, t0.squeeze(1)], dim=0)[-512:]
                else:
                    loss_enc = loss_inv + loss_ego_g + loss_nce + loss_obj_g + loss_obj_slow + 0.5 * loss_hsic
            else:
                x_sub = torch.cat([x_win[:, 0], x_win[:, K]], dim=0)
                s_ref = torch.cat([s_win[:, 0], s_win[:, K]], dim=0).detach()
                s_jit = model.encoder((x_sub + 0.02 * torch.randn_like(x_sub)).clamp(0.0, 1.0))
                loss_ret = 0.50 * F.mse_loss(s_jit, s_ref)
                loss_smooth = 0.50 * F.mse_loss(s_win[:, 1:], s_win[:, :-1].detach())
                sf = s_win.reshape(-1, model.d)
                loss_geom = 0.30 * exp_v2.polar_marginal_reg(sf) + 3.0 * exp_v2.smooth_sliced_var_floor(sf, alpha_sv=0.7)
                loss_enc = loss_inv + loss_ret + loss_smooth + loss_geom

            assert_finite_tensor(loss_enc, f"loss_enc_{variant}")
            opt_enc.zero_grad()
            loss_enc.backward()
            torch.nn.utils.clip_grad_norm_(enc_params, 5.0)
            opt_enc.step()

        # --- Stage 2: FREEZE Encoder & Pre-Encode Offline (tr, val) Once (Stationary Targets!) ---
        model.eval()
        for em in model.encoder_modules():
            for p_ in em.parameters():
                p_.requires_grad_(False)
        with torch.no_grad():
            s_tr_chunks = [model.enc(x_tr[i:i + 250]) for i in range(0, N_tr, 250)]
            s_tr = torch.cat(s_tr_chunks, dim=0)   # (N_tr, T, 16)
            s_va = model.enc(val["x"])             # (N_va, T, 16)
        assert_finite_tensor(s_tr, "s_tr_frozen")
        assert_finite_tensor(s_va, "s_va_frozen")

        # --- Stage 3: Detached Dynamics Ensemble on Frozen Latents (Converged Cosine LR!) ---
        opt_dyn = torch.optim.AdamW(model.dyn_ens.parameters(), lr=3e-3, weight_decay=1e-5)
        sched_dyn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dyn, T_max=max(1, dyn_steps), eta_min=3e-4)
        bs_lat = 128
        for _step in range(1, dyn_steps + 1):
            model.dyn_ens.train()
            idx = torch.randint(0, N_tr, (bs_lat,), device=device)
            b_ar = torch.arange(bs_lat, device=device)[:, None]
            t0 = torch.randint(0, T - K, (bs_lat, 1), device=device)
            sw_d = s_tr[idx][b_ar, t0 + torch.arange(K + 1, device=device)]
            aw_norm = a_tr[idx][b_ar, t0 + torch.arange(K, device=device)] / env.max_step

            loss_dyn_tot = sw_d.new_tensor(0.0)
            for dm in model.dyn_ens:
                bb = torch.randint(0, bs_lat, (bs_lat,), device=device)
                swe, awe = sw_d[bb], aw_norm[bb]
                s1 = dm.step(swe[:, :-1], awe, deterministic=True)
                sr = swe[:, 0]
                lr = sw_d.new_tensor(0.0)
                for k in range(K):
                    sr = dm.step(sr, awe[:, k], deterministic=True)
                    lr = lr + (0.95 ** k) * F.mse_loss(sr, swe[:, k + 1])
                loss_dyn_tot = loss_dyn_tot + 2.0 * F.mse_loss(s1, swe[:, 1:]) + (lr / K)

            assert_finite_tensor(loss_dyn_tot, f"loss_dyn_{variant}")
            opt_dyn.zero_grad()
            loss_dyn_tot.backward()
            torch.nn.utils.clip_grad_norm_(model.dyn_ens.parameters(), 5.0)
            opt_dyn.step()
            sched_dyn.step()

        # --- Stage 4: Post-Freeze Primal-Dual HardCappedIQE (Converged 1500 steps, Targeting local_viol < 0.05!) ---
        opt_qm = torch.optim.AdamW(model.dist_head.parameters(), lr=4e-3, weight_decay=1e-5)
        sched_qm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qm, T_max=max(1, qm_steps), eta_min=3e-4)
        mu_dual = torch.tensor(2.0, device=device)
        tr_ego_s0 = s_tr[:, :-1, :model.d_ego].reshape(-1, model.d_ego)
        tr_ego_s1 = s_tr[:, 1:, :model.d_ego].reshape(-1, model.d_ego)
        tr_ego_all = s_tr[:, :, :model.d_ego].reshape(-1, model.d_ego)
        N_edges = len(tr_ego_s0)
        N_states = len(tr_ego_all)

        for _step in range(1, qm_steps + 1):
            model.dist_head.train()
            e_idx = torch.randint(0, N_edges, (1024,), device=device)
            pa = torch.randint(0, N_states, (1024,), device=device)
            pb = torch.randint(0, N_states, (1024,), device=device)

            v1 = F.relu(model.dist_head(tr_ego_s0[e_idx], tr_ego_s1[e_idx]) - 1.0)
            pot = model.dist_head(tr_ego_all[pa], tr_ego_all[pb]).mean()
            # Augmented Lagrangian with strict tolerance eps_tol=0.005 & quadratic penalty rho_al=24
            loss_qm = -pot + (mu_dual.detach() * v1 + 12.0 * v1.pow(2)).mean()
            assert_finite_tensor(loss_qm, f"loss_qm_{variant}")
            opt_qm.zero_grad()
            loss_qm.backward()
            torch.nn.utils.clip_grad_norm_(model.dist_head.parameters(), 5.0)
            opt_qm.step()
            sched_qm.step()
            mu_dual = torch.clamp(mu_dual + 1.0 * (v1.detach().mean() - 0.005), min=0.5, max=250.0)

        # Freeze dynamics & QM completely before calibrating offline OOD + graph
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)

        cal_diag = model.fit_ood_and_offline_graph(
            s_tr, a_tr, s_va, val["a"], env.max_step,
            bank_seed=st["calibrator_bank"], graph_seed=st["latent_graph_fps"],
        )
        out["v2c1"][variant] = {
            "enc_params": enc_param_counts[variant],
            "hsic_empty_strata_skips": hsic_empty_skips,
            "innov_empty_neg_skips": innov_empty_skips,
            "cal_diag": cal_diag,
        }
        frozen_models[variant] = (model, s_tr)

    # Hard assertion: <= 1.0% encoder parameter difference vs Mono-Base, and 0.00% across all 4 Split arms!
    split_counts = {enc_param_counts[v] for v in V2C1_VARIANTS if v.startswith("Split-")}
    assert len(split_counts) == 1, f"Split encoder params mismatch: {enc_param_counts}"
    mono_cnt = enc_param_counts["Mono-Base"]
    split_cnt = next(iter(split_counts))
    assert abs(split_cnt - mono_cnt) / mono_cnt <= 0.01, f"Split vs Mono param gap > 1%: {split_cnt} vs {mono_cnt}"

    # --- Stage 5: Load Strictly Held-Out Blind Test Data ONLY AFTER ALL MODELS & GRAPHS ARE FROZEN! ---
    te_traj = env.sample_trajectories(n_traj=280, T=20, seed=st["test_traj"])
    te_pairs = exp_v2.build_heldout_distance_pairs(env, seed=st["test_pairs"])
    test_panel = exp_v2b.make_eval_panel(env, seed=st["test_panel"], n_eps=n_test_eps)

    for variant in V2C1_VARIANTS:
        model, s_tr = frozen_models[variant]
        with torch.no_grad():
            s_te = model.enc(te_traj["x"])
        rep = eval_v2c_repr_and_qm(env, model, s_tr, tr, s_te, te_traj, te_pairs, K=K)
        out["v2c1"][variant].update(rep)

    # --- Stage 6: V2c-2 5-Planner Ablation on IDENTICAL Frozen Primary Model (Split-Innov) + Oracle-Ref ---
    primary_model, _ = frozen_models["Split-Innov"]
    out["v2c2"]["Oracle-Ref"] = eval_v2c_planner(
        env, None, test_panel, plan_seed=st["oracle_test_plan"], planner_mode="Oracle-Ref"
    )
    for pmode in V2C2_PLANNERS:
        out["v2c2"][pmode] = eval_v2c_planner(
            env, primary_model, test_panel, plan_seed=st["eval_plan_shared"], planner_mode=pmode
        )
    # Also run a clean secondary check of GraphSubgoal-HardHALT on Split-NoInnov (exploratory comparison)
    noinnov_model, _ = frozen_models["Split-NoInnov"]
    out["v2c2"]["SplitNoInnov_GraphSubgoal-HardHALT"] = eval_v2c_planner(
        env, noinnov_model, test_panel, plan_seed=st["eval_plan_shared"], planner_mode="GraphSubgoal-HardHALT"
    )

    return out


# ==============================================================================
# Statistical Aggregation (Two Pre-Registered Families, m=8 Each, Holm alpha<0.01)
# ==============================================================================

def aggregate_v2c(raw_seeds: List[dict]) -> dict:
    def stat_dict(vals: List[float]) -> dict:
        arr = np.asarray(vals, dtype=np.float64)
        assert_finite_arr(arr, "stat_dict")
        ci_l, ci_h = paired_t_ci95(arr)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "ci95_t": [ci_l, ci_h],
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    # Summarize V2c-1
    v2c1_sum = {}
    v2c1_metrics = [
        "r2_agent", "r2_block_lin", "r2_block_mlp", "contact_block_delta_r2",
        "rmse_1step", "rmse_kstep", "rmse_kstep_p", "rmse_kstep_b",
        "rho_oracle_dc", "mae_oracle_dc", "asym_acc", "local_viol_test",
    ]
    for v in V2C1_VARIANTS:
        v2c1_sum[v] = {
            "enc_params": int(raw_seeds[0]["v2c1"][v]["enc_params"]),
            "total_hsic_empty_skips": int(sum(r["v2c1"][v]["hsic_empty_strata_skips"] for r in raw_seeds)),
            "total_innov_empty_skips": int(sum(r["v2c1"][v]["innov_empty_neg_skips"] for r in raw_seeds)),
        }
        for mk in v2c1_metrics:
            v2c1_sum[v][mk] = stat_dict([r["v2c1"][v][mk] for r in raw_seeds])
        # Pre-registered quality gates count
        g_p = [r["v2c1"][v]["r2_agent"] > 0.95 for r in raw_seeds]
        g_b = [r["v2c1"][v]["r2_block_mlp"] > 0.75 for r in raw_seeds]
        g_r = [r["v2c1"][v]["rho_oracle_dc"] > 0.85 for r in raw_seeds]
        g_v = [r["v2c1"][v]["local_viol_test"] < 0.05 for r in raw_seeds]
        v2c1_sum[v]["gate_counts"] = {
            "r2_agent_gt_095": int(sum(g_p)),
            "r2_block_mlp_gt_075": int(sum(g_b)),
            "rho_gt_085": int(sum(g_r)),
            "local_viol_lt_005": int(sum(g_v)),
            "all_4_gates": int(sum(a and b and c and d for a, b, c, d in zip(g_p, g_b, g_r, g_v))),
        }

    # Summarize V2c-2
    v2c2_sum = {}
    all_planners = ["Oracle-Ref"] + V2C2_PLANNERS + ["SplitNoInnov_GraphSubgoal-HardHALT"]
    for pm in all_planners:
        v2c2_sum[pm] = {}
        for mk in ("detour", "block", "mean", "wall_hit_rate", "detour_wall_hit_rate", "halt_dead_frac", "halt_all_infeasible_rate"):
            v2c2_sum[pm][mk] = stat_dict([r["v2c2"][pm][mk] for r in raw_seeds])

    def run_family(specs: List[Tuple[str, np.ndarray]]) -> dict:
        fam = {}
        pvals = []
        keys = []
        for lbl, d in specs:
            ci_l, ci_h = paired_t_ci95(d)
            pr = exact_paired_sign_flip_p(d)
            fam[lbl] = {
                "mean_diff": float(d.mean()),
                "std_diff": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                "ci95_t": [ci_l, ci_h],
                "n_pos": int(np.sum(d > 0)),
                "n_neg": int(np.sum(d < 0)),
                "p_raw_two_sided": pr,
            }
            pvals.append(pr)
            keys.append(lbl)
        padj = holm_bonferroni(pvals)
        for k, pa in zip(keys, padj):
            fam[k]["p_holm"] = pa
            fam[k]["pass_alpha_001"] = bool(pa < 0.01)
        return fam

    def s1(v: str, mk: str) -> np.ndarray:
        return np.array([r["v2c1"][v][mk] for r in raw_seeds], dtype=np.float64)

    def s2(pm: str, mk: str) -> np.ndarray:
        return np.array([r["v2c2"][pm][mk] for r in raw_seeds], dtype=np.float64)

    fam_v2c1 = run_family([
        ("R1_SplitNoInnov_vs_MonoBase_r2_block_mlp", s1("Split-NoInnov", "r2_block_mlp") - s1("Mono-Base", "r2_block_mlp")),
        ("R2_SplitInnov_vs_MonoBase_r2_block_mlp", s1("Split-Innov", "r2_block_mlp") - s1("Mono-Base", "r2_block_mlp")),
        ("R3_SplitInnov_vs_SplitNoInnov_r2_block_lin", s1("Split-Innov", "r2_block_lin") - s1("Split-NoInnov", "r2_block_lin")),
        ("R4_SplitInnov_vs_SplitNoInnov_rmse_kstep", s1("Split-Innov", "rmse_kstep") - s1("Split-NoInnov", "rmse_kstep")),
        ("R5_SplitInnov_vs_ActShuffle_r2_block_lin", s1("Split-Innov", "r2_block_lin") - s1("Split-Innov-ActShuffle", "r2_block_lin")),
        ("R6_SplitInnov_vs_ActShuffle_rmse_kstep", s1("Split-Innov", "rmse_kstep") - s1("Split-Innov-ActShuffle", "rmse_kstep")),
        ("R7_SplitInnov_vs_ZeroAct_r2_block_lin", s1("Split-Innov", "r2_block_lin") - s1("Split-Innov-ZeroAct", "r2_block_lin")),
        ("R8_SplitInnov_vs_ZeroAct_rmse_kstep", s1("Split-Innov", "rmse_kstep") - s1("Split-Innov-ZeroAct", "rmse_kstep")),
    ])

    fam_v2c2 = run_family([
        ("P1_CEMHardHALT_vs_CEMNoBar_detour", s2("CEM-HardHALT", "detour") - s2("CEM-NoBar", "detour")),
        ("P2_CEMHardHALT_vs_CEMSoftAdd_detour", s2("CEM-HardHALT", "detour") - s2("CEM-SoftAdd", "detour")),
        ("P3_GraphNoBar_vs_CEMNoBar_detour", s2("GraphSubgoal-NoBar", "detour") - s2("CEM-NoBar", "detour")),
        ("P4_GraphHardHALT_vs_CEMNoBar_detour", s2("GraphSubgoal-HardHALT", "detour") - s2("CEM-NoBar", "detour")),
        ("P5_GraphHardHALT_vs_CEMSoftAdd_detour", s2("GraphSubgoal-HardHALT", "detour") - s2("CEM-SoftAdd", "detour")),
        ("P6_GraphHardHALT_vs_GraphNoBar_detour", s2("GraphSubgoal-HardHALT", "detour") - s2("GraphSubgoal-NoBar", "detour")),
        ("P7_GraphHardHALT_vs_CEMNoBar_mean", s2("GraphSubgoal-HardHALT", "mean") - s2("CEM-NoBar", "mean")),
        ("P8_GraphHardHALT_vs_CEMNoBar_wall_hit", s2("GraphSubgoal-HardHALT", "wall_hit_rate") - s2("CEM-NoBar", "wall_hit_rate")),
    ])

    return {
        "v2c1_summary": v2c1_sum,
        "v2c2_summary": v2c2_sum,
        "family_v2c1_m8": fam_v2c1,
        "family_v2c2_m8": fam_v2c2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_mode", choices=["smoke", "formal"], required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--enc_steps", type=int, default=650)
    parser.add_argument("--dyn_steps", type=int, default=600)
    parser.add_argument("--qm_steps", type=int, default=1500)
    parser.add_argument("--n_test", type=int, default=64)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    out_path = pathlib.Path(args.out).resolve()
    manifest_path = out_path.with_suffix(".manifest.json")
    run_tag = (
        "formal_v2c_confirmatory_20261215"
        if args.run_mode == "formal"
        else f"smoke_v2c_dev_{out_path.stem}"
    )

    script_sha256 = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    seed_manifest = build_seed_manifest(run_tag, args.seeds)

    # Per-file exclusive creation (refuses to overwrite existing manifest or output!)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_path}")
    prereg_manifest = {
        "experiment": "V2c_equal_param_linnov_and_hard_halt_graph",
        "run_mode": args.run_mode,
        "run_tag": run_tag,
        "script_sha256": script_sha256,
        "seeds": args.seeds,
        "enc_steps": args.enc_steps,
        "dyn_steps": args.dyn_steps,
        "qm_steps": args.qm_steps,
        "n_test_eps": args.n_test,
        "planner_config": {
            "H_plan": 10,
            "N_cand": 64,
            "cem_iters": 2,
            "n_elite": 10,
            "subgoal_dist": 8.5,
            "conformal_q_traj": 0.99,
            "conformal_margin": 1.05,
            "graph_type": "2nd_order_debruijn_line_graph",
            "graph_nodes": 900,
        },
        "v2c1_variants": V2C1_VARIANTS,
        "v2c2_planners": V2C2_PLANNERS,
        "families": {
            "v2c1_m8": [
                "R1_SplitNoInnov_vs_MonoBase_r2_block_mlp",
                "R2_SplitInnov_vs_MonoBase_r2_block_mlp",
                "R3_SplitInnov_vs_SplitNoInnov_r2_block_lin",
                "R4_SplitInnov_vs_SplitNoInnov_rmse_kstep",
                "R5_SplitInnov_vs_ActShuffle_r2_block_lin",
                "R6_SplitInnov_vs_ActShuffle_rmse_kstep",
                "R7_SplitInnov_vs_ZeroAct_r2_block_lin",
                "R8_SplitInnov_vs_ZeroAct_rmse_kstep",
            ],
            "v2c2_m8": [
                "P1_CEMHardHALT_vs_CEMNoBar_detour",
                "P2_CEMHardHALT_vs_CEMSoftAdd_detour",
                "P3_GraphNoBar_vs_CEMNoBar_detour",
                "P4_GraphHardHALT_vs_CEMNoBar_detour",
                "P5_GraphHardHALT_vs_CEMSoftAdd_detour",
                "P6_GraphHardHALT_vs_GraphNoBar_detour",
                "P7_GraphHardHALT_vs_CEMNoBar_mean",
                "P8_GraphHardHALT_vs_CEMNoBar_wall_hit",
            ],
            "test": "Two-sided exact paired sign-flip + Holm-Bonferroni (alpha < 0.01)",
        },
        "seed_manifest": seed_manifest,
    }
    with open(manifest_path, "x", encoding="utf-8") as mf:
        mf.write(json.dumps(prereg_manifest, indent=2, allow_nan=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[V2c] mode={args.run_mode} tag={run_tag} device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) "
        f"seeds={args.seeds} enc={args.enc_steps} dyn={args.dyn_steps} qm={args.qm_steps} "
        f"streams={seed_manifest['total_unique_streams']} (0 collisions)",
        flush=True,
    )

    t0 = time.perf_counter()
    env = InstrumentedUMazeEnv(device=device, img_size=32, cap_c=35.0)
    raw_seeds = []
    for s_entry in seed_manifest["seeds"]:
        ts = time.perf_counter()
        r = run_v2c_seed(
            env, s_entry,
            enc_steps=args.enc_steps, dyn_steps=args.dyn_steps, qm_steps=args.qm_steps, n_test_eps=args.n_test,
        )
        raw_seeds.append(r)
        s1 = r["v2c1"]
        s2 = r["v2c2"]
        done_k = len(raw_seeds)
        el_tot = time.perf_counter() - t0
        eta_s = (el_tot / done_k) * (args.seeds - done_k)
        print(
            f"  [seed {r['seed_id']:2d}/{args.seeds}] {time.perf_counter()-ts:5.1f}s (el={el_tot/60:.1f}m, ETA={eta_s/60:.1f}m) | "
            f"bLin(M/SN/SI/AS/ZA)={s1['Mono-Base']['r2_block_lin']:.2f}/{s1['Split-NoInnov']['r2_block_lin']:.2f}/"
            f"{s1['Split-Innov']['r2_block_lin']:.2f}/{s1['Split-Innov-ActShuffle']['r2_block_lin']:.2f}/{s1['Split-Innov-ZeroAct']['r2_block_lin']:.2f} "
            f"rK(SN/SI/AS/ZA)={s1['Split-NoInnov']['rmse_kstep']:.3f}/{s1['Split-Innov']['rmse_kstep']:.3f}/"
            f"{s1['Split-Innov-ActShuffle']['rmse_kstep']:.3f}/{s1['Split-Innov-ZeroAct']['rmse_kstep']:.3f} "
            f"SI(p={s1['Split-Innov']['r2_agent']:.3f},bM={s1['Split-Innov']['r2_block_mlp']:.2f},viol={s1['Split-Innov']['local_viol_test']:.4f},rho={s1['Split-Innov']['rho_oracle_dc']:.3f}) | "
            f"det(Or/NB/SA/HH/GN/GH)={s2['Oracle-Ref']['detour']:.2f}/{s2['CEM-NoBar']['detour']:.2f}/"
            f"{s2['CEM-SoftAdd']['detour']:.2f}/{s2['CEM-HardHALT']['detour']:.2f}/"
            f"{s2['GraphSubgoal-NoBar']['detour']:.2f}/{s2['GraphSubgoal-HardHALT']['detour']:.2f} "
            f"blk(Or/NB/GN/GH)={s2['Oracle-Ref']['block']:.2f}/{s2['CEM-NoBar']['block']:.2f}/{s2['GraphSubgoal-NoBar']['block']:.2f}/{s2['GraphSubgoal-HardHALT']['block']:.2f} "
            f"hit(NB/GN/GH)={s2['CEM-NoBar']['wall_hit_rate']:.2f}/{s2['GraphSubgoal-NoBar']['wall_hit_rate']:.2f}/{s2['GraphSubgoal-HardHALT']['wall_hit_rate']:.2f}",
            flush=True,
        )

    agg = aggregate_v2c(raw_seeds)
    elapsed = time.perf_counter() - t0

    payload = {
        "meta": {
            "experiment": "V2c_equal_param_linnov_and_hard_halt_graph",
            "run_mode": args.run_mode,
            "run_tag": run_tag,
            "script_sha256": script_sha256,
            "manifest_file": manifest_path.name,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "scipy_version": scipy.__version__,
            "seeds": args.seeds,
            "enc_steps": args.enc_steps,
            "dyn_steps": args.dyn_steps,
            "qm_steps": args.qm_steps,
            "n_test_eps": args.n_test,
            "elapsed_sec": round(elapsed, 2),
        },
        **agg,
        "seed_manifest": seed_manifest,
        "raw_seeds": raw_seeds,
    }
    with open(out_path, "x", encoding="utf-8") as of:
        of.write(json.dumps(payload, indent=2, allow_nan=False))
    print(f"\n[V2c DONE in {elapsed:.1f}s] Saved cleanly to {out_path}", flush=True)


if __name__ == "__main__":
    main()
