"""
SCG-JEPA Experiment V5 (Confirmatory v2): Single-Simulator Continuous Timescale-Multiplier Sweep
(Testing [H5-Adaptive], [H5-Forced], and Axiom A5 Error-Compounding Diagnostics across kappa in {1, 3, 10, 30})

Design & Audit Controls (remediating all 6 P1s + P2s from Dot PR #13 Pre-Run Review):
1. Single continuously-tunable two-timescale Zermelo Laminar Shear-Jet ODE:
   - Fast actuator u in [-1.5, 1.5]^2 with discrete relaxation alpha_u = 0.65
     (residual decay 0.35/step -> analytical relaxation time tau_fast = -1/ln(0.35) ~= 0.953 fine steps).
   - Slow payload x in [-1.15, 1.15]^2 driven by (h_slow / kappa) * (u_{t+1} + v_flow(x_t)) with
     h_slow = 0.18, shear-jet half-period w_jet = 0.85, characteristic crossing timescale
     tau_slow(kappa) = kappa * (w_jet / h_slow) ~= 4.722 * kappa fine steps.
   - Thus kappa in {1, 3, 10, 30} is a pure slow-to-fast speed-separation multiplier (1x, 3x, 10x, 30x)
     with exact constant dimensionless episode duration T_phys = ep_steps * h_slow / kappa = 4.68
     (ep_steps = 26 * kappa = {26, 78, 260, 780}).
   - kappa = 1 is calibrated and honestly reported as the LOW-SEPARATION NEGATIVE CONTROL
     (tau_slow / tau_fast ~= 4.95, single slow step h_slow = 0.18 comparable to fast settling);
     empirical SFA sqrt(lam_fast / lam_slow) is reported purely as an observational diagnostic, NOT physical tau_ratio.
   - ZERO kappa-varying dataset confounds: ALL 4 kappa share IDENTICAL traj_len=400, n_tr=104 (41,600 trans),
     n_val=28 (11,200 trans), identical multi-scale hold choices {1,2,4,8,16,32,64} (fully realizable at all kappa),
     AND paired observation mixing matrices (W1, W2) + paired offline exploration actions/initial states per seed!
2. Sealed confirmatory namespace & collision-free cryptographic RNG streams:
   - Separate --run_mode {smoke, formal} namespaces so formal seeds NEVER reuse any smoke seed/panel.
   - Deterministic blake2b stream allocator keyed on (run_tag, seed_id, kappa_tag, stage) with pre-flight
     global uniqueness assertion (0 cross-seed / cross-kappa / cross-stage collisions).
   - Only planners inside the SAME (seed_id, kappa) cell share a common CEM evaluation stream.
   - Writes a pre-run exclusive-create local manifest JSON (<out>.manifest.json) + script SHA-256 BEFORE training starts (refusing to overwrite pre-existing manifest or output files).
3. Exact finite-episode budget fairness & realized telemetry:
   - Amortized neural-forward FLOPs/step computed with exact finite-episode trigger count ceil(ep_steps / R) / ep_steps
     (NEVER approximate 1/R), asserted <= +-5% BOTH analytically AND on actual realized runtime counters!
   - Trainable dynamics parameters reported separately from fixed SFA buffers (W_full, mean_s, W_slow) and shared
     frozen encoder; trainable param parity <= +-5%; Hier total training FLOPs strictly <= 1.00 * Flat!
   - Full-8D-macro ablation honestly named `FullZMacro` (bundle ablation retaining shared SFA basis & slow goal cost).
4. Unclamped raw rollout finiteness & nullable closed-loop tracking telemetry:
   - `audit_a5_error_recursion` steps raw unclamped latents with per-step finiteness checks (NEVER hides +-Inf via
     pre-check clamping!). Raw non-finite divergence of f0_low sets `self_fine_raw_diverged=True` and activates the
     self-contained validation gate honestly; clipped error at 1e3 is stored ONLY in a separate diagnostic field.
   - Open-loop error recursion is explicitly labelled an open-loop diagnostic (not a closed-loop A5 upper bound).
   - Shared closed-loop tracker for Hier-Forced2L, Hier-ValGated (when gate=True), and FullZMacro reports BOTH
     R-step interpolated tracking error (including final interval when E % R == 0) AND uninterpolated Delta_1-step
     endpoint tracking error; single-level arms emit null (`None`) and valid_n=0 (NEVER fake 0.0!).
   - Geometric trajectory telemetry (`mean_max_abs_x`, `bypass_frac`, `stagnation_frac`) empirically verifies detouring.
5. Pre-registered non-stitched statistical protocol (zero cross-arm/baseline stitching):
   - Primary Confirmatory Family (`[H5-Adaptive]`, single contrast `Hier-ValGated` vs `Flat-Short`, m=2, alpha=0.01):
       P1: OLS slope on log(kappa) > 0 (exact two-sided paired sign-flip + Holm over m=2)
       P2: kappa=30 net gain > +15 pp (exact one-sided shifted sign-flip against +0.15 + exact paired-t 98% CI LB > +0.15)
       P3 (co-endpoint): kappa=1 +-3 pp equivalence via LOCKED primary parametric paired-t TOST (alpha=0.05 primary /
           alpha=0.01 strict reported alongside; exploratory shifted sign-flip & bootstrap reported strictly separately).
   - Complete Secondary / Mechanistic Family (separate Holm family, m=8, alpha=0.01) reporting ALL THREE criteria
     individually for `Hier-ValGated vs Flat-Long`, `Hier-Forced2L vs Flat-Short` (`[H5-Forced]`),
     `Hier-Forced2L vs Flat-Long`, `Hier-Forced2L vs FullZMacro`, and `A5 open-loop rollout error at kappa=30`.
   - Exact scipy.stats.t CDF/PPF; `None` ("undetermined") for n <= 1 or near-zero SE; a priori power/MDE recorded.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.stats as sp_stats
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 0. Strict Hygiene, Cryptographic Seed Streams & Exact Stats
# ============================================================

def assert_finite(x: torch.Tensor, name: str) -> None:
    if not torch.isfinite(x).all():
        raise ValueError(f"Non-finite values detected in {name}")


def assert_finite_scalar(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite scalar detected in {name}: {val}")
    return f


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_seed(run_tag: str, seed_id: int, kappa_tag: str, stage: str) -> int:
    """Collision-resistant deterministic 31-bit positive integer seed via BLAKE2b."""
    msg = f"SCG_JEPA_V5|{run_tag}|sid={seed_id}|k={kappa_tag}|stage={stage}".encode("utf-8")
    digest = hashlib.blake2b(msg, digest_size=4).digest()
    val = int.from_bytes(digest, "big") & 0x7FFFFFFF
    return val if val > 0 else 1


def build_and_verify_seed_manifest(
    run_tag: str,
    n_seeds: int,
    kappas: List[int],
) -> Dict[str, Any]:
    """
    Pre-allocates ALL RNG streams for the entire sweep and enforces ZERO collisions globally
    before any GPU training runs.
      - Paired across kappa within each seed_id: obs_mix, tr_explore, val_explore
      - Distinct per (seed_id, kappa): env_tr_noise, env_val_noise, enc_train, f0_flat,
        f0_low, f1_high, f1_fullz, sealed_test_panel, cem_eval (shared ONLY across planners
        in the same (seed_id, kappa) cell!)
    """
    seen: Dict[int, str] = {}
    manifest_seeds: List[Dict[str, Any]] = []

    def reg(sid: int, ktag: str, stage: str) -> int:
        s = derive_seed(run_tag, sid, ktag, stage)
        label = f"sid={sid}|k={ktag}|stage={stage}"
        if s in seen:
            raise AssertionError(f"RNG seed collision detected: {s} shared by ({seen[s]}) and ({label})")
        seen[s] = label
        return s

    for sid in range(n_seeds):
        paired = {
            "obs_mix": reg(sid, "paired", "obs_mix"),
            "tr_explore": reg(sid, "paired", "tr_explore"),
            "val_explore": reg(sid, "paired", "val_explore"),
        }
        per_kappa: Dict[str, Dict[str, int]] = {}
        for kp in kappas:
            ktag = f"k{kp}"
            per_kappa[str(kp)] = {
                "env_tr_noise": reg(sid, ktag, "env_tr_noise"),
                "env_val_noise": reg(sid, ktag, "env_val_noise"),
                "enc_train": reg(sid, ktag, "enc_train"),
                "f0_flat": reg(sid, ktag, "f0_flat"),
                "f0_low": reg(sid, ktag, "f0_low"),
                "f1_high": reg(sid, ktag, "f1_high"),
                "f1_fullz": reg(sid, ktag, "f1_fullz"),
                "sealed_test_panel": reg(sid, ktag, "sealed_test_panel"),
                "cem_eval": reg(sid, ktag, "cem_eval"),
            }
        manifest_seeds.append({"seed_id": sid, "paired": paired, "per_kappa": per_kappa})

    return {
        "run_tag": run_tag,
        "n_seeds": n_seeds,
        "kappas": kappas,
        "total_unique_streams": len(seen),
        "collisions": 0,
        "seeds": manifest_seeds,
    }


def exact_sign_flip_p(diffs: np.ndarray, two_sided: bool = True) -> Optional[float]:
    """Vectorized exact permutation sign-flip p-value (exact over all 2^n sign assignments)."""
    d = np.asarray(diffs, dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite diffs in exact_sign_flip_p")
    n = len(d)
    if n <= 0:
        return None
    if n > 20:
        raise ValueError(f"n={n} too large for exact 2^n enumeration")
    # Vectorized bitmask table: (2^n, n) in {-1.0, +1.0}
    bits = np.arange(1 << n, dtype=np.uint32)[:, None]
    shifts = np.arange(n, dtype=np.uint32)[None, :]
    signs = np.where(((bits >> shifts) & 1) == 1, 1.0, -1.0)
    means = (signs @ d) / float(n)
    obs = float(d.mean())
    if two_sided:
        ge = int(np.sum(np.abs(means) >= abs(obs) - 1e-12))
    else:
        ge = int(np.sum(means >= obs - 1e-12))
    return float(ge / float(1 << n))


def holm_bonferroni(pvals: List[Optional[float]]) -> List[Optional[float]]:
    if any(p is None for p in pvals):
        return [None for _ in pvals]
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        v = min(1.0, (m - rank) * arr[idx])
        v = max(v, prev)
        adj[idx] = v
        prev = v
    return adj.tolist()


def bootstrap_ci(vals: np.ndarray, alpha: float = 0.05, n_boot: int = 4000, seed: int = 12345) -> Optional[List[float]]:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) <= 1:
        return None
    if not np.isfinite(v).all():
        raise ValueError("Non-finite vals in bootstrap_ci")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return [lo, hi]


def paired_t_ci(diffs: np.ndarray, alpha: float) -> Optional[List[float]]:
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n <= 1:
        return None
    mean_d = float(d.mean())
    std_d = float(d.std(ddof=1))
    se = std_d / math.sqrt(n)
    if se < 1e-12:
        return None
    t_crit = float(sp_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return [mean_d - t_crit * se, mean_d + t_crit * se]


def paired_tost(diffs: np.ndarray, margin: float = 0.03, boot_seed: int = 7001) -> Dict[str, Any]:
    """
    Pre-registered PRIMARY TOST: exact parametric paired-t TOST via scipy.stats.t (alpha_primary=0.05 -> 90% t-CI;
    strict alpha=0.01 -> 98% t-CI reported alongside). Shifted sign-flip and bootstrap CIs are explicitly
    labelled exploratory sensitivity diagnostics (NOT claimed distribution-free exact for discrete mean equivalence).
    Returns None ("undetermined") when n <= 1 or SE < 1e-12 (never fake 0.0 / 1.0).
    """
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mean_d = assert_finite_scalar(float(d.mean()), "tost_mean") if n > 0 else None
    std_d = assert_finite_scalar(float(d.std(ddof=1)), "tost_std") if n > 1 else None

    if n <= 1:
        return {
            "status": "undetermined_n_le_1",
            "n": n,
            "margin": margin,
            "mean_diff": mean_d,
            "std_diff": std_d,
            "primary_method": "parametric_paired_t_tost",
            "p_tost_t": None,
            "p_low_t": None,
            "p_high_t": None,
            "pass_alpha_005": None,
            "pass_alpha_001": None,
            "ci90_t": None,
            "ci95_t": None,
            "ci98_t": None,
            "exploratory_shifted_signflip_p": None,
            "exploratory_bootstrap_ci90": None,
        }

    se = std_d / math.sqrt(n)
    if se < 1e-12:
        status = "undetermined_zero_variance"
        p_low_t = None
        p_high_t = None
        p_tost_t = None
        pass_005 = None
        pass_001 = None
    else:
        status = "evaluated"
        df = n - 1
        t_low = (mean_d + margin) / se
        t_high = (margin - mean_d) / se
        p_low_t = assert_finite_scalar(float(sp_stats.t.sf(t_low, df=df)), "p_low_t")
        p_high_t = assert_finite_scalar(float(sp_stats.t.sf(t_high, df=df)), "p_high_t")
        p_tost_t = max(p_low_t, p_high_t)
        pass_005 = bool(p_tost_t < 0.05)
        pass_001 = bool(p_tost_t < 0.01)

    # Exploratory sensitivity only (shifted sign-flip around +-margin is NOT claimed exact distribution-free!)
    p_low_sf = exact_sign_flip_p(d + margin, two_sided=False)
    p_high_sf = exact_sign_flip_p(margin - d, two_sided=False)
    p_tost_sf = max(p_low_sf, p_high_sf) if (p_low_sf is not None and p_high_sf is not None) else None

    return {
        "status": status,
        "n": n,
        "margin": margin,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "se_diff": assert_finite_scalar(se, "tost_se"),
        "primary_method": "parametric_paired_t_tost",
        "p_low_t": p_low_t,
        "p_high_t": p_high_t,
        "p_tost_t": p_tost_t,
        "pass_alpha_005": pass_005,
        "pass_alpha_001": pass_001,
        "ci90_t": paired_t_ci(d, alpha=0.10),
        "ci95_t": paired_t_ci(d, alpha=0.05),
        "ci98_t": paired_t_ci(d, alpha=0.02),
        "exploratory_shifted_signflip_p": p_tost_sf,
        "exploratory_bootstrap_ci90": bootstrap_ci(d, alpha=0.10, seed=boot_seed),
    }


def compute_a_priori_power_mde(n_seeds: int, m_primary: int = 2, m_secondary: int = 8, margin: float = 0.03) -> Dict[str, Any]:
    """Records exact a priori seed-level statistical resolution & TOST max-SD boundaries."""
    min_p_2s = 2.0 / float(1 << n_seeds) if n_seeds <= 20 else 0.0
    min_p_1s = 1.0 / float(1 << n_seeds) if n_seeds <= 20 else 0.0
    if n_seeds > 1:
        df = n_seeds - 1
        t_95 = float(sp_stats.t.ppf(0.95, df=df))
        t_99 = float(sp_stats.t.ppf(0.99, df=df))
        t_9975 = float(sp_stats.t.ppf(0.9975, df=df))
        tost_max_sd_005 = margin * math.sqrt(n_seeds) / t_95
        tost_max_sd_001 = margin * math.sqrt(n_seeds) / t_99
        # Approximate 80%-power two-sided alpha=0.005 (Holm m=2 -> alpha/2 = 0.0025 -> quantile 0.9975) MDE in paired SD units
        mde_sd_mult_80 = (t_9975 + float(sp_stats.norm.ppf(0.80))) / math.sqrt(n_seeds)
    else:
        tost_max_sd_005 = None
        tost_max_sd_001 = None
        mde_sd_mult_80 = None
    return {
        "n_seeds_statistical_unit": n_seeds,
        "min_exact_signflip_p_two_sided": min_p_2s,
        "min_exact_signflip_p_one_sided": min_p_1s,
        "primary_family_m": m_primary,
        "primary_holm_min_p_two_sided": min(1.0, m_primary * min_p_2s),
        "primary_holm_min_p_with_2_zero_ties": min(1.0, m_primary * (2.0 / float(1 << max(1, n_seeds - 2)))) if n_seeds > 2 else 1.0,
        "secondary_family_m": m_secondary,
        "secondary_holm_min_p_two_sided": min(1.0, m_secondary * min_p_2s),
        "tost_margin": margin,
        "tost_max_paired_sd_at_zero_mean_alpha005": tost_max_sd_005,
        "tost_max_paired_sd_at_zero_mean_alpha001": tost_max_sd_001,
        "approx_80pct_power_mde_in_paired_sd_units_alpha005": mde_sd_mult_80,
    }


def summary_stats(vals: List[Optional[float]], seed: int = 999) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"valid_n": 0, "mean": None, "std": None, "min": None, "max": None, "ci95_boot": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "valid_n": len(clean),
        "mean": assert_finite_scalar(arr.mean(), "mean"),
        "std": assert_finite_scalar(arr.std(ddof=1), "std") if len(arr) > 1 else None,
        "min": assert_finite_scalar(arr.min(), "min"),
        "max": assert_finite_scalar(arr.max(), "max"),
        "ci95_boot": bootstrap_ci(arr, alpha=0.05, seed=seed),
    }


# ============================================================
# 1. Single Continuously-Tunable Two-Timescale Simulator
# ============================================================

class TwoScaleNavEnv:
    """
    Two-timescale Zermelo Laminar Shear-Jet ODE:
      - Fast actuator u in [-1.5, 1.5]^2 (alpha_u = 0.65 -> relaxation time tau_fast = -1/ln(0.35) ~= 0.953 steps):
          u_{t+1} = clamp((1 - alpha_u) u_t + alpha_u R(theta(x_t)) a_t + sigma_u eps_u)
      - Slow payload x in [-1.15, 1.15]^2 (speed-separation multiplier kappa, crossing time tau_slow ~= 4.722*kappa):
          x_{t+1} = clamp(x_t + (h_slow / kappa) * (u_{t+1} + v_flow(x_t)) + (sigma_x / sqrt(kappa)) eps_x)
          with 2-substep Euler integration and C-infinity shear-jet flow:
          v_flow(x, y) = (0, -1.35 * cos(pi * x / 0.85) * exp(-y^2 / (2 * 0.42^2))).
      - Nonlinear mixed 16D observation o_t = W1 z + 0.25 sin(1.6 W2 z) + sigma_obs eps_o,
        where (W1, W2) are PAIRED IDENTICALLY across all kappa for the same seed_id!
    """

    def __init__(self, kappa: float, obs_seed: int, device: torch.device):
        self.kappa = float(kappa)
        self.device = device
        self.arena = 1.15
        self.jet_amp = 1.35
        self.jet_wx = 0.85
        self.jet_sy = 0.42
        self.alpha_u = 0.65
        self.h_slow = 0.18
        self.swirl_amp = 0.40
        self.sigma_u = 0.025
        self.sigma_x = 0.012
        self.sigma_obs = 0.008
        self.goal_tol = 0.22
        self.obs_dim = 16
        self.act_dim = 2

        # Analytical timescale quantities (honestly reported; NOT conflated with SFA ratio!)
        self.tau_fast_steps = -1.0 / math.log(1.0 - self.alpha_u)       # ~= 0.953 fine steps
        self.tau_slow_cross_steps = self.kappa * (self.jet_wx / self.h_slow)  # ~= 4.722 * kappa fine steps
        self.analytical_timescale_ratio = self.tau_slow_cross_steps / self.tau_fast_steps

        # Exact constant dimensionless physical time T_phys = 26 * 0.18 = 4.68 across ALL kappa!
        self.ep_steps = int(round(26.0 * self.kappa))

        # Paired smooth nonlinear mixing map g: R^4 -> R^16 (identical across kappa for fixed seed_id!)
        g_rng = torch.Generator(device="cpu")
        g_rng.manual_seed(obs_seed)
        A1 = torch.randn(16, 4, generator=g_rng)
        Q1, _ = torch.linalg.qr(A1, mode="reduced")
        A2 = torch.randn(16, 4, generator=g_rng)
        Q2, _ = torch.linalg.qr(A2, mode="reduced")
        self.W1 = Q1.to(device)
        self.W2 = Q2.to(device)

    def _shear_flow(self, x: torch.Tensor) -> torch.Tensor:
        px = x[:, 0]
        py = x[:, 1]
        vy = -self.jet_amp * torch.cos(math.pi * px / self.jet_wx) * torch.exp(-0.5 * (py / self.jet_sy) ** 2)
        return torch.stack([torch.zeros_like(vy), vy], dim=-1)

    def _integrate_slow(self, x: torch.Tensor, u_next: torch.Tensor, noise_x: torch.Tensor, n_sub: int = 2) -> torch.Tensor:
        cur = x
        dt = (self.h_slow / self.kappa) / float(n_sub)
        dn = noise_x / float(n_sub) if isinstance(noise_x, torch.Tensor) else 0.0
        for _ in range(n_sub):
            vel = u_next + self._shear_flow(cur)
            cur = torch.clamp(cur + dt * vel + dn, -self.arena, self.arena)
        return cur

    def step(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        a: torch.Tensor,
        eps_u: Optional[torch.Tensor] = None,
        eps_x: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        a_clamped = torch.clamp(a, -1.0, 1.0)
        theta = self.swirl_amp * torch.sin(math.pi * x[:, 0] / self.arena)
        ct = torch.cos(theta)
        st = torch.sin(theta)
        a_rot = torch.stack([
            a_clamped[:, 0] * ct - a_clamped[:, 1] * st,
            a_clamped[:, 0] * st + a_clamped[:, 1] * ct,
        ], dim=-1)

        noise_u = 0.0 if eps_u is None else (self.sigma_u * eps_u)
        u_next = torch.clamp((1.0 - self.alpha_u) * u + self.alpha_u * a_rot + noise_u, -1.5, 1.5)

        noise_x = 0.0 if eps_x is None else ((self.sigma_x / math.sqrt(self.kappa)) * eps_x)
        x_next = self._integrate_slow(x, u_next, noise_x, n_sub=2)
        return x_next, u_next

    def observe(self, x: torch.Tensor, u: torch.Tensor, eps_o: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = torch.cat([x, u / 1.5], dim=-1)
        o = F.linear(z, self.W1) + 0.25 * torch.sin(1.6 * F.linear(z, self.W2))
        if eps_o is not None:
            o = o + self.sigma_obs * eps_o
        return o

    def sample_detour_panel(self, n_eps: int, panel_seed: int) -> Dict[str, torch.Tensor]:
        """
        Strictly sealed upstream Zermelo navigation panel (sampled ONLY after training, SFA & gate freeze!):
          - Start bottom (x in [-0.25, +0.25], y in [-0.92, -0.72]) -> Goal top (x in [-0.25, +0.25], y in [+0.72, +0.92]).
          - Pre-sampled identical process & observation noise across ALL planners in this cell.
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(panel_seed)
        x0_x = (torch.rand(n_eps, generator=gen) * 2.0 - 1.0) * 0.25
        x0_y = -(0.72 + torch.rand(n_eps, generator=gen) * 0.20)
        x0 = torch.stack([x0_x, x0_y], dim=-1).to(self.device)
        u0 = torch.zeros(n_eps, 2, device=self.device)

        xg_x = (torch.rand(n_eps, generator=gen) * 2.0 - 1.0) * 0.25
        xg_y = +(0.72 + torch.rand(n_eps, generator=gen) * 0.20)
        xg = torch.stack([xg_x, xg_y], dim=-1).to(self.device)
        ug = torch.zeros(n_eps, 2, device=self.device)

        eps_u = torch.randn(self.ep_steps, n_eps, 2, generator=gen).to(self.device)
        eps_x = torch.randn(self.ep_steps, n_eps, 2, generator=gen).to(self.device)
        eps_o = torch.randn(self.ep_steps + 1, n_eps, self.obs_dim, generator=gen).to(self.device)
        return {"x0": x0, "u0": u0, "xg": xg, "ug": ug, "eps_u": eps_u, "eps_x": eps_x, "eps_o": eps_o}

    def collect_offline_dataset(
        self,
        n_traj: int,
        traj_len: int,
        explore_seed: int,
        noise_seed: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Fixed traj_len=400 across ALL kappa -> identical realized hold distribution {1,2,4,8,16,32,64},
        identical reset rate (1/400), and PAIRED initial states + exploration actions via explore_seed!
        """
        gen_exp = torch.Generator(device="cpu")
        gen_exp.manual_seed(explore_seed)
        x = ((torch.rand(n_traj, 2, generator=gen_exp) * 2.0 - 1.0) * (self.arena - 0.03)).to(self.device)
        u = (torch.rand(n_traj, 2, generator=gen_exp) * 2.0 - 1.0).to(self.device) * 0.8

        hold_choices = [1, 2, 4, 8, 16, 32, 64]
        # Scale-invariant inverse-length hold sampling: P(hold=h) proportional to 1/h
        # -> each octave {1,2,4,8,16,32,64} occupies approx 1/7 of transitions (up to finite traj_len=400 end truncation) identically at ALL kappa!
        hold_probs = torch.tensor([1.0 / float(h) for h in hold_choices], dtype=torch.float32)
        hold_probs = hold_probs / hold_probs.sum()
        a_cpu = torch.zeros(n_traj, traj_len, self.act_dim)
        for i in range(n_traj):
            t = 0
            while t < traj_len:
                h_idx = int(torch.multinomial(hold_probs, 1, generator=gen_exp).item())
                hold = hold_choices[h_idx]
                act = torch.rand(self.act_dim, generator=gen_exp) * 2.0 - 1.0
                norm = float(act.norm().item())
                if norm > 1e-4 and float(torch.rand(1, generator=gen_exp).item()) < 0.75:
                    act = act / norm * (0.70 + 0.30 * float(torch.rand(1, generator=gen_exp).item()))
                t_end = min(traj_len, t + hold)
                a_cpu[i, t:t_end] = act
                t = t_end
        a_all = a_cpu.to(self.device)

        gen_n = torch.Generator(device="cpu")
        gen_n.manual_seed(noise_seed)
        eps_u = torch.randn(traj_len, n_traj, 2, generator=gen_n).to(self.device)
        eps_x = torch.randn(traj_len, n_traj, 2, generator=gen_n).to(self.device)
        eps_o = torch.randn(traj_len + 1, n_traj, self.obs_dim, generator=gen_n).to(self.device)

        obs_list = [self.observe(x, u, eps_o[0])]
        x_list = [x]
        u_list = [u]
        for t in range(traj_len):
            x, u = self.step(x, u, a_all[:, t], eps_u[t], eps_x[t])
            obs_list.append(self.observe(x, u, eps_o[t + 1]))
            x_list.append(x)
            u_list.append(u)

        return {
            "obs": torch.stack(obs_list, dim=1),
            "act": a_all,
            "x": torch.stack(x_list, dim=1),
            "u": torch.stack(u_list, dim=1),
        }


# ============================================================
# 2. Pure-MLP SCG-JEPA Models & Exact MAC/FLOP/Param Counters
# ============================================================

class EncoderMLP(nn.Module):
    def __init__(self, obs_dim: int = 16, hid: int = 64, lat_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.SiLU(),
            nn.Linear(hid, lat_dim),
        )

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        return self.net(o)


class ResidualDynMLP(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, hid: int):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.hid = hid
        self.fc1 = nn.Linear(state_dim + act_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.fc3 = nn.Linear(hid, state_dim)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(torch.cat([s, a], dim=-1)))
        h = F.silu(self.fc2(h))
        return s + self.fc3(h)

    def macs_per_eval(self) -> int:
        d_in = self.state_dim + self.act_dim
        return d_in * self.hid + self.hid * self.hid + self.hid * self.state_dim

    def flops_per_eval(self) -> int:
        return 2 * self.macs_per_eval() + self.state_dim


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def std_sliced_var_floor(z: torch.Tensor, gamma0: float, n_proj: int = 64, beta: float = 10.0) -> torch.Tensor:
    z_flat = z.reshape(-1, z.shape[-1])
    proj = F.normalize(torch.randn(z_flat.shape[-1], n_proj, device=z.device), dim=0)
    zp = z_flat @ proj
    std = torch.sqrt(zp.var(dim=0, unbiased=False) + 1e-4)
    return F.softplus(beta * (gamma0 - std)).mean() / beta


def compute_rankme(z: torch.Tensor) -> Tuple[float, float]:
    zf = z.detach().reshape(-1, z.shape[-1])
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(zc.shape[0], 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
    p = eigvals / eigvals.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item()), float(eigvals.min().item())


def linear_probe_r2(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor) -> float:
    zt = z_tr.detach().reshape(-1, z_tr.shape[-1]).double()
    yt = y_tr.detach().reshape(-1, y_tr.shape[-1]).double()
    ze = z_te.detach().reshape(-1, z_te.shape[-1]).double()
    ye = y_te.detach().reshape(-1, y_te.shape[-1]).double()
    Xt = torch.cat([zt, torch.ones(zt.shape[0], 1, dtype=torch.float64, device=zt.device)], dim=-1)
    Xe = torch.cat([ze, torch.ones(ze.shape[0], 1, dtype=torch.float64, device=zt.device)], dim=-1)
    reg = 1e-3 * torch.eye(Xt.shape[1], dtype=torch.float64, device=zt.device)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Xt.T @ Xt + reg, Xt.T @ yt)
    pred = Xe @ W
    ss_res = ((ye - pred) ** 2).sum().item()
    ss_tot = ((ye - ye.mean(dim=0, keepdim=True)) ** 2).sum().item()
    return assert_finite_scalar(1.0 - ss_res / max(ss_tot, 1e-12), "r2")


# ============================================================
# 3. Unsupervised Level-0 Encoder & SFA Slow-Subspace Discovery
# ============================================================

def train_level0_encoder(
    tr_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    steps: int,
    seed: int,
    device: torch.device,
) -> Tuple[EncoderMLP, Dict[str, float]]:
    set_seed(seed)
    enc = EncoderMLP(obs_dim=16, hid=64, lat_dim=8).to(device)
    inv_head = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(inv_head.parameters()), lr=2.5e-3)

    obs_tr = tr_data["obs"]
    act_tr = tr_data["act"]
    N, Tp1, _ = obs_tr.shape
    T = Tp1 - 1
    B = 256
    gamma0 = 0.65 / math.sqrt(8)

    for st in range(steps):
        ep_idx = torch.randint(0, N, (B,), device=device)
        t0 = torch.randint(0, T - 1, (B,), device=device)
        o0 = obs_tr[ep_idx, t0]
        o1 = obs_tr[ep_idx, t0 + 1]
        a0 = act_tr[ep_idx, t0]

        s0 = enc(o0)
        s1 = enc(o1)

        loss_inv = F.mse_loss(inv_head(torch.cat([s0, s1], dim=-1)), a0)
        logits = (F.normalize(s0, dim=-1) @ F.normalize(s1, dim=-1).T) / 0.20
        loss_nce = F.cross_entropy(logits, torch.arange(B, device=device))
        loss_sv = std_sliced_var_floor(s0, gamma0=gamma0)
        loss_rad = (torch.sqrt(s0.pow(2).mean() + 1e-6) - 1.0).pow(2)

        loss = 2.0 * loss_inv + 0.55 * loss_nce + 3.0 * loss_sv + 1.0 * loss_rad
        assert_finite(loss, f"enc_loss_step_{st}")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(inv_head.parameters()), 5.0)
        opt.step()

    enc.eval()
    with torch.no_grad():
        s_tr = enc(obs_tr)
        s_val = enc(val_data["obs"])
        assert_finite(s_tr, "s_tr")
        assert_finite(s_val, "s_val")
        rankme, lam_min = compute_rankme(s_val)
        r2_x = linear_probe_r2(s_tr, tr_data["x"], s_val, val_data["x"])
        r2_u = linear_probe_r2(s_tr, tr_data["u"], s_val, val_data["u"])
    return enc, {"enc_r2_x": r2_x, "enc_r2_u": r2_u, "enc_rankme": rankme, "enc_lam_min": lam_min}


def fit_unsupervised_sfa_and_stride(
    s_tr: torch.Tensor,
    s_val: torch.Tensor,
    tr_x: torch.Tensor,
    val_x: torch.Tensor,
    d_slow: int = 4,
    r_target: float = 0.15,
    min_stride: int = 2,
    max_stride: int = 48,
) -> Dict[str, Any]:
    """
    Strictly unsupervised SFA whitened basis W_full, slow projection Pi_0 = W_full[:, :d_slow],
    and macro-stride Delta_1 in [2, 48] computed EXCLUSIVELY on training latents s_tr.
    """
    with torch.no_grad():
        N, Tp1, D = s_tr.shape
        s_flat = s_tr.reshape(-1, D).double()
        mean_s = s_flat.mean(dim=0, keepdim=True)
        zc = s_flat - mean_s
        cov0 = (zc.T @ zc) / max(zc.shape[0], 1) + 1e-4 * torch.eye(D, dtype=torch.float64, device=s_tr.device)

        ds = (s_tr[:, 1:, :] - s_tr[:, :-1, :]).reshape(-1, D).double()
        cov_d = (ds.T @ ds) / max(ds.shape[0], 1)

        evals0, evecs0 = torch.linalg.eigh(cov0)
        evals0 = evals0.clamp(min=1e-6)
        inv_sqrt = evecs0 @ torch.diag(evals0.rsqrt()) @ evecs0.T
        M = 0.5 * (inv_sqrt @ cov_d @ inv_sqrt + (inv_sqrt @ cov_d @ inv_sqrt).T)
        sfa_evals, sfa_vecs = torch.linalg.eigh(M)

        W_full = inv_sqrt @ sfa_vecs
        W_full_f = W_full.float()
        W_slow = W_full_f[:, :d_slow]
        mean_sf = mean_s.squeeze(0).float()

        y_tr_2 = (s_tr - mean_sf) @ W_slow[:, :2]
        max_lag = min(max_stride, Tp1 - 2)
        chosen_stride = max_lag
        for lag in range(min_stride, max_lag + 1):
            diff = y_tr_2[:, lag:, :] - y_tr_2[:, :-lag, :]
            rms = float(torch.sqrt(diff.pow(2).mean()).item())
            if rms >= r_target:
                chosen_stride = lag
                break

        lam_slow = max(float(sfa_evals[:2].mean().item()), 1e-8)
        lam_fast = max(float(sfa_evals[-2:].mean().item()), 1e-8)
        sfa_obs_speed_ratio = math.sqrt(lam_fast / lam_slow)

        y_tr = (s_tr - mean_sf) @ W_slow
        y_val = (s_val - mean_sf) @ W_slow
        r2_x_slow = linear_probe_r2(y_tr, tr_x, y_val, val_x)
        rankme_slow, lam_min_slow = compute_rankme(y_val)

    return {
        "mean_s": mean_sf,
        "W_full": W_full_f,
        "W_slow": W_slow,
        "delta_1": int(chosen_stride),
        "sfa_obs_speed_ratio": assert_finite_scalar(sfa_obs_speed_ratio, "sfa_obs_speed_ratio"),
        "sfa_evals": [assert_finite_scalar(v, "sfa_ev") for v in sfa_evals.cpu().tolist()],
        "slow_r2_x": r2_x_slow,
        "slow_rankme": rankme_slow,
        "slow_lam_min": lam_min_slow,
    }


# ============================================================
# 4. Dynamics Training (Strictly Detached from Frozen Encoder)
# ============================================================

def train_fine_dynamics(
    s_tr: torch.Tensor,
    act_tr: torch.Tensor,
    hid: int,
    steps: int,
    seed: int,
    device: torch.device,
    k_roll: int = 6,
) -> ResidualDynMLP:
    set_seed(seed)
    N, Tp1, D = s_tr.shape
    T = Tp1 - 1
    model = ResidualDynMLP(state_dim=D, act_dim=2, hid=hid).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)
    B = 256
    max_t0 = max(1, T - k_roll)

    for st in range(steps):
        ep = torch.randint(0, N, (B,), device=device)
        t0 = torch.randint(0, max_t0, (B,), device=device)
        s_cur = s_tr[ep, t0]
        loss = torch.zeros((), device=device)
        for k in range(k_roll):
            s_cur = model(s_cur, act_tr[ep, t0 + k])
            yk = s_tr[ep, t0 + k + 1]
            w = 1.0 if k == 0 else (0.85 ** k) * 0.5
            loss = loss + w * F.mse_loss(s_cur, yk)
        assert_finite(loss, f"fine_dyn_loss_{st}")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def train_macro_dynamics(
    y_tr: torch.Tensor,
    act_tr: torch.Tensor,
    delta_1: int,
    hid: int,
    steps: int,
    seed: int,
    device: torch.device,
    k_macro: int = 4,
) -> Tuple[ResidualDynMLP, int]:
    """
    Direct Delta_1-step macro dynamics f^(1)(y_t, a_bar) -> y_{t + Delta_1} on frozen training latents.
    Returns (model, actual_evals_per_train_sample_per_step) for exact training FLOPs verification.
    """
    set_seed(seed)
    N, Tp1, D = y_tr.shape
    T = Tp1 - 1
    eff_k = max(1, min(k_macro, (T - 1) // delta_1))
    max_t0 = max(1, T - eff_k * delta_1)

    csum = torch.cat([torch.zeros(N, 1, 2, device=device), act_tr.cumsum(dim=1)], dim=1)
    csum2 = torch.cat([torch.zeros(N, 1, 2, device=device), act_tr.pow(2).cumsum(dim=1)], dim=1)
    a_bar_all = (csum[:, delta_1:, :] - csum[:, :-delta_1, :]) / float(delta_1)
    a_sq_all = (csum2[:, delta_1:, :] - csum2[:, :-delta_1, :]) / float(delta_1)
    a_std_all = torch.sqrt((a_sq_all - a_bar_all.pow(2)).clamp(min=0.0).mean(dim=-1) + 1e-8)
    w_coh_all = torch.exp(-4.0 * a_std_all)

    coh_flat = (a_std_all[:, : T - delta_1 + 1] < 0.08).nonzero(as_tuple=False)
    has_coh = coh_flat.shape[0] >= 256
    evals_per_step = eff_k + (1 if has_coh else 0)

    model = ResidualDynMLP(state_dim=D, act_dim=2, hid=hid).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.0e-4)
    B = 256

    for st in range(steps):
        loss = torch.zeros((), device=device)
        if has_coh:
            c_idx = torch.randint(0, coh_flat.shape[0], (B,), device=device)
            ep1 = coh_flat[c_idx, 0]
            t1 = coh_flat[c_idx, 1]
            y1_pred = model(y_tr[ep1, t1], a_bar_all[ep1, t1])
            loss = loss + 1.5 * F.mse_loss(y1_pred, y_tr[ep1, t1 + delta_1])

        ep = torch.randint(0, N, (B,), device=device)
        t0 = torch.randint(0, max_t0, (B,), device=device)
        y_cur = y_tr[ep, t0]
        cum_w = torch.ones(B, device=device)
        for m in range(eff_k):
            tm = t0 + m * delta_1
            y_cur = model(y_cur, a_bar_all[ep, tm])
            ym_tgt = y_tr[ep, tm + delta_1]
            cum_w = cum_w * w_coh_all[ep, tm]
            w_norm = cum_w / cum_w.mean().clamp(min=1e-4)
            step_mse = (y_cur - ym_tgt).pow(2).mean(dim=-1)
            w_h = 1.0 if m == 0 else (0.90 ** m) * 0.6
            loss = loss + w_h * (w_norm * step_mse).mean()
        assert_finite(loss, f"macro_dyn_loss_{st}")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

    model.eval()
    return model, evals_per_step


# ============================================================
# 5. Shared Correlated-Noise CEM & Finite-Episode Exact Budgets
# ============================================================

_AR1_CACHE: Dict[Tuple[int, float, str], torch.Tensor] = {}


def sample_correlated_actions(
    mean: torch.Tensor,
    std: torch.Tensor,
    n_cand: int,
    beta_corr: float = 0.80,
) -> torch.Tensor:
    B, H, A = mean.shape
    raw = torch.randn(B, n_cand, H, A, device=mean.device)
    if H > 1 and beta_corr > 0.0:
        key = (H, beta_corr, str(mean.device))
        L = _AR1_CACHE.get(key)
        if L is None:
            idx = torch.arange(H, device=mean.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0).float()
            L = (beta_corr ** diff.clamp(min=0).float()) * mask
            scale = math.sqrt(1.0 - beta_corr * beta_corr)
            L[:, 1:] = L[:, 1:] * scale
            _AR1_CACHE[key] = L
        noise = torch.einsum("ij,bnja->bnia", L, raw)
    else:
        noise = raw
    acts = mean[:, None, :, :] + std[:, None, :, :] * noise
    acts[:, 0, :, :] = mean
    return torch.clamp(acts, -1.0, 1.0)


@torch.no_grad()
def cem_plan_latent(
    s_init: torch.Tensor,
    s_goal: torch.Tensor,
    dyn_fn,
    horizon: int,
    n_cand: int,
    n_iters: int = 3,
    elite_frac: float = 0.15,
    init_mean: Optional[torch.Tensor] = None,
    proj_fn=None,
    action_repeat: int = 1,
    terminal_only: bool = False,
    prior_act: Optional[torch.Tensor] = None,
    prior_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Returns (mean_plan, predicted_s1_out, actual_model_evals_per_episode)."""
    B = s_init.shape[0]
    device = s_init.device
    mean = torch.zeros(B, horizon, 2, device=device) if init_mean is None else init_mean.clone()
    std = torch.full((B, horizon, 2), 0.85 if init_mean is None else 0.45, device=device)
    n_elite = max(2, int(round(n_cand * elite_frac)))
    evals_per_ep = 0

    for it in range(n_iters):
        acts = sample_correlated_actions(mean, std, n_cand=n_cand, beta_corr=0.80)
        s = s_init[:, None, :].expand(B, n_cand, s_init.shape[-1]).reshape(B * n_cand, -1)
        g = s_goal[:, None, :].expand(B, n_cand, s_goal.shape[-1])

        min_dist = torch.full((B, n_cand), float("inf"), device=device)
        last_dist = None
        for h in range(horizon):
            ah = acts[:, :, h, :].reshape(B * n_cand, 2)
            for _ in range(action_repeat):
                s = dyn_fn(s, ah)
                evals_per_ep += n_cand
            s_eval = proj_fn(s) if proj_fn is not None else s
            dist = torch.linalg.vector_norm(s_eval.reshape(B, n_cand, -1) - g, dim=-1)
            min_dist = torch.minimum(min_dist, dist)
            last_dist = dist

        cost = last_dist if terminal_only else (0.70 * min_dist + 0.30 * last_dist)
        if prior_act is not None and prior_weight > 0.0:
            cost = cost + prior_weight * (acts - prior_act[:, None, None, :]).pow(2).mean(dim=(2, 3))
        assert_finite(cost, f"cem_cost_iter_{it}")
        elite_idx = torch.topk(cost, k=n_elite, dim=1, largest=False).indices
        idx_exp = elite_idx[:, :, None, None].expand(B, n_elite, horizon, 2)
        elites = torch.gather(acts, 1, idx_exp)
        mean = elites.mean(dim=1)
        std = elites.std(dim=1, unbiased=False).clamp(min=0.06)

    s1 = s_init
    a0 = mean[:, 0, :]
    for _ in range(action_repeat):
        s1 = dyn_fn(s1, a0)
        evals_per_ep += 1
    assert_finite(s1, "cem_s1_out")
    s1_out = proj_fn(s1) if proj_fn is not None else s1
    return mean, s1_out, evals_per_ep


@torch.no_grad()
def cem_plan_oracle(
    env: TwoScaleNavEnv,
    x_init: torch.Tensor,
    u_init: torch.Tensor,
    x_goal: torch.Tensor,
    horizon: int,
    n_cand: int,
    action_repeat: int,
    n_iters: int = 3,
) -> torch.Tensor:
    B = x_init.shape[0]
    device = x_init.device
    mean = torch.zeros(B, horizon, 2, device=device)
    std = torch.full((B, horizon, 2), 0.85, device=device)
    n_elite = max(2, int(round(n_cand * 0.15)))

    for _ in range(n_iters):
        acts = sample_correlated_actions(mean, std, n_cand=n_cand, beta_corr=0.80)
        x = x_init[:, None, :].expand(B, n_cand, 2).reshape(B * n_cand, 2)
        u = u_init[:, None, :].expand(B, n_cand, 2).reshape(B * n_cand, 2)
        g = x_goal[:, None, :].expand(B, n_cand, 2)
        min_dist = torch.full((B, n_cand), float("inf"), device=device)
        last_dist = None
        for h in range(horizon):
            ah = acts[:, :, h, :].reshape(B * n_cand, 2)
            for _ in range(action_repeat):
                x, u = env.step(x, u, ah, eps_u=None, eps_x=None)
            dist = torch.linalg.vector_norm(x.reshape(B, n_cand, 2) - g, dim=-1)
            min_dist = torch.minimum(min_dist, dist)
            last_dist = dist
        cost = 0.70 * min_dist + 0.30 * last_dist
        elite_idx = torch.topk(cost, k=n_elite, dim=1, largest=False).indices
        idx_exp = elite_idx[:, :, None, None].expand(B, n_elite, horizon, 2)
        elites = torch.gather(acts, 1, idx_exp)
        mean = elites.mean(dim=1)
        std = elites.std(dim=1, unbiased=False).clamp(min=0.06)
    return mean


def compute_matched_budgets(
    f0_flat: ResidualDynMLP,
    f0_low: ResidualDynMLP,
    f1_high: ResidualDynMLP,
    f1_fullz: ResidualDynMLP,
    delta_1: int,
    ep_steps: int,
    gate_active: bool,
    h_macro: int = 12,
    n_iters: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """
    Matches EXACT finite-episode amortized neural-forward FLOPs/step across ALL 5 learned planners
    using exact trigger count ceil(ep_steps / replan_macro) / ep_steps (NEVER approximate 1/R!),
    asserted <= +-5% analytically AND verified against actual realized runtime counters!
    """
    replan_macro = max(1, delta_1 // 2)
    h_low = min(delta_1, 3)
    n_macro_triggers = math.ceil(ep_steps / float(replan_macro))
    trig_rate = float(n_macro_triggers) / float(ep_steps)

    n_short = 64
    fl_f0_flat = float(f0_flat.flops_per_eval())
    target_flops = float(n_iters * h_macro * n_short + 1) * fl_f0_flat

    # Flat-Long-EqualFLOPs: H=12 chunks x delta_1 fine steps, triggers n_macro_triggers times in ep_steps
    n_long = max(8, int(round((target_flops / (trig_rate * fl_f0_flat) - delta_1) / (n_iters * h_macro * delta_1))))
    fl_flat_long = trig_rate * float(n_iters * h_macro * delta_1 * n_long + delta_1) * fl_f0_flat

    # Hier-Forced2L: ALWAYS runs 2-level (exact ceil(E/R)/E macro rate + every-step fine tracker)
    n_high = 64
    fl_high_amort = trig_rate * float(n_iters * h_macro * n_high + 1) * float(f1_high.flops_per_eval())
    fl_low_eval = float(f0_low.flops_per_eval())
    n_low = max(12, int(round(((target_flops - fl_high_amort) / fl_low_eval - 1.0) / (n_iters * h_low))))
    fl_hier_f2l = fl_high_amort + float(n_iters * h_low * n_low + 1) * fl_low_eval

    # FullZMacro: full-8D-macro bundle ablation (same exact ceil(E/R)/E rate)
    fl_high_fz_amort = trig_rate * float(n_iters * h_macro * n_high + 1) * float(f1_fullz.flops_per_eval())
    n_low_fz = max(12, int(round(((target_flops - fl_high_fz_amort) / fl_low_eval - 1.0) / (n_iters * h_low))))
    fl_fullz = fl_high_fz_amort + float(n_iters * h_low * n_low_fz + 1) * fl_low_eval

    # Hier-ValGated: self-contained Axiom A5 gate
    if gate_active:
        vg_budget = {
            "flops_per_step": fl_hier_f2l, "gate_active": True,
            "h_macro": h_macro, "h_low": h_low, "n_high": n_high, "n_low": n_low, "replan_macro": replan_macro,
        }
    else:
        n_vg_flat = max(12, int(round((target_flops / fl_low_eval - 1.0) / (n_iters * h_macro))))
        fl_vg_flat = float(n_iters * h_macro * n_vg_flat + 1) * fl_low_eval
        vg_budget = {
            "flops_per_step": fl_vg_flat, "gate_active": False,
            "horizon": h_macro, "n_cand": n_vg_flat, "replan_every": 1,
        }

    budgets: Dict[str, Dict[str, Any]] = {
        "Flat-Short": {
            "flops_per_step": target_flops, "horizon": h_macro, "n_cand": n_short, "replan_every": 1,
        },
        "Flat-Long-EqualFLOPs": {
            "flops_per_step": fl_flat_long, "horizon": h_macro, "action_repeat": delta_1,
            "n_cand": n_long, "replan_every": replan_macro,
        },
        "Hier-Forced2L": {
            "flops_per_step": fl_hier_f2l, "h_macro": h_macro, "h_low": h_low,
            "n_high": n_high, "n_low": n_low, "replan_macro": replan_macro,
        },
        "Hier-ValGated": vg_budget,
        "FullZMacro": {
            "flops_per_step": fl_fullz, "h_macro": h_macro, "h_low": h_low,
            "n_high": n_high, "n_low": n_low_fz, "replan_macro": replan_macro,
        },
    }
    for name, b in budgets.items():
        rel_err = abs(b["flops_per_step"] - target_flops) / target_flops
        b["rel_flops_err"] = float(rel_err)
        b["expected_macro_triggers"] = int(n_macro_triggers) if ("replan_macro" in b or name == "Flat-Long-EqualFLOPs") else 0
        if rel_err > 0.05:
            raise AssertionError(f"Analytical finite-episode FLOPs violation for {name}: rel_err={rel_err:.4f} > 0.05")
    return budgets


# ============================================================
# 6. Sealed Panel Evaluation & Unclamped Open-Loop Audit
# ============================================================

@torch.no_grad()
def evaluate_planner_on_panel(
    planner_name: str,
    env: TwoScaleNavEnv,
    panel: Dict[str, torch.Tensor],
    enc: EncoderMLP,
    sfa: Dict[str, Any],
    models: Dict[str, ResidualDynMLP],
    budgets: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    x = panel["x0"].clone()
    u = panel["u0"].clone()
    xg = panel["xg"]
    ug = panel["ug"]
    eps_u = panel["eps_u"]
    eps_x = panel["eps_x"]
    eps_o = panel["eps_o"]
    B = x.shape[0]
    delta_1 = int(sfa["delta_1"])
    replan_macro = max(1, delta_1 // 2)
    mean_s = sfa["mean_s"]
    W_full = sfa["W_full"]
    d_slow = sfa["W_slow"].shape[1]

    def to_white(s: torch.Tensor) -> torch.Tensor:
        return (s - mean_s) @ W_full

    def slice_slow(z: torch.Tensor) -> torch.Tensor:
        return z[:, :d_slow]

    o_goal = env.observe(xg, ug, eps_o=None)
    y_goal = slice_slow(to_white(enc(o_goal)))

    reached = torch.zeros(B, dtype=torch.bool, device=device)
    min_phys_dist = torch.linalg.vector_norm(x - xg, dim=-1)
    max_abs_x = x[:, 0].abs().clone()

    cached_plan = None
    cached_macro_act = None
    cached_subgoal = None
    cached_start_y = None
    steps_since_macro = 0

    # Shared closed-loop tracking accumulators (BOTH R-step interpolated AND uninterpolated Delta_1-step endpoints!)
    cl_replan_errs: List[float] = []
    cl_delta_errs: List[float] = []
    pending_delta_subgoals: Dict[int, torch.Tensor] = {}

    # Exact realized runtime telemetry counters (per episode)
    actual_macro_replans = 0
    actual_low_replans = 0
    total_flops_per_ep = 0.0
    total_macs_per_ep = 0.0
    total_evals_per_ep = 0

    is_two_level = (
        planner_name in ("Hier-Forced2L", "FullZMacro")
        or (planner_name == "Hier-ValGated" and bool(budgets["Hier-ValGated"]["gate_active"]))
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    orc_rep = max(1, int(round(env.kappa)))
    orc_replan = max(1, orc_rep)
    steps_executed = 0

    for t in range(env.ep_steps):
        if planner_name == "Oracle-Ref" and reached.all():
            break
        steps_executed += 1
        o = env.observe(x, u, eps_o[t])
        z = to_white(enc(o))
        y = slice_slow(z)

        # Check any completed uninterpolated Delta_1 endpoint checkpoints at exact step t
        if is_two_level and (t in pending_delta_subgoals):
            y_tgt_delta = pending_delta_subgoals.pop(t)
            cl_delta_errs.append(float(torch.linalg.vector_norm(y - y_tgt_delta, dim=-1).mean().item()))

        if planner_name == "Oracle-Ref":
            if t % orc_replan == 0 or cached_plan is None:
                cached_plan = cem_plan_oracle(env, x, u, xg, horizon=12, n_cand=64, action_repeat=orc_rep, n_iters=3)
                actual_macro_replans += 1
            act = cached_plan[:, 0, :]

        elif planner_name == "Flat-Short":
            b = budgets["Flat-Short"]
            plan, _, n_ev = cem_plan_latent(
                z, y_goal, models["f0_flat"], horizon=int(b["horizon"]), n_cand=int(b["n_cand"]), n_iters=3,
                proj_fn=slice_slow,
            )
            actual_low_replans += 1
            total_evals_per_ep += n_ev
            total_macs_per_ep += n_ev * models["f0_flat"].macs_per_eval()
            total_flops_per_ep += n_ev * models["f0_flat"].flops_per_eval()
            act = plan[:, 0, :]

        elif planner_name == "Flat-Long-EqualFLOPs":
            b = budgets["Flat-Long-EqualFLOPs"]
            if t % int(b["replan_every"]) == 0 or cached_plan is None:
                cached_plan, _, n_ev = cem_plan_latent(
                    z, y_goal, models["f0_flat"],
                    horizon=int(b["horizon"]), n_cand=int(b["n_cand"]), n_iters=3, action_repeat=delta_1,
                    proj_fn=slice_slow,
                )
                actual_macro_replans += 1
                total_evals_per_ep += n_ev
                total_macs_per_ep += n_ev * models["f0_flat"].macs_per_eval()
                total_flops_per_ep += n_ev * models["f0_flat"].flops_per_eval()
            act = cached_plan[:, 0, :]

        elif is_two_level:
            bkey = "FullZMacro" if planner_name == "FullZMacro" else "Hier-Forced2L"
            b = budgets[bkey]
            macro_model = models["f1_fullz"] if planner_name == "FullZMacro" else models["f1_high"]
            if t % int(b["replan_macro"]) == 0 or cached_subgoal is None:
                if cached_subgoal is not None and steps_since_macro == replan_macro:
                    expected_y = cached_start_y + (float(replan_macro) / float(delta_1)) * (cached_subgoal - cached_start_y)
                    cl_replan_errs.append(float(torch.linalg.vector_norm(y - expected_y, dim=-1).mean().item()))
                if planner_name == "FullZMacro":
                    macro_plan, y_subgoal, n_ev_h = cem_plan_latent(
                        z, y_goal, macro_model, horizon=int(b["h_macro"]), n_cand=int(b["n_high"]), n_iters=3,
                        proj_fn=slice_slow,
                    )
                else:
                    macro_plan, y_subgoal, n_ev_h = cem_plan_latent(
                        y, y_goal, macro_model, horizon=int(b["h_macro"]), n_cand=int(b["n_high"]), n_iters=3
                    )
                actual_macro_replans += 1
                total_evals_per_ep += n_ev_h
                total_macs_per_ep += n_ev_h * macro_model.macs_per_eval()
                total_flops_per_ep += n_ev_h * macro_model.flops_per_eval()

                cached_macro_act = macro_plan[:, 0, :]
                cached_subgoal = y_subgoal
                cached_start_y = y
                steps_since_macro = 0
                if t % delta_1 == 0 and (t + delta_1) <= env.ep_steps:
                    pending_delta_subgoals[t + delta_1] = y_subgoal

            h_low = int(b["h_low"])
            init_low = cached_macro_act[:, None, :].expand(B, h_low, 2)
            low_plan, _, n_ev_l = cem_plan_latent(
                z, cached_subgoal, models["f0_low"],
                horizon=h_low, n_cand=int(b["n_low"]), n_iters=3,
                init_mean=init_low, proj_fn=slice_slow, terminal_only=True,
                prior_act=cached_macro_act, prior_weight=0.15,
            )
            actual_low_replans += 1
            total_evals_per_ep += n_ev_l
            total_macs_per_ep += n_ev_l * models["f0_low"].macs_per_eval()
            total_flops_per_ep += n_ev_l * models["f0_low"].flops_per_eval()
            act = low_plan[:, 0, :]
            steps_since_macro += 1

        elif planner_name == "Hier-ValGated":
            # gate_active == False -> single-level f0_low
            b = budgets["Hier-ValGated"]
            plan, _, n_ev = cem_plan_latent(
                z, y_goal, models["f0_low"], horizon=int(b["horizon"]), n_cand=int(b["n_cand"]), n_iters=3,
                proj_fn=slice_slow,
            )
            actual_low_replans += 1
            total_evals_per_ep += n_ev
            total_macs_per_ep += n_ev * models["f0_low"].macs_per_eval()
            total_flops_per_ep += n_ev * models["f0_low"].flops_per_eval()
            act = plan[:, 0, :]

        else:
            raise ValueError(f"Unknown planner: {planner_name}")

        assert_finite(act, f"{planner_name}_act_t{t}")
        x, u = env.step(x, u, act, eps_u[t], eps_x[t])
        d_now = torch.linalg.vector_norm(x - xg, dim=-1)
        min_phys_dist = torch.minimum(min_phys_dist, d_now)
        max_abs_x = torch.maximum(max_abs_x, x[:, 0].abs())
        reached = reached | (d_now <= env.goal_tol)

    # Catch final completed R-step and Delta_1-step tracking intervals right after step ep_steps-1!
    if is_two_level and steps_executed == env.ep_steps:
        o_end = env.observe(x, u, eps_o[env.ep_steps])
        y_end = slice_slow(to_white(enc(o_end)))
        if cached_subgoal is not None and steps_since_macro == replan_macro:
            expected_y = cached_start_y + (float(replan_macro) / float(delta_1)) * (cached_subgoal - cached_start_y)
            cl_replan_errs.append(float(torch.linalg.vector_norm(y_end - expected_y, dim=-1).mean().item()))
        if env.ep_steps in pending_delta_subgoals:
            y_tgt_delta = pending_delta_subgoals.pop(env.ep_steps)
            cl_delta_errs.append(float(torch.linalg.vector_norm(y_end - y_tgt_delta, dim=-1).mean().item()))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms_per_step = ((time.perf_counter() - t_start) * 1000.0) / float(max(steps_executed, 1))

    actual_flops_per_step = total_flops_per_ep / float(env.ep_steps)
    actual_macs_per_step = total_macs_per_ep / float(env.ep_steps)
    if planner_name != "Oracle-Ref":
        target_fl = float(budgets["Flat-Short"]["flops_per_step"])
        realized_rel_err = abs(actual_flops_per_step - target_fl) / target_fl
        if realized_rel_err > 0.05:
            raise AssertionError(
                f"Realized runtime FLOPs violation for {planner_name}: rel_err={realized_rel_err:.4f} > 0.05 "
                f"(actual={actual_flops_per_step:.1f}, target={target_fl:.1f})"
            )
    else:
        realized_rel_err = None

    bypass_frac = float((max_abs_x >= 0.45).float().mean().item())
    stagnation_frac = float(((x[:, 1] < 0.0) & (x[:, 0].abs() < 0.35)).float().mean().item())

    return {
        "success": assert_finite_scalar(reached.float().mean().item(), f"{planner_name}_success"),
        "final_dist": assert_finite_scalar(torch.linalg.vector_norm(x - xg, dim=-1).mean().item(), f"{planner_name}_final_dist"),
        "min_dist": assert_finite_scalar(min_phys_dist.mean().item(), f"{planner_name}_min_dist"),
        "mean_max_abs_x": assert_finite_scalar(max_abs_x.mean().item(), f"{planner_name}_max_abs_x"),
        "bypass_frac": assert_finite_scalar(bypass_frac, f"{planner_name}_bypass"),
        "stagnation_frac": assert_finite_scalar(stagnation_frac, f"{planner_name}_stag"),
        "ms_per_step_batch": assert_finite_scalar(ms_per_step, f"{planner_name}_ms"),
        "actual_macro_replans": int(actual_macro_replans),
        "actual_low_replans": int(actual_low_replans),
        "actual_evals_per_step": assert_finite_scalar(total_evals_per_ep / float(env.ep_steps), f"{planner_name}_evals"),
        "actual_macs_per_step": assert_finite_scalar(actual_macs_per_step, f"{planner_name}_macs"),
        "actual_flops_per_step": assert_finite_scalar(actual_flops_per_step, f"{planner_name}_flops"),
        "realized_rel_flops_err": realized_rel_err,
        "cl_track_err_replan_interp": assert_finite_scalar(float(np.mean(cl_replan_errs)), f"{planner_name}_cl_r") if cl_replan_errs else None,
        "cl_track_n_replan": int(len(cl_replan_errs)),
        "cl_track_err_full_delta": assert_finite_scalar(float(np.mean(cl_delta_errs)), f"{planner_name}_cl_d") if cl_delta_errs else None,
        "cl_track_n_delta": int(len(cl_delta_errs)),
    }


@torch.no_grad()
def audit_open_loop_error_compounding(
    val_data: Dict[str, torch.Tensor],
    enc: EncoderMLP,
    sfa: Dict[str, Any],
    models: Dict[str, ResidualDynMLP],
    n_macro_steps: int = 8,
    gate_threshold: float = 1.25,
) -> Dict[str, Any]:
    """
    Open-loop multi-step error-compounding diagnostic on held-out val_data (strictly BEFORE sealed test panel).
    NOTE: Measures OPEN-LOOP compounding, NOT closed-loop Axiom A5 tracking contraction!
    Steps RAW UNCLAMPED rollouts with per-step finiteness checks (NEVER masks +-Inf via clamp!).
    Self-contained gate uses ONLY Hier's own (f0_low vs f1_high) raw rollout on val_data (zero peeking at f0_flat!).
    """
    s_val = enc(val_data["obs"])
    act = val_data["act"]
    N, Tp1, _ = s_val.shape
    T = Tp1 - 1
    delta_1 = int(sfa["delta_1"])
    mean_s = sfa["mean_s"]
    W_full = sfa["W_full"]
    d_slow = sfa["W_slow"].shape[1]

    z_val = (s_val - mean_s) @ W_full
    y_val = z_val[:, :, :d_slow]
    eff_m = max(1, min(n_macro_steps, T // delta_1))
    total_fine = eff_m * delta_1

    def rollout_raw_and_diag(model: ResidualDynMLP, init_state: torch.Tensor, act_seq: torch.Tensor, n_steps: int, is_macro: bool):
        raw = init_state.clone()
        raw_finite = True
        first_nonfinite_step: Optional[int] = None
        max_abs_seen = 0.0
        for st in range(n_steps):
            a_in = act_seq[:, st * delta_1 : (st + 1) * delta_1].mean(dim=1) if is_macro else act_seq[:, st]
            if raw_finite:
                raw = model(raw, a_in)
                if not torch.isfinite(raw).all():
                    raw_finite = False
                    first_nonfinite_step = st + 1
                else:
                    max_abs_seen = max(max_abs_seen, float(raw.abs().max().item()))
        # Separate clipped diagnostic (explicitly isolated from raw finiteness!)
        clipped = init_state.clone()
        sat_any = torch.zeros(init_state.shape[0], dtype=torch.bool, device=init_state.device)
        for st in range(n_steps):
            a_in = act_seq[:, st * delta_1 : (st + 1) * delta_1].mean(dim=1) if is_macro else act_seq[:, st]
            clipped = model(clipped, a_in)
            sat_any = sat_any | (clipped.abs().amax(dim=-1) > 1e3) | (~torch.isfinite(clipped).all(dim=-1))
            clipped = torch.nan_to_num(clipped, nan=1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        return raw, raw_finite, first_nonfinite_step, max_abs_seen, clipped, float(sat_any.float().mean().item())

    z1_pred = models["f0_flat"](z_val[:, 0], act[:, 0])
    eps_model_0 = assert_finite_scalar(float(torch.linalg.vector_norm(z1_pred[:, :d_slow] - y_val[:, 1], dim=-1).mean().item()), "eps0")
    y1_pred = models["f1_high"](y_val[:, 0], act[:, :delta_1].mean(dim=1))
    eps_model_1 = assert_finite_scalar(float(torch.linalg.vector_norm(y1_pred - y_val[:, delta_1], dim=-1).mean().item()), "eps1")

    raw_f, fin_f, fnf_f, max_f, clip_f, sat_f = rollout_raw_and_diag(models["f0_flat"], z_val[:, 0], act, total_fine, False)
    raw_l, fin_l, fnf_l, max_l, clip_l, sat_l = rollout_raw_and_diag(models["f0_low"], z_val[:, 0], act, total_fine, False)
    raw_m, fin_m, fnf_m, max_m, clip_m, sat_m = rollout_raw_and_diag(models["f1_high"], y_val[:, 0], act, eff_m, True)

    y_tgt = y_val[:, total_fine]
    raw_flat_err = assert_finite_scalar(float(torch.linalg.vector_norm(raw_f[:, :d_slow] - y_tgt, dim=-1).mean().item()), "raw_flat") if fin_f else None
    raw_low_err = assert_finite_scalar(float(torch.linalg.vector_norm(raw_l[:, :d_slow] - y_tgt, dim=-1).mean().item()), "raw_low") if fin_l else None
    raw_macro_err = assert_finite_scalar(float(torch.linalg.vector_norm(raw_m - y_tgt, dim=-1).mean().item()), "raw_macro") if fin_m else None

    clip_flat_err = assert_finite_scalar(float(torch.linalg.vector_norm(clip_f[:, :d_slow] - y_tgt, dim=-1).mean().item()), "clip_flat")
    clip_low_err = assert_finite_scalar(float(torch.linalg.vector_norm(clip_l[:, :d_slow] - y_tgt, dim=-1).mean().item()), "clip_low")
    clip_macro_err = assert_finite_scalar(float(torch.linalg.vector_norm(clip_m - y_tgt, dim=-1).mean().item()), "clip_macro")

    # Self-contained gate decision on RAW unclamped (f0_low vs f1_high) only:
    # If f1_high diverges -> gate MUST stay False; if f0_low diverges while f1_high stays finite -> gate True!
    if not fin_m:
        gate_active = False
        self_ratio_raw = None
    elif not fin_l:
        gate_active = True
        self_ratio_raw = None
    else:
        self_ratio_raw = assert_finite_scalar(raw_low_err / max(raw_macro_err, 1e-8), "self_ratio_raw")
        gate_active = bool(self_ratio_raw > gate_threshold)

    flat_over_macro_raw = (
        assert_finite_scalar(raw_flat_err / max(raw_macro_err, 1e-8), "flat_over_macro_raw")
        if (fin_f and fin_m and raw_flat_err is not None and raw_macro_err is not None) else None
    )

    return {
        "note": "open_loop_compounding_diagnostic_not_closed_loop_bound",
        "eval_macro_steps": int(eff_m),
        "eval_fine_steps": int(total_fine),
        "eps_model_0_slow": eps_model_0,
        "eps_model_1_slow": eps_model_1,
        "raw_finite_flat": bool(fin_f),
        "raw_finite_low": bool(fin_l),
        "raw_finite_macro": bool(fin_m),
        "first_nonfinite_step": {"flat": fnf_f, "low": fnf_l, "macro": fnf_m},
        "raw_max_abs": {"flat": max_f, "low": max_l, "macro": max_m},
        "raw_flat_compounded_err": raw_flat_err,
        "raw_self_low_compounded_err": raw_low_err,
        "raw_macro_compounded_err": raw_macro_err,
        "raw_error_ratio_flat_over_macro": flat_over_macro_raw,
        "raw_self_error_ratio_low_over_macro": self_ratio_raw,
        "gate_threshold": gate_threshold,
        "gate_active": bool(gate_active),
        "diagnostic_clipped_at_1e3": {
            "flat_err": clip_flat_err,
            "low_err": clip_low_err,
            "macro_err": clip_macro_err,
            "saturated_frac": {"flat": sat_f, "low": sat_l, "macro": sat_m},
            "clipped_ratio_flat_over_macro": assert_finite_scalar(clip_flat_err / max(clip_macro_err, 1e-8), "clip_ratio"),
        },
    }


# ============================================================
# 7. Per-(Seed, Kappa) Runner & Pre-Registered Non-Stitched Stats
# ============================================================

def run_one_cell(
    seed_id: int,
    kappa: int,
    seed_entry: Dict[str, Any],
    n_test: int,
    enc_steps: int,
    dyn_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    paired_s = seed_entry["paired"]
    k_s = seed_entry["per_kappa"][str(kappa)]

    env = TwoScaleNavEnv(kappa=float(kappa), obs_seed=paired_s["obs_mix"], device=device)

    # IDENTICAL traj_len=400, n_tr=104 (41,600 trans), n_val=28 (11,200 trans) across ALL 4 kappa!
    traj_len = 400
    n_tr_traj = 104
    n_val_traj = 28

    tr_data = env.collect_offline_dataset(
        n_tr_traj, traj_len, explore_seed=paired_s["tr_explore"], noise_seed=k_s["env_tr_noise"]
    )
    val_data = env.collect_offline_dataset(
        n_val_traj, traj_len, explore_seed=paired_s["val_explore"], noise_seed=k_s["env_val_noise"]
    )

    enc, enc_diag = train_level0_encoder(tr_data, val_data, steps=enc_steps, seed=k_s["enc_train"], device=device)
    with torch.no_grad():
        s_tr = enc(tr_data["obs"])
        s_val = enc(val_data["obs"])

    sfa = fit_unsupervised_sfa_and_stride(s_tr, s_val, tr_data["x"], val_data["x"], d_slow=4, r_target=0.15)
    delta_1 = int(sfa["delta_1"])
    mean_s = sfa["mean_s"]
    W_full = sfa["W_full"]
    W_slow = sfa["W_slow"]
    z_tr = (s_tr - mean_s) @ W_full
    y_tr = z_tr[:, :, :4]

    # Matched trainable params (<= +-1.2%) AND Hier training FLOPs strictly <= 1.00 * Flat:
    #   Flat: f0_flat(hid=66) = 5,684 params
    #   Hier-Forced2L: f0_low(hid=56, 4,264) + f1_high(hid=32, 1,412) = 5,676 params (-0.14% vs Flat; train FLOPs -5.0%)
    #   FullZMacro:    f0_low(hid=56, 4,264) + f1_fullz(hid=28, 1,352) = 5,616 params (-1.20% vs Flat; train FLOPs -5.8%)
    f0_flat = train_fine_dynamics(z_tr, tr_data["act"], hid=66, steps=dyn_steps, seed=k_s["f0_flat"], device=device)
    f0_low = train_fine_dynamics(z_tr, tr_data["act"], hid=56, steps=dyn_steps, seed=k_s["f0_low"], device=device)
    f1_high, ev_high = train_macro_dynamics(y_tr, tr_data["act"], delta_1=delta_1, hid=32, steps=dyn_steps, seed=k_s["f1_high"], device=device)
    f1_fullz, ev_fullz = train_macro_dynamics(z_tr, tr_data["act"], delta_1=delta_1, hid=28, steps=dyn_steps, seed=k_s["f1_fullz"], device=device)

    B_tr = 256
    train_flops_audit = {
        "Flat": float(3 * B_tr * dyn_steps * 6 * f0_flat.flops_per_eval()),
        "Hier-Forced2L": float(3 * B_tr * dyn_steps * (6 * f0_low.flops_per_eval() + ev_high * f1_high.flops_per_eval())),
        "FullZMacro": float(3 * B_tr * dyn_steps * (6 * f0_low.flops_per_eval() + ev_fullz * f1_fullz.flops_per_eval())),
    }
    # Strict <= 1.00 * Flat training FLOPs assertion (zero gap between assertion and claim!)
    for k_tf, v_tf in train_flops_audit.items():
        if v_tf > train_flops_audit["Flat"] + 1e-6:
            raise AssertionError(f"Training FLOPs violation for {k_tf}: {v_tf:.3e} > Flat ({train_flops_audit['Flat']:.3e})")

    # Separate trainable dynamics params from fixed non-trainable SFA buffers & shared frozen encoder
    trainable_dyn_params = {
        "Flat": count_trainable_params(f0_flat),
        "Hier-Forced2L": count_trainable_params(f0_low) + count_trainable_params(f1_high),
        "FullZMacro": count_trainable_params(f0_low) + count_trainable_params(f1_fullz),
    }
    for k_p, v_p in trainable_dyn_params.items():
        if abs(v_p - trainable_dyn_params["Flat"]) / float(trainable_dyn_params["Flat"]) > 0.05:
            raise AssertionError(f"Trainable param mismatch for {k_p}: {v_p} vs Flat {trainable_dyn_params['Flat']}")

    fixed_buffers_and_shared = {
        "shared_frozen_encoder_params": count_trainable_params(enc),
        "sfa_mean_s_floats": int(mean_s.numel()),
        "sfa_W_full_floats": int(W_full.numel()),
        "sfa_W_slow_view_floats": int(W_slow.numel()),
    }

    models = {"f0_flat": f0_flat, "f0_low": f0_low, "f1_high": f1_high, "f1_fullz": f1_fullz}
    ol_audit = audit_open_loop_error_compounding(val_data, enc, sfa, models, n_macro_steps=8, gate_threshold=1.25)
    gate_active = bool(ol_audit["gate_active"])
    budgets = compute_matched_budgets(
        f0_flat, f0_low, f1_high, f1_fullz, delta_1=delta_1, ep_steps=env.ep_steps, gate_active=gate_active
    )

    # STRICTLY SEALED TEST PANEL (sampled ONLY after training, SFA & validation gate freeze!)
    sealed_test_panel = env.sample_detour_panel(n_eps=n_test, panel_seed=k_s["sealed_test_panel"])
    planners = ["Oracle-Ref", "Flat-Short", "Flat-Long-EqualFLOPs", "FullZMacro", "Hier-Forced2L", "Hier-ValGated"]
    eval_res: Dict[str, Any] = {}
    for pname in planners:
        # Order-invariant: all planners inside THIS (seed, kappa) cell share exact same CEM stream
        set_seed(k_s["cem_eval"])
        eval_res[pname] = evaluate_planner_on_panel(pname, env, sealed_test_panel, enc, sfa, models, budgets, device=device)

    return {
        "seed_id": seed_id,
        "kappa": int(kappa),
        "ep_steps": env.ep_steps,
        "T_phys": assert_finite_scalar(env.ep_steps * env.h_slow / env.kappa, "T_phys"),
        "tau_fast_steps": assert_finite_scalar(env.tau_fast_steps, "tau_fast"),
        "tau_slow_cross_steps": assert_finite_scalar(env.tau_slow_cross_steps, "tau_slow"),
        "analytical_timescale_ratio": assert_finite_scalar(env.analytical_timescale_ratio, "ana_ratio"),
        "traj_len": traj_len,
        "n_tr_transitions": n_tr_traj * traj_len,
        "n_val_transitions": n_val_traj * traj_len,
        "delta_1_unsupervised": delta_1,
        "sfa_obs_speed_ratio": sfa["sfa_obs_speed_ratio"],
        "val_gate_active": gate_active,
        "enc_diag": enc_diag,
        "slow_diag": {
            "slow_r2_x": sfa["slow_r2_x"],
            "slow_rankme": sfa["slow_rankme"],
            "slow_lam_min": sfa["slow_lam_min"],
        },
        "trainable_dyn_params": trainable_dyn_params,
        "fixed_buffers_and_shared": fixed_buffers_and_shared,
        "train_grad_steps": {"Flat": dyn_steps, "Hier_low": dyn_steps, "Hier_high": dyn_steps, "FullZ_high": dyn_steps},
        "train_flops_audit": train_flops_audit,
        "analytical_flops_audit": {
            k: {
                "flops_per_step": v["flops_per_step"],
                "rel_flops_err": v["rel_flops_err"],
                "expected_macro_triggers": v["expected_macro_triggers"],
            }
            for k, v in budgets.items()
        },
        "open_loop_audit": ol_audit,
        "planners": eval_res,
    }


def _evaluate_non_stitched_contrast(
    raw_seeds: List[Dict[str, Any]],
    kappas: List[int],
    arm: str,
    baseline: str,
    seed_base: int,
    k30_margin: float = 0.15,
    tost_margin: float = 0.03,
) -> Dict[str, Any]:
    """
    Computes ALL THREE [H5] criteria strictly on a SINGLE (arm, baseline) pair (ZERO cross-arm/baseline stitching!):
      (1) OLS slope of DeltaSuccess(kappa) on log(kappa)
      (2) kappa=30 net gain tested BOTH against 0 (two-sided) AND directly against +15 pp (one-sided + paired-t 98% CI LB)
      (3) kappa=1 equivalence via locked parametric paired-t TOST (+-3 pp)
    """
    log_k = np.log(np.asarray(kappas, dtype=np.float64))
    log_k_c = log_k - log_k.mean()
    denom = float((log_k_c ** 2).sum())

    slopes = []
    for s in raw_seeds:
        ds = np.asarray([s["kappas"][str(kp)]["planners"][arm]["success"] - s["kappas"][str(kp)]["planners"][baseline]["success"] for kp in kappas])
        slopes.append(float((log_k_c * ds).sum() / denom))
    slopes_arr = np.asarray(slopes, dtype=np.float64)

    k30_diff = np.asarray([
        s["kappas"]["30"]["planners"][arm]["success"] - s["kappas"]["30"]["planners"][baseline]["success"]
        for s in raw_seeds
    ], dtype=np.float64)
    k1_diff = np.asarray([
        s["kappas"]["1"]["planners"][arm]["success"] - s["kappas"]["1"]["planners"][baseline]["success"]
        for s in raw_seeds
    ], dtype=np.float64)

    p_slope_raw = exact_sign_flip_p(slopes_arr, two_sided=True)
    p_k30_vs0_raw = exact_sign_flip_p(k30_diff, two_sided=True)
    p_k30_gt_margin_raw = exact_sign_flip_p(k30_diff - k30_margin, two_sided=False)
    ci95_t_k30 = paired_t_ci(k30_diff, alpha=0.05)
    ci98_t_k30 = paired_t_ci(k30_diff, alpha=0.02)
    tost_k1 = paired_tost(k1_diff, margin=tost_margin, boot_seed=seed_base + 77)

    return {
        "contrast": f"{arm} - {baseline}",
        "slope_logk": {
            "mean": assert_finite_scalar(slopes_arr.mean(), "slope_mean"),
            "std": assert_finite_scalar(slopes_arr.std(ddof=1), "slope_std") if len(slopes_arr) > 1 else None,
            "ci95_t": paired_t_ci(slopes_arr, alpha=0.05),
            "ci95_boot": bootstrap_ci(slopes_arr, alpha=0.05, seed=seed_base + 1),
            "p_raw_two_sided": p_slope_raw,
            "n_pos": int((slopes_arr > 0).sum()),
            "n_neg": int((slopes_arr < 0).sum()),
            "n_zero": int((slopes_arr == 0).sum()),
        },
        "k30_net_gain": {
            "mean": assert_finite_scalar(k30_diff.mean(), "k30_mean"),
            "std": assert_finite_scalar(k30_diff.std(ddof=1), "k30_std") if len(k30_diff) > 1 else None,
            "margin": k30_margin,
            "ci95_t": ci95_t_k30,
            "ci98_t": ci98_t_k30,
            "ci95_boot": bootstrap_ci(k30_diff, alpha=0.05, seed=seed_base + 2),
            "p_raw_vs_0_two_sided": p_k30_vs0_raw,
            "p_raw_gt_15pp_one_sided": p_k30_gt_margin_raw,
            "point_ge_15pp": bool(float(k30_diff.mean()) >= k30_margin),
            "ci98_t_lb_gt_15pp": bool(ci98_t_k30 is not None and ci98_t_k30[0] > k30_margin),
            "n_pos": int((k30_diff > 0).sum()),
            "n_gt_15pp": int((k30_diff > k30_margin).sum()),
            "n_zero": int((k30_diff == 0).sum()),
        },
        "k1_tost": tost_k1,
    }


def aggregate_and_test(raw_seeds: List[Dict[str, Any]], kappas: List[int]) -> Dict[str, Any]:
    planners = ["Oracle-Ref", "Flat-Short", "Flat-Long-EqualFLOPs", "FullZMacro", "Hier-Forced2L", "Hier-ValGated"]
    by_kappa: Dict[str, Any] = {}
    for kp in kappas:
        kstr = str(kp)
        cells = [s["kappas"][kstr] for s in raw_seeds]
        kp_sum: Dict[str, Any] = {
            "ep_steps": cells[0]["ep_steps"],
            "T_phys": cells[0]["T_phys"],
            "analytical_timescale_ratio": cells[0]["analytical_timescale_ratio"],
            "delta_1_unsupervised": summary_stats([c["delta_1_unsupervised"] for c in cells], seed=100 + kp),
            "sfa_obs_speed_ratio": summary_stats([c["sfa_obs_speed_ratio"] for c in cells], seed=110 + kp),
            "val_gate_active_rate": assert_finite_scalar(float(np.mean([1.0 if c["val_gate_active"] else 0.0 for c in cells])), "gate_rate"),
            "enc_r2_x": summary_stats([c["enc_diag"]["enc_r2_x"] for c in cells], seed=120 + kp),
            "enc_r2_u": summary_stats([c["enc_diag"]["enc_r2_u"] for c in cells], seed=130 + kp),
            "slow_r2_x": summary_stats([c["slow_diag"]["slow_r2_x"] for c in cells], seed=140 + kp),
            "raw_finite_rate_flat": float(np.mean([1.0 if c["open_loop_audit"]["raw_finite_flat"] else 0.0 for c in cells])),
            "raw_finite_rate_low": float(np.mean([1.0 if c["open_loop_audit"]["raw_finite_low"] else 0.0 for c in cells])),
            "raw_finite_rate_macro": float(np.mean([1.0 if c["open_loop_audit"]["raw_finite_macro"] else 0.0 for c in cells])),
            "raw_flat_compounded_err": summary_stats([c["open_loop_audit"]["raw_flat_compounded_err"] for c in cells], seed=150 + kp),
            "raw_macro_compounded_err": summary_stats([c["open_loop_audit"]["raw_macro_compounded_err"] for c in cells], seed=160 + kp),
            "raw_error_ratio_flat_over_macro": summary_stats([c["open_loop_audit"]["raw_error_ratio_flat_over_macro"] for c in cells], seed=170 + kp),
            "clipped_error_ratio_flat_over_macro": summary_stats([c["open_loop_audit"]["diagnostic_clipped_at_1e3"]["clipped_ratio_flat_over_macro"] for c in cells], seed=180 + kp),
            "planners": {},
        }
        for p in planners:
            kp_sum["planners"][p] = {
                "success": summary_stats([c["planners"][p]["success"] for c in cells], seed=200 + kp),
                "final_dist": summary_stats([c["planners"][p]["final_dist"] for c in cells], seed=300 + kp),
                "mean_max_abs_x": summary_stats([c["planners"][p]["mean_max_abs_x"] for c in cells], seed=320 + kp),
                "bypass_frac": summary_stats([c["planners"][p]["bypass_frac"] for c in cells], seed=340 + kp),
                "stagnation_frac": summary_stats([c["planners"][p]["stagnation_frac"] for c in cells], seed=360 + kp),
                "ms_per_step_batch": summary_stats([c["planners"][p]["ms_per_step_batch"] for c in cells], seed=400 + kp),
                "actual_flops_per_step": summary_stats([c["planners"][p]["actual_flops_per_step"] for c in cells], seed=410 + kp),
                "actual_macro_replans": summary_stats([c["planners"][p]["actual_macro_replans"] for c in cells], seed=420 + kp),
                "cl_track_err_replan_interp": summary_stats([c["planners"][p]["cl_track_err_replan_interp"] for c in cells], seed=450 + kp),
                "cl_track_err_full_delta": summary_stats([c["planners"][p]["cl_track_err_full_delta"] for c in cells], seed=460 + kp),
            }
        by_kappa[kstr] = kp_sum

    # Non-stitched full 3-criteria batteries for EVERY contrast
    contrasts = {
        "H5_Adaptive_ValGated_vs_FlatShort": _evaluate_non_stitched_contrast(raw_seeds, kappas, "Hier-ValGated", "Flat-Short", 8100),
        "H5_Adaptive_ValGated_vs_FlatLong": _evaluate_non_stitched_contrast(raw_seeds, kappas, "Hier-ValGated", "Flat-Long-EqualFLOPs", 8200),
        "H5_Forced_Forced2L_vs_FlatShort": _evaluate_non_stitched_contrast(raw_seeds, kappas, "Hier-Forced2L", "Flat-Short", 8300),
        "H5_Forced_Forced2L_vs_FlatLong": _evaluate_non_stitched_contrast(raw_seeds, kappas, "Hier-Forced2L", "Flat-Long-EqualFLOPs", 8400),
        "Ablation_Forced2L_vs_FullZMacro": _evaluate_non_stitched_contrast(raw_seeds, kappas, "Hier-Forced2L", "FullZMacro", 8500),
    }

    # 1. PRIMARY CONFIRMATORY FAMILY (m = 2, alpha = 0.01, single contrast Hier-ValGated vs Flat-Short)
    c_prim = contrasts["H5_Adaptive_ValGated_vs_FlatShort"]
    prim_raw_ps = [c_prim["slope_logk"]["p_raw_two_sided"], c_prim["k30_net_gain"]["p_raw_gt_15pp_one_sided"]]
    prim_holm_ps = holm_bonferroni(prim_raw_ps)
    c_prim["slope_logk"]["p_holm_primary_m2"] = prim_holm_ps[0]
    c_prim["k30_net_gain"]["p_holm_primary_m2"] = prim_holm_ps[1]

    # Joint non-stitched verdict for Primary [H5-Adaptive]
    c_prim["joint_verdict_alpha005_tost"] = bool(
        (prim_holm_ps[0] is not None and prim_holm_ps[0] < 0.01 and c_prim["slope_logk"]["mean"] > 0)
        and (prim_holm_ps[1] is not None and prim_holm_ps[1] < 0.01 and c_prim["k30_net_gain"]["ci98_t_lb_gt_15pp"])
        and bool(c_prim["k1_tost"]["pass_alpha_005"])
    )
    c_prim["joint_verdict_alpha001_tost"] = bool(
        (prim_holm_ps[0] is not None and prim_holm_ps[0] < 0.01 and c_prim["slope_logk"]["mean"] > 0)
        and (prim_holm_ps[1] is not None and prim_holm_ps[1] < 0.01 and c_prim["k30_net_gain"]["ci98_t_lb_gt_15pp"])
        and bool(c_prim["k1_tost"]["pass_alpha_001"])
    )

    # 2. SECONDARY / MECHANISTIC FAMILY (separate Holm m = 8, alpha = 0.01)
    # Open-loop k30 error diagnostic (using clipped diagnostic ONLY if any raw diverged, else raw!)
    ol_k30_raw_diffs = [
        (s["kappas"]["30"]["open_loop_audit"]["raw_macro_compounded_err"] - s["kappas"]["30"]["open_loop_audit"]["raw_flat_compounded_err"])
        for s in raw_seeds
        if (s["kappas"]["30"]["open_loop_audit"]["raw_macro_compounded_err"] is not None
            and s["kappas"]["30"]["open_loop_audit"]["raw_flat_compounded_err"] is not None)
    ]
    ol_k30_clip_diffs = np.asarray([
        (s["kappas"]["30"]["open_loop_audit"]["diagnostic_clipped_at_1e3"]["macro_err"]
         - s["kappas"]["30"]["open_loop_audit"]["diagnostic_clipped_at_1e3"]["flat_err"])
        for s in raw_seeds
    ], dtype=np.float64)
    ol_k30_arr = np.asarray(ol_k30_raw_diffs, dtype=np.float64) if len(ol_k30_raw_diffs) == len(raw_seeds) else ol_k30_clip_diffs
    ol_k30_source = "raw_unclamped" if len(ol_k30_raw_diffs) == len(raw_seeds) else "diagnostic_clipped_due_to_raw_divergence"
    p_ol_k30 = exact_sign_flip_p(ol_k30_arr, two_sided=True)

    sec_specs = [
        ("S1_ValGated_vs_FlatLong_slope", contrasts["H5_Adaptive_ValGated_vs_FlatLong"]["slope_logk"]["p_raw_two_sided"]),
        ("S2_ValGated_vs_FlatLong_k30_gt15pp", contrasts["H5_Adaptive_ValGated_vs_FlatLong"]["k30_net_gain"]["p_raw_gt_15pp_one_sided"]),
        ("S3_Forced2L_vs_FlatShort_slope", contrasts["H5_Forced_Forced2L_vs_FlatShort"]["slope_logk"]["p_raw_two_sided"]),
        ("S4_Forced2L_vs_FlatShort_k30_gt15pp", contrasts["H5_Forced_Forced2L_vs_FlatShort"]["k30_net_gain"]["p_raw_gt_15pp_one_sided"]),
        ("S5_Forced2L_vs_FlatLong_slope", contrasts["H5_Forced_Forced2L_vs_FlatLong"]["slope_logk"]["p_raw_two_sided"]),
        ("S6_Forced2L_vs_FlatLong_k30_gt15pp", contrasts["H5_Forced_Forced2L_vs_FlatLong"]["k30_net_gain"]["p_raw_gt_15pp_one_sided"]),
        ("S7_Forced2L_vs_FullZMacro_k30_vs0", contrasts["Ablation_Forced2L_vs_FullZMacro"]["k30_net_gain"]["p_raw_vs_0_two_sided"]),
        ("S8_A5_OpenLoop_k30_macro_vs_flat_err", p_ol_k30),
    ]
    sec_holm_ps = holm_bonferroni([p for _, p in sec_specs])
    secondary_holm = {
        name: {"p_raw": pr, "p_holm_secondary_m8": ph}
        for (name, pr), ph in zip(sec_specs, sec_holm_ps)
    }

    return {
        "by_kappa": by_kappa,
        "contrasts": contrasts,
        "primary_family_m2": {
            "contrast": "Hier-ValGated - Flat-Short",
            "P1_slope_logk": {"p_raw": prim_raw_ps[0], "p_holm": prim_holm_ps[0]},
            "P2_k30_gt_15pp": {"p_raw": prim_raw_ps[1], "p_holm": prim_holm_ps[1]},
            "P3_k1_tost_primary_paired_t": c_prim["k1_tost"],
            "joint_pass_alpha005_tost": c_prim["joint_verdict_alpha005_tost"],
            "joint_pass_alpha001_tost": c_prim["joint_verdict_alpha001_tost"],
        },
        "secondary_family_m8": secondary_holm,
        "open_loop_k30_test": {
            "source": ol_k30_source,
            "n_raw_finite_both": len(ol_k30_raw_diffs),
            "mean_macro_minus_flat": assert_finite_scalar(ol_k30_arr.mean(), "ol_mean"),
            "std": assert_finite_scalar(ol_k30_arr.std(ddof=1), "ol_std") if len(ol_k30_arr) > 1 else None,
            "p_raw": p_ol_k30,
            "p_holm_secondary_m8": secondary_holm["S8_A5_OpenLoop_k30_macro_vs_flat_err"]["p_holm_secondary_m8"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_mode", type=str, choices=["smoke", "formal"], default="formal")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--n_test", type=int, default=128)
    parser.add_argument("--enc_steps", type=int, default=600)
    parser.add_argument("--dyn_steps", type=int, default=700)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kappas = [1, 3, 10, 30]
    run_tag = "smoke_v5_dev_v2" if args.run_mode == "smoke" else "formal_v5_confirmatory_20261215"
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # Build & verify collision-free cryptographic RNG manifest BEFORE any GPU work!
    seed_manifest = build_and_verify_seed_manifest(run_tag=run_tag, n_seeds=args.seeds, kappas=kappas)
    power_mde = compute_a_priori_power_mde(n_seeds=args.seeds, m_primary=2, m_secondary=8, margin=0.03)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path.with_suffix(".manifest.json")
    prereg_manifest = {
        "experiment": "V5_timescale_multiplier_sweep_v2",
        "run_mode": args.run_mode,
        "run_tag": run_tag,
        "script_sha256": script_sha256,
        "kappas": kappas,
        "n_seeds": args.seeds,
        "n_test_episodes": args.n_test,
        "enc_steps": args.enc_steps,
        "dyn_steps": args.dyn_steps,
        "fixed_traj_len": 400,
        "fixed_n_tr_traj": 104,
        "fixed_n_val_traj": 28,
        "preregistered_primary_contrast": "Hier-ValGated vs Flat-Short ([H5-Adaptive])",
        "preregistered_primary_tost": "parametric_paired_t_tost (margin=+-0.03, alpha_primary=0.05, alpha_strict=0.01)",
        "a_priori_power_mde": power_mde,
        "seed_manifest": seed_manifest,
    }
    # Per-file OS-level exclusive creation on BOTH manifest and result paths (prevents overwriting pre-existing
    # manifest OR result files across formal and smoke runs; note: NOT a two-file atomic transaction—if a run
    # aborts mid-sweep, the pre-run manifest remains on disk while no result file is written).
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_path}")
    with open(manifest_path, "x", encoding="utf-8") as mf:
        mf.write(json.dumps(prereg_manifest, indent=2, allow_nan=False))

    t0_all = time.perf_counter()
    raw_seeds: List[Dict[str, Any]] = []

    print(
        f"[V5-v2] mode={args.run_mode} tag={run_tag} device={device} seeds={args.seeds} "
        f"n_test={args.n_test} enc={args.enc_steps} dyn={args.dyn_steps} "
        f"streams={seed_manifest['total_unique_streams']} (0 collisions)",
        flush=True,
    )
    for sid in range(args.seeds):
        t_s = time.perf_counter()
        seed_rec: Dict[str, Any] = {"seed_id": sid, "kappas": {}}
        for kp in kappas:
            cell = run_one_cell(
                sid, kp, seed_manifest["seeds"][sid], args.n_test, args.enc_steps, args.dyn_steps, device
            )
            seed_rec["kappas"][str(kp)] = cell
            p = cell["planners"]
            ol = cell["open_loop_audit"]
            r_str = f"{ol['raw_error_ratio_flat_over_macro']:.2f}x" if ol["raw_error_ratio_flat_over_macro"] is not None else "rawDIV"
            s_str = f"{ol['raw_self_error_ratio_low_over_macro']:.2f}x" if ol["raw_self_error_ratio_low_over_macro"] is not None else "rawDIV"
            print(
                f"  seed={sid:2d} k={kp:2d} | d1={cell['delta_1_unsupervised']:2d} gate={int(cell['val_gate_active'])} "
                f"R2(x/u)={cell['enc_diag']['enc_r2_x']:.3f}/{cell['enc_diag']['enc_r2_u']:.3f} | "
                f"Orc={p['Oracle-Ref']['success']:.3f} FSh={p['Flat-Short']['success']:.3f} "
                f"FLg={p['Flat-Long-EqualFLOPs']['success']:.3f} FZM={p['FullZMacro']['success']:.3f} "
                f"F2L={p['Hier-Forced2L']['success']:.3f} VG={p['Hier-ValGated']['success']:.3f} | "
                f"olR={r_str} (self={s_str}) byp(FSh/VG)={p['Flat-Short']['bypass_frac']:.2f}/{p['Hier-ValGated']['bypass_frac']:.2f}",
                flush=True,
            )
        raw_seeds.append(seed_rec)
        print(f"  [seed {sid} done in {time.perf_counter() - t_s:.1f}s]", flush=True)

    agg = aggregate_and_test(raw_seeds, kappas)
    elapsed_total = time.perf_counter() - t0_all

    out_obj = {
        "meta": {
            "experiment": "V5_timescale_multiplier_sweep_v2",
            "run_mode": args.run_mode,
            "run_tag": run_tag,
            "script_sha256": script_sha256,
            "manifest_file": str(manifest_path.name),
            "device": str(device),
            "torch_version": torch.__version__,
            "scipy_version": scipy.__version__,
            "n_seeds": args.seeds,
            "n_test_episodes": args.n_test,
            "kappas": kappas,
            "enc_steps": args.enc_steps,
            "dyn_steps": args.dyn_steps,
            "fixed_traj_len": 400,
            "elapsed_sec": assert_finite_scalar(elapsed_total, "elapsed_sec"),
        },
        "a_priori_power_mde": power_mde,
        "summary": agg["by_kappa"],
        "primary_family_m2": agg["primary_family_m2"],
        "secondary_family_m8": agg["secondary_family_m8"],
        "contrasts": agg["contrasts"],
        "open_loop_k30_test": agg["open_loop_k30_test"],
        "seed_manifest": seed_manifest,
        "raw_seeds": raw_seeds,
    }
    with open(out_path, "x", encoding="utf-8") as of:
        of.write(json.dumps(out_obj, indent=2, allow_nan=False))
    print(f"\n[V5-v2 DONE in {elapsed_total:.1f}s] Saved to {out_path}", flush=True)

    print("\n=== V5-v2 SUMMARY BY KAPPA ===")
    for kp in kappas:
        s = agg["by_kappa"][str(kp)]
        pl = s["planners"]
        r_m = s["raw_error_ratio_flat_over_macro"]["mean"]
        r_disp = f"{r_m:.2f}x" if r_m is not None else "n/a"
        print(
            f"  k={kp:2d} (d1={s['delta_1_unsupervised']['mean']:.1f}, gate={s['val_gate_active_rate']:.2f}) | "
            f"Orc={pl['Oracle-Ref']['success']['mean']:.3f} | "
            f"FSh={pl['Flat-Short']['success']['mean']:.3f} | "
            f"FLg={pl['Flat-Long-EqualFLOPs']['success']['mean']:.3f} | "
            f"FZM={pl['FullZMacro']['success']['mean']:.3f} | "
            f"F2L={pl['Hier-Forced2L']['success']['mean']:.3f} | "
            f"VG={pl['Hier-ValGated']['success']['mean']:.3f} | "
            f"rawOL={r_disp}"
        )


if __name__ == "__main__":
    main()
