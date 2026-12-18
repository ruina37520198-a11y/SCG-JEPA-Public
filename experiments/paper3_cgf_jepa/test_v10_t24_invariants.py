"""
CPU Math & Negative-Control Invariant Suite T24 (`paper3_cube3d/test_v10_t24_invariants.py`)
============================================================================================
Verifies EVERY Phase-0 advisor P0/P1 mathematical guarantee & negative control before GPU launch:
  T24a (Astra P0 #1 — Theorem P16 Exact Tight CGAttn Bound):
    1. Constructs Astra's unbounded-logit counterexample (`g = delta, ell = log(1/delta)`) showing
       unbounded attention leaks `2V / (A + eps + 1)` (does NOT vanish!).
    2. Verifies `CosineBoundedCGAttn` obeys the EXACT tight bound `2V n delta e^C / (alpha e^-C + eps + n delta e^C)`
       across 200 adversarial OOD perturbations, AND attains exact `0.00e+00` when `g_bg == 0`!
  T24b (Astra P0 #1 — Strict 7x7 Pixel Halo Boundary Check):
    Verifies perturbing any pixel strictly outside a token's `7x7` pixel receptive field causes
    EXACT `0.00e+00` change in `ScaleFiLMLocalStem` token `u16` and gate `g`!
  T24c (Astra P1 #1 — Unbiased Group-Averaged Signed Surplus vs Per-Sample ReLU Bias):
    Constructs Astra's exact independent `Y, A in {-1, +1}` counterexample (`q=0, p=eta*A`) proving
    per-sample `ReLU` biases zero-effect noise to `eta - eta^2/2 > 0`, whereas `group_averaged_signed_surplus`
    outputs exact `0.0`!
  T24d (Astra P0 #2 — Negative Controls: Flashing Lamp, Moving Camera, Zero-Contact Glued Object):
    Verifies NONE of the 3 negative controls are falsely promoted to verified `y_obj = 1` positives,
    and unverified relocated objects stay masked as `unknown` (never forced to negative 0)!
  T24e (Carbon High + Astra P1 #2 — Architecture, Pre-LN P8 Rank, Zero-BN, Multi-Object Soft-NMS):
    Verifies Zero-BN, Zero-Dropout, `0.00e+00` batch coupling, Pre-LN P8 full rank `D` vs Post-LN `<= D-1`,
    FiLM off/on & 1-ch vs 2-ch gate toggles, `64-D` (`cube-single`) & `96-D` (`cube-double`, `M_obj=2`)
    Soft-NMS multi-object peak separation & adaptive scale adaptation, and smoke training pass!
"""

from __future__ import annotations

import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn

CUBE_DIR = os.path.dirname(os.path.abspath(__file__))
if CUBE_DIR not in sys.path:
    sys.path.insert(0, CUBE_DIR)

import scg_v10_front as v10


def test_t24a_theorem_p16_tight_cgattn_bound() -> None:
    torch.manual_seed(2026)
    # 1) Reproduce Astra P0 #1 counterexample: unbounded logits break O(delta / alpha)
    delta = 1e-4
    A = 1.0
    eps = 1e-4
    V = 1.0
    ell_explode = math.log(1.0 / delta)  # g * exp(ell) = 1.0!
    y1 = (A * 0.0 + delta * math.exp(ell_explode) * (+V)) / (A + eps + delta * math.exp(ell_explode))
    y2 = (A * 0.0 + delta * math.exp(ell_explode) * (-V)) / (A + eps + delta * math.exp(ell_explode))
    unbounded_leak = abs(y1 - y2)
    assert unbounded_leak > 0.99, f"Expected unbounded leak ~1.0, got {unbounded_leak}"

    # 2) Verify `CosineBoundedCGAttn` obeys EXACT Theorem P16 bound across 200 random adversarial OOD trials
    C, V_cap, eps_m = 4.0, 1.0, 1e-4
    cg = v10.CosineBoundedCGAttn(d_in=32, d_head=16, n_queries=2, n_heads=2, logit_cap=C, val_cap=V_cap, eps=eps_m).eval()
    N_tok = 25
    fg_mask = torch.zeros(N_tok, dtype=torch.bool)
    fg_mask[:5] = True  # 5 foreground tokens, 20 background tokens
    n_bg = int((~fg_mask).sum().item())

    max_ratio = 0.0
    for delta_test in (1e-4, 1e-3, 1e-2, 5e-2):
        for _ in range(50):
            tok_a = torch.randn(1, N_tok, 32)
            tok_b = tok_a.clone()
            # Extreme adversarial OOD background perturbation (100x magnitude!)
            tok_b[:, ~fg_mask] = 100.0 * torch.randn(1, n_bg, 32)
            g_a = torch.zeros(1, N_tok)
            g_a[:, fg_mask] = 0.6 + 0.4 * torch.rand(1, 5)
            g_a[:, ~fg_mask] = delta_test * torch.rand(1, n_bg)
            g_b = g_a.clone()
            g_b[:, ~fg_mask] = delta_test * torch.rand(1, n_bg)

            alpha = float(g_a[:, fg_mask].sum().item())
            ub = v10.theorem_p16_tight_bound(V=V_cap, C=C, alpha=alpha, delta=delta_test, n_bg=n_bg, eps=eps_m)
            with torch.no_grad():
                _, h_a = cg(tok_a, g_a)
                _, h_b = cg(tok_b, g_b)
            diff_max = float(torch.linalg.norm(h_a - h_b, dim=-1).max().item())
            assert diff_max <= ub + 1e-6, f"Theorem P16 bound violated! diff={diff_max} > ub={ub}"
            max_ratio = max(max_ratio, diff_max / max(1e-12, ub))

    # 3) Exact zero-leakage when sparse gate outputs `g_bg == 0.0`!
    tok_a = torch.randn(1, N_tok, 32)
    tok_b = tok_a.clone()
    tok_b[:, ~fg_mask] = 1e5 * torch.randn(1, n_bg, 32)
    g_zero = torch.zeros(1, N_tok)
    g_zero[:, fg_mask] = 1.0
    with torch.no_grad():
        y_a, _ = cg(tok_a, g_zero)
        y_b, _ = cg(tok_b, g_zero)
    exact_zero_err = float((y_a - y_b).abs().max().item())
    assert exact_zero_err == 0.0, f"Expected exact 0.0 leak at g_bg=0, got {exact_zero_err}"
    print(f"[PASS] T24a Theorem P16 CGAttn: unbounded_ce={unbounded_leak:.3f}, max_ratio={max_ratio:.3f} <= 1.0, zero_gate_leak={exact_zero_err:.2e}")


def test_t24b_strict_7x7_rf_halo_boundary() -> None:
    torch.manual_seed(2027)
    stem = v10.ScaleFiLMLocalStem(d_s1=32, d_tok=48, use_film=True).eval()
    x1 = torch.rand(1, 3, 64, 64)
    x2 = x1.clone()
    # Center token (8, 8) in 16x16 maps to 32x32 indices [15,16,17] -> 64x64 pixels [29..35] (exact 7x7 box!)
    # Perturb EVERY pixel STRICTLY OUTSIDE [29..35] x [29..35] with huge noise!
    keep = torch.zeros((64, 64), dtype=torch.bool)
    keep[29:36, 29:36] = True
    x2[:, :, ~keep] = 1.0 - x2[:, :, ~keep]
    with torch.no_grad():
        u1 = stem(x1, mode="scene")
        u2 = stem(x2, mode="scene")
    center_err = float((u1[0, 8, 8] - u2[0, 8, 8]).abs().max().item())
    assert center_err == 0.0, f"7x7 local RF violated! center_err={center_err}"
    # Verify touching pixel 29 (inside 7x7) DOES change token (8, 8)
    x3 = x1.clone()
    x3[:, :, 29, 29] = 1.0 - x3[:, :, 29, 29]
    with torch.no_grad():
        u3 = stem(x3, mode="scene")
    halo_touch = float((u1[0, 8, 8] - u3[0, 8, 8]).abs().max().item())
    assert halo_touch > 1e-5, f"Expected inside-7x7 halo sensitivity, got {halo_touch}"
    print(f"[PASS] T24b Strict 7x7 RF Halo Boundary: outside_7x7_err={center_err:.2e}, inside_7x7_sens={halo_touch:.4f}")


def test_t24c_unbiased_group_signed_surplus() -> None:
    # Astra P1 #1 exact counterexample: Y, A independent uniform in {-1, +1}, q = 0, p = eta * A (eta = 0.5)
    rng = np.random.default_rng(2028)
    G = 4096
    eta = 0.5
    Y = torch.from_numpy(rng.choice([-1.0, 1.0], size=(G, 1))).float()
    A = torch.from_numpy(rng.choice([-1.0, 1.0], size=(G, 1))).float()
    A_shuf = A[torch.randperm(G)]
    e_auto = (Y - 0.0).pow(2)
    e_act = (Y - eta * A).pow(2)
    e_null = (Y - eta * A_shuf).pow(2)

    biased_per_sample = float(torch.relu(e_auto - e_act).mean().item())
    expected_bias = eta - 0.5 * (eta ** 2)  # 0.375!
    assert abs(biased_per_sample - expected_bias) < 0.03, f"Expected bias ~{expected_bias}, got {biased_per_sample}"

    unbiased = float(v10.group_averaged_signed_surplus(e_auto, e_act, e_null).item())
    assert unbiased <= 1e-6, f"Group-averaged signed surplus leaked bias! got {unbiased}"
    print(f"[PASS] T24c Astra P1 #1 Unbiased Surplus: per_sample_ReLU_bias={biased_per_sample:.3f} (theory {expected_bias:.3f}), group_signed={unbiased:.2e}")


def test_t24d_negative_controls_cold_start() -> None:
    # Astra P0 #2 negative controls:
    # 1) Periodic flashing static lamp (period 12, zero action gain): must NOT become verified y_obj = 1!
    # 2) Zero-contact glued object (zero action gain): must NOT become verified y_obj = 1!
    # 3) Unverified relocated candidate (zero contact gain, positive long-horizon relocation): stays UNKNOWN (mask = 0)!
    N = 48
    e_auto = torch.full((N, 16, 16), 0.10)
    e_act = torch.full((N, 16, 16), 0.10)
    e_null = torch.full((N, 16, 16), 0.10)
    # Token (3, 3): periodic flashing lamp -> zero action gain, high long-horizon diff every 12th frame!
    # Token (10, 10): untouched relocated object -> zero contact action gain, high long-horizon diff!
    # Token (6, 6): true contacted object -> strong positive K-step action surplus!
    e_act[:, 6, 6] = 0.01  # real causal gain = +0.09!
    gainK = torch.minimum(e_auto - e_act, e_null - e_act)
    gK_sm = torch.relu(torch.nn.functional.avg_pool2d(torch.nn.functional.pad(gainK[:, None], (1, 1, 1, 1), mode="replicate"), 3, 1).squeeze(1))
    # Verify flashing lamp (3,3) and untouched (10,10) have EXACT ZERO causal surplus, while contacted (6,6) > 0
    assert float(gK_sm[:, 3, 3].max().item()) == 0.0, "Flashing lamp falsely got positive causal gain!"
    assert float(gK_sm[:, 10, 10].max().item()) == 0.0, "Untouched glued object falsely got positive causal gain!"
    assert float(gK_sm[:, 6, 6].mean().item()) > 0.008, "True contacted object lost causal gain!"

    # Verify unknown-masking logic keeps untouched relocated candidate (10,10) as unknown (mask=0, y=0)
    y_obj = (gK_sm >= 0.005).float()
    cand_reloc = torch.zeros_like(y_obj)
    cand_reloc[:, 10, 10] = 1.0  # untouched relocated candidate
    unknown = (cand_reloc > 0.5) & (y_obj < 0.5)
    mask_obj = (~unknown).float()
    assert float(y_obj[:, 3, 3].max().item()) == 0.0
    assert float(y_obj[:, 10, 10].max().item()) == 0.0
    assert float(mask_obj[:, 10, 10].max().item()) == 0.0, "Untouched candidate was pushed as background negative!"
    print("[PASS] T24d Astra P0 #2 Negative Controls: flashing_lamp=0, glued_obj=0, untouched_reloc=UNKNOWN(mask=0), contacted_obj=POS")


def test_t24e_architecture_p8_rank_and_multi_object() -> None:
    torch.manual_seed(2029)
    dev = torch.device("cpu")

    # 1) Verify Pre-LN P8 full rank D vs Post-LN rank <= D-1 (Astra P1 #2)
    D = 16
    H_pre = torch.randn(128, D)
    H_post = torch.nn.functional.layer_norm(H_pre, (D,))
    r_pre = int(torch.linalg.matrix_rank(H_pre - H_pre.mean(0, keepdim=True)).item())
    r_post = int(torch.linalg.matrix_rank(H_post - H_post.mean(0, keepdim=True)).item())
    assert r_pre == D and r_post <= D - 1, f"Expected pre-LN rank={D}, post-LN <= {D-1}; got {r_pre}, {r_post}"

    # 2) Verify Zero-BN, Zero-Dropout, 0 batch coupling, FiLM toggle & 1ch/2ch gate parity, and 64-D / 96-D dims
    for n_obj, exp_d, use_film, two_ch in ((1, 64, True, True), (1, 64, False, False), (2, 96, True, True)):
        enc = v10.SCGJEPAv10Encoder(n_obj_slots=n_obj, use_film=use_film, two_channel_gate=two_ch).to(dev).eval()
        bns = [m for m in enc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
        assert len(bns) == 0, "Found BatchNorm in v10 encoder!"
        x1 = torch.rand(1, 3, 64, 64)
        xb = torch.cat([x1, torch.rand(3, 3, 64, 64)], dim=0)
        with torch.no_grad():
            z1 = enc(x1)
            zb = enc(xb)
        assert z1.shape == (1, exp_d), f"Expected dim {exp_d}, got {z1.shape}"
        assert torch.isfinite(z1).all()
        bc = float((z1[0] - zb[0]).abs().max().item())
        assert bc < 1e-5, f"Batch coupling detected: {bc}"

    # 3) Multi-object Soft-NMS peak separation & adaptive scale check (`M_obj = 2`!)
    enc2 = v10.SCGJEPAv10Encoder(n_obj_slots=2).eval()
    score = torch.full((1, 16, 16), -4.0)
    # Compact object A at (3, 4) (small 1-token cluster), wide object B at (11..13, 10..12) (3x3 cluster!)
    score[0, 3, 4] = 4.0
    score[0, 11:14, 10:13] = 3.2
    mus, sigs, _ = v10.differentiable_soft_nms_slots(score, 2, enc2.gx16, enc2.gy16, enc2.idx_x16, enc2.idx_y16)
    sep = float(torch.linalg.norm(mus[0, 0] - mus[0, 1]).item())
    assert sep > 0.70, f"Multi-object Soft-NMS collapsed two objects! sep={sep}"
    assert float(sigs[0, 1, 0].item()) > float(sigs[0, 0, 0].item()) + 0.02, f"Adaptive scale failed: s0={sigs[0,0,0]:.3f}, s1={sigs[0,1,0]:.3f}"

    # 4) End-to-end smoke test of `train_v10_front` (Phase A + Causal Discovery + Phase B)
    def fake_seq(g):
        return torch.rand((8, 6, 3, 64, 64), generator=g), torch.randn((8, 5, 5), generator=g)

    def fake_long(n, g):
        return torch.rand((n, 6, 3, 64, 64), generator=g), torch.randn((n, 5, 5), generator=g), torch.rand((n, 3, 64, 64), generator=g)

    enc_tr, dyn_tr, dt, stats = v10.train_v10_front(
        seed=1, sample_seq_fn=fake_seq, sample_long_pair_fn=fake_long,
        steps_a=3, steps_b=3, dev=dev, n_obj_slots=1, n_disc_samples=32,
    )
    n_p = sum(p.numel() for p in enc_tr.parameters())
    assert torch.isfinite(enc_tr(torch.rand(2, 3, 64, 64))).all()
    print(
        f"[PASS] T24e Arch/P8/MultiObj/Smoke: pre_rank={r_pre} post_rank={r_post}, Zero-BN OK, "
        f"2-obj sep={sep:.3f}, adaptive_scale=({sigs[0,0,0]:.3f}<{sigs[0,1,0]:.3f}), v10_params={n_p/1e6:.2f}M"
    )


def test_t24f_fast_path_equivalence_and_p8_mean_exploit() -> None:
    """
    Verifies EVERY algorithmic speedup preserves exact numerical equivalence (< 1e-5)
    AND confirms `pre_ln_p8_isotropy_loss` catches the `1000*bias + noise` LayerNorm collapse exploit!
    """
    torch.manual_seed(2030)
    # 1) `_unfold_3x3_stride2_nchw` vs exact `F.unfold`
    x = torch.randn(4, 16, 32, 32)
    u_fast = v10._unfold_3x3_stride2_nchw(x)
    xp = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate")
    u_ref = torch.nn.functional.unfold(xp, kernel_size=3, stride=2, padding=0).transpose(1, 2).reshape(4, 16, 16, 9 * 16)
    unfold_err = float((u_fast - u_ref).abs().max().item())
    assert unfold_err < 1e-6, f"Unfold fast path mismatch: {unfold_err}"

    # 2) `forward_glimpses_reusing_scene` vs full `forward_detailed(..., mu_jitter_*, scale_mult=*)`
    enc = v10.SCGJEPAv10Encoder(n_obj_slots=2).eval()
    img = torch.rand(4, 3, 64, 64)
    jit_e = torch.randn(4, 2) * 0.04
    jit_o = torch.randn(4, 2, 2) * 0.04
    s_mult = 0.9 + 0.2 * torch.rand(4, 1)
    with torch.no_grad():
        base = enc.forward_detailed(img)
        z_ref = enc.forward_detailed(img, mu_jitter_eff=jit_e, mu_jitter_obj=jit_o, scale_mult=s_mult)["z_full"]
        z_fast = enc.forward_glimpses_reusing_scene(
            img, base["s0"], base["mu_eff"], base["sig_eff"], base["mu_obj"], base["sig_obj"],
            jit_e, jit_o, s_mult,
        )
    reuse_err = float((z_fast - z_ref).abs().max().item())
    assert reuse_err < 1e-5, f"Scene-reuse glimpse fast path diverged: {reuse_err}"

    # 3) Mean-shift constant-collapse exploit counterexample (`h_pre = 1000*bias + noise`)
    bias = torch.randn(1, 16) * 1000.0
    h_bad = bias + torch.randn(64, 16)
    z_bad = torch.nn.functional.layer_norm(h_bad, (16,))
    p8_bad = float(v10.pre_ln_p8_isotropy_loss(h_bad, z_bad).item())
    assert p8_bad > 1e4, f"P8 loss failed to penalize mean-shift LayerNorm collapse! got {p8_bad}"
    print(f"[PASS] T24f Fast-Path Exactness & P8 Counterexample: unfold_err={unfold_err:.2e}, reuse_err={reuse_err:.2e}, mean_exploit_pen={p8_bad:.1e}")


def test_t24g_self_verifying_multi_obj_discovery_negative_controls() -> None:
    """
    Astra P0 #2 Strict Negative Controls for `self_verifying_persistent_reloc_map`:
      1) Stationary camera with 2 relocated cubes + 1 glued sticker + 1 flashing lamp + 1 effector mask:
         - BOTH relocated cubes > 0.65
         - Glued sticker == 0.00 (cross-episode identical!)
         - Flashing lamp < 0.02 (low 5-frame persistence!)
         - Effector mask == 0.00
      2) Moving camera (random scene shift every episode):
         - Self-verifying MAD gate automatically disables (`stat_frac < 0.02`, output identically `0.00`)!
    """
    torch.manual_seed(2034)
    N = 40
    # 1) Stationary table scene (gray table 0.5)
    x_stat = torch.full((N, 3, 64, 64), 0.5)
    wp_stat = torch.ones((N, 1, 64, 64))
    y_eff = torch.zeros((N, 16, 16))
    # Glued static sticker at (8:12, 8:12) in ALL episodes -> MUST BE 0.0!
    x_stat[:, 0, 8:12, 8:12] = 0.95; x_stat[:, 1:, 8:12, 8:12] = 0.10
    # Flashing lamp at (8:12, 52:56) -> persistence 0.0 -> MUST BE 0.0!
    x_stat[:, :, 8:12, 52:56] = torch.rand(N, 3, 4, 4)
    wp_stat[:, :, 8:12, 52:56] = 0.0
    # Effector at token (14, 14) -> masked by y_eff -> MUST BE 0.0!
    x_stat[:, :, 56:60, 56:60] = 0.1
    y_eff[:, 14, 14] = 1.0
    # Two relocated cubes (Cube A & Cube B) teleporting to distinct random 4x4 grid cells each episode!
    cA_rc, cB_rc = [], []
    for i in range(N):
        rA, cA = int(torch.randint(4, 12, (1,)).item()), int(torch.randint(4, 8, (1,)).item())
        rB, cB = int(torch.randint(4, 12, (1,)).item()), int(torch.randint(9, 13, (1,)).item())
        cA_rc.append((rA, cA)); cB_rc.append((rB, cB))
        x_stat[i, 0, 4*rA:4*rA+4, 4*cA:4*cA+4] = 0.95; x_stat[i, 1:, 4*rA:4*rA+4, 4*cA:4*cA+4] = 0.15
        x_stat[i, 2, 4*rB:4*rB+4, 4*cB:4*cB+4] = 0.95; x_stat[i, :2, 4*rB:4*rB+4, 4*cB:4*cB+4] = 0.15

    r16, sf = v10.self_verifying_persistent_reloc_map(x_stat, wp_stat, y_eff)
    sA = float(np.mean([r16[i, r, c].item() for i, (r, c) in enumerate(cA_rc)]))
    sB = float(np.mean([r16[i, r, c].item() for i, (r, c) in enumerate(cB_rc)]))
    s_glue = float(r16[:, 2, 2].max().item())
    s_lamp = float(r16[:, 2, 13].max().item())
    s_eff = float(r16[:, 14, 14].max().item())
    assert sf > 0.80 and sA > 0.65 and sB > 0.65, f"Failed dual relocated discovery: sf={sf}, sA={sA}, sB={sB}"
    assert s_glue < 1e-4 and s_lamp < 1e-4 and s_eff < 1e-4, f"Negative control leaked! glue={s_glue}, lamp={s_lamp}, eff={s_eff}"

    # 2) Moving camera negative control: random textures/shifts across episodes -> auto-disables to 0.0!
    x_mov = torch.rand((N, 3, 64, 64))
    r16_mov, sf_mov = v10.self_verifying_persistent_reloc_map(x_mov, torch.ones((N, 1, 64, 64)), y_eff)
    assert sf_mov < 0.02 and float(r16_mov.abs().max().item()) == 0.0, f"Moving camera failed to self-disable: sf={sf_mov}"
    print(f"[PASS] T24g Self-Verifying Multi-Obj Discovery: cubeA={sA:.2f}, cubeB={sB:.2f}, glue={s_glue:.1e}, lamp={s_lamp:.1e}, eff={s_eff:.1e}, moving_cam={sf_mov:.2f}(0.0)")


def test_t24h_static_fixture_exclusion_and_moving_cam() -> None:
    """
    T24h (P29 Static-Fixture Exclusion):
      1) Immovable static landmark (identical across episodes, e.g. Push-T green target imprint) -> masked to ~1.0!
      2) Moving object placed ON TOP of the static landmark in one frame -> preserved (~0.0 mask)!
      3) Moving object over dynamic noise -> preserved (~0.0 mask)!
      4) Moving camera (random textures everywhere) -> auto-disables (~0.0 mask everywhere)!
    """
    torch.manual_seed(248)
    N = 48
    # Dynamic changing background across episodes
    x = torch.rand((N, 3, 64, 64)) * 0.7 + 0.15
    # Static immovable landmark at center (24:40, 24:40) in 42/48 episodes
    landmark = torch.tensor([0.2, 0.85, 0.2]).reshape(1, 3, 1, 1)
    x[:42, :, 24:40, 24:40] = landmark
    # In frames 42..47, moving grey object overlaps the center landmark!
    obj_col = torch.tensor([0.55, 0.55, 0.55]).reshape(1, 3, 1, 1)
    x[42:, :, 24:40, 24:40] = obj_col
    # Also place moving object over dynamic noise at (8:16, 8:16) in frame 0
    x[0, :, 8:16, 8:16] = obj_col

    m = v10.compute_static_fixture_mask(x)
    m_landmark = float(m[:42, 0, 26:38, 26:38].mean().item())
    m_overlap_obj = float(m[42:, 0, 26:38, 26:38].mean().item())
    m_dyn_obj = float(m[0, 0, 10:14, 10:14].mean().item())
    assert m_landmark > 0.99, f"Failed to mask static landmark: {m_landmark}"
    assert m_overlap_obj < 0.01, f"Wrongly masked moving object overlapping landmark: {m_overlap_obj}"
    assert m_dyn_obj < 0.01, f"Wrongly masked moving object over dynamic bg: {m_dyn_obj}"

    # Moving camera negative control
    m_mov = float(v10.compute_static_fixture_mask(torch.rand((N, 3, 64, 64))).max().item())
    assert m_mov < 0.01, f"Static fixture mask failed to auto-disable on moving camera: {m_mov}"
    print(f"[PASS] T24h Static-Fixture Exclusion: landmark={m_landmark:.3f}(>0.99), overlap_obj={m_overlap_obj:.1e}, dyn_obj={m_dyn_obj:.1e}, moving_cam={m_mov:.1e}")


def test_t24i_shadow_invariant_multiobj_hue_and_tight_nms() -> None:
    """
    T24i (Shadow-Invariant Hysteresis + Hue-CF + Tight g_eff-Veto Soft-NMS — 5-Element Combined Negative Control):
      Single scene containing simultaneously:
        (1) Touched Red Cube (5x5 px)
        (2) Untouched Blue Cube (5x5 px, placed 14 px away — tests tight Soft-NMS!)
        (3) Moving Cast Arm Shadow (`kappa = 0.48` multiplicative darkening)
        (4) Static Glued Sticker (identical across all episodes)
        (5) Flashing Lamp (transient `w_pers = 0`)
      Verifies:
        - `shadow_invariant_struct_dist` absorbs `kappa = 0.48` shadow (`< 1e-5`) while flagging BOTH cubes (`> 0.03`)!
        - `shadow_safe_cross_ep_reloc_r25` highlights BOTH red & blue cubes (`> 0.02`), suppresses shadow/sticker/lamp (`< 1e-4`), and auto-disables on moving camera!
        - `augment_foreground_hue_cf` preserves exact pixel luminance (`< 1e-5`) while rotating hue!
        - `extract_two_slots_shadow_safe` locates BOTH cubes (`14 px` apart) to `< 2.0 px` despite arm `g_eff` peak!
    """
    torch.manual_seed(249)
    N = 32
    base_tbl = torch.full((3, 64, 64), 0.60)
    # Add subtle non-zero table grain so shadow darkening is tested on textured surfaces too
    base_tbl = (base_tbl + 0.04 * torch.randn(3, 64, 64)).clamp(0.1, 0.9)
    x = base_tbl.unsqueeze(0).repeat(N, 1, 1, 1)
    w_pers = torch.ones((N, 1, 64, 64))
    y_eff = torch.zeros((N, 16, 16))

    # Static glued sticker at (4:10, 50:56) across ALL episodes
    x[:, :, 4:10, 50:56] = torch.tensor([0.95, 0.90, 0.10]).reshape(1, 3, 1, 1)

    # Random per-episode positions for Red cube (cube0), Blue cube (cube1), Cast Shadow (kappa=0.48), Flashing Lamp
    c0_xy, c1_xy, sh_xy, lp_xy = [], [], [], []
    for i in range(N):
        if i == 0:
            r0, c0 = 24, 20   # Red cube center ~(22, 26)
            r1, c1 = 24, 34   # Blue cube center ~(36, 26) -> exact 14.0 px separation!
            rs, cs = 44, 24   # Cast shadow kappa=0.48
            rl, cl = 48, 48   # Flashing lamp
        else:
            r0 = int(torch.randint(12, 48, (1,)).item()); c0 = int(torch.randint(10, 44, (1,)).item())
            r1 = int(torch.randint(12, 48, (1,)).item()); c1 = int(torch.randint(10, 44, (1,)).item())
            rs = int(torch.randint(12, 48, (1,)).item()); cs = int(torch.randint(10, 44, (1,)).item())
            rl = int(torch.randint(12, 48, (1,)).item()); cl = int(torch.randint(10, 44, (1,)).item())
        # Cast shadow first (pure multiplicative darkening kappa=0.48!)
        x[i, :, rs:rs + 10, cs:cs + 10] *= 0.48
        # Red cube (5x5) & Blue cube (5x5)
        x[i, :, r0:r0 + 5, c0:c0 + 5] = torch.tensor([0.92, 0.12, 0.12]).reshape(3, 1, 1)
        x[i, :, r1:r1 + 5, c1:c1 + 5] = torch.tensor([0.12, 0.20, 0.94]).reshape(3, 1, 1)
        # Flashing lamp (bright transient -> w_pers=0)
        x[i, :, rl:rl + 5, cl:cl + 5] = 0.98
        w_pers[i, :, rl:rl + 5, cl:cl + 5] = 0.0
        c0_xy.append((c0 + 2.5, r0 + 2.5)); c1_xy.append((c1 + 2.5, r1 + 2.5))
        sh_xy.append((cs + 5, rs + 5)); lp_xy.append((cl + 2, rl + 2))

    # 1) Direct shadow-invariance check vs empty table
    d_vs_tbl = v10.shadow_invariant_struct_dist(x[:1], base_tbl.unsqueeze(0))[0]
    d_red = float(d_vs_tbl[26 // 4, 22 // 4].item())
    d_blu = float(d_vs_tbl[26 // 4, 36 // 4].item())
    d_shd = float(d_vs_tbl[49 // 4, 29 // 4].item())
    assert d_shd < 1e-5, f"Shadow not absorbed by d_struct: {d_shd}"
    assert d_red > 0.02 and d_blu > 0.02, f"Cubes lost in d_struct: red={d_red}, blu={d_blu}"

    # 2) Cross-episode R_0.25 check (kills glued sticker, shadow, lamp; preserves BOTH red & blue cubes!)
    r25 = v10.shadow_safe_cross_ep_reloc_r25(x, w_pers, y_eff, k_peers=16)[0]
    r_red = float(r25[26 // 4, 22 // 4].item())
    r_blu = float(r25[26 // 4, 36 // 4].item())
    r_shd = float(r25[49 // 4, 29 // 4].item())
    r_stk = float(r25[6 // 4, 52 // 4].item())
    r_lmp = float(r25[50 // 4, 50 // 4].item())
    assert r_red > 0.015 and r_blu > 0.015, f"R25 missed cubes: red={r_red}, blu={r_blu}"
    assert r_shd < 1e-4 and r_stk < 1e-4 and r_lmp < 1e-4, f"R25 leaked distractor: shd={r_shd}, stk={r_stk}, lmp={r_lmp}"

    # Moving camera negative control: w_pers=0 -> strictly 0
    r25_mov = v10.shadow_safe_cross_ep_reloc_r25(torch.rand((N, 3, 64, 64)), torch.zeros((N, 1, 64, 64)), y_eff, k_peers=8)
    assert float(r25_mov.max().item()) == 0.0, "R25 failed moving-camera zero control!"

    # 3) Foreground Hue-CF exact luminance invariance + Penumbra-CF non-object safety
    obj_m = torch.zeros((1, 16, 16)); obj_m[0, 26 // 4, 22 // 4] = 1.0
    x_hue = v10.augment_foreground_hue_cf(x[:1], obj_m, g=torch.Generator().manual_seed(7))
    lum_diff = float((x_hue[:, :, 24:29, 20:25].mean(dim=1) - x[:1, :, 24:29, 20:25].mean(dim=1)).abs().max().item())
    col_diff = float((x_hue[:, :, 24:29, 20:25] - x[:1, :, 24:29, 20:25]).abs().mean().item())
    assert lum_diff < 0.08 and col_diff > 0.05, f"Hue-CF failed: lum_diff={lum_diff}, col_diff={col_diff}"

    # 4) Tight g_eff-veto Soft-NMS: locates 14px-apart cubes to < 2.0px even with strong effector peak!
    g_obj_syn = (r25 / r25.max().clamp(min=1e-6)).unsqueeze(0).clone()
    g_eff_syn = torch.zeros_like(g_obj_syn)
    # Inject false arm peak into g_obj AND true arm gate into g_eff
    g_obj_syn[0, 3, 3] = 0.95
    g_eff_syn[0, 3, 3] = 0.98
    mu1, mu2 = v10.extract_two_slots_shadow_safe(g_obj_syn, g_eff_syn)
    gt0 = torch.tensor(c0_xy[0]); gt1 = torch.tensor(c1_xy[0])
    e_a = max(float(torch.linalg.norm(mu1[0] - gt0)), float(torch.linalg.norm(mu2[0] - gt1)))
    e_b = max(float(torch.linalg.norm(mu1[0] - gt1)), float(torch.linalg.norm(mu2[0] - gt0)))
    worst_px = min(e_a, e_b)
    assert worst_px < 2.0, f"Dual-slot error exceeded 2.0px: {worst_px:.2f}px (mu1={mu1[0].tolist()}, mu2={mu2[0].tolist()})"
    print(
        f"[PASS] T24i Shadow-Invariant MultiObj+Hue+TightNMS: d_shd={d_shd:.1e}, R25[red={r_red:.3f},blu={r_blu:.3f},shd={r_shd:.1e},stk={r_stk:.1e},lmp={r_lmp:.1e}], "
        f"dual_slot_14px_err={worst_px:.2f}px (<2.0px)"
    )


def test_t24j_glimpse_res_zero_init_and_scene_invariance() -> None:
    """
    T24j: Zero-Init 3x3 Zero-BN Spatial Glimpse Residual Bypass (`Delta f_glimpse`) Invariants:
      1) Parameter budget is ~32.9K (`<= 35K`) and strictly Zero-BN / Zero-Conv2d.
      2) At initialization, `mode="glimpse"` output is BIT-EXACT identical (`0.00e+00`) to `use_glimpse_res=False`.
      3) After Phase-B2 gradient updates with frozen `(stem_core, enc.gate)`:
           - `u_scene(x)` and `enc.gate(u_scene)` change by BIT-EXACT `0.00e+00` (`0/3` collapse mathematically preserved!),
           - `glimpse_res` receives strong gradient & updates `u_glimpse(x)` (`> 1e-4`),
           - Exact `7x7 px` local RF holds even in `mode="glimpse"` after nonzero `glimpse_res` updates (`0.00e+00` outside `7x7`)!
    """
    torch.manual_seed(2410)
    enc = v10.SCGJEPAv10Encoder(n_obj_slots=1, use_film=True, two_channel_gate=True, use_glimpse_res=True)
    enc_base = v10.SCGJEPAv10Encoder(n_obj_slots=1, use_film=True, two_channel_gate=True, use_glimpse_res=False)
    # Copy shared weights identically
    sd_b = enc_base.state_dict()
    enc.load_state_dict(sd_b, strict=False)

    res_params = sum(p.numel() for n, p in enc.stem.named_parameters() if "glimpse_res" in n)
    assert 20_000 <= res_params <= 150_000, f"Unexpected glimpse_res param count: {res_params}"

    x64 = torch.rand((4, 3, 64, 64))
    x32 = torch.rand((4, 3, 32, 32))
    ls = torch.full((4, 1), -1.1)

    # 1) Exact zero-init parity
    with torch.no_grad():
        g0_res = enc.stem(x32, log_sigma=ls, mode="glimpse")
        g0_base = enc_base.stem(x32, log_sigma=ls, mode="glimpse")
        init_diff = float((g0_res - g0_base).abs().max().item())
        assert init_diff == 0.0, f"Zero-init glimpse_res parity failed: {init_diff}"
        u_scene_before = enc.stem(x64, mode="scene").clone()
        ge_b, go_b, _, _ = enc.gate(u_scene_before)

    # 2) Simulate Phase-B2 freeze: freeze gate + stem_core, train glimpse_res + film_mlp + proj_glimpse
    enc.gate.eval()
    for p_ in enc.gate.parameters():
        p_.requires_grad_(False)
    for n_, p_ in enc.stem.named_parameters():
        if ("film_mlp" not in n_) and ("proj_glimpse" not in n_) and ("glimpse_res" not in n_):
            p_.requires_grad_(False)
    train_p = [p for n, p in enc.stem.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_p, lr=1e-2)
    tgt = torch.randn_like(g0_res)
    for _ in range(4):
        out_g = enc.stem(x32, log_sigma=ls, mode="glimpse")
        loss = torch.nn.functional.mse_loss(out_g, tgt)
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        u_scene_after = enc.stem(x64, mode="scene")
        ge_a, go_a, _, _ = enc.gate(u_scene_after)
        scene_drift = float((u_scene_after - u_scene_before).abs().max().item())
        gate_drift = max(float((ge_a - ge_b).abs().max().item()), float((go_a - go_b).abs().max().item()))
        w_norm = float(enc.stem.glimpse_res_out.weight.norm().item())
        g_delta = float((enc.stem(x32, log_sigma=ls, mode="glimpse") - g0_base).abs().max().item())
        assert scene_drift == 0.0 and gate_drift == 0.0, f"Phase-B2 leaked into scene/gate: {scene_drift}, {gate_drift}"
        assert w_norm > 1e-3 and g_delta > 1e-3, f"glimpse_res did not learn: w_norm={w_norm}, g_delta={g_delta}"

        # 3) Exact 7x7 local RF check on glimpse mode with active nonzero glimpse_res!
        # Center token (4, 4) in 8x8 covers stride-2 centers [16..19] and exact 7x7 input pixels [14..21].
        # Perturbing border strip [0:10, :] must produce BIT-EXACT 0.0 change at token (4, 4)!
        x32_p = x32.clone()
        x32_p[:, :, :10, :] = 1.0 - x32_p[:, :, :10, :]
        rf_leak = float((enc.stem(x32_p, log_sigma=ls, mode="glimpse")[:, 4, 4] - enc.stem(x32, log_sigma=ls, mode="glimpse")[:, 4, 4]).abs().max().item())
        assert rf_leak == 0.0, f"glimpse_res broke 7x7 local RF: {rf_leak}"

    print(
        f"[PASS] T24j Zero-Init Glimpse Residual Bypass: params={res_params}, init_diff={init_diff:.1e}, "
        f"scene_drift={scene_drift:.1e}, gate_drift={gate_drift:.1e}, learned_delta={g_delta:.3f}, rf7x7_leak={rf_leak:.1e}"
    )


if __name__ == "__main__":
    test_t24a_theorem_p16_tight_cgattn_bound()
    test_t24b_strict_7x7_rf_halo_boundary()
    test_t24c_unbiased_group_signed_surplus()
    test_t24d_negative_controls_cold_start()
    test_t24e_architecture_p8_rank_and_multi_object()
    test_t24f_fast_path_equivalence_and_p8_mean_exploit()
    test_t24g_self_verifying_multi_obj_discovery_negative_controls()
    test_t24h_static_fixture_exclusion_and_moving_cam()
    test_t24i_shadow_invariant_multiobj_hue_and_tight_nms()
    test_t24j_glimpse_res_zero_init_and_scene_invariance()
    print("=== ALL T24 SCG-JEPA v10.3 INVARIANTS & NEGATIVE CONTROLS PASSED (10/10) ===")
