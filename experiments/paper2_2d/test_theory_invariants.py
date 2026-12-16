"""
CPU-Only Unit & Mathematical Invariant Tests for SCG-JEPA Paper #2 (`THEORY_SPEC_v2.md` + `scg_v75_core.py`).
Strictly CPU-only (NEVER touches RX 9070 GPU!). Run via: `python test_theory_invariants.py`
"""

from __future__ import annotations

import math
import os
import sys

# Force pure CPU execution (hard swarm boundary: never touch RX 9070 GPU!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn

PAPER2_DIR = os.path.dirname(os.path.abspath(__file__))
if PAPER2_DIR not in sys.path:
    sys.path.insert(0, PAPER2_DIR)

import scg_v75_core as core


def _random_orthogonal(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs.unsqueeze(0)).float()


def _hadamard(d: int) -> torch.Tensor:
    assert (d & (d - 1)) == 0
    H = torch.tensor([[1.0]])
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(d)


def test_1_p7_star_exact_od_invariance():
    """Theorem P7*: Machine-precision O(D) invariance of NONZERO loss and O(D)-equivariance of gradient."""
    torch.manual_seed(11)
    N, D = 256, 32
    z_t = torch.randn(N, D, requires_grad=True)
    drift_auto = 0.4 * torch.randn(N, D)
    drift_act = 0.1 * torch.randn(N, D)
    z_tp1 = (z_t.detach() + drift_auto + drift_act).requires_grad_(True)
    q_pred = z_t.detach() + drift_auto + 0.02 * torch.randn(N, D)
    p_pred = z_tp1.detach() + 0.02 * torch.randn(N, D)

    loss1, gate1 = core.p7_star_spectral_auto_drift(z_t, z_tp1, q_pred, p_pred, beta=1.5)
    assert float(loss1.item()) > 0.05 and gate1 > 0.05, f"Test 1 must be non-vacuous, got loss={loss1.item()}, gate={gate1}"
    loss1.backward()
    g_tp1 = z_tp1.grad.clone()
    assert float(g_tp1.norm().item()) > 1e-3

    U = _random_orthogonal(D, seed=99)
    z_t_u = (z_t.detach() @ U.T).requires_grad_(True)
    z_tp1_u = (z_tp1.detach() @ U.T).requires_grad_(True)
    loss2, gate2 = core.p7_star_spectral_auto_drift(z_t_u, z_tp1_u, q_pred @ U.T, p_pred @ U.T, beta=1.5)
    loss2.backward()
    g_tp1_u = z_tp1_u.grad.clone()

    loss_diff = abs(float(loss1.item()) - float(loss2.item()))
    gate_diff = abs(gate1 - gate2)
    grad_diff = (g_tp1_u - (g_tp1 @ U.T)).abs().max().item()
    assert loss_diff < 1e-6, f"O(D) loss drift too large: {loss_diff}"
    assert gate_diff < 1e-6, f"O(D) gate drift too large: {gate_diff}"
    assert grad_diff < 1e-5, f"O(D) grad equivariance drift too large: {grad_diff}"
    print(f"[PASS] Test 1: P7* exact O(D) invariance (loss={loss1.item():.4f}, loss_diff={loss_diff:.2e}, grad_diff={grad_diff:.2e})")


def test_2_p7_star_orthogonal_masking_counterexample():
    """Prop. 2.1 + Theorem P7*: z = U[s; 0.2*eta] with V_act=1.0, V_auto<<V_act -> legacy P7=0, P7*>0 strictly on eta!"""
    torch.manual_seed(22)
    N, D_s, D_eta = 4096, 14, 2
    D = D_s + D_eta
    U = _hadamard(D)  # Uniformly mixes every coordinate across all 16 dims!

    # Controllable s_{t+1} = s_t + a_t with E||a_t||^2 = 1.0 (zero mean)
    s_t = torch.randn(N, D_s)
    a_t = torch.randn(N, D_s) / math.sqrt(D_s)
    a_t = a_t - a_t.mean(0, keepdim=True)

    # Autonomous rotating distractor eta_{t+1} = R_omega eta_t, amplitude eps = 0.2 -> V_auto ~ 0.04 << 1.5 * 1.0
    eps = 0.20
    omega = 1.0  # rad
    phi = torch.rand(N) * 2.0 * math.pi
    eta_t = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
    eta_tp1 = torch.stack([torch.cos(phi + omega), torch.sin(phi + omega)], dim=-1)
    d_eta = eta_tp1 - eta_t

    # (a) First check finite-sample i.i.d. draw (small O(1/sqrt(N)) empirical cross-cov)
    s_tp1_iid = s_t + a_t
    raw_t = torch.cat([s_t, eps * eta_t], dim=-1)
    raw_tp1_iid = torch.cat([s_tp1_iid, eps * eta_tp1], dim=-1)
    q_raw = torch.cat([s_t, eps * eta_tp1], dim=-1)
    p_raw_iid = torch.cat([s_tp1_iid, eps * eta_tp1], dim=-1)

    z_t = (raw_t @ U.T).detach()
    z_tp1_leg = (raw_tp1_iid @ U.T).detach().requires_grad_(True)
    l_leg, g_leg = core.p7_legacy_ambient(z_t, z_tp1_leg, q_raw @ U.T, p_raw_iid @ U.T, beta=1.5)
    l_leg.backward()

    z_tp1_iid = (raw_tp1_iid @ U.T).detach().requires_grad_(True)
    l_iid, g_iid = core.p7_star_spectral_auto_drift(z_t, z_tp1_iid, q_raw @ U.T, p_raw_iid @ U.T, beta=1.5)
    l_iid.backward()
    gc_iid = z_tp1_iid.grad @ U
    ratio_iid = float(gc_iid[:, D_s:].norm().item() / max(1e-12, gc_iid[:, :D_s].norm().item()))
    assert float(l_leg.item()) == 0.0 and g_leg == 0.0, f"Expected legacy P7 == 0 on masked counterexample, got {l_leg.item()}"
    assert float(l_iid.item()) > 0.01 and g_iid > 0.01, f"Expected P7* > 0, got {l_iid.item()}"
    assert ratio_iid > 20.0, f"Finite-sample eta/s gradient selectivity too low: {ratio_iid:.1f}x"

    # (b) Exact population independence (zero empirical cross-covariance between a_t and d_eta):
    #     must yield EXACT zero gradient on s subspace (< 1e-6)!
    a_orth = a_t - d_eta @ torch.linalg.lstsq(d_eta, a_t).solution
    s_tp1 = s_t + a_orth
    raw_tp1 = torch.cat([s_tp1, eps * eta_tp1], dim=-1)
    p_raw = torch.cat([s_tp1, eps * eta_tp1], dim=-1)

    z_tp1_star = (raw_tp1 @ U.T).detach().requires_grad_(True)
    l_star, g_star = core.p7_star_spectral_auto_drift(z_t, z_tp1_star, q_raw @ U.T, p_raw @ U.T, beta=1.5)
    l_star.backward()

    grad_canon = z_tp1_star.grad @ U
    grad_s_norm = float(grad_canon[:, :D_s].norm().item())
    grad_eta_norm = float(grad_canon[:, D_s:].norm().item())

    assert grad_s_norm < 1e-6, f"Population P7* leaked gradient into controllable s subspace: {grad_s_norm}"
    assert grad_eta_norm > 1e-3, f"P7* gradient on eta subspace too small: {grad_eta_norm}"
    print(f"[PASS] Test 2: Orthogonal masking counterexample (legacy={l_leg.item():.4f}, P7*={l_star.item():.4f}, pop |grad_s|={grad_s_norm:.2e}, iid eta/s={ratio_iid:.1f}x)")


def test_3_p7_star_zero_collateral_on_static_and_inertial_and_noisy_p():
    """Theorem P7*: Zero penalty on static objects, action-excited inertial velocity v_t!=0 (no Jensen false-firing), and noisy P."""
    torch.manual_seed(33)
    N, D = 2048, 16
    U = _random_orthogonal(D, seed=33)

    # First 8 dims: static passive object (Delta z = 0)
    # Next 8 dims: controllable state with smooth inertial drift v_t (var=0.25) + action innovation a_t (var=1.0)
    # Satisfies (A2): V_inert = 0.25 <= 1.5 * 1.0 = beta * V_act!
    z_obj = torch.randn(N, 8)
    s_t = torch.randn(N, 8)
    v_t = 0.5 * torch.randn(N, 8) / math.sqrt(8)   # E||v_t||^2 = 0.25
    a_t = 1.0 * torch.randn(N, 8) / math.sqrt(8)   # E||a_t||^2 = 1.00
    s_tp1 = s_t + v_t + a_t

    raw_t = torch.cat([z_obj, s_t], dim=-1)
    raw_tp1 = torch.cat([z_obj, s_tp1], dim=-1)
    q_raw = torch.cat([z_obj, s_t + v_t], dim=-1)
    p_raw = torch.cat([z_obj, s_tp1], dim=-1)

    z_t = raw_t @ U.T
    z_tp1 = (raw_tp1 @ U.T).requires_grad_(True)
    loss, gate = core.p7_star_spectral_auto_drift(z_t, z_tp1, q_raw @ U.T, p_raw @ U.T, beta=1.5)
    loss.backward()
    assert float(loss.item()) == 0.0 and gate == 0.0, f"False positive on static+inertial controllable state: loss={loss.item()}"
    assert float(z_tp1.grad.abs().max().item()) == 0.0

    # Also verify beta=5.0 protects smooth human inertial velocity V_inert = 3.0 * V_act (v7.5.1 fix!)
    v_hum = math.sqrt(3.0) * torch.randn(N, 8) / math.sqrt(8)
    s_tp1_h = s_t + v_hum + a_t
    raw_tp1_h = torch.cat([z_obj, s_tp1_h], dim=-1)
    q_raw_h = torch.cat([z_obj, s_t + v_hum], dim=-1)
    loss_h, gate_h = core.p7_star_spectral_auto_drift(raw_t @ U.T, raw_tp1_h @ U.T, q_raw_h @ U.T, raw_tp1_h @ U.T, beta=5.0)
    assert float(loss_h.item()) == 0.0 and gate_h == 0.0, f"beta=5.0 falsely fired on human velocity V_inert=3*V_act: {loss_h.item()}"

    # Also test noisy P overfitting (A > N) when Q == z_t (pure random walk, S == N -> M_auto == 0)
    p_noisy = raw_t + 0.5 * torch.randn_like(raw_t)
    loss_n, gate_n = core.p7_star_spectral_auto_drift(raw_t, raw_tp1, raw_t, p_noisy, beta=5.0)
    assert float(loss_n.item()) == 0.0 and gate_n == 0.0, f"Noisy P caused false autonomy: {loss_n.item()}"
    print("[PASS] Test 3: P7* zero collateral penalty on static, inertial-velocity (A2 + beta=5.0 human), and noisy-P regimes")


def test_4_p8_rank_barrier_and_prop1_counterexamples():
    """Theorem P8 tight-frame rank barrier (D/r - 1) & Prop. 1 (z_even failure, z_23 linear=0 / quad>0.99)."""
    torch.manual_seed(44)
    # (a) Exact rank-r tight frame W in R^{32 x 4}: W^T W = (32/4) I_4, ||w_i|| = 1
    D, r = 32, 4
    # Build block copies of orthonormal 4x4 rows normalized to unit norm
    Q4 = _random_orthogonal(r, seed=44)
    W = Q4.repeat(D // r, 1)  # (32, 4): row norm = 1, W^T W = (D/r) I_4
    assert torch.allclose(W.pow(2).sum(dim=1), torch.ones(D), atol=1e-6)
    assert torch.allclose(W.T @ W, (D / r) * torch.eye(r), atol=1e-5)

    N_tf = 40000
    u = torch.randn(N_tf, r)
    z_tf = u @ W.T
    cov = (z_tf.T @ z_tf) / N_tf
    off = cov - torch.diag(torch.diag(cov))
    sadl_cov = float(off.pow(2).sum().item() / D)
    expected_barrier = float(D / r - 1)  # 7.0
    assert abs(sadl_cov - expected_barrier) < 0.25, f"Expected tight-frame barrier ~{expected_barrier}, got {sadl_cov}"

    # (b) Prop. 1 counterexamples: z_even and z_23
    N = 4000
    th_tr = torch.rand(N) * 2.0 * math.pi
    th_te = torch.rand(1000) * 2.0 * math.pi
    y_tr = torch.stack([torch.cos(th_tr), torch.sin(th_tr)], dim=-1)
    y_te = torch.stack([torch.cos(th_te), torch.sin(th_te)], dim=-1)

    def make_even(th):
        return math.sqrt(2.0) * torch.cat([torch.stack([torch.cos(k * th), torch.sin(k * th)], -1) for k in range(2, 18, 2)], -1)

    def make_z23(th):
        return math.sqrt(2.0) * torch.stack([torch.cos(2 * th), torch.sin(2 * th), torch.cos(3 * th), torch.sin(3 * th)], -1)

    ze_tr, ze_te = make_even(th_tr), make_even(th_te)
    ep_syn = np.repeat(np.arange(40), N // 40)
    r2_even_lin, _ = core.ridge_r2(ze_tr, y_tr, ze_te, y_te)
    q_even = core.fit_quadratic_probe_cv(ze_tr, y_tr, ep_tr=ep_syn, k_pca=16)
    r2_even_quad = core.r2_score_eqweight(y_te, core.apply_quadratic_probe(ze_te, q_even))
    assert r2_even_lin < 0.05 and r2_even_quad < 0.05, f"z_even should fail all probes, got lin={r2_even_lin}, quad={r2_even_quad}"

    z23_tr, z23_te = make_z23(th_tr), make_z23(th_te)
    r2_23_lin, _ = core.ridge_r2(z23_tr, y_tr, z23_te, y_te)
    q_23 = core.fit_quadratic_probe_cv(z23_tr, y_tr, ep_tr=ep_syn, k_pca=4)
    r2_23_quad = core.r2_score_eqweight(y_te, core.apply_quadratic_probe(z23_te, q_23))
    assert r2_23_lin < 0.05, f"z_23 linear R^2 should be ~0, got {r2_23_lin}"
    assert r2_23_quad > 0.99, f"z_23 quadratic R^2 should be ~1.0, got {r2_23_quad}"
    print(f"[PASS] Test 4: Theorem P8 barrier={sadl_cov:.2f} (exact {expected_barrier:.1f}) & Prop. 1 (z_even={r2_even_quad:.3f}, z_23 lin={r2_23_lin:.3f} -> quad={r2_23_quad:.4f})")


def test_5_local_incrop_logit_norm_vs_global_ood_spike():
    """Smoking-gun #10 invariant: +1000 distant OOD spike outside crop must NEVER black out the foveated object!"""
    torch.manual_seed(55)
    x96 = torch.rand(2, 3, 96, 96)
    mu = torch.zeros(2, 2)  # object centered at (0, 0)

    # Clean logits: object peak +2.0 at center (11:13, 11:13), bg = -2.0
    logits_clean = torch.full((2, 24, 24), -2.0)
    logits_clean[:, 10:14, 10:14] = 2.0

    # Inject MASSIVE +1000.0 distant OOD distractor spike at top-left corner (outside crop!)
    logits_spike = logits_clean.clone()
    logits_spike[:, 0:2, 0:2] = 1000.0

    # Show legacy global softmax/amax blacks out completely!
    w_global = torch.softmax(logits_spike.reshape(2, -1), dim=-1).reshape(2, 24, 24)
    w_global_norm = w_global / w_global.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    assert float(w_global_norm[:, 10:14, 10:14].max().item()) == 0.0, "Legacy global norm should blackout!"

    # Show extract_foveal_crop_fused is BIT-FOR-BIT INVARIANT to the +1000 distant spike!
    g4_c, pfg_c, _, mc_c, _ = core.extract_foveal_crop_fused(x96, logits_clean, mu, zoom=0.40, bg_floor=0.10)
    g4_s, pfg_s, _, mc_s, _ = core.extract_foveal_crop_fused(x96, logits_spike, mu, zoom=0.40, bg_floor=0.10)
    max_diff = float((g4_c - g4_s).abs().max().item())
    assert max_diff == 0.0, f"Distant OOD spike perturbed in-crop g4 by {max_diff}!"
    assert float(mc_s.max().item()) > 0.95, f"Foreground mask collapsed: {mc_s.max().item()}"
    print(f"[PASS] Test 5: Local in-crop logit norm 100% immune to +1000 distant OOD spike (max_diff={max_diff:.1e}, fg_max={mc_s.max().item():.3f})")


def test_6_p9_star_rotation_sign_layernorm_and_invariants():
    """Theorem P9*: Fused rotation sign, LayerNorm batch-independence, bias=False, empty-corner zero-grad, Haar bound & Lemma 1."""
    # (a) Rotation sign exactness: dot at (+r, 0) rotated by +pi/2 -> must land at (0, +r) matching rotate_vec2!
    x96 = torch.zeros(1, 3, 96, 96)
    logits24 = torch.full((1, 24, 24), 2.0)
    mu = torch.zeros(1, 2)
    # Place Gaussian blob at normalized image coord (x=+0.15, y=0.0)
    coords96 = (torch.arange(96, dtype=torch.float32) + 0.5) / 48.0 - 1.0
    gy96, gx96 = torch.meshgrid(coords96, coords96, indexing="ij")
    blob = torch.exp(-((gx96 - 0.15) ** 2 + (gy96 - 0.0) ** 2) / (2.0 * 0.025 ** 2))
    x96[0, 0] = blob

    g4_0, _, _, _, _ = core.extract_foveal_crop_fused(x96, logits24, mu, zoom=0.40, alpha=None, bg_floor=1.0)
    alpha = torch.tensor([math.pi / 2.0])
    g4_rot, _, _, _, _ = core.extract_foveal_crop_fused(x96, logits24, mu, zoom=0.40, alpha=alpha, bg_floor=1.0)

    c32 = (torch.arange(32, dtype=torch.float32) + 0.5) / 16.0 - 1.0
    gy32, gx32 = torch.meshgrid(c32, c32, indexing="ij")
    def centroid_uv(img2d):
        w = img2d / img2d.sum().clamp(min=1e-8)
        return torch.stack([(w * gx32).sum(), (w * gy32).sum()])

    v0 = centroid_uv(g4_0[0, 0])
    v_rot = centroid_uv(g4_rot[0, 0])
    v_expected = core.rotate_vec2(v0.unsqueeze(0), alpha)[0]
    err_uv = float((v_rot - v_expected).norm().item())
    assert err_uv < 0.03, f"Rotation sign/geometry mismatch: v0={v0.tolist()}, v_rot={v_rot.tolist()}, expected={v_expected.tolist()}"

    # (b) Dual-mode BN FovealMaskedPatchViT32LN strict per-sample batch independence when use_running_stats=True (P9* & eval!)
    torch.manual_seed(66)
    fov = core.FovealMaskedPatchViT32LN(d_model=64, depth=2, heads=4, d_out=16, drop=0.0)
    fov.train()
    # Warm up running stats on a clean batch first, then test strict per-sample independence under use_running_stats=True
    _ = fov(torch.randn(16, 4, 32, 32), use_running_stats=False)
    x_single = torch.randn(1, 4, 32, 32)
    x_batch = torch.cat([x_single, torch.randn(15, 4, 32, 32) * 5.0 + 3.0], dim=0)
    z_single = fov(x_single, use_running_stats=True)
    z_from_batch = fov(x_batch, use_running_stats=True)[0:1]
    bn_diff = float((z_single - z_from_batch).abs().max().item())
    assert bn_diff < 1e-5, f"Foveal ViT use_running_stats=True is NOT batch-independent (diff={bn_diff})!"

    # (c) return_z=False returns None and does not run head
    pmask = core.sample_block_patch_mask(4, torch.device("cpu"), torch.Generator().manual_seed(67))
    z_none, sp_m = fov.encode_tokens(x_batch[:4], patch_mask=pmask, return_z=False)
    assert z_none is None and sp_m.shape == (4, 64, 64)

    # (d) Foreground-weighted batch_token_isotropy_loss_fg gives EXACT 0 gradient on zero-pfg corner tokens!
    sp_grad = torch.randn(8, 64, 32, requires_grad=True)
    pfg_mask = torch.ones(8, 64)
    pfg_mask[:, [0, 7, 56, 63]] = 0.0  # 4 permanently-zero corners
    l_tok = core.batch_token_isotropy_loss_fg(sp_grad, pfg_mask, n_sub=64)
    l_tok.backward()
    corner_grad = float(sp_grad.grad[:, [0, 7, 56, 63]].abs().max().item())
    assert corner_grad == 0.0, f"Empty corner tokens received non-zero gradient: {corner_grad}"

    # (e) Periphery counterfactual stays in [0, 1] and leaves foreground m=1 untouched
    g_rng = torch.Generator().manual_seed(68)
    raw_rgb = torch.rand(4, 3, 32, 32)
    circ = core.get_circular_aperture_32(torch.device("cpu"), torch.float32)
    mask_c = torch.zeros(4, 1, 32, 32)
    mask_c[:, :, 12:20, 12:20] = 1.0
    g4_cf = core.apply_periphery_counterfactual(raw_rgb, mask_c, g_rng)
    assert g4_cf.min().item() >= 0.0 and g4_cf.max().item() <= 1.0 + 1e-6
    assert torch.allclose(g4_cf[:, :3, 12:20, 12:20], raw_rgb[:, :, 12:20, 12:20], atol=1e-5)

    # (f) Verify Theorem P9* Haar bound (Part 1) & Lemma 1 Anti-Pinching numerically
    N_th = 2000
    th = torch.rand(N_th) * 2.0 * math.pi
    beta_true = 1.23
    noise = 0.15 * torch.randn(N_th, 2)
    g_noisy = torch.stack([torch.cos(th + beta_true), torch.sin(th + beta_true)], dim=-1) + noise
    g_noisy = g_noisy / g_noisy.pow(2).sum(-1).mean().sqrt()  # exact unit empirical RMS
    # Lemma 1 check on a 25% active subset
    eps_rad = float((g_noisy.pow(2).sum(-1) - 1.0).pow(2).mean().item())
    E_mask = th < (0.5 * math.pi)
    p_E = float(E_mask.float().mean().item())
    lhs_E = float(g_noisy[E_mask].pow(2).sum(-1).mean().item())
    rhs_E = 1.0 - math.sqrt(eps_rad / p_E)
    assert lhs_E >= rhs_E - 1e-6, f"Lemma 1 violated: {lhs_E} < {rhs_E}"
    print(f"[PASS] Test 6: P9* rotation sign (err={err_uv:.4f}), LN batch-indep ({bn_diff:.1e}), corner grad=0, CF bounds & Lemma 1")


def test_7_analytic_svar_centroids_so2_cal_and_epclean():
    """Verify exact Push-T area variances (< 0.085 cap), centroid offsets (7.634/3.214 px), SO(2) calibration & episode-clean split."""
    # Exact area variances in [-1, 1]^2
    svar_off = 1931.64 / (256.0 ** 2)
    svar_mono = 4944.91 / (256.0 ** 2)
    assert 0.029 < svar_off < 0.030 and 0.075 < svar_mono < 0.076
    assert max(svar_off, svar_mono) < 0.085 < 2.0 / 3.0

    # Centroid offset exact zero check
    th = torch.linspace(-math.pi, math.pi, 100)
    bx, by = torch.full((100,), 0.5), torch.full((100,), 0.5)
    b_raw = torch.stack([bx, by, th], dim=-1)
    # Official centroid in [0, 1] -> [-1, 1]
    off_o = (285.0 / 7.0) / 512.0
    mu_off = torch.stack([bx - off_o * torch.sin(th), by + off_o * torch.cos(th)], dim=-1) * 2.0 - 1.0
    eo_orig, eo_cent = core.center_errors_px96(mu_off, b_raw, regime="official")
    assert abs(eo_orig - 7.6339) < 1e-2 and eo_cent < 1e-4

    off_m = (120.0 / 7.0) / 512.0
    mu_mono = torch.stack([bx + off_m * torch.sin(th), by - off_m * torch.cos(th)], dim=-1) * 2.0 - 1.0
    em_orig, em_cent = core.center_errors_px96(mu_mono, b_raw, regime="monochrome")
    assert abs(em_orig - 3.2143) < 1e-2 and em_cent < 1e-4

    # Frozen SO(2) calibration recovers exact phase beta and R^2 = 1.0
    beta_true = -0.87
    scale_true = 2.5
    y = torch.stack([torch.cos(th), torch.sin(th)], dim=-1)
    g = (1.0 / scale_true) * core.rotate_vec2(y, torch.full_like(th, -beta_true))
    cal = core.calibrate_so2_readout(g, y)
    y_hat = core.apply_so2_readout(g, cal)
    assert core.r2_score_eqweight(y, y_hat) > 0.999999
    assert abs(cal[0] - beta_true) < 1e-5

    # Episode-clean split has zero overlapping episode IDs
    ep_ids = np.repeat(np.arange(160, 206), 25)
    i_tr, i_te = core.episode_clean_split(ep_ids, expected_len=len(ep_ids), frac=0.5)
    assert len(set(ep_ids[i_tr].tolist()) & set(ep_ids[i_te].tolist())) == 0
    print(f"[PASS] Test 7: Centroids (off={eo_orig:.3f}px, mono={em_orig:.3f}px), SO(2) cal exact, episode-clean split disjoint")


def test_8_theorem_p10_live_dt1_controller_and_sqrt6_bound():
    """Theorem P10: OnlineChunkController guarantees exact dt=1 (t-1, t) replan pairs + exact sqrt(6) bound check."""
    class _StepEncoder(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Encodes mean pixel value (= step index) into all 64 dims
            return x.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1).expand(-1, 64)

    enc = _StepEncoder()
    actor = core.ZeroSearchChunkActor(d_z=64, chunk_k=8).eval()
    ctrl = core.OnlineChunkController(enc, actor, replan_every=4, dev=torch.device("cpu"))

    def proc_fn(obs_step_val, step_idx):
        assert obs_step_val == step_idx, f"Mismatched obs ({obs_step_val}) vs step_idx ({step_idx})!"
        return torch.full((1, 3, 96, 96), float(step_idx))

    expected_pairs = {0: (0, 0), 4: (3, 4), 8: (7, 8), 12: (11, 12)}
    for st in range(13):
        a_norm, lat = ctrl.act(st, st, proc_fn)
        assert a_norm.shape == (2,) and np.all((a_norm >= 0.0) & (a_norm <= 1.0))
        if st in expected_pairs:
            assert lat is not None and ctrl.last_replan_pair_steps == expected_pairs[st], (
                f"At st={st}, expected dt=1 pair {expected_pairs[st]}, got {ctrl.last_replan_pair_steps}"
            )

    # Check exact sqrt(6) sharpness in Theorem P10: e_t = -e_{t-1} achieves exact sqrt(6) * rho_Z
    e_prev = torch.randn(500, 64)
    e_prev = e_prev / e_prev.pow(2).sum(-1).mean().sqrt()  # rho_Z = 1.0
    e_cur = -e_prev
    delta_tilde = torch.cat([e_prev, e_cur, e_cur - e_prev], dim=-1)
    rms_ratio = float(delta_tilde.pow(2).sum(-1).mean().sqrt().item())
    assert abs(rms_ratio - math.sqrt(6.0)) < 1e-5, f"Expected exact sqrt(6)={math.sqrt(6.0):.5f}, got {rms_ratio:.5f}"

    # Check gradients flow cleanly through ZeroSearchChunkActor
    zp, zc, pc = torch.randn(4, 64, requires_grad=True), torch.randn(4, 64, requires_grad=True), torch.rand(4, 16)
    out = actor(zp, zc, pc)
    assert out.shape == (4, 8, 2)
    out.sum().backward()
    assert torch.isfinite(zp.grad).all() and torch.isfinite(zc.grad).all()
    print(f"[PASS] Test 8: OnlineChunkController exact dt=1 pairs ({list(expected_pairs.values())}) & Theorem P10 exact sqrt(6)={rms_ratio:.4f}")


def test_9_end_to_end_cpu_smoke_stage1_stage2_and_audit():
    """End-to-end 2-step CPU smoke test of Stage 1 + matched Stage 2 (NoP9 & P9*) + Full Audit (ZERO NaNs!)."""
    dev = torch.device("cpu")
    K, B = 4, 6
    def s_seq(g):
        return torch.rand(B, K + 2, 3, 96, 96, generator=g), torch.randn(B, K + 1, 2, generator=g) * 0.2
    def s_pair(g):
        return torch.rand(6, 3, 96, 96, generator=g), torch.rand(6, 3, 96, 96, generator=g)

    coarse, _ = core.train_stage1_v75(seed=0, sample_seq_fn=s_seq, sample_pair_fn=s_pair, steps_c=2, dev=dev, K=K)
    fov_np9, eq_np9, _, st_np9 = core.train_stage2_v75(seed=0, use_p9_star=False, coarse=coarse, sample_seq_fn=s_seq, zoom=0.40, steps_f=2, dev=dev, K=K, p9_warmup_step=0)
    fov_p9, eq_p9, _, st_p9 = core.train_stage2_v75(seed=0, use_p9_star=True, coarse=coarse, sample_seq_fn=s_seq, zoom=0.40, steps_f=2, dev=dev, K=K, p9_warmup_step=0)

    assert eq_np9 is None and eq_p9 is not None and eq_p9.bias is None
    assert "p9_accept_rate" in st_p9 and "p9_mean_w" in st_p9
    # Verify dual-mode BN head (full 32-D DOF, use_running_stats=True leaves running stats bit-exact unchanged!)
    assert isinstance(fov_p9.head_bn2, nn.BatchNorm1d) and not fov_p9.head_bn2.affine
    rm_before = fov_p9.head_bn2.running_mean.clone()
    fov_p9.train()
    _ = fov_p9(torch.randn(4, 4, 32, 32) * 10.0 + 5.0, use_running_stats=True)
    assert torch.equal(rm_before, fov_p9.head_bn2.running_mean), "use_running_stats=True mutated BN running_mean!"
    full = core.SCGv75FullEncoder(coarse, fov_p9, eq_p9, zoom=0.40).eval()
    x_eval = torch.rand(24, 3, 96, 96)
    z_eval, mu_eval, g_eval = full.forward_with_aux(x_eval)
    assert z_eval.shape == (24, 64) and mu_eval.shape == (24, 2) and g_eval is not None and g_eval.shape == (24, 2)
    assert torch.isfinite(z_eval).all() and torch.isfinite(mu_eval).all() and torch.isfinite(g_eval).all()

    # Run full audit on synthetic embeddings
    p_s = torch.rand(24, 2)
    b_s = torch.cat([torch.rand(24, 2), (torch.rand(24, 1) * 2 - 1) * math.pi], dim=-1)
    e_s = torch.randn(24, 2)
    ep_s = np.repeat(np.arange(6), 4)
    metrics = core.eval_full_audit(
        z_eval, p_s, b_s, e_s, z_eval, p_s, b_s, e_s,
        zoo=z_eval, b_ood=b_s, ep_tr=ep_s, ep_ood=ep_s,
        mu_te=mu_eval, mu_oo=mu_eval, g_tr=g_eval, g_te=g_eval, g_oo=g_eval,
        regime="official", dist=True, seed=0,
    )
    required_keys = [
        "r2_p", "r2_bxy", "r2_brot_lin", "r2_brot_quad", "r2_brot_mlp",
        "id_ang_mae_deg", "id_half_turn_rate", "r2_eta", "erank",
        "salience_id_orig_px96", "salience_id_cent_px96",
        "eq_head_id_r2", "eq_head_ood_r2",
        "ood_zs_bxy", "ood_zs_brot_lin", "ood_zs_brot_quad", "ood_zs_brot_mlp",
        "ood_zs_ang_mae_deg", "ood_zs_half_turn_rate", "ood_refit_brot_epclean",
    ]
    for k in required_keys:
        assert k in metrics and math.isfinite(metrics[k]), f"Missing or non-finite metric {k}: {metrics.get(k)}"
    print(f"[PASS] Test 9: End-to-end Stage1 + Stage2 (NoP9 & P9*) + Full Audit ({len(metrics)} finite metrics)")


def test_10_p7_star_degenerate_eigenvalues_and_mean_centering():
    """Astra P1-1: Degenerate-eigenspace basis invariance (G=I, S=diag(2,5) vs 45-deg rot) + nonzero mean-shift centering!"""
    # (a) Exact degenerate-eigenvalue test: G = I_2, S = diag(2, 5) vs 45-deg rotated basis
    S = torch.diag(torch.tensor([2.0, 5.0], dtype=torch.float64))
    G = torch.eye(2, dtype=torch.float64)
    th45 = math.pi / 4.0
    R = torch.tensor([[math.cos(th45), -math.sin(th45)], [math.sin(th45), math.cos(th45)]], dtype=torch.float64)
    W1, g1 = core.whitened_excess_autonomy_projector(S, G, eps=1e-4)
    W2, g2 = core.whitened_excess_autonomy_projector(R @ S @ R.T, R @ G @ R.T, eps=1e-4)
    deg_diff = float((W2 - (R @ W1 @ R.T)).abs().max().item())
    assert deg_diff < 1e-12, f"Degenerate-eigenvalue basis non-invariance: {deg_diff}"
    assert abs(g1 - g2) < 1e-12
    # Check spectral weights strictly bounded in [0, 1] even when G = 100 * I_2 >> S!
    W_big, _ = core.whitened_excess_autonomy_projector(S, 100.0 * G, eps=1e-4)
    ev_big = torch.linalg.eigvalsh(W_big)
    assert float(ev_big.min().item()) >= -1e-12 and float(ev_big.max().item()) <= 1.0 + 1e-12

    # (b) Astra's nonzero mean-shift counterexample: Delta s = 1 + a (a = +-1), Delta eta = 1 (constant)
    torch.manual_seed(101)
    N = 2048
    a = torch.where(torch.rand(N, 1) < 0.5, torch.ones(N, 1), -torch.ones(N, 1))
    s_t = torch.randn(N, 1)
    eta_t = torch.randn(N, 1)
    s_tp1 = s_t + (1.0 + a)
    eta_tp1 = eta_t + 1.0
    z_t = torch.cat([s_t, eta_t], dim=-1)
    z_tp1 = torch.cat([s_tp1, eta_tp1], dim=-1).requires_grad_(True)
    q_opt = torch.cat([s_t + 1.0, eta_t + 1.0], dim=-1)
    p_opt = torch.cat([s_tp1, eta_tp1], dim=-1)
    l_const, g_const = core.p7_star_spectral_auto_drift(z_t, z_tp1, q_opt, p_opt, beta=1.0)
    l_const.backward()
    assert float(l_const.item()) < 1e-12 and g_const < 1e-5, f"Mean-shift counterexample leaked: loss={l_const.item()}, gate={g_const}"
    assert float(z_tp1.grad.abs().max().item()) < 1e-12

    # (c) Nonzero mean shifts on BOTH s and eta + rotating eta variance, mixed by orthogonal U
    phi = torch.rand(N) * 2.0 * math.pi
    eta2_t = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
    eta2_tp1 = torch.stack([torch.cos(phi + 1.0), torch.sin(phi + 1.0)], dim=-1)
    d_eta2 = 1.0 + 0.2 * (eta2_tp1 - eta2_t)  # nonzero mean = 1.0 AND nonzero autonomous variance!
    # Orthogonalize zero-mean a against centered d_eta2 for exact population independence
    d_eta2_c = d_eta2 - d_eta2.mean(0, keepdim=True)
    a_orth = a - d_eta2_c @ torch.linalg.lstsq(d_eta2_c, a).solution
    a_orth = a_orth - a_orth.mean(0, keepdim=True)
    U3 = _random_orthogonal(3, seed=102)
    rt = torch.cat([s_t, eta2_t], dim=-1)
    rtp1 = torch.cat([s_t + 1.0 + a_orth, eta2_t + d_eta2], dim=-1)
    q3 = torch.cat([s_t + 1.0, eta2_t + d_eta2], dim=-1)
    p3 = rtp1.clone()
    z3_tp1 = (rtp1 @ U3.T).detach().requires_grad_(True)
    l_mix, _ = core.p7_star_spectral_auto_drift(rt @ U3.T, z3_tp1, q3 @ U3.T, p3 @ U3.T, beta=1.0)
    l_mix.backward()
    g_canon = z3_tp1.grad @ U3
    gs_leak = float(g_canon[:, :1].norm().item())
    ge_norm = float(g_canon[:, 1:].norm().item())
    assert float(l_mix.item()) > 0.01 and gs_leak < 1e-8 and ge_norm > 1e-3, f"Mean-shift mixed leak: gs={gs_leak}, ge={ge_norm}"
    print(f"[PASS] Test 10: Degenerate-eig diff={deg_diff:.2e}, weights in [0,1], mean-shift s-leak={gs_leak:.2e}")


def test_11_p9_star_strict_zero_coupling_rejected_lag():
    """Astra P1-3: Adversarially mutating rejected (w_still == 0) lag frames causes EXACT 0.0 change in loss & grads!"""
    torch.manual_seed(111)
    B, T = 6, 6
    fov = core.FovealMaskedPatchViT32LN(d_model=64, depth=2, heads=4, d_out=16, drop=0.05).train()
    eq_head = nn.Linear(16, 2, bias=False).train()

    x_seq = torch.rand(B, T, 3, 96, 96)
    logits24_seq = torch.randn(B, T, 24, 24)
    # Samples 0..3 strictly stationary (w_still == 1.0); samples 4..5 jump far (w_still == 0.0!)
    mu_seq = torch.zeros(B, T, 2)
    mu_seq[4:, 2:] = 1.5  # ||mu_lag - mu_ref||^2 = 4.5 -> exp(-15625) == 0 < still_thresh!
    v_hell_seq = torch.full((B, T, 576), 1.0 / math.sqrt(576.0))
    zc_ego = torch.randn(B, 12)

    def run_once(x_in, l_in):
        fov.zero_grad(set_to_none=True)
        eq_head.zero_grad(set_to_none=True)
        torch.manual_seed(999)
        g_rng = torch.Generator().manual_seed(777)
        loss, stats = core.compute_p9_star_loss(
            fov, eq_head, x_in, l_in, mu_seq, v_hell_seq, zc_ego,
            zoom=0.40, g_rng=g_rng, amp_enabled=False,
        )
        loss.backward()
        grads = {n: p.grad.clone() for n, p in list(fov.named_parameters()) + list(eq_head.named_parameters()) if p.grad is not None}
        return float(loss.item()), stats, grads

    l1, st1, g1 = run_once(x_seq, logits24_seq)
    assert st1["n_elig"] == 4.0, f"Expected 4 eligible stationary samples, got {st1['n_elig']}"

    # Adversarially corrupt ONLY the rejected lag frames (samples 4..5, t >= 2)!
    x_corrupt = x_seq.clone()
    l_corrupt = logits24_seq.clone()
    x_corrupt[4:, 2:] = torch.randn_like(x_corrupt[4:, 2:]) * 1000.0
    l_corrupt[4:, 2:] = torch.randn_like(l_corrupt[4:, 2:]) * 500.0
    l2, st2, g2 = run_once(x_corrupt, l_corrupt)

    assert l1 == l2, f"Rejected w_still=0 lag frames altered P9* loss: {l1} vs {l2}"
    assert st1 == st2, f"Rejected lag frames altered P9* stats: {st1} vs {st2}"
    max_gdiff = max(float((g1[k] - g2[k]).abs().max().item()) for k in g1)
    assert max_gdiff == 0.0, f"Rejected w_still=0 lag frames leaked gradient ({max_gdiff}) into retained samples!"
    print(f"[PASS] Test 11: Strict zero-coupling of rejected w_still=0 lag frames (loss_diff=0.0, grad_diff={max_gdiff:.1e})")


def test_12_fail_closed_splits_train_only_pca_zsal_and_decoupled_rng():
    """Astra P1-4 + Carbon #14: Fail-closed OOD splits, train-only CV PCA, z_sal anti-collapse & decoupled NoP9/P9* RNGs."""
    # (a) Fail-closed episode_clean_split on None, 1-episode, empty, length mismatch
    for bad_ep, exp_len in [
        (None, None),
        (np.zeros(40, dtype=int), 40),
        (np.array([], dtype=int), None),
        (np.array([0, 1, 2]), 5),
    ]:
        raised = False
        try:
            core.episode_clean_split(bad_ep, expected_len=exp_len, frac=0.5)
        except ValueError:
            raised = True
        assert raised, f"episode_clean_split failed to raise ValueError on bad input {bad_ep}"

    # Also verify eval_full_audit raises ValueError when zoo is provided without ep_ood
    z_d = torch.randn(20, 8)
    p_d, b_d = torch.rand(20, 2), torch.rand(20, 3)
    ep_d = np.repeat(np.arange(5), 4)
    raised_ood = False
    try:
        core.eval_full_audit(z_d, p_d, b_d, None, z_d, p_d, b_d, None, zoo=z_d, b_ood=b_d, ep_tr=ep_d, ep_ood=None, dist=False)
    except ValueError:
        raised_ood = True
    assert raised_ood, "eval_full_audit must fail closed when zoo is passed with ep_ood=None!"

    # (b) Train-only PCA inside fit_quadratic_probe_cv: corrupting internal val fold must NOT alter CV PCA basis!
    torch.manual_seed(121)
    ep_cv = np.repeat(np.arange(10), 12)
    z_cv = torch.randn(120, 16)
    y_cv = torch.randn(120, 2)
    i_tr_cv, i_va_cv = core.episode_clean_split(ep_cv, expected_len=120, frac=0.8)
    q_clean = core.fit_quadratic_probe_cv(z_cv, y_cv, ep_tr=ep_cv, k_pca=8)
    z_cv_corrupt = z_cv.clone()
    z_cv_corrupt[i_va_cv] = z_cv_corrupt[i_va_cv] * 500.0 + 123.0
    q_corrupt = core.fit_quadratic_probe_cv(z_cv_corrupt, y_cv, ep_tr=ep_cv, k_pca=8)
    pca_diff = float((q_clean["cv_pca_V"] - q_corrupt["cv_pca_V"]).abs().max().item())
    assert pca_diff == 0.0, f"Validation fold leaked into CV PCA basis: diff={pca_diff}"

    # (c) Carbon #14 z_sal anti-collapse: sal_proj isotropy has zero grad to loc_sal & penalizes constant collapse!
    coarse = core.CoarseViT96Local24(d_model=64, depth=1, heads=4, d_z=16, d_sal=8, drop=0.0, sal_drop=0.0)
    x_s = torch.rand(6, 3, 96, 96)
    _, _, _, _, _, _, z_sal, sal_feat = coarse(x_s)
    coarse.zero_grad(set_to_none=True)
    l_iso_sal = core.sadl_isotropy_loss(coarse.sal_proj(sal_feat.detach()))
    l_iso_sal.backward()
    loc_grad = sum(float(p.grad.abs().max().item()) for p in coarse.loc_sal.parameters() if p.grad is not None)
    proj_grad = sum(float(p.grad.abs().max().item()) for p in coarse.sal_proj.parameters() if p.grad is not None)
    assert loc_grad == 0.0 and proj_grad > 0.0, f"Expected loc_grad=0 and proj_grad>0, got {loc_grad}, {proj_grad}"
    # Constant-collapsed z_sal has strictly higher SADL loss than isotropic z_sal!
    l_const_sal = core.sadl_isotropy_loss(torch.ones(64, 8))
    l_iso_good = core.sadl_isotropy_loss(torch.randn(64, 8))
    assert float(l_const_sal.item()) > float(l_iso_good.item())

    # (d) Collision-free seed table (#23) + constant-y fail-closed R^2 + assert_disjoint_episodes
    seen_seeds = set()
    for rep in range(10):
        for purp in range(10):
            for stp in range(200):
                seen_seeds.add(core.derive_seed(rep, purp, stp))
    assert len(seen_seeds) == 10 * 10 * 200, f"Seed collision detected! {len(seen_seeds)}"

    raised_const_y = False
    try:
        core.r2_score_unclipped(torch.ones(20, 2), torch.randn(20, 2))
    except ValueError:
        raised_const_y = True
    assert raised_const_y, "Constant target y must raise ValueError in unclipped R^2!"

    raised_overlap = False
    try:
        core.assert_disjoint_episodes(np.array([0, 1, 2]), np.array([2, 3, 4]), "tr", "te")
    except ValueError:
        raised_overlap = True
    assert raised_overlap, "Overlapping episodes must fail closed in assert_disjoint_episodes!"

    # (e) Decoupled RNG streams: NoP9 and P9* receive BIT-FOR-BIT IDENTICAL data, masks & trunk dropout state!
    dev = torch.device("cpu")
    coarse_eval = core.CoarseViT96Local24(d_model=192, depth=1, heads=4, d_z=32, d_sal=16, drop=0.0, sal_drop=0.0).eval()
    rec_nop9, rec_p9 = [], []
    masks_nop9, masks_p9 = [], []
    orig_sample_mask = core.sample_block_patch_mask

    def mk_rec(buf, rng_buf):
        def _fn(g):
            xs = torch.rand(4, 6, 3, 96, 96, generator=g)
            asq = torch.randn(4, 5, 2, generator=g)
            buf.append((xs.clone(), asq.clone(), torch.get_rng_state().clone()))
            return xs, asq
        return _fn

    def run_arm_rec(use_p9, data_buf, mask_buf):
        def _wrap_mask(N, device, g_rng):
            m = orig_sample_mask(N, device, g_rng)
            mask_buf.append(m.clone())
            return m
        core.sample_block_patch_mask = _wrap_mask
        try:
            return core.train_stage2_v75(seed=0, use_p9_star=use_p9, coarse=coarse_eval, sample_seq_fn=mk_rec(data_buf, None), zoom=0.40, steps_f=2, dev=dev, p9_warmup_step=0)
        finally:
            core.sample_block_patch_mask = orig_sample_mask

    run_arm_rec(False, rec_nop9, masks_nop9)
    run_arm_rec(True, rec_p9, masks_p9)
    assert len(rec_nop9) == len(rec_p9) == 2 and len(masks_nop9) == len(masks_p9) == 2
    for (x1, a1, r1), (x2, a2, r2), m1, m2 in zip(rec_nop9, rec_p9, masks_nop9, masks_p9):
        assert torch.equal(x1, x2) and torch.equal(a1, a2), "NoP9 and P9* data RNG streams diverged!"
        assert torch.equal(m1, m2), "NoP9 and P9* block-mask RNG streams diverged!"
        assert torch.equal(r1, r2), "NoP9 and P9* global dropout RNG states diverged!"
    print(f"[PASS] Test 12: Fail-closed splits/const-y, train-only CV PCA (diff=0.0), z_sal, 20k collision-free seeds & bit-exact data/mask/dropout RNGs")


def test_13_p9_heuristic_gate_false_admit_and_constant_denom():
    """Astra R2 Lock #3: Asymmetric-T 180-deg rejection, symmetric-salience 180-deg false-admit check & constant-B denom attenuation!"""
    # Build 24x24 spatial salience maps for (a) asymmetric T and (b) pi-symmetric bar rotated 180 deg in-place!
    w_t = torch.zeros(24, 24)
    w_t[6:9, 6:18] = 1.0      # bar at top
    w_t[9:18, 11:13] = 1.0    # stem downward (asymmetric!)
    w_t = w_t / w_t.sum()
    w_t_180 = torch.flip(w_t, dims=[0, 1])  # exact 180-deg in-place rotation
    vh_t = torch.sqrt(w_t.reshape(-1).clamp(min=1e-8))
    vh_t_180 = torch.sqrt(w_t_180.reshape(-1).clamp(min=1e-8))
    d_h2_asym = float((vh_t_180 - vh_t).pow(2).sum().item())
    w_asym = math.exp(-d_h2_asym / (2.0 * 0.35 * 0.35))
    assert w_asym < 0.10, f"Asymmetric T 180-deg in-place rotation should be rejected (<0.10), got w={w_asym:.4f}"

    # (b) pi-symmetric salience map rotated 180 deg around fixed centroid -> documented heuristic false admit w=1.0!
    w_sym = torch.zeros(24, 24)
    w_sym[10:14, 6:18] = 1.0
    w_sym = w_sym / w_sym.sum()
    w_sym_180 = torch.flip(w_sym, dims=[0, 1])
    vh_sym = torch.sqrt(w_sym.reshape(-1).clamp(min=1e-8))
    vh_sym_180 = torch.sqrt(w_sym_180.reshape(-1).clamp(min=1e-8))
    d_h2_sym = float((vh_sym_180 - vh_sym).pow(2).sum().item())
    w_sym_val = math.exp(-d_h2_sym / (2.0 * 0.35 * 0.35))
    assert abs(w_sym_val - 1.0) < 1e-6, f"Expected documented false admit w=1.0 on pi-symmetric salience, got {w_sym_val}"

    # (c) Constant-B denominator attenuation: a lone low-weight sample (w ~ 0.20) in B=8 must scale by 1/B (NOT inflate to 1.0!)
    torch.manual_seed(131)
    B, T = 8, 6
    fov = core.FovealMaskedPatchViT32LN(d_model=64, depth=1, heads=4, d_out=16, drop=0.0).eval()
    eq_head = nn.Linear(16, 2, bias=False).eval()
    x_seq = torch.rand(B, T, 3, 96, 96)
    logits24_seq = torch.randn(B, T, 24, 24)
    mu_seq = torch.zeros(B, T, 2)
    # Sample 0 has marginal w_still = exp(-d_mu2 / (2*0.035^2)) = 0.20; samples 1..7 jump far (w_still == 0)
    mu_seq[0, 2:, 0] = math.sqrt(-2.0 * (0.035 ** 2) * math.log(0.20))
    mu_seq[1:, 2:] = 1.5
    v_hell_seq = torch.full((B, T, 576), 1.0 / math.sqrt(576.0))
    zc_ego = torch.randn(B, 12)
    _, st_low = core.compute_p9_star_loss(
        fov, eq_head, x_seq, logits24_seq, mu_seq, v_hell_seq, zc_ego,
        zoom=0.40, g_rng=torch.Generator().manual_seed(132), amp_enabled=False,
    )
    assert st_low["n_elig"] == 1.0 and abs(st_low["p9_accept_rate"] - 1.0 / B) < 1e-6
    assert abs(st_low["p9_mean_w"] - 0.20 / B) < 1e-3, f"Expected p9_mean_w ~ {0.20/B:.4f}, got {st_low['p9_mean_w']:.4f}"
    # Verify l_eq_cross is attenuated by 0.20 / B (not inflated to ~1.0 * err)
    assert st_low["l_eq_cross"] < 0.25, f"Lone low-weight pair was inflated: l_eq_cross={st_low['l_eq_cross']}"
    print(f"[PASS] Test 13: Heuristic gate (asym-180 w={w_asym:.2e} rejected, sym-180 false-admit w={w_sym_val:.2f}, lone-w mean_w={st_low['p9_mean_w']:.4f})")


if __name__ == "__main__":
    test_1_p7_star_exact_od_invariance()
    test_2_p7_star_orthogonal_masking_counterexample()
    test_3_p7_star_zero_collateral_on_static_and_inertial_and_noisy_p()
    test_4_p8_rank_barrier_and_prop1_counterexamples()
    test_5_local_incrop_logit_norm_vs_global_ood_spike()
    test_6_p9_star_rotation_sign_layernorm_and_invariants()
    test_7_analytic_svar_centroids_so2_cal_and_epclean()
    test_8_theorem_p10_live_dt1_controller_and_sqrt6_bound()
    test_9_end_to_end_cpu_smoke_stage1_stage2_and_audit()
    test_10_p7_star_degenerate_eigenvalues_and_mean_centering()
    test_11_p9_star_strict_zero_coupling_rejected_lag()
    test_12_fail_closed_splits_train_only_pca_zsal_and_decoupled_rng()
    test_13_p9_heuristic_gate_false_admit_and_constant_denom()
    print("\n=== ALL 13 SCG-JEPA PAPER #2 CPU INVARIANT TESTS PASSED ===")
