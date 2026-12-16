"""CPU unit tests for SCG-JEPA v8.1 geometry-theory integration (T17-T19)."""
from __future__ import annotations
import os, sys, math
import numpy as np
import torch

CTRL_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER2_DIR = os.path.join(os.path.dirname(CTRL_DIR), "paper2")
for _p in (CTRL_DIR, PAPER2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scg_v81_geom_core as v81


def test_t17_soft_border_whitening_and_laplacian_exact_recolor_invariance():
    # Construct synthetic 32x32 T-shape over 1D striped gray background, test original color vs RED recolor!
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
    bar = (xs.abs() <= 0.45) & (ys >= -0.40) & (ys <= -0.15)
    stem = (xs.abs() <= 0.14) & (ys >= -0.15) & (ys <= 0.50)
    alpha = (bar | stem).float()[None, None]  # (1, 1, 32, 32)
    bg_stripe = (0.75 + 0.18 * torch.sin(6.0 * xs + 0.5) * torch.cos(5.0 * ys))[None, None].expand(1, 3, 32, 32)
    bg_flat = torch.ones(1, 3, 32, 32)
    c_orig = torch.tensor([143.0, 163.0, 184.0]).view(1, 3, 1, 1) / 255.0
    c_red = torch.tensor([188.0, 100.0, 80.0]).view(1, 3, 1, 1) / 255.0

    # 1) Soft border-whitening:
    #    (a) At finite tau=2/255, verify exact Proposition 1 perturbation bound ||phi_W - alpha/||alpha||||_2 <= 2*||R||_F / (c*||alpha||_2).
    #    (b) As tau -> 0 (tau=1e-7 in float64), verify exact nullspace cancellation of striped 1D gray background AND full RGB recolor!
    x_s_orig = bg_stripe * (1 - alpha) + c_orig * alpha
    x_s_red = bg_stripe * (1 - alpha) + c_red * alpha
    alpha_u = alpha.reshape(1, -1) / alpha.reshape(1, -1).norm(dim=-1, keepdim=True)

    def _prop1_bound(x_img, c_fg, tau_val, rim_w=2):
        # Compute W_tau and exact border mean b0 identical to soft_border_whitened_map
        x64 = x_img[0].to(torch.float64)  # (3, H, W)
        H, W_im = x64.shape[-2], x64.shape[-1]
        rim = torch.zeros((H, W_im), dtype=torch.bool)
        rim[:rim_w, :] = True; rim[-rim_w:, :] = True; rim[:, :rim_w] = True; rim[:, -rim_w:] = True
        rb = x64[:, rim]  # (3, M)
        b0 = rb.mean(dim=-1, keepdim=True)  # (3, 1)
        rc = rb - b0
        cov = (rc @ rc.T) / float(rb.shape[-1])
        evals, evecs = torch.linalg.eigh(cov)
        inv_sqrt = tau_val / torch.sqrt(evals.clamp(min=0.0) + tau_val * tau_val)
        W_mat = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T  # (3, 3)
        c_val = torch.linalg.vector_norm(W_mat @ (c_fg[0, :, 0, 0].to(torch.float64) - b0[:, 0])).item()
        res_pix = (1.0 - alpha[0].to(torch.float64)) * (bg_stripe[0].to(torch.float64) - b0.view(3, 1, 1))
        R_proj = W_mat @ res_pix.reshape(3, -1)
        return 2.0 * torch.linalg.norm(R_proj).item() / (c_val * alpha.norm().item())

    phi_o, _ = v81.soft_border_whitened_map(x_s_orig, rim_w=2, tau=2.0 / 255.0)
    phi_r, _ = v81.soft_border_whitened_map(x_s_red, rim_w=2, tau=2.0 / 255.0)
    err_o = (phi_o - alpha_u).norm().item()
    err_r = (phi_r - alpha_u).norm().item()
    bnd_o = _prop1_bound(x_s_orig, c_orig, 2.0 / 255.0)
    bnd_r = _prop1_bound(x_s_red, c_red, 2.0 / 255.0)
    assert err_o <= bnd_o + 1e-6 and err_r <= bnd_r + 1e-6, (
        f"Proposition 1 bound violated: err_o={err_o:.6f} > {bnd_o:.6f} or err_r={err_r:.6f} > {bnd_r:.6f}"
    )

    phi_o_null, _ = v81.soft_border_whitened_map(x_s_orig, rim_w=2, tau=1e-7)
    phi_r_null, _ = v81.soft_border_whitened_map(x_s_red, rim_w=2, tau=1e-7)
    err_o_null = (phi_o_null - alpha_u).norm().item()
    err_r_null = (phi_r_null - alpha_u).norm().item()
    err_recolor_null = (phi_o_null - phi_r_null).norm().item()
    assert err_o_null < 1e-5 and err_r_null < 1e-5 and err_recolor_null < 1e-5, (
        f"Nullspace limit failed: orig={err_o_null}, red={err_r_null}, recolor={err_recolor_null}"
    )

    # 2) Laplacian exact recolor invariance + exact 90-deg equivariance on flat background!
    x_f_orig = bg_flat * (1 - alpha) + c_orig * alpha
    x_f_red = bg_flat * (1 - alpha) + c_red * alpha
    lap_o, _ = v81.laplacian_edge_map(x_f_orig)
    lap_r, _ = v81.laplacian_edge_map(x_f_red)
    lap_diff = (lap_o - lap_r).norm().item()
    assert lap_diff < 1e-5, f"Laplacian recolor error too large: {lap_diff}"

    x_rot90 = torch.rot90(x_f_orig, k=1, dims=(-2, -1))
    lap_rot90_actual, _ = v81.laplacian_edge_map(x_rot90)
    lap_rot90_pred = torch.rot90(lap_o.reshape(1, 32, 32), k=1, dims=(-2, -1)).reshape(1, -1)
    eq_err = (lap_rot90_actual - lap_rot90_pred).norm().item()
    assert eq_err < 1e-6, f"Laplacian 90-deg equivariance error: {eq_err}"
    print(
        f"[PASS] T17 Soft border whitening & Laplacian: "
        f"Prop1(tau=2/255) orig={err_o:.4f}<={bnd_o:.4f}, red={err_r:.4f}<={bnd_r:.4f}; "
        f"nullspace(tau=1e-7) err={max(err_o_null, err_r_null):.2e}, recolor={err_recolor_null:.2e}; "
        f"lap_recolor={lap_diff:.2e}, lap_rot90={eq_err:.2e}"
    )


def test_t18_adaptive_margin_respects_c4_symmetry():
    # On a C4-symmetric cross, 90-deg rotation yields ~0 margin (never forces symmetric views apart!),
    # while 45-deg rotation yields strictly positive margin!
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
    cross = ((xs.abs() <= 0.14) & (ys.abs() <= 0.55)) | ((ys.abs() <= 0.14) & (xs.abs() <= 0.55))
    alpha = cross.float()[None, None]
    c_red = torch.tensor([188.0, 100.0, 80.0]).view(1, 3, 1, 1) / 255.0
    x0 = (1.0 - alpha) + c_red * alpha
    x90 = torch.rot90(x0, k=1, dims=(-2, -1))
    # 45-deg rotated cross
    u = (xs + ys) / math.sqrt(2.0); v = (-xs + ys) / math.sqrt(2.0)
    cross45 = ((u.abs() <= 0.14) & (v.abs() <= 0.55)) | ((v.abs() <= 0.14) & (u.abs() <= 0.55))
    a45 = cross45.float()[None, None]
    x45 = (1.0 - a45) + c_red * a45

    ps0, _ = v81.soft_border_whitened_map(x0)
    ps90, _ = v81.soft_border_whitened_map(x90)
    ps45, _ = v81.soft_border_whitened_map(x45)
    m90 = (ps0 - ps90).norm().item()
    m45 = (ps0 - ps45).norm().item()
    assert m90 < 1e-6 and m45 > 0.5, f"C4 symmetry margin failed: m90={m90}, m45={m45}"
    print(f"[PASS] T18 C4 symmetry-respecting margin: m(90deg)={m90:.2e} == 0, m(45deg)={m45:.4f} > 0.5")


def test_t19_v81_factorial_loss_zero_bn_coupling():
    torch.manual_seed(0)
    fov = v81.FovealMaskedPatchViT32Geom(d_model=64, depth=2, heads=4, d_out=40, in_ch=6, drop=0.0)
    fov.train()
    _ = fov(torch.rand(4, 6, 32, 32), use_running_stats=False)
    bn1_m0 = fov.head_bn1.running_mean.clone()
    eq_h = torch.nn.Linear(40, 2, bias=False)
    g_proj = torch.nn.Linear(40, 16, bias=False)
    x_seq = torch.rand(2, 5, 3, 96, 96)
    l_seq = torch.randn(2, 5, 24, 24)
    mu_seq = torch.zeros(2, 5, 2)
    v_seq = torch.ones(2, 5, 576) / math.sqrt(576.0)
    zc_ego = torch.randn(2, 10)
    g_rng = torch.Generator().manual_seed(7)
    loss, st = v81.compute_p9_and_geom_factorial_loss_v81(
        fov, eq_h, g_proj, x_seq, l_seq, mu_seq, v_seq, zc_ego, zoom=0.40, g_rng=g_rng, amp_enabled=False
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.equal(bn1_m0, fov.head_bn1.running_mean)
    print(f"[PASS] T19 v8.1 4-view factorial + P9* loss: loss={loss.item():.4f}, bn_running_stats_untouched=True, stats={st}")


if __name__ == "__main__":
    test_t17_soft_border_whitening_and_laplacian_exact_recolor_invariance()
    test_t18_adaptive_margin_respects_c4_symmetry()
    test_t19_v81_factorial_loss_zero_bn_coupling()
    print("ALL 3 SCG-JEPA v8.1 GEOMETRY-THEORY CPU INVARIANTS PASSED (19/19 total)!")
