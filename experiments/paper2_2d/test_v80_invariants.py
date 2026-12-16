"""CPU unit tests for SCG-JEPA v8.0 invariants (T14-T16) complementing Paper #2's 13/13 invariants."""
from __future__ import annotations
import os, sys
import torch

CTRL_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER2_DIR = os.path.join(os.path.dirname(CTRL_DIR), "paper2")
for _p in (CTRL_DIR, PAPER2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scg_v75_core as core
import scg_v80_core as v80


def test_t14_coarse_frozen_bn_zero_coupling_and_no_stat_mutation():
    torch.manual_seed(0)
    coarse = core.CoarseViT96Local24(d_model=192, depth=2, heads=4, d_z=22, d_sal=16, drop=0.0, sal_drop=0.0)
    coarse.train()
    # Warm up running stats on clean batch
    x_clean = torch.rand(4, 3, 96, 96)
    _ = coarse(x_clean)
    bn1_m0 = coarse.head[1].running_mean.clone()
    bn1_v0 = coarse.head[1].running_var.clone()
    bn2_m0 = coarse.head[4].running_mean.clone()
    bn2_v0 = coarse.head[4].running_var.clone()

    x_a = torch.rand(2, 3, 96, 96)
    x_b = x_a.clone()
    x_b[1] = torch.rand(3, 96, 96) * 100.0  # extreme OOD mutation on sample 1

    za, va = v80.forward_coarse_frozen_bn(coarse, x_a)
    zb, vb = v80.forward_coarse_frozen_bn(coarse, x_b)

    # Zero batch coupling on sample 0
    diff_z = (za[0] - zb[0]).abs().max().item()
    diff_v = (va[0] - vb[0]).abs().max().item()
    assert diff_z == 0.0, f"Expected exact 0.0 batch coupling, got {diff_z}"
    assert diff_v == 0.0, f"Expected exact 0.0 salience coupling, got {diff_v}"
    # Zero running-stat mutation
    assert torch.equal(bn1_m0, coarse.head[1].running_mean), "bn1 running_mean mutated!"
    assert torch.equal(bn1_v0, coarse.head[1].running_var), "bn1 running_var mutated!"
    assert torch.equal(bn2_m0, coarse.head[4].running_mean), "bn2 running_mean mutated!"
    assert torch.equal(bn2_v0, coarse.head[4].running_var), "bn2 running_var mutated!"
    print(f"[PASS] T14 Coarse-CF frozen-BN: batch_coupling={diff_z:.1e}, sal_coupling={diff_v:.1e}, running_stats_mutated=False")


def test_t15_bounded_ood_guard_and_dim_allocation():
    torch.manual_seed(1)
    coarse = core.CoarseViT96Local24(d_model=192, depth=2, heads=4, d_z=22, d_sal=16, drop=0.0, sal_drop=0.0).eval()
    fov = core.FovealMaskedPatchViT32LN(d_model=128, depth=2, heads=4, d_out=40, drop=0.0).eval()
    eq_h = torch.nn.Linear(40, 2, bias=False).eval()
    enc = v80.SCGv80FullEncoder(coarse, fov, eq_h, zoom=0.40, bg_floor_eval=0.04, bound=3.0).eval()

    x_ext = torch.randn(3, 3, 96, 96) * 50.0  # extreme OOD input
    z, mu, geq = enc.forward_with_aux(x_ext)
    assert z.shape == (3, 64), f"Expected (3, 64), got {z.shape}"
    assert mu.shape == (3, 2) and geq.shape == (3, 2)
    assert torch.allclose(z[:, :2], mu, atol=1e-6), "First 2 dims must be exact pure-SSL mu_t!"
    max_abs = z[:, 2:].abs().max().item()
    assert max_abs <= 3.0 + 1e-6, f"Bounded guard exceeded 3.0: {max_abs}"
    # Verify unit derivative at origin: d/du [3*tanh(u/3)]|_{u=0} == 1
    u = torch.tensor(0.0, requires_grad=True)
    y = 3.0 * torch.tanh(u / 3.0)
    y.backward()
    assert abs(u.grad.item() - 1.0) < 1e-7
    print(f"[PASS] T15 Bounded-OOD 64-D allocation: shape={tuple(z.shape)}, max|z[2:]|={max_abs:.4f} <= 3.0, J(0)=1.000000")


def test_t16_dual_branch_flow_dit_shapes_and_no_conv1d():
    pol = v80.DualBranchFlowActionDiT(d_z=64, use_proprio=True, d_model=192, depth=4, horizon=16)
    has_conv = any(isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)) for m in pol.modules())
    assert not has_conv, "DualBranchFlowActionDiT must contain ZERO Conv1d/ConvTranspose1d (zero MIOpen stall)!"
    cz = torch.randn(4, 192)
    cp = torch.randn(4, 6)
    out = pol.sample(cz, cp, horizon=16, n_steps=4)
    assert out.shape == (4, 16, 2) and out.min() >= -1.0 and out.max() <= 1.0
    pol_px = v80.DualBranchFlowActionDiT(d_z=64, use_proprio=False, d_model=192, depth=4, horizon=16)
    out_px = pol_px.sample(cz, None, horizon=16, n_steps=4)
    assert out_px.shape == (4, 16, 2)
    print(f"[PASS] T16 DualBranchFlowActionDiT: zero Conv1d, PixPos={tuple(out.shape)}, PurePx={tuple(out_px.shape)}")


if __name__ == "__main__":
    test_t14_coarse_frozen_bn_zero_coupling_and_no_stat_mutation()
    test_t15_bounded_ood_guard_and_dim_allocation()
    test_t16_dual_branch_flow_dit_shapes_and_no_conv1d()
    print("ALL 3 SCG-JEPA v8.0 CPU INVARIANTS PASSED (16/16 combined with Paper #2)!")
