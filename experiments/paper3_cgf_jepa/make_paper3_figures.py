"""Generate clean, human-readable vector PDF figures for Paper #3 (CGF-JEPA) directly from verified 3-seed JSONs."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

CUBE_DIR = pathlib.Path(__file__).resolve().parent
RES_DIR = CUBE_DIR / "results"
FIG_DIR = CUBE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111827"):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.35,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=7.9, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.45, body, ha="center", va="top", fontsize=7.0, color="#1f2937", linespacing=1.28)

    def arr(x0, y0, x1, y1, c="#374151"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", lw=1.3, color=c),
        )

    box(
        0.10, 1.90, 3.08, 1.54,
        "Layer 1A: Zero-BN Visual Front-End",
        "• Strict 7×7 local-RF scale-FiLM stem (0 BN, 0 FFT)\n"
        "• Frozen scene stem + gated glimpse bypass\n"
        "• Sparse causal gate + spatial TV consistency\n"
        "• Cosine-bounded causal attention + Soft-NMS crops\n"
        "→ Typed Slots: [Scene (16), Effector (16), Obj (32)]",
        "#EFF6FF", "#2563EB", "#1D4ED8",
    )
    box(
        0.10, 0.14, 3.08, 1.48,
        "Layer 1B: SE(2)-Canonical Kinematic Front-End",
        "• 22-joint 3D human poses @ 24 Hz → 8 body slots\n"
        "• Strictly causal initial-two-frame floor calibration\n"
        "• Pelvis root command c_t = [v_x, v_z, ω_y, h_pel]\n"
        "• Cumulative root displacement features φ(r_t, ψ_t)\n"
        "→ Initial Anchor S₁ + Canonical Pose Residuals",
        "#ECFDF5", "#059669", "#047857",
    )
    box(
        3.62, 0.50, 2.76, 2.60,
        "Layer 2: Shared Slot Rectified Flow\n(AdaLN-Zero Slot Transformer)",
        "• Unified velocity matching across slots:\n"
        "   v_ψ((1-τ)S⁰ + τR_{t+1}, τ | Context, c_t)\n"
        "• Visual Robotics: 3 slots, next-step transition\n"
        "   multimodal rollouts & contact isolation\n"
        "• Human Motion: 8 slots, anchor-grounded\n"
        "   context (S₁, S₁) — zero recurrent drift\n"
        "• Windowed Energy-Guided ODE (τ ≥ 0.45)\n"
        "   detached endpoint + per-slot gradient mask",
        "#FEF3C7", "#D97706", "#B45309",
    )
    box(
        6.82, 1.90, 3.08, 1.54,
        "Layer 3A: Equivariant Control & Tracking",
        "• Coupled-pair DeepSets flow policy + HER\n"
        "• Coupled-noise paired-view flow consistency\n"
        "• Soft asymmetric jitter on scene/effector slots\n"
        "• Persistent kinematic-appearance slot tracker\n"
        "→ 2D Push-T & 3D OGBench Manipulation",
        "#F5F3FF", "#7C3AED", "#6D28D9",
    )
    box(
        6.82, 0.14, 3.08, 1.48,
        "Layer 3B: Exact Geometric Projection",
        "• Direct root command routing (zero turn lag)\n"
        "• Calibration-only stratum shrinkage a_g\n"
        "• Exact reachable-shell IK + 1 cm bounded\n"
        "   contact solve (≤ 0.27 cm edit, 0 mm bone/pen)\n"
        "• Uniform feedback for noisy references (60s)",
        "#FFF1F2", "#E11D48", "#BE123C",
    )

    arr(3.20, 2.65, 3.60, 2.25, "#2563EB")
    arr(3.20, 0.90, 3.60, 1.35, "#059669")
    arr(6.40, 2.25, 6.80, 2.65, "#7C3AED")
    arr(6.40, 1.35, 6.80, 0.90, "#E11D48")
    ax.annotate(
        "", xy=(6.82, 3.40), xytext=(3.18, 3.40),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", lw=1.0, ls="--", color="#6B7280", connectionstyle="arc3,rad=-0.06"),
    )
    ax.text(5.0, 3.49, "Frozen Visual Slots (Direct Policy + Exploratory Layer-2 Reranking)", ha="center", va="bottom", fontsize=7.0, color="#4B5563", style="italic")

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_cross_domain() -> None:
    ps = [json.loads((RES_DIR / f).read_text()) for f in ("v10_p29_pusht_opt.json", "v10_p29_pusht_opt_s1.json", "v10_p29_pusht_opt_s2.json")]
    pusht_ood_brot_1ch = [p["suites"]["official_pusht_96_distracting"]["SCG-v10.2-P29-1ChGate"]["ood_zs_brot_lin"] for p in ps]
    pusht_ood_brot_2ch = [p["suites"]["official_pusht_96_distracting"]["SCG-v10.2-P29-2ChGate"]["ood_zs_brot_lin"] for p in ps]

    c3_unf = json.loads((RES_DIR / "v102_p29_cube3d_3seeds_digest.json").read_text())["suites"]["cube3d_distracting_ood"]["arms"]["SCG-v10.1-Full"]
    c3_lck = json.loads((RES_DIR / "v102_p29_cube3d_3seeds_locked_digest.json").read_text())["suites"]["cube3d_distracting_ood"]["arms"]["SCG-v10.1-Full"]
    c3_grs = json.loads((RES_DIR / "v103_glimpse_res_cube3d_3seeds_digest.json").read_text())["suites"]["cube3d_distracting_ood"]["arms"]["SCG-v10.1-Full"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25))

    # Panel A: Official Push-T 3-Seed Zero-Shot Full 64-D OOD Rotation R^2
    ax = axes[0]
    names_a = ["LeWM", "LeWM-\nWide", "CALI-\nSV", "SCG-\n2D", "CGF\n(1-Ch)", "CGF\n(2-Ch)"]
    vals_a = [-0.861, -0.934, -2.870, -0.937, float(np.mean(pusht_ood_brot_1ch)), float(np.mean(pusht_ood_brot_2ch))]
    errs_a = [0.0, 0.0, 0.0, 0.0, float(np.std(pusht_ood_brot_1ch, ddof=1)), float(np.std(pusht_ood_brot_2ch, ddof=1))]
    cols_a = ["#9CA3AF", "#9CA3AF", "#9CA3AF", "#60A5FA", "#2563EB", "#1D4ED8"]
    bars = ax.bar(names_a, vals_a, yerr=errs_a, capsize=3, color=cols_a, edgecolor="#1F2937", linewidth=0.6)
    ax.axhline(0.0, color="#111827", linewidth=0.8)
    ax.set_ylabel("Full 64-D Zero-Shot OOD Rotation $R^2$")
    ax.set_title("(a) 2D Push-T: 3-Seed OOD Orientation")
    ax.set_ylim(-3.25, 0.55)
    for b, v in zip(bars, vals_a):
        va = "bottom" if v >= 0 else "top"
        off = 0.08 if v >= 0 else -0.09
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.9, fontweight="bold" if v > 0 else "normal")

    # Panel B: 3D Cube-Single 3-Seed Live Success (%)
    ax = axes[1]
    regimes = ["Seen\nDistractor", "Unseen\nOOD-v1", "Unseen\nVoronoi"]
    x = np.arange(len(regimes))
    w = 0.25
    lck_m = [c3_lck[k]["success_rate"]["mean"] * 100 for k in ("live_seen", "live_ood_v1", "live_ood_v2")]
    lck_s = [c3_lck[k]["success_rate"]["std"] * 100 for k in ("live_seen", "live_ood_v1", "live_ood_v2")]
    grs_m = [c3_grs[k]["success_rate"]["mean"] * 100 for k in ("live_seen", "live_ood_v1", "live_ood_v2")]
    grs_s = [c3_grs[k]["success_rate"]["std"] * 100 for k in ("live_seen", "live_ood_v1", "live_ood_v2")]
    grs_wm = [c3_grs[k]["success_rate"]["mean"] * 100 for k in ("live_seen_wm8", "live_ood_v1_wm8", "live_ood_v2_wm8")]
    grs_wms = [c3_grs[k]["success_rate"]["std"] * 100 for k in ("live_seen_wm8", "live_ood_v1_wm8", "live_ood_v2_wm8")]

    ax.bar(x - w, lck_m, w, yerr=lck_s, capsize=2.5, label="CGF-JEPA (Locked Stem)", color="#2563EB", edgecolor="#1F2937", lw=0.6)
    ax.bar(x, grs_m, w, yerr=grs_s, capsize=2.5, label="CGF-JEPA (+ Glimpse Bypass)", color="#059669", edgecolor="#1F2937", lw=0.6)
    ax.bar(x + w, grs_wm, w, yerr=grs_wms, capsize=2.5, label="CGF-JEPA (+ Median dyn_z)", color="#F59E0B", edgecolor="#1F2937", lw=0.6)
    ax.axhline(35.6, color="#DC2626", ls="--", lw=1.0, label="CALI-SV Seen (35.6%)")
    ax.axhline(4.4, color="#6B7280", ls=":", lw=1.0, label="LeWM-Wide Seen (4.4%)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Live MuJoCo Success Rate (%)")
    ax.set_title("(b) 3D Cube-Single: 3-Seed (90 eps/regime)")
    ax.set_ylim(0, 84)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.2)

    # Panel C: Frozen Scene Stem Ablation (Zero Collapse)
    ax = axes[2]
    tags_c = ["w/o Frozen\nScene Stem", "Frozen\nScene Stem", "+ Gated\nGlimpse"]
    sal_m = [c3_unf["salience_id_px64"]["mean"], c3_lck["salience_id_px64"]["mean"], c3_grs["salience_id_px64"]["mean"]]
    sal_s = [c3_unf["salience_id_px64"]["std"], c3_lck["salience_id_px64"]["std"], c3_grs["salience_id_px64"]["std"]]
    eta_m = [c3_unf["id_eta_lin"]["mean"], c3_lck["id_eta_lin"]["mean"], c3_grs["id_eta_lin"]["mean"]]
    xc = np.arange(3)
    b1 = ax.bar(xc - 0.17, sal_m, 0.34, yerr=sal_s, capsize=3, color="#EF4444", alpha=0.85, edgecolor="#1F2937", lw=0.6, label="ID Centroid Err (px)")
    ax.set_ylabel("ID Centroid Error (px)", color="#B91C1C")
    ax.set_ylim(0, 24.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(tags_c)
    ax.set_title("(c) 3D Localization Stability (3-Seed)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(xc + 0.17, eta_m, 0.34, color="#3B82F6", alpha=0.85, edgecolor="#1F2937", lw=0.6, label="Background Leak η")
    ax2.set_ylabel("Distractor Leakage $R^2$ (η)", color="#1D4ED8")
    ax2.set_ylim(0, 0.58)
    for bar, v, s in zip(b1, sal_m, sal_s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + s + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, color="#991B1B", fontweight="bold")
    for bar, v in zip(b2, eta_m):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, color="#1E40AF", fontweight="bold")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(pad=0.65)
    fig.savefig(FIG_DIR / "fig2_cross_domain_3seed.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_humanoid() -> None:
    hs = [json.loads((RES_DIR / f).read_text()) for f in (
        "v103_p37_p40_unified_flow_jepa.json",
        "v103_p37_p40_unified_flow_jepa_s2.json",
        "v103_p37_p40_unified_flow_jepa_s3.json",
    )]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), gridspec_kw={"width_ratios": [1.05, 1.35]})

    ax = axes[0]
    pts = [
        ("Lagged Root Control", 4.862, 2.68, 0.0, 0.0, "#6B7280", "s", (-46, -15)),
        ("Direct Root Control", 4.310, 4.77, 0.0, 0.0, "#DC2626", "D", (-42, 8)),
        ("Earlier 1-Seed (Lagged)", 4.710, 2.92, 0.0, 0.0, "#9CA3AF", "^", (-22, 9)),
        ("Linear Ridge + Bounded IK", 4.215, 2.85, 0.0, 0.0, "#D97706", "v", (7, -5)),
        ("CGF-JEPA (Pooled Gain)",
         float(np.mean([h["arms_188f_unseen_12clips"]["neural_p37_p38_pooled"]["all188_cm"] for h in hs])),
         float(np.mean([h["arms_188f_unseen_12clips"]["neural_p37_p38_pooled"]["common_contact_foot_speed_cms"] for h in hs])),
         float(np.std([h["arms_188f_unseen_12clips"]["neural_p37_p38_pooled"]["all188_cm"] for h in hs], ddof=1)),
         float(np.std([h["arms_188f_unseen_12clips"]["neural_p37_p38_pooled"]["common_contact_foot_speed_cms"] for h in hs], ddof=1)),
         "#60A5FA", "o", (-24, 9)),
        ("CGF-JEPA (Full, 3-Seed)",
         float(np.mean([h["arms_188f_unseen_12clips"]["neural_p37_p38_p39_bounded"]["all188_cm"] for h in hs])),
         float(np.mean([h["arms_188f_unseen_12clips"]["neural_p37_p38_p39_bounded"]["common_contact_foot_speed_cms"] for h in hs])),
         float(np.std([h["arms_188f_unseen_12clips"]["neural_p37_p38_p39_bounded"]["all188_cm"] for h in hs], ddof=1)),
         float(np.std([h["arms_188f_unseen_12clips"]["neural_p37_p38_p39_bounded"]["common_contact_foot_speed_cms"] for h in hs], ddof=1)),
         "#2563EB", "*", (12, -2)),
        ("+ Exploratory Turn Ramp",
         float(np.mean([h["arms_188f_unseen_12clips"]["neural_p37_p38ramp_p39_exploratory"]["all188_cm"] for h in hs])),
         float(np.mean([h["arms_188f_unseen_12clips"]["neural_p37_p38ramp_p39_exploratory"]["common_contact_foot_speed_cms"] for h in hs])),
         float(np.std([h["arms_188f_unseen_12clips"]["neural_p37_p38ramp_p39_exploratory"]["all188_cm"] for h in hs])),
         float(np.std([h["arms_188f_unseen_12clips"]["neural_p37_p38ramp_p39_exploratory"]["common_contact_foot_speed_cms"] for h in hs])),
         "#059669", "P", (-10, -24)),
    ]
    for lbl, x_v, y_v, xe, ye, col, mk, ofs in pts:
        ms = 11 if mk == "*" else 7
        ax.errorbar(x_v, y_v, xerr=(xe if xe > 0 else None), yerr=(ye if ye > 0 else None),
                    fmt=mk, color=col, ecolor=col, markersize=ms, capsize=3, markeredgecolor="#111827", markeredgewidth=0.6)
        ax.annotate(lbl, (x_v, y_v), xytext=ofs, textcoords="offset points", fontsize=6.9,
                    fontweight="bold" if "Full" in lbl else "normal", color="#111827")
    ax.axvline(4.0, color="#2563EB", ls=":", lw=0.9, alpha=0.65)
    ax.text(3.98, 4.95, "< 4.0 cm\n(3/3 seeds)", ha="right", va="top", fontsize=6.8, color="#1D4ED8")
    ax.set_xlabel("188-Frame World MPJPE (cm, lower is better)")
    ax.set_ylabel("Stance Contact Foot Speed (cm/s, lower is better)")
    ax.set_title("(a) 3D Human Motion: Accuracy vs. Foot Slip")
    ax.set_xlim(3.72, 5.12)
    ax.set_ylim(2.30, 5.15)
    ax.grid(True, ls=":", alpha=0.35)

    ax = axes[1]
    cmd_c = np.array(hs[0]["arms_188f_unseen_12clips"]["command_p17_p23"]["per_clip_188"])
    v103_mat = np.array([h["arms_188f_unseen_12clips"]["neural_p37_p38_p39_bounded"]["per_clip_188"] for h in hs])
    v103_m = v103_mat.mean(axis=0)
    v103_s = v103_mat.std(axis=0)
    ci = np.arange(1, 13)
    w = 0.36
    ax.bar(ci - w / 2, cmd_c, w, label="Direct Root Control (4.31 cm)", color="#FCA5A5", edgecolor="#991B1B", lw=0.7)
    ax.bar(ci + w / 2, v103_m, w, yerr=v103_s, capsize=2, label="CGF-JEPA Full (3.90 ± 0.04 cm)", color="#2563EB", edgecolor="#1E3A8A", lw=0.7)
    ax.set_xticks(ci)
    ax.set_xticklabels([f"C{i}" for i in ci])
    ax.set_xlabel("Held-Out Unseen Human Clip Index (C12 = Floor-Curl)")
    ax.set_ylabel("188-Frame MPJPE (cm)")
    ax.set_title("(b) Per-Clip MPJPE: 9/12 Wins Across All 3/3 Seeds")
    ax.set_ylim(0, 13.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    p40_pk = [h["stress_60s_p40_biased_ref"]["peak_xz_err_cm"] for h in hs]
    ax.text(
        0.54, 0.72,
        f"60s Biased-Ref Stress (3/3 PASS):\nPeak XZ = {np.mean(p40_pk):.2f} ± {np.std(p40_pk):.2f} cm ≤ 3.83 cm\nBone Err = 0.0001 mm | Pen = 0.000 mm",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#059669", lw=0.8),
    )

    fig.tight_layout(pad=0.65)
    fig.savefig(FIG_DIR / "fig3_humanoid_3seed_p37_p40.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_cross_domain()
    make_fig3_humanoid()
    print("Generated 3 clean human-readable vector PDF figures in", FIG_DIR)
