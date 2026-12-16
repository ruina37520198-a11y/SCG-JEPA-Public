# SCG-JEPA: Structured Controllable-Geometry Joint-Embedding Predictive Architectures

**Companion Papers #1 (v6.8 Audited) & #2 (v8.2 Audited) — Theory, CPU Invariants, and Reproducible Scripts**

[![Paper #1 PDF](https://img.shields.io/badge/Paper%20%231-v6.8%20PDF-blue.svg)](paper1/scg_jepa_paper.pdf)
[![Paper #2 PDF](https://img.shields.io/badge/Paper%20%232-v8.2%20PDF-purple.svg)](paper2/scg_jepa_paper2.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25292372.svg)](https://doi.org/10.5281/zenodo.25292372)

> **Epistemic Discipline Notice**: SCG-JEPA is a falsification-driven research program. Every claim separates **claim types** (`[Proven]`, `[Axiom]`, `[Hypothesis]`) from **empirical verdicts** (`Supported`, `Partial / Confounded / Conditional`, `Not Supported`, `Falsified`). Both papers in this public release have undergone full internal cross-paper auditing (`A1–A5`, `B1–B14`, `C1–C14`) so all scopes, negative results, compute asymmetries, and statistical limits are disclosed transparently.

---

## Papers Included

### 1. Paper #1 — *SCG-JEPA v6.8: Structured Controllable-Geometry JEPAs* ([PDF](paper1/scg_jepa_paper.pdf) | [LaTeX](paper1/scg_jepa_paper.tex))
- **Theory (`P1–P6`)**: Nine scoped results (four tightened literature scopes + five new proofs), including linear stacked-history anti-smuggling (`P3b`), shared-disturbance $O(h^2)$ counterfactual bounds (`P4`), ego shielding (`P5a`), same-horizon additive OOD arbitrage (`P5b`), stochastic stepwise-capped Bellman triangle inequality (`P5c`), and Cartan moving-frame $\mathrm{SE}(2)$ factorization (`P6`).
- **Ten Script-Pre-Specified GPU Suites ($n=12/16$ seeds, Holm $\alpha < 0.01$)**: Internal suites `V1–V6, V2b, V2c`, reduced-budget official 29D OGBench AntMaze (`1.77×/2.96×` 2nd-order De Bruijn; `2.03×/3.43×` 1st-order ablation over matched GCBC; below full-budget 1M-step OGBench SOTA), and custom zero-overlap `pymunk` Push-T / Distracting Push-T (`0.938 / 0.923` linear $b\mathrm{Rot}$, `15/16` passes; Distracting `T7` Not Supported, $p=0.1274$).
- **Scope Boundary**: Subsequent v6.9 stress tests (documented in Paper #2) exposed three structural ceilings of handcrafted Cartan-$C_4$ (monochrome OOD `0.432`, $C_4$ cross `0.017`, official `96×96` human demos `0.132/0.090`), motivating its retirement in Paper #2. Appendix B (`experiments/paper1_exploratory_3d/`) documents an exploratory 3-seed 3D multi-view slot prototype (`v7.5-MVSlot`, zero Holm claims).

### 2. Paper #2 — *SCG-JEPA v8.2: Spectral Excess-Autonomy, Appearance-Invariant Geometry, and Translation-Decoupled Spectral World Models Across 2D and 3D Manipulation* ([PDF](paper2/scg_jepa_paper2.pdf) | [LaTeX](paper2/scg_jepa_paper2.tex) | [Spec](paper2/THEORY_SPEC_v2.md) | [中文稿](paper2/manuscript_paper2_zh_tw.md))
- **Harmonic-Free, Symmetry-Order-Agnostic, Color-Free SSL**: Retires learned/steerable circular harmonic filter banks and $m\in\{1,2\}$ locked convolutions (using fixed Sobel/Laplacian/$|\mathrm{FFT2}|$ edge-spectral cues and self-synthesized RGB counterfactuals, with zero pretrained backbones, zero pixel decoders, zero palette rules, and zero UR5e kinematics).
- **Four Pillars**: Theorem `P7*` (basis-invariant centered whitened spectral excess-autonomy), Theorem `P8` (tight-frame covariance barrier + conditional weighted-MSE CF-MJEPA), Theorem `P9*` (expectation-level Lipschitz orbit-tube synchronization) + v8.1 4-view factorial geometry, and 3D causal token-ablation discovery + 1-step Sobel re-centering + Proposition `P11` windowed $|\mathrm{FFT2}|$ spectral encoding.
- **Observed 3-Seed Results ($n=3$, descriptive only — no formal significance tests; baselines are reduced-budget unaugmented re-implementations)**:
  - **19/19 CPU mathematical invariant tests** (`test_theory_invariants.py`, `test_v80_invariants.py`, `test_v81_geom_invariants.py`).
  - **2D Monochrome / Official Push-T / Fixed-Zoom $C_4$ Cross**: Monochrome ID/OOD `0.967/0.945`; Official Distracting ID/OOD lin `0.713/+0.500` (v8.0) and ID `0.749` / MLP `0.899` / OOD `0.396` (v8.1); fixed-`zoom=0.43` $C_4$ cross ID/OOD `0.825/0.698` (`0.701` without P9*). Live Push-T reports both **Raw Max and Final coverage** (`v8.0` OOD PixPos `0.526 max / 0.308 final`; `v8.1 18D-h_geom` `0.652 max / 0.516 final` OOD-bg, `0.595 max / 0.425 final` recolored).
  - **Custom-Collected 3D `OGBench visual-cube-single-v0` ($64\times 64$)**: Distracting 3D $C_4$ block yaw `0.304` lin / `0.495` MLP (`9.55°` MAE; comparator means $\le -0.023$), `21×–24×` lower distractor leakage (`0.024`), and `50.0%` live 5-task SR vs. `CALI-SV` `35.6%` and `LeWM-Wide` `4.4%` (`3/3` seeds).
- **Honest Open Limits**: `CALI-SV` leads clean-only control (`0.476/0.204` PurePx Push-T; `62.2%` Clean 3D); 2D representation gains decouple partially from live coverage; Seed 0 and the single `unseen_ood_distract` pattern overlapped with development; and extreme 3D Unseen-OOD live control collapses to `0%` in v8.2.

---

## Repository Structure

```text
.
├── paper1/                          # Paper #1 (v6.8 audited): .tex, .pdf, references.bib, figures/
├── paper2/                          # Paper #2 (v8.2 audited): .tex, .pdf, refs_paper2.bib, specs
├── experiments/
│   ├── paper1_internal/             # V1–V6, V2b, V2c scripts (exp_v1.py .. exp_v6.py)
│   ├── paper1_external/             # AntMaze v6.7 & Push-T v6.6/v6.7/v6.8 scripts
│   ├── paper1_exploratory_3d/       # Appendix B 3-camera MVSlot prototype scripts
│   ├── paper2_2d/                   # v7.5.2, v8.0, v8.1 cores, CPU tests T1–T19, 3-seed runners
│   └── paper2_3d/                   # 3D OGBench data compositor, scg_cube3d_core.py, benchmark
├── results/
│   ├── paper1_internal/             # Full JSON results, manifests, digests (V1–V6, V2c, V5)
│   ├── paper1_external/             # AntMaze v6.7 & Push-T v6.7/v6.8 JSONs & digests
│   ├── paper1_exploratory_3d/       # Appendix B JSON results
│   └── paper2/                      # v6.9, v8.0, v8.1, and 3D v5 verified JSON digests
├── CITATION.cff
├── LICENSE                          # MIT
└── requirements.txt
```

---

## Quick Verification (CPU Invariant Suite — T1 to T19)

```bash
pip install -r requirements.txt

# Paper #2 CPU Invariants (T1–T19)
python experiments/paper2_2d/test_theory_invariants.py
python experiments/paper2_2d/test_v80_invariants.py
python experiments/paper2_2d/test_v81_geom_invariants.py
```

For Paper #2 3D scripts (`experiments/paper2_3d/`), include `experiments/paper2_2d` on `PYTHONPATH`:

```bash
PYTHONPATH=experiments/paper2_2d:experiments/paper2_3d python experiments/paper2_3d/exp_cube3d_benchmark.py --smoke
```

## License

MIT License — see [LICENSE](LICENSE).
