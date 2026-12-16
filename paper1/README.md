# SCG-JEPA LaTeX Manuscript (v6.8 + Exploratory Appendix B)

This folder contains the self-contained LaTeX source, verified BibTeX bibliography, and figures for:

> **SCG-JEPA: Structured Controllable-Geometry Joint-Embedding Predictive Architectures for Verifiable World Models**  
> *A Falsification-Driven Theoretical and Empirical Research Program (v6.8)*

## Contents

- `scg_jepa_paper.tex` — Complete publication-ready English LaTeX manuscript (pure ASCII, LF line endings; sealed v6.8 main text covering 9 proven propositions `P1–P6` and 10 in-script pre-specified internal/external benchmark suites, Appendix A per-seed/IEEE-754 diagnostics, and **Exploratory Appendix B** on 3-seed multi-view 2D causal slot tracking & articulated 3D character-motion outlook).
- `references.bib` — 45 verified pure-ASCII BibTeX references (`plainnat` / `natbib`).
- `figures/` — Visual assets embedded in Appendix B and the repository README:
  - `v75_3cam_slot_audit.png` (embedded in Appendix B, Figure 2: single Seed-0 `Yank+2Dist` episode diagnostic)
  - `bimanual_storyboard.png` (Seed-0 `Yank+2Dist` outcome-selected storyboard)
  - `bimanual_scg_vs_intact.gif` (Seed-0 `Yank+2Dist` animated comparison for GitHub README)

## Compiling to PDF

### Option 1: Overleaf
Upload `scg_jepa_paper.tex`, `references.bib`, and the `figures/` directory into an Overleaf project (keep `figures/v75_3cam_slot_audit.png` relative to `scg_jepa_paper.tex`) and compile with **pdfLaTeX** (TeX Live 2023+ recommended).

### Option 2: Local `pdflatex` + `bibtex`
```bash
cd paper
pdflatex -interaction=nonstopmode scg_jepa_paper.tex
bibtex scg_jepa_paper
pdflatex -interaction=nonstopmode scg_jepa_paper.tex
pdflatex -interaction=nonstopmode scg_jepa_paper.tex
```

### Option 3: `tectonic`
```bash
cd paper
tectonic scg_jepa_paper.tex
```

## Notes
- Pure ASCII with uniform LF line endings throughout `scg_jepa_paper.tex` and `references.bib` for maximum TeX compiler portability.
- Main-text Figure 1 (SCG-JEPA architecture diagram) is rendered natively via inline `tikz` (no external image needed).
- Appendix B explicitly separates its exploratory 3-seed proof-of-concept (`SCG-JEPA v7.5`) and future articulated 3D character-motion hypotheses from the sealed 12-seed / 16-seed v6.8 confirmatory claims in Sections 1–8.
- Abstract is compressed below 1,800 characters to satisfy arXiv's 1,920-character submission cap; the full manuscript is formatted as a self-contained TMLR / JMLR monograph (and can be condensed to an 8-page conference main paper by moving Sections 6.1–6.7 to the appendix).
