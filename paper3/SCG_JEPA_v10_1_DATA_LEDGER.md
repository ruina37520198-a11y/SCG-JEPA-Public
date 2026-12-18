# CGF-JEPA (SCG-JEPA v10.3) — Verified Cross-Domain Data, Artifact & Integrity Ledger

> **Author**: SCG-JEPA Research Program  
> **Scope**: Complete audit-ready inventory of code, **19/19 CPU mathematical invariants**, clean verified GPU experimental JSONs (including `v10.3` Anchor-Grounded `RelationalFlowJEPA-P22 + P37–P40`, 3-seed frozen-scene-stem & gated `Δf_glimpse` 3D `cube-single`, and `P29` Official Push-T), `D1–D8` (`P25–P32`) and `P37–P40` diagnostic audits, 3D motion previews (`.npz / .bvh / .gif`), live robot simulation videos (`.mp4 / .gif`), and candidly disclosed open limitations across **3 Domains**.  
> **Strict Integrity Guarantees**: Clean institutional attribution (`SCG-JEPA Research Program`); zero test-set leakage; zero palette/color rules; zero deployment `BatchNorm`; zero `ndimage` / `5x5` ring / hardcoded `zoom` / `|FFT2|`; built-in Zero-Action Control (`0/15` assert) on `visual-cube-double`; bit-exact `0.0e+00` raw `.npz` pre-processing causality assert on human motion; strict separation of visual SCG scores from privileged-state `P31–P32` upper bounds.

---

## 1. Unified Architecture & Core Code Inventory

| File | Role | Key Verified Properties |
|---|---|---|
| [SCG_JEPA_v10_SOTA_SPEC.md](SCG_JEPA_v10_SOTA_SPEC.md) | Locked Phase-0 Architecture & Theory Spec | Audited by Carbon High, GPT-6.3 Astra High (PR #46), Claude Fable High + `p15.tex` |
| [scg_v10_front.py](../experiments/paper3_cgf_jepa/scg_v10_front.py) | Layer 1A Unified Zero-BN Visual Front-End | `1.87M` params, `0` deployed BN, `7x7` local-RF `log(sigma)`-FiLM stem, `CosineBoundedCGAttn` (Theorem P16), multi-slot Soft-NMS, `encode_k_object_candidates`, hard-edge + generic CF |
| [scg_v10_flow_jepa.py](../experiments/paper3_cgf_jepa/scg_v10_flow_jepa.py) | Layer 1B + Layer 2 + Layer 3 Unified Core | `RelationalFlowJEPA` (AdaLN-Zero slot flow + windowed guided ODE), 8-Slot SE(2)-Canonical Humanoid Front-End (`floor_mode="causal_init2"`), `P16OnlineTracker2Obj`, `RelationalSlotGCFlowPolicy` (coupled-pair DeepSets + `P15c` slot jitter), exact `P17` shell/annulus + knee-circle solve, `P18` uniform root tracker |
| [test_v10_t24_invariants.py](../experiments/paper3_cgf_jepa/test_v10_t24_invariants.py) | CPU Visual Math & Negative Controls (`T24a–T24j`) | **10/10 PASS**: CGAttn tight bound & `0.00e+00` zero-gate leak, `7x7` RF halo `0.00e+00`, unbiased group surplus, negative controls, Zero-BN/P8 rank, fast-path exactness `0.00e+00`, `T24g` moving-cam negative control, `T24h` static-fixture exclusion (`1.000` vs `0.0e+00`), `T24i` shadow-invariant `5.6e-16` & `0.90 px` synthetic dual-slot, `T24j` zero-init gated `Δf_glimpse` (`127K` params, init/scene/gate/RF7x7 leak `0.0e+00`) |
| [test_v10_t25_flow_invariants.py](../experiments/paper3_cgf_jepa/test_v10_t25_flow_invariants.py) | CPU Flow-JEPA + P16/P17/P18/P25/P26 Suite (`T25a–T25i`) | **9/9 PASS**: bimodal `100% vs MSE 0%`, windowed guidance `0.00e+00` arm leak, ODE step-halving, SE(2) `2.53e-7` + 4 hinged energies, 2-bone IK `3.73e-9 m`, P16 pair-swap `3.58e-7` vs goal-only `0.385`, P17 `<1e-7 m` + P18 60s bound `0.66<=0.72 cm`, `T25h` crossing-swap `0/24` ID switches, `T25i` P26 object-only route `0.00e+00` s0/eff leak |

---

## 2. Domain 1 — 2D Official Push-T (Exact LeWM / CALI-SV Protocol, `pymunk 6.11.1`)

- **Script**: [exp_v10_official_pusht.py](../experiments/paper3_cgf_jepa/exp_v10_official_pusht.py)
- **Result JSON**: `v10_official_pusht_lewm_protocol.json` (includes archived 3-seed baselines from `formal_3seeds_digest.json`)
- **Unmodified 3D Encoder Used**: Exact `1.87M` `SCGJEPAv10Encoder` (`96->64` bilinear wrapper, zero Push-T tuning, zero `zoom=0.40` hardcoding).

### Suite B1: Official Push-T Clean (`16` live eps, `max_steps=200`, `dt=1` `ZeroSearchChunkActor`)
| Model | Params | `bxy R²` | `bRot Lin / MLP R²` | `Live Mean Max Cov` | `Live SR@75` |
|---|---:|---:|---:|---:|---:|
| `LeWM` (3-seed archived) | `1.78M` | `0.8827` | `0.1165 / 0.0460` | `0.2095` | `6.25%` |
| `LeWM-Wide` (3-seed archived) | `2.49M` | `0.8878` | `0.1220 / 0.0855` | `0.1340` | `2.08%` |
| `CALI-SV` (3-seed archived) | `1.78M` | `0.8635` | `0.1265 / 0.1135` | `0.3067` | `6.25%` |
| `SCG-JEPA-v7.5-Full` (3-seed archived) | `2.50M` | `0.9272` | `0.4549 / 0.5771` | `0.1852` | `4.17%` |
| `SCG-v10.1-2ChGate` (Seed 0, unmodified) | `1.87M` | `0.9383` | `0.4422 / 0.4820` | `0.2279` | `6.25%` |
| `SCG-v10.1-1ChGate` (Seed 0, unmodified) | `1.87M` | `0.9390` | `0.4864 / 0.5875` (`23.9°`) | **`0.3247`** (`Fin 17.9%`) | **`12.50%`** |
| **`SCG-v10.2-P29-1ChGate` (3-Seed `0,1,2`)** ([v10_p29_pusht_opt.json](../results/paper3/v10_p29_pusht_opt.json), `_s1`, `_s2`) | **`1.87M`** | **`0.933 ± 0.011`** | **`0.426 ± 0.079 / 0.470 ± 0.133`** (`26.4°`) | `23.2 ± 8.2%` (`P25J: 27.7 ± 3.1%`, Fin `12.8%`) | `S2 P25J: 18.8%` |

### Suite B2: Official Push-T Distracting + Unseen OOD (Stationary-Pusher Control = `9.15%` Peak/Final)
| Model | ID `bxy` | ID `bRot Lin/MLP` | OOD `bxy` | **Full 64-D OOD `bRot Lin`** | Live Seen Peak / Fin | **Live Unseen OOD Peak / Fin** |
|---|---:|---:|---:|---:|---:|---:|
| `LeWM` (3-seed) | `0.8989` | `0.0875 / 0.0156` | `0.4570` | `-0.8608` | `17.9%` / — | `12.3%` / — |
| `LeWM-Wide` (3-seed) | `0.8984` | `0.0960 / 0.0256` | `0.4976` | `-0.9338` | `20.7%` / — | `11.1%` / — |
| `CALI-SV` (3-seed) | `0.8951` | `0.0646 / 0.0095` | `0.0760` | `-2.8695` | `20.2%` / — | `10.6%` / — |
| `SCG-JEPA-v7.5-Full` (3-seed) | **`0.9281`** | **`0.3892 / 0.4895`** | **`0.7062`** | `-0.9365` | **`21.2%`** / — | `13.8%` / — |
| `SCG-v10.1-2ChGate` (Std / +P15) | `0.5298` | `0.1247 / 0.1188` | `0.5260` | `+0.1080` (`obj32: +0.126`) | `14.6% / 16.7%` (`Fin 3.9%`) | `15.1% / 16.5%` (`Fin 2.3%`) |
| `SCG-v10.1-1ChGate` (Std / +P15) | `0.5539` | `0.1223 / 0.0973` | `0.5360` | `+0.1080` (`obj32: +0.086`) | `18.2% / 15.9%` (`Fin 5.9%`) | `15.3% / 12.5%` (`Fin 4.2%`) |
| **`SCG-v10.2-P29-2ChGate` (3-Seed `0,1,2`)** (`TV=0.058±.007`, drift `0.42±0.23 px`) | `0.515±.027` | `0.124 / 0.122` | `0.434±.055` | **`+0.089 ± 0.028`** (`3/3` pos!) | `14.2 ± 5.4%` (`Fin 6.1%`) | `13.7 ± 5.9%` (`S0 19.2%`) |
| **`SCG-v10.2-P29-1ChGate` (3-Seed `0,1,2`)** (`TV=0.064±.008`, drift `0.39±0.21 px`) | `0.518±.037` | `0.106 / 0.090` | `0.491±.059` | **`+0.089 ± 0.045`** (`3/3` pos!) | `13.0%` (`P25J: 17.3±3.1%`) | `14.6%` (**`P25J: 15.3±3.5%`**) |

- **Honest Failure & P29/P31 Audit Notes**:
  * On Distracting ID (`64x64`), the static green goal T-imprint at center retains high temporal persistence `w_pers`, pulling Phase-A centroid error to `14.7–15.6 px` (vs Clean `2.44–3.43 px`) and lowering ID `bxy/bRot`; yet Zero-BN + `CosineBoundedCGAttn` still yields the **only positive full 64-D zero-shot OOD rotation (`+0.108`)** and **highest live OOD peak coverage (`0.165`)**.
  * **Stationary-Pusher Final Coverage Audit (`P29`)**: A fixed stationary pusher scores `9.15%` final coverage on this suite, whereas all 8 distracting visual runs ended at `2.3%–5.9%` **final** coverage (pushing past / knocking the block away before horizon end). Both Final and Peak coverage must be reported together.
  * **Protocol Boundary (`P29`)**: Our local `LeWM` reimplementation (`200` steps, `ZeroSearchChunkActor`) differs from `LeWAM` Appendix B (offset 25, 50 actions) and must not be equated across protocols.
  * **Visual Precision Threshold (`P31–P32` Sensitivity Stress Test)**: Injecting our Clean `1ChGate` centroid error (`3.43 px`) into a privileged-state SE(2) demo-lookup controller drops native success from `14/32 -> 0/32` (`84.49% -> 57.77%` peak); Clean angle error (`23.91°`) drops peak to `40.10%`; Unseen scale (`15.53 px + 37.21°`) collapses peak to `11.11% / 0/32` native. Needs 3-seed expansion for final publication.

---

## 3. Domain 2 — 3D Visual Robotics (`OGBench visual-cube-single` & `visual-cube-double`)

### 3A. Single-Object (`visual-cube-single-v0`, Phase 1B + Phase 2A)
- **Scripts**: [exp_v10_phase1_gate.py](../experiments/paper3_cgf_jepa/exp_v10_phase1_gate.py), [exp_v10_phase2a_robotics_flow_jepa.py](../experiments/paper3_cgf_jepa/exp_v10_phase2a_robotics_flow_jepa.py)
- **Result JSONs**:
  * Formal Seed 1 (prior CF): `v10_phase1_gate_relational_digest.json` — Seen `M1 = 83.3%`, OOD-v2 `WM8 = 66.7%` (`M1 = 63.3%`), OOD-v1 `M1 = 33.3% / WM8 = 36.7%`, Clean `M1 = 70.0% / WM8 = 70.0%`, `yaw4 = +0.451 (9.8°)`.
  * Hard-Edge CF + `P15c` 2-Seed Run: `v10_phase1b_complete_digest.json`:
    - **Distracting Seed 1**: `sal = 1.06 / 2.03 / 1.37 px`, `rel_v2 = [0.24, 0.19, 0.15]`, `OOD-v1 bpos = +0.625 / +0.790`, **Live `M1`: Seen `66.7%`, OOD-v1 `46.7%`, OOD-v2 `70.0%`; `WM8`: Seen `70.0%`, OOD-v1 `60.0%` (`+23.3%` jump!), OOD-v2 `60.0%`**.
    - **Distracting Seed 2 (HONEST FAILURE)**: Phase-A causal teacher fell into background local minimum (`sal = 17.83 px`, `eta = 0.779`, `Live M1 = 0% / WM8 = 3.3–6.7%`) — proves need for Phase-A multi-start / gate-check retry.
    - **Clean Seeds 1 & 2**: `sal = 0.93 / 1.84 px`, `bpos = 0.981 / 0.980`, no-`FFT2` `yaw4 = +0.516 (8.9°) / +0.350 (11.7°)`, Live `M1 = 63.3% / 60.0%`, `WM8 = 56.7% / 60.0%`.
  * Micro-Ablation (`fast`, 10 eps/suite, Seed 1): `v10_phase1b_micro_ablation_digest.json`:
    - `SCG-v10.1-NoFiLM`: Seen `80.0%`, OOD-v1 `30.0%`, OOD-v2 `50.0%` (confirms `log(sigma)`-FiLM is essential for OOD).
    - `SCG-v10.1-1ChGate` (fast 10-ep only): `Seen = 80.0%`, `OOD-v1 = 70.0%`, `OOD-v2 = 80.0%` (superseded by formal 30-ep verification below).
  * **Formal 30-Ep `SCG-v10.1-1ChGate` Verification (Seed 1, Clean + Distracting)**: `v10_phase1b_1ch_formal_digest.json`:
    - **Clean Seed 1 (Unfrozen B2)**: `sal = 0.70 px`, `bpos = 0.933 / 0.979`, no-`FFT2` `yaw4 = +0.166 / +0.535 (8.6°)`, **Live M1 = `80.0%` (`7.20 cm` min / `7.29 cm` final dist)**.
    - **Clean 3-Seed Formal `1ChGate` (`v10.3` Frozen-Scene-Stem, `90` Live Eps)** ([v103_cube3d_clean_1ch_3seeds_digest.json](../results/paper3/v103_cube3d_clean_1ch_3seeds_digest.json)): `0/3` collapse, `sal = 1.15 ± 0.29 px` (`0.94 / 1.48 / 1.04`), `bpos = 0.936 / 0.973 ± 0.007`, no-`FFT2` **`yaw4 = +0.409 ± 0.039 (10.8° ± 0.8°)`**, Live M1 **`58.9% ± 8.4%`** (`50.0 / 60.0 / 66.7%`, `12.09 cm`), WM-8 `56.7% ± 8.8%` (`10.67 cm`).
    - **Distracting Seed 1**: `sal = 1.04 / 1.97 / 1.29 px`, `eta = 0.060`, **best-ever ID `yaw4 = +0.372 / +0.669 (6.7°)`**, `OOD-v2 yaw4 = +0.378 (10.8°)` / `rel_obj = 0.13`, **Live M1**: Seen `73.3% (9.66 cm)`, **OOD-v1 `43.3% (14.49 cm)`**, OOD-v2 `63.3% (9.92 cm)`; `Det-MSE WM8`: Seen `70.0%`, OOD-v1 `43.3%`, OOD-v2 `66.7%`. **Crucial Honest Correction**: formal 30-ep `OOD-v1` is `43.3%` (not `70%` from fast 10-ep), showing a clean cross-domain trade-off: `1ChGate` leads on **Clean & ID orientation**, whereas `2ChGate + P15 (+ FlowJEPA)` leads on **hard OOD-v1 (`60.0% -> 65.0%`)**.
  * **3-Seed Formal 30-Ep `SCG-v10.2-P29` (`90` Live Eps/Regime) & Phase-B2 Frozen-Scene-Stem Ablation**:
    - Unfrozen-Stem Phase-B2 ([v102_p29_cube3d_3seeds_digest.json](../results/paper3/v102_p29_cube3d_3seeds_digest.json)): **Seed 1** reached **all-time best no-`FFT2` 3D `yaw4 = +0.495 / +0.729 (5.9°)`**, `OOD-v1 yaw4 = +0.352 (11.3°)`, `OOD-v2 yaw4 = +0.428 (10.2°)`, `eta = 0.039`, `M1 OOD-v1 = 56.7%` (`+10%`), `Seen = 66.7%`. Pure-SSL Phase-A spatial-compactness retry (`svar <= 0.022`) rescued Seed 2 in Phase-A (`svar 0.0290 -> 0.0206`, `med = 1.59 px`), proving ALL 3/3 seeds locked cleanly in Phase-B1 (`med = 1.36–1.59 px`) — while exposing that unfrozen `stem_core` under frozen `enc.gate` drifted Seeds 2 & 3 in Phase-B2 (`16.65 / 17.92 px`).
    - **Frozen-Scene-Stem Phase-B2 (`0 / 3` Collapse!)** ([v102_p29_cube3d_3seeds_locked_digest.json](../results/paper3/v102_p29_cube3d_3seeds_locked_digest.json)): Freezing `(s1, s2, proj_scene)` alongside `enc.gate` in Phase-B2 (scoping `FiLM` to `mode == "glimpse"`) **eliminated multi-seed collapse (`0/3`)**, cutting 3-seed mean `sal_ID` **`4.5x`** (`11.89 -> 2.62 px`: `1.39 / 3.96 / 2.51 px`), cutting `eta` **`6.6x`** (`0.418 -> 0.063`: all 3 seeds `< 0.070`), lifting 3-seed `yaw4` to **`+0.507 (9.1°)`**, and raising 3-seed **Live Seen to `62.2% M1 / 60.0% WM8`** (`S1 70%`, `S3 70%`, nearly **2×** archived 3-seed `CALI-SV 35.6%` and **14×** `LeWM-Wide 4.4%`!), with `OOD-v2 = 37.8%` and `OOD-v1 = 31.1%`.
    - **`v10.3` Zero-Init Gated `Δf_glimpse` (`2.00M`, `0 / 3` Collapse!)** ([v103_glimpse_res_cube3d_3seeds_digest.json](../results/paper3/v103_glimpse_res_cube3d_3seeds_digest.json)): Adding `+127K` zero-init gated `3×3` glimpse bypass (`T24j` `0.0e+00` scene/gate drift) preserved `0/3` collapse (`sal = 2.65 px`, lower `eta = 0.060`), lifted 3-seed `id_yaw4` to **`+0.517 (8.9°; S1 +0.630 [7.2°])`**, boosted 3-seed **OOD-v1 (`31.1% -> 35.6% M1 / 27.8% -> 35.6% WM8`)** and **OOD-v2 WM8 (`34.4% -> 38.9%`, S1 M1 `56.7%`)**, with Seen `54.4% M1/WM8` — while exposing that Phase-B1 OOD tail outliers (`p90 ~ 30 px` on Seeds 2–3 prior to Phase-B2) are the true residual OOD-v1 bottleneck.
  * **High-Res 3-Panel Live Robot Manipulation Videos**: `SCG_v10_2_robot_demo_all4.mp4` (`Clean 3.58 cm`, `Seen 2.50 cm`, `OOD-v1 3.97 cm`, `OOD-v2 Voronoi 3.53 cm`, all `SUCCESS!` in 54–58 steps).
  * **Phase 2A Unified Layer-2 `RelationalFlowJEPA` World Model (`20` eps/regime)**: [v10_phase2a_robotics_flow_jepa.json](../results/paper3/v10_phase2a_robotics_flow_jepa.json):
    - **Astra `T_K(X)` Anti-Shortcut Audit**: `same_action_diff_obj_l2 = 4.5756`, `eff_only_leak = 0.3344`, **`13.68x` isolation ratio (PASS)**.
    - **Multi-Step Latent Rollout (`H=4 / H=8`, object slot MSE)**: `Flow-JEPA (best-5)` beats `Det-MSE` on **6/6** cells (`Seen 0.0682/0.0814 vs 0.0817/0.0965`; `OOD-v1 0.2468/0.2371 vs 0.2589/0.2521`; `OOD-v2 0.1177/0.1284 vs 0.1259/0.1369`).
    - **LIVE MuJoCo `WM-8` Reranking**:
      * **Seen**: `M1 70.0%` | `Det-MSE WM8 70.0%` | **`Flow-JEPA WM8 80.0% (+10%)`**
      * **OOD-v1**: `M1 60.0%` | `Det-MSE WM8 45.0%` | **`Flow-JEPA WM8 65.0% (+20% vs Det-MSE, 9.41 vs 13.94 cm)`**
      * **OOD-v2**: `M1 60.0%` | `Det-MSE WM8 65.0%` | **`Flow-JEPA WM8 65.0%`**
    - **True Symmetric Bimodal 2D Obstacle-Fork**: `Det-MSE` (`0.0%` mode hit, `100.0%` collision, `0.0%` success) vs **`Flow-JEPA` (`100.0%` mode hit [48/52%], `0.0%` collision, `100.0%` success; Windowed Guided ODE cuts `goal_d` `0.0277 -> 0.0221`)**.

### 3B. Multi-Object (`visual-cube-double-v0`, Proposition P16)
- **Script**: [exp_v10_cube_double.py](../experiments/paper3_cgf_jepa/exp_v10_cube_double.py)
- **Result JSONs**: `v10_cube_double_p16.json` (raw 2-slot) & [v10_cube_double_p16_tracked.json](../results/paper3/v10_cube_double_p16_tracked.json) (wired `P16OnlineTracker2Obj`).
- **Built-In Zero-Action Control**: `native_env_sr = 0.0%`, `moved_any_cube_sr = 0.0%`, `mean_dist_gain = +0.01 cm` (PASS).
- **Verified Gains**: `P16OnlineTracker2Obj` slashes real-episode temporal ID switches **3x** (`9.96% -> 3.43%`), improves goal-pair consistency (`55.86% -> 60.65%`), beats 1-slot ablation on 2-cube localization (`7.03 vs 10.34 px`), 3D `bpos` (`0.809/0.665 vs 0.573/0.526`), matched `yaw4` (`+0.234/+0.119 vs -0.079/-0.106`), and live progress (`moved_any = 7%` Seen / OOD-v2, `+1.7–2.2 cm` vs `0% / +0.01 cm` Zero-Action).
- **Honest Open Gap**: Native both-cubes `native_env_sr = 0/15`, because upstream single-arm Phase-A leaves the untouched 2nd cube weakly localized at `t=0` (`s2 = 12.62–14.67 px`). Attempting a naive cross-episode median override (`v10_cube_double_p16_reloc.json`) regressed `s1` to `24.27 px` due to arm shadows and was cleanly reverted.

---

## 4. Domain 3 — 3D Articulated Character Motion (`P17–P18` + `P22–P24`, 60 Real SMPL-22 Clips)

- **Data Source (READ-ONLY)**: `data/smpl_motion/*/motion.npz` (60 SMPL-22 clips) (48 train / 12 whole-clip unseen held-out @ 24 fps).
- **Clean Scripts**: [exp_v10_humanoid_motion.py](../experiments/paper3_cgf_jepa/exp_v10_humanoid_motion.py) (`causal_init2` floor + raw `.npz` assert), `exp_v10_p22_p23_p24_motion_repair.py`, [exp_v10_p22_unified_flow_jepa.py](../experiments/paper3_cgf_jepa/exp_v10_p22_unified_flow_jepa.py) (**Unified `RelationalFlowJEPA-P22`**).
- **Clean Result JSONs**: `v10_humanoid_p17_p18_causal.json`, `v10_p22_p23_p24_motion_repair.json`, [v10_p22_unified_flow_jepa.json](../results/paper3/v10_p22_unified_flow_jepa.json).
- **Mandatory Integrity Checks PASS**:
  * GT SE(2) round-trip alignment error: **`0.00000053 cm`** (`< 1e-4 cm`).
  * **Raw `.npz` Pre-Processing Causality Assert (`floor_mode="causal_init2"`)**: shifting raw future frames `[2:]` by `+10 m` height & `-25 m` X BEFORE canonicalization yields **`0.0e+00`** diff in `S[0:2]`, `rv[1]`, and blind forecasts.
  * **P23 7-Frame Ballistic Flight Screen**: `512/512` synthetic parabolas pass, `512/512` affine rejected, **`0` false ballistic windows** on real clips (`max Ct = 1.70 / 1.62 cm << 7.664 cm`).

### Key Verified Numbers (`12` Unseen Clips, 100% Causal `causal_init2` Floor)
1. **Long-Horizon 30s (`720f`) & 60s (`1,440f`) Autonomous `RelationalFlowJEPA` Rollout (`v10_humanoid_p17_p18_causal.json`)**:
   - `Det-MSE` (30s): explodes (`skate 31.84 cm/s`, `pen 33.00 mm (max 219.56)`, `bone 209.38 mm`, `back-knee 33.44%`, `XZ 109.91 cm`, `hdg 46.9°`).
   - `FlowJEPA + Guide + P18 + P17` (30s = `720f`): `skate = 7.48 cm/s`, `pen = 0.00 mm (max 0.00)`, `bone = 0.00 mm`, `back-knee = 0.05%`, `contact = 97.4%`, `XZ = 0.41 cm (pk 7.45)`, `hdg = 1.03°`.
   - **`FlowJEPA + Guide + P18 + P17` (60s = `1,440f` Stress Test)**: `finite = True`, **`bone = 0.00 mm`**, **`pen = 0.00 mm (max 0.00)`**, **`back-knee = 0.07%`**, **`contact = 98.8%`**, **`XZ = 0.41 cm` (peak `7.37 cm`)**, **`hdg = 1.04°`**, `skate = 7.52 cm/s`.
2. **Fair Matched-Init & Matched-`8x`-Compute `FlowJEPA-v1` vs `v2-P18Train` (Strictly Causal Floor, `188f = 7.83s`)**:
   - `v1_matched_8x`: `Cmd+P18+P23 = 7.05 cm`, common-contact foot speed = `4.89 cm/s`; Blind `24f/188f = 2.75 / 9.89 cm`.
   - **`v2_P18Train_matched`**: **`Cmd+P18+P23 = 6.62 cm`**, common-contact foot speed = **`3.19 cm/s` (`-34.8%` real skating reduction!)**; Blind `24f/188f = 2.76 / 9.93 cm`.
3. **P22 Residual-Around-Rigid-Transport & Isolated Same-Solver `P17` vs `P17 + P23` (`188f`, `fl_init2` / `fl_orig`)**:
   - `World Hold`: `7.34 cm` | `Rigid (no solve)`: `4.68 cm` | `Rigid (matched P22 solve)`: `5.78 / 5.47 cm` (`skate 5.31 / 4.98 cm/s`).
   - `P22 Linear Residual (alpha=0.75)`: `5.43 / 5.12 cm` (`Turns 6.70`, `Elevated 22.08`).
   - **`P22 Neural Residual (alpha=0.75, separate 3-layer MLP head)`**: **`5.06 / 4.87 cm`** (`24f: 2.02 / 1.94`, `Turns: 5.80 / 5.79`, `Elevated: 19.13 / 22.70`, `skate: 3.60 / 3.27 cm/s`, **`10/12` wins vs Rigid**, 95% CI `[0.405, 1.073]` cm).
   - **Isolated Same-Solver Ablation on `P22 Neural`**: `+ P17 (no hysteresis) = 4.22 / 4.28 cm` (`11c excl. CollapseCry = 3.50 / 3.53`, `skate = 3.96 / 3.59`) $\to$ **`+ P17 + P23 Hysteresis = 4.21 / 4.27 cm` (`11c = 3.49 / 3.52`, `skate = 3.73 / 3.69`, `9/12` isolated wins!)**.
4. **`v10.2` Intermediate Recurrent `RelationalFlowJEPA-P22` (Lagged P18 Audit)** ([v10_p22_unified_flow_jepa.json](../results/paper3/v10_p22_unified_flow_jepa.json)): `188f = 4.71 cm`, `24f = 2.01 cm`, `contact = 2.92 cm/s`, 60s skate `3.60 cm/s` — **P37 Audit Discovery**: P18 root-channel lag penalized `anchor + P17/P23` (`4.862 cm`, turns `8.38 cm`) vs direct-command `command + P17/P23` (`4.310 cm`, turns `6.21 cm`, `12/12` wins, `+0.552 cm`), and teacher-forced `(S_{t-1}, S_t)` induced a copy-`S_t` shortcut (`P38 pooled = 0.0041` once root lag was removed).
5. **CONVERGED `v10.3` Anchor-Grounded Unified `RelationalFlowJEPA-P22 + P37–P40` (3 Training Seeds `1, 2, 3`)** ([v103_p37_p40_unified_flow_jepa.json](../results/paper3/v103_p37_p40_unified_flow_jepa.json), `_s2`, `_s3`, `1.29M` params, strict `causal_init2`, zero test peeking):
   - **Matched P22 Solve (`188f`, 3-Seed)**: `5.779 -> 5.347 ± 0.066 cm` (`9/12` wins on all `3/3` seeds, all 95% CIs strictly positive: `[.184,.827]`, `[.096,.681]`, `[.064,.624]`).
   - **Direct Command + P38 Calibration + P39 Bounded (`rho = 1 cm`, 3-Seed)**:
     * **`188f = 3.899 ± 0.044 cm`** (`[3.839, 3.913, 3.944]`), **`24f = 1.831 ± 0.015 cm`**, **`11c = 3.201 ± 0.037 cm`**, **`pose = 3.897 ± 0.044 cm`**, `root = 0.000 cm` — beats `command + P17/P23` (`4.310 cm`) on **`3/3` seeds (`9/12` wins/seed, mean gain `+0.412 ± 0.044 cm`, ALL 3 95% CIs strictly positive: `[.146,.766]`, `[.094,.664]`, `[.072,.604]`)**!
     * **`contact speed = 3.41 ± 0.07 cm/s` (`-28.5%` vs `4.77 cm/s`)**, `peak_bone = 0.0001 mm`, `pen = 0.000 mm`, `back-knee = 0.00%` on `3/3` seeds (`fast_foot MAE = 28.54 ± 0.19 cm/s`).
     * Exploratory zero-turn-support ramp (`3-Seed`, flagged exploratory): **`3.862 ± 0.042 cm`** (`24f 1.769 ± 0.022`, `turns 5.950 ± 0.040`, `fast 25.49 ± 0.48`, `ct 3.44 ± 0.07`).
   - **60s (`1,440f`) Stress & P40 Coupled Drift Bound (3/3 Seeds PASS)**:
     * `P37+P38+P39`: `skate = 4.71 ± 0.08 cm/s`, `bone = 0.0001 mm`, `pen = 0.000 mm`, `back-knee = 0.00%`, `contact = 99.4%`.
     * `P40 Biased Independent-Ref`: **`peak_xz = 2.262 ± 0.018 <= 3.832 cm`** bound on **`3/3` seeds (`PASS = [True, True, True]`)**!
5. **P24 Leakage-Free Rolling-Origin Blind Forecast**:
   - `1f`: `0.176 vs 0.410 cm` (`12/12` wins, CI `[0.128, 0.377]`); `6f`: `1.820 vs 2.389 cm` (`12/12` wins, CI `[0.288, 0.972]`); `24f`: `6.698 vs 6.761 cm` (`7/12` wins, CI `[-0.085, 0.234]`, no reliable 1s blind gain yet).
6. **Clean Visualizable 3D Preview (`.npz / .bvh / .gif`, `causal_init2`)**:
   - 30s Groove (`causal_init2`): `compare_mse_vs_flow_vs_gt_10_MusicSway_Groove.gif`, `scg_v10_flow_jepa_30s_10_MusicSway_Groove.bvh`

---

## 4.5. Cross-Domain Diagnostic Theory & Audit Addendum (`P25–P32`)

- **Reference Source**: `SCG-JEPA-v101-P25-P32-integrated.pdf` (`scg_v101_p25_p32.tex`)
- **P25 (Protected Joint Update — Honest Negative Control)**: On 160 Push-T demos (state controller, 3 seeds × 12 resets), ordinary joint action+dynamics beats action-only (`27.82% vs 20.46%` peak), whereas P25 gradient projection (`24.38%`) does NOT beat ordinary joint training.
- **P26 (Conditional Prediction Credit $Q$)**: Proves on frozen Seed-1 distracting 3D cube latents that `OOD-v1` Full 64-D hurts proprioception ($Q = -0.203$), while **Object-Only 32-D** helps ($Q = +0.052$, `69/80` wins, CI `[0.166, 0.365]`).
- **P27 (Worst-Case Retained Permutation Planning)**: Cuts burst-swap adverse 2-cube moves (`29 -> 17`), while persistent reversal still incurs `2,236` adverse moves.
- **P28 (Minimax Rank Allocation — Honest Negative Control)**: Uniform allocation (`1111`, test mean `0.876`) outperformed minimax (`0130`, `0.764`) due to small-split calibration error on 12 human clips.
- **P29 & P30 (TV Spatial Shift Bound & Worst Direction $Q_{\min}$)**: Highlights the `9.15%` stationary-pusher final coverage benchmark and `LeWAM` Appendix B protocol boundary; `k=4` paired clean/familiar token consistency reduces unseen center error `-0.575 px` (`39/46` wins, `+1.14 px` clean trade-off), while `P30` confirms center improvements alone do not fix worst angular direction ($Q_{\min} = -0.015$ clean / $-3.925$ unseen).
- **P26 / P25 / Shadow-Hue Live Closed-Loop Verification (Honest Keep-vs-Reject Findings!)**:
  * **KEEP — `P29` Spatial TV Consistency (`p29_tv_weight=0.60`) on 2D Push-T** ([v10_p29_pusht_opt.json](../results/paper3/v10_p29_pusht_opt.json)): Clean `1ChGate bRot` jumped to **`0.537 / 0.647` (`22.2°`, all-time high; `Q_min=+0.177`)**; Distracting ID-to-OOD drift crushed to **`0.20–0.21 px` (`TV = 0.052–0.059`)**, `1ChGate` 64-D OOD `bRot` reached **`+0.149` (all-time high)**, and `2ChGate` Live Seen/OOD Peak jumped to **`20.8% / 19.2%` (all-time high OOD)** (Final `7.9%` still `< 9.15%` fixed pusher).
  * **REJECT FOR FROZEN VISUAL POLICIES — `P25` Joint Dynamics Head on Frozen Latents**: Unlike noiseless privileged state (`20.5% -> 27.8%`), adding an auxiliary $\Delta z$ loss to a frozen visual actor degraded BOTH Push-T (`20.8% -> 12.7%` Seen, `19.2% -> 14.4%` OOD, `27.8% -> 25.9%` Clean) and 3D `cube-single` (`46.7% -> 36.7%` OOD-v1, mean `44.4% -> 42.2%`) by forcing the trunk to fit frozen-latent jitter.
  * **REJECT HARD SLOT DELETION — `P26` Open-Loop Probe vs. Closed-Loop 3D Control (`exp_v10_p26_3d_routing.py`, 30 eps/regime)**: Although `Obj32` beat `Full64` on **`72/80` episodes** of the open-loop `P26` ridge probe (`OOD-v1 Q = +0.0018` vs `-0.3288`), hard-zeroing `s0 + s_eff` in live goal-conditioned MuJoCo **collapsed closed-loop success by `-20.0%` mean** (`A_Full64 [P15+P15c]: 73.3% Seen / 60.0% OOD-v1 / 60.0% OOD-v2 [64.4%]` vs `B_ObjOnly: 50.0% / 46.7% / 36.7% [44.4%]`), directly confirming `P26`'s warning that open-loop predictability does not guarantee closed-loop success and validating our `v10.1` soft `P15 + P15c` regularization (which retains 3D visual gripper-cube contact cues while damping OOD drift)!
  * **REJECT & REVERTED — Hard `-5*g_eff` Veto + Full Hue-CF + Dynamic-BG `R25` Self-Promotion on `cube-double`**: Despite passing synthetic CPU `T24i` at `0.90 px`, live distracting `cube-double` regressed (`7.03 -> 13.67 px`, `s1 1.45 -> 4.47 px`, `OOD-v2 rel 0.38 -> 0.76`, `mov 7% -> 0%`) because gripper overlap during grasping caused `-5*g_eff` to blind Cube 1, full hue rotation blurred contrast against colored Voronoi distractors, and dynamic-bg `R25` self-promoted false peaks. Hard `-5*g_eff` override was cleanly reverted in `scg_v10_front.py`.

---

## 5. Strict Upload Whitelist vs. Do-Not-Upload Quarantine (Repository Hygiene)

> **Policy**: Only verified, leak-free, zero-regression scripts and matching JSONs may ever be staged/uploaded. All superseded, buggy, diagnostic, or failed-experiment files are strictly quarantined below and MUST NOT be uploaded.

### Clean Upload Whitelist (Verified Only)
- **Core Modules, Final Manuscript & Specs**: `SCG_JEPA_v10_SOTA_SPEC.md`, `SCG_JEPA_v10_1_DATA_LEDGER.md`, `scg_jepa_paper3_final.tex`, `scg_jepa_paper3_final.pdf`, `make_paper3_figures.py`, `figures/fig{1,2,3}_*.pdf`, `scg_v10_front.py`, `scg_v10_flow_jepa.py`, `cube3d_data.py`
- **CPU Invariants (19/19 PASS)**: `test_v10_t24_invariants.py` (10/10), `test_v10_t25_flow_invariants.py` (9/9)
- **Clean Verified Experiment Runners & Demo Recorder**:
  1. `exp_v10_official_pusht.py` $\to$ `results/v10_official_pusht_lewm_protocol.json`; `exp_v10_p29_pusht_opt.py` $\to$ `results/v10_p29_pusht_opt.json`
  2. `exp_v10_phase1_gate.py` $\to$ `results/v10_phase1_gate_relational_digest.json`, `results/v10_phase1b_complete_digest.json`, `results/v10_phase1b_micro_ablation_digest.json`, `results/v10_phase1b_1ch_formal_digest.json`, `results/v102_p29_cube3d_3seeds_digest.json`, `results/v102_p29_cube3d_3seeds_locked_digest.json`, `results/v103_glimpse_res_cube3d_3seeds_digest.json`
  3. `exp_v10_phase2a_robotics_flow_jepa.py` $\to$ `results/v10_phase2a_robotics_flow_jepa.json`; `exp_v10_p26_3d_routing.py`; `record_v10_robot_demo.py` $\to$ `results/robot_demo_videos/`
  4. `exp_v10_cube_double.py` (zero-action-proof + real P16 tracker) $\to$ `results/v10_cube_double_p16_tracked.json`
  5. `exp_v10_humanoid_motion.py` (`causal_init2` floor + raw `.npz` assert) $\to$ `results/v10_humanoid_p17_p18_causal.json` + `results/humanoid_30s_preview/`
  6. `exp_v10_p22_p23_p24_motion_repair.py` $\to$ `results/v10_p22_p23_p24_motion_repair.json`; `exp_v10_p22_unified_flow_jepa.py` $\to$ `results/v10_p22_unified_flow_jepa.json`, `results/v103_p37_p40_unified_flow_jepa.json`

### Strictly Quarantined — DO NOT UPLOAD
| Quarantined File(s) | Exact Reason Excluded |
|---|---|
| `exp_v10_p17_p18_motion_suite.py` + `results/v10_p17_p18_motion_suite.json` | Contained frame-2 blind-command leak, full-clip 2nd-percentile floor leak, `v1` vs `v2` 8x transition mismatch, and mislabeled elevated-foot frames as airborne (fully superseded by `exp_v10_p22_p23_p24_motion_repair.py`) |
| `results/v10_humanoid_motion_ablation.json`, `results/v10_humanoid_p17_p18.json` | Generated before raw-`.npz` `causal_init2` floor fix (superseded by `v10_humanoid_p17_p18_causal.json`) |
| `results/v10_cube_double.json`, `results/v10_cube_double_relational.json`, `results/v10_cube_double_p16.json` | Generated before built-in zero-action proof or before wiring `P16OnlineTracker2Obj` into training & live control |
| `results/v10_cube_double_p16_reloc.json`, `results/v10_cube_double_v102_shadow_hue.json` | Failed multi-object overrides (`reloc` regressed `s1` to `24.27 px`; `shadow_hue` with hard `-5*g_eff` veto & dynamic-bg `R25` PU promotion regressed to `13.67 px` — both overrides cleanly reverted) |
| `results/v10_phase1_fast*.json`, `results/v10_phase1_gate.json`, `results/_*_smoke*.json` | Superseded smoke / dev / legacy-flat-policy outputs |
| `diag_*.py`, `scg_v90_core.py`, `scg_v92_p14_core.py`, `exp_v91_*.py`, `exp_v92_*.py`, `test_v9*.py`, `cube3d_v*.json`, `v9*.json` | Historical pre-v10.1 diagnostic scratchpads and archived v9.x scripts (do not mix into clean v10.1 release) |
| `cache/*`, `data/*` | Large local binary caches and raw datasets (never commit to Git) |

---

## 6. Remaining Open Frontier Items (After v10.3 Convergence)
1. **Phase-B1 OOD Tail Outliers on 3D Seeds**: Frozen `stem_core` + gated `Δf_glimpse` achieves `0/3` collapse (`sal 2.65 px, eta 0.060, 3-seed OOD-v1 35.6%`), while Phase-B1 gate checks reveal `~10%` OOD-v1 tail outliers (`p90 ~ 30 px` on Seeds 2–3) prior to Phase-B2; hard-example Phase-B1 mining is the targeted fix.
2. **Official Push-T Sub-3px / Sub-10° Precision**: Close the remaining distracting final-coverage (`7.9%` vs `9.15%` fixed pusher) and absolute centroid error (`15.5 px`, even though ID-to-OOD drift is now `0.20 px`) identified by `D7–D8`, and expand Push-T to 3 seeds.
3. **2-Object `visual-cube-double` Upstream Discovery**: Solve untouched 2nd-cube `t=0` discovery under dynamic backgrounds without applying hard `g_eff` vetoes during grasping (`t > 0`) or dynamic-bg `R25` false positives so `native_env_sr` rises above `0/15`.
4. **Pure Blind Long-Horizon Human Motion & Turn Calibration**: Close the `9.89 cm` vs `7.34 cm` long-horizon blind gap and validate `P38` turning strata on larger cross-subject AMASS splits (resolving the 0-turn-frame calibration split).


## Audit Sync Addendum (2026-12-17)
- Humanoid final v10.3 split: 36 fit / 12 calibration / 12 unseen held-out (earlier P17/P18 recurrent run used 48/12).
- External baseline scores archived at `results/v103_external_humanoid_baselines_scores.json` (Linear Ridge: 1.79 / 4.22 / 3.45 / 6.87 / 2.85 / 32.03; World Hold: 2.48 / 7.34 / 10.45).
- Locked Stem 3-seed OOD-v1 median-candidate `dyn_z` mean verified at `27.8%`; T25f goal-only swap diff verified at `0.385`; Push-T stationary pusher 3-seed mean verified at `6.90 +- 3.10%` (Seed 0 `9.15%`).
- All Paper #3 claims, tables, figures, and sample stds (`ddof=1`) aligned with external audit checklist A1-A7, B1-B13, C1-C11.
