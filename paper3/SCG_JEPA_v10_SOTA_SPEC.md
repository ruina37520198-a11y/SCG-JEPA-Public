# SCG-JEPA v10.1 (`CGF-JEPA`): Locked Phase-0 SOTA Architecture & Theory Blueprint

> **Status**: **LOCKED Phase-0 Blueprint** (Audited & Revised via **Carbon High**, **GPT-6.3 Astra High [PR #46]**, **Claude Fable High**, and **Proposition P15**)  
> **Goal**: True JEPA SOTA unifying **(A) Zero-Patchwork Multi-Object Visual Robotics (`Clean / Seen / OOD-v1 / OOD-v2 / Cube-Double / Push-T`)** and **(B) Lifelike Multimodal 3D Articulated Character Motion** on ONE Zero-BN, mathematically audited computation graph.

---

## 1. Unified Three-Layer Architecture (All Advisor P0/P1 Fixes Integrated)

### Layer 1A: Visual Front-End — `log(σ)`-FiLM Local-RF Token Stem + 2-Channel Causal Gate + Weight-Tied Multi-Slot Glimpses
*Eliminates `v9.1`'s 4 disconnected encoders, `ndimage`, `d_side < 0.014`, `5×5` ring, hardcoded `zoom=0.25`, `|FFT2|`, and `BatchNorm` (which caused `74.8%` of `OOD-v2` shift).*

1. **Shared Zero-BN Local-RF Stem with `log(σ)`-FiLM + Untied `1×1` Readouts** *(Carbon High fix)*:
   - Strict local receptive field `RF ≤ 7×7 px`, **100% Zero-BN** (`RMSNorm/LayerNorm`, **Zero Dropout**).
   - Continuous scale-conditioning `FiLM(log σ) -> (γ, β)` (`σ_0 = 1.0` for full `64×64` scene; `σ_m ∈ [0.18, 0.70]` for zoomed `32×32` glimpses) + untied `1×1` heads (`proj_scene`, `proj_glimpse`, `< 15K` extra params) resolves the `3×` spatial frequency shift between full-scene detection and zoomed 3D bevel/facet `yaw4` vernier **without `|FFT2|`**!
2. **2-Channel Purely Local Causal Gate `(g_eff, g_obj) ∈ [0, 1]^2`** *(Carbon High + Astra P0 #2 + Astra P1 #1)*:
   - **`g_eff(u_i)` (Effector / Direct Actuation)**: supervised by 1-step **group-averaged signed** action surplus `ReLU(E_group[e_auto - e_act])` calibrated against an action-shuffled null *(Astra P1 #1: NEVER per-sample `ReLU`, which biases independent noise to `η - η²/2 > 0`! Both predictors `p, q` share identical noisy inputs, horizon, target, and capacity; multi-step predictors NEVER peek at future closed-loop actions).*
   - **`g_obj(u_i)` (Manipuland / Delayed Contact)**: supervised by multi-step (`k = 2..K`) group-averaged signed contact surplus. **Crucial Astra P0 #2 Honesty Fix**: Long-vs-short persistence (`Signal 2`) is strictly a **candidate proposal**, NEVER a causal ground-truth label; regions without interventional contact evidence are labeled **`unknown` (masked out of loss, NEVER forced to background negative `0`)**! Identifiability explicitly rests on interventional contact coverage + appearance-label consistency `P(Y=1 | u) ∈ {0, 1}` (verified on moving-camera, flashing-lamp, and zero-contact negative controls).
   - **Sparsity**: Apply sparse/clipped gate (`ReLU-clipped` / sparsemax or temperature-sharpened gate so true background tokens reach exact `0`, NOT only asymptotic `sigmoid > 0`), with Clean-retention margin so harmless Clean landmarks are not over-pruned.
3. **Theorem P16 (Exact Tight `CGAttn` Zero-Leakage Bound — Replaces Naive `O(δ/α)`)** *(Astra P0 #1 fix)*:
   - **Architectural Enforcement**: **Post-projection L2/Cosine normalization** on `q, k_j` with **capped temperature** `|ℓ_j| ≤ C` AND **bounded value norm** `‖v_j‖_2 ≤ V` (`RMSNorm`/sphere projection)! Without bounded logits, `g_j = δ` with `ℓ_j = log(1/δ)` leaks `2V / (A + ε + 1)`!
   - **Exact Worst-Case Perturbation Bound**: For fixed common foreground tokens $F$ ($A = \sum_{j \in F} g_j e^{\ell_j}$, $\sum_{j \in F} g_j \ge \alpha$, $D = A + \varepsilon$) and $n$ perturbed tokens $B$ (explicitly including **all convolution/norm/resampling dependency halo tokens**!) with $g_j \le \delta$, $|\ell_j| \le C$, $\|v_j\|_2 \le V$:
     $$\|\mathrm{CGAttn}(x) - \mathrm{CGAttn}(x')\|_2 \;\le\; \frac{2V\, n \delta e^C}{\alpha e^{-C} + \varepsilon + n \delta e^C}$$
     *(Tight and attained when background mass is maximal on both views with opposite value vectors `±Vu`; `O(δ/α)` holds ONLY for fixed `n, C` in the small-leakage regime. Raw-image glimpse resampling and peak-ordering/slot-swap sensitivity sit outside this bound and are tested explicitly in T24!)*
   - Global scene slot `s_0` uses `CGAttn` gating appearance values strictly by `g_j` while keeping continuous spatial coordinates crisp.
4. **Differentiable Multi-Slot Adaptive Glimpses (`M` Object Slots + Dedicated Effector Slot) + Coord Fusion** *(Carbon High fix)*:
   - Soft-NMS competitive clustering on `g_eff` (1 effector slot) and `g_obj` (`M` manipuland slots, e.g., `M=1..3`) extracts continuous sub-pixel `(μ_m, log σ_m, Δμ_m)`.
   - Resample `32×32` glimpses at `(μ_m, σ_m)` through the **same `log(σ)`-FiLM stem** + fuse **ungated continuous `(μ_m, log σ_m, Δμ_m)`** directly into every slot `s_m` -> restores exact final-mm **gripper-to-object-to-goal relative geometry** (fixing `v9.1`'s Clean gap vs. `CALI-SV`!).
5. **Single-Point Pre-Resampling 4-View P14 Consistency** *(on unified Zero-BN slots `S_t`)*:
   - One unified 4-view `{00, 10, 01, 11}` perturbation (50% generic clutter + 50% flat achromatic fill outside learned `g`, + shared center/scale jitter) applied directly to `S_t`, eliminating the `fov16` vs `spec16` split.

---

### Layer 1B: 3D Articulated Character Motion Front-End — 8-Slot SE(2)-Canonical Kinematic Interface *(Fable High revision)*
Plugs directly into the **exact same slot space** $S_t \in \mathbb{R}^{8 \times D}$ (compatible with Unity Humanoid / humanoid SMPL-22 / Kimodo SOMA rigs, 30–60 fps):
- **8 Factorized Slots** (fixing the 3 coupling traps in the initial 7-slot draft):
  1. `s_0` **Ground Trajectory Root**: ground-projected `(v_x, v_z, ω_y)` **in per-second units** + optional future trajectory/intent (NO gravity vector here!).
  2. `s_1` **Pelvis / Hips**: height `y`, 3D tilt/sway/bob, angular velocity.
  3. `s_2` **Chest / Spine**: separated from Pelvis to preserve pelvis–thorax counter-rotation (eliminates stiff-plank motion!).
  4. `s_3` **Head / Gaze**: neck/head 6D rot + gaze target.
  5. `s_4, s_5` **Left & Right Arms** *(weight-shared with mirror aug + side embed)*: Clavicle + Shoulder + Elbow + Wrist kept together (preserves scapulohumeral rhythm!) with **both root-relative AND chest-relative hand offsets** (prevents hand swimming during torso lean!).
  6. `s_6, s_7` **Left & Right Legs** *(weight-shared with mirror aug + side embed)*: Hip + Knee + Ankle + Foot, each owning its **own dual-point `(heel, toe)` contact pair** (enables natural heel-strike to toe-off roll instead of flat-footed stamping!).
- **Fingers & Eyes Sidecar**: Conditioned on Wrist & Head slots outside the core relational flow.
- **Hard Kinematic Parameterization in $\mathcal{D}_{\mathrm{kin}}(S_t)$**: Fixed bone lengths, bounded 1-DoF sigmoid-squashed knees/elbows, swing-twist elsewhere + Jacobian/noise regularization on $\mathcal{D}_{\mathrm{kin}}$ (fixes rubber joints by construction!).

---

### Layer 2: Unified Relational `Flow-JEPA` Dynamics Core *(Astra P1 #2 + P8 Pre-Norm Rank Guard)*
- **Relational Rectified Flow Predictor** $v_\psi(S^{(\tau)}_{t+1:t+H}, \tau \mid S_{t-L:t}, c)$ in slot space replaces deterministic MSE dynamics (handles bimodal pushing AND natural multimodal 3D motion!).
- **Honest Anti-Collapse & Shortcut Guardrails** *(Astra P1 #2 fix)*:
  - Stop-grad on target + `P8` centered rank checked **strictly pre-LayerNorm** (with effective batch size `N_eff ≥ D + 1`, since terminal `LayerNorm(D)` caps rank at `D - 1`).
  - **Explicit Anti-Shortcut Tests (closing the `T_K(X)` action-indicator loophole)**: Do NOT treat non-constant `inv_dyn + Flow` as proving task-state sufficiency — enforce **per-slot prediction support**, **same-action different-object-state pairs**, **HUD/effector intervention negative controls**, and **multi-step counterfactual rollouts**.
- **Parallel `P7*` Autonomous Baseline** $q_\phi(S_{t-L:t})$ matched in input noise, horizon, target, and capacity.

---

### Layer 3: Unified Control — `P15` Coupled-Noise Paired Flow + Safe Energy-Guided ODE *(P15 + Astra P1 #3 + Fable High)*
1. **Visual Robotics Policy / Control (`P15` Integration)**:
   - Keep visual encoder strictly pure-SSL; place **coupled-noise paired view-consistency** $\mathbb{E}_{v,\omega}\|\mathcal{A}_\theta(v,\omega) - \mathcal{A}_\theta(0,\omega)\|_2^2$ (`p15.tex` Eq. 325) + **residual-over-proprioception group calibration (`P15c`)** directly in the downstream Flow Policy / adapter so `‖Dπ(S) δS‖_2^2` (not just raw `‖δS‖`) is minimized across Seen, OOD-v1, OOD-v2, AND gated separately on Clean!
2. **Safe Energy-Guided ODE Steering** *(Convergent Astra P1 #3 + Fable High Guardrails)*:
   - **Windowed schedule `η(τ)`**: `η(τ) = 0` for early blurry mean poses (`τ < 0.45`) AND damped/capped near `τ → 1` (preventing `1/(1-τ)²` Tweedie Jacobian blow-up!).
   - **Detached `v_psi`**, **per-slot gradient routing** (foot energy $\to$ Legs & Pelvis ONLY, never Trajectory/Arms/Head!), **trust-region clip** `‖η ∇E‖ ≤ 0.25 ‖v_psi‖`, and **unguided latent autoregressive history** (apply guidance + post-decode projection / **analytic 2-bone IK foot lock** on output branch only!).
   - **Minimal 4-Term Hinged 3D Character Energy $E_{\mathrm{char}}$** *(zero in-distribution up to dataset p99; kills `‖Δ³q‖²` over-damping!)*:
     1. `stop_grad(contact)`-gated **heel/toe lock** (blocks the contact-off float cheat!).
     2. **Ground-penetration hinge** (heel, toe, optional hands/knees).
     3. **Anti-float hinge** (ballistic `-g` airborne; generous CoM-over-support-polygon when grounded).
     4. **Swing-twist joint-limit hinge** + contact-masked (`±2` frames) hinged FK/SO(3) accel (soft Huber attractors for goal/gaze/beat).

---

## 2. Locked Staged Execution & Hard Go/No-Go Gates (Zero Big-Bang!)

| Phase | Exact Deliverable | Hard Quantitative Go/No-Go Gate |
|---|---|---|
| **Phase 0 (DONE)** | Audited `v10.1` Blueprint (`Carbon + Astra PR #46 + Fable + P15`) | All 2 P0 & 3 P1 math/3D traps resolved in spec before coding |
| **Phase 1A (Next)** | `scg_v10_front.py` + CPU Math & Negative-Control Suite **T24** | 100% PASS on T24: exact Theorem P16 cosine-bounded `CGAttn` tightness, halo boundary check, shuffled-null signed `Token-P7*`, moving-camera / flashing-lamp / zero-contact negative controls, pre-LN `P8` rank, Zero-BN |
| **Phase 1B (Visual MVP)** | Layer-1A Swap ONLY (`~2.5M`) + `P15` Coupled-Noise Flow Policy on `visual-cube-single` (`Clean / Seen / OOD-v1 / OOD-v2`) + `visual-cube-double` (2-object!) | 1. All slots OOD-v2 `rel_drift < 0.15` (vs `v9.1` `fov16` `1.103`)<br>2. Clean `bpos ≥ 0.985` & **no-`FFT2` `yaw4 ≥ 0.88` (`≤ 4°`)**, OOD-v2 linear `yaw4 > +0.30`<br>3. Live SR: **Clean ≥ 72%** (beats `CALI-SV` `71.1%`) AND **Seen / OOD-v1 / OOD-v2 ≥ 68% / 65% / 58%**<br>4. Micro-ablation rows (`FiLM off/on`, `1-ch vs 2-ch gate`) + positive `visual-cube-double` multi-object SR! |
| **Phase 2A (Robotics Flow-JEPA)** | Upgrade Layer 2 to Relational `Flow-JEPA` + Guided ODE on `cube-single`, `cube-double`, `Push-T` | Passes Astra bimodal + step-halving + `T_K(X)` HUD-intervention checks; beats deterministic predictor on multimodal/OOD control |
| **Phase 2B (3D Character Motion)** | Plug 8-Slot SE(2)-Canonical Front-End into exact same `Flow-JEPA` on local 3D humanoid motion packs (read-only) | 30–60s rollout ablation (`no-guide / guide-only / IK-only / guide+IK`) on gait, turn-in-place, jump, dance: lower foot-skate (cm/s), preserved contact-on ratio & knee-angle histogram, zero root drift, higher natural diversity |
