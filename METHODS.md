# Methods (revision 2)

## Conventions
- Navigation frame: local ENU, gravity `g_n = [0,0,-9.81]`. Body frame: FRD.
- Attitude: scalar-first Hamilton unit quaternion `q_nb` (body→nav), `x_n = C(q) x_b`, `C(q1⊗q2) = C(q1)C(q2)` (tested).
- Attitude error is local: `q_true = q_est ⊗ Exp(δθ)`.

## Navigation
**Trajectory and truth.** Smooth analytic nav-frame acceleration and body rates (sinusoids). Truth position and
velocity are closed-form integrals; truth attitude integrates the body rate with 20 midpoint sub-steps per IMU sample.
The estimators use a simpler zero-order-hold strapdown mechanization, so they carry genuine model error (perfect-IMU
dead reckoning drifts 0.43 m in 30 s; tested). T = 120 s, IMU 50 Hz, instantaneous IMU samples.

**Sensors.** IMU: true specific force / rate + white noise (σa = 0.05 m/s², σg = 0.002 rad/s per sample) + bias
(random initial 0.05 m/s², 0.002 rad/s, plus random walk). GPS: 5 Hz position, σ = 2 m, dropout 50–70 s in NAV-02/03.
VO: 10 Hz; incremental displacement over the frame interval divided by the interval, in the body frame at frame end,
used as a body-velocity pseudo-measurement (σ = 0.05 m/s).

**ES-EKF (15 states)** `δx = [δp, δv, δθ, δba, δbg]`:
`δṗ = δv`, `δv̇ = −C[f×]δθ − Cδba`, `δθ̇ = −[ω×]δθ − δbg`, biases random walk; `F ≈ I + AΔt`.
GPS `H = [I 0 0 0 0]`. Joseph-form update; error injected and reset (reset Jacobian approximated by I).

**VO prediction.** VO reports the average velocity over the frame interval, so both filters predict it at mid-interval:
`h = Cᵀ(v − a·T_vo/2)`, with `a` the nav-frame acceleration from the latest bias-corrected IMU sample;
`H_v = Cᵀ`, `H_θ = [h×]`.

**GPS bias state (NAV-04 design).** Optional 3 first-order Gauss-Markov states (τ = 60 s, σ = 5 m; design values, not
the truth), GPS `h = p + b` (18-state EKF). NEES is evaluated on the 15 navigation states.

**Innovation monitoring.** Per-epoch NIS gate at χ²₃(0.999) = 16.27 (rejects the update). Windowed monitor: mean NIS
over 25 GPS epochs against χ²(3·25)/25, with a per-run false-alarm budget of 1 % Bonferroni-split over the
independent windows.

**UKF.** Error-state unscented filter, 31 sigma points on the 15-D error (α = 0.1, β = 2, κ = 0). Sigma points map to
full states via `q ⊗ Exp(δθ)`, propagate through the nonlinear mechanization, and are pulled back with
`Log(q_ref⁻¹ ⊗ q_i)` about the propagated central point. Identical P0, Q, R and measurement schedule to the EKF
(15-state design only).

**Baselines.** GPS-CV-KF (constant-velocity KF on GPS alone, q = 0.5 m/s²); INS-coast and VO-coast (EKF until the
outage, then free IMU or VO + gyro navigation with the EKF's bias estimates). Raw IMU dead reckoning and raw VO-only
(no bias knowledge) are kept as labelled lower bounds.

**Scenarios.** NAV-01 nominal; NAV-02 20 s dropout, IMU only; NAV-03 dropout with VO; NAV-04 Confidence Trap;
NAV-05 UKF stress (0.5 rad initial attitude error, 1 Hz GPS, dropout).

**Metrics.** 3-D position RMSE over overall, denied (dropout) and recovery (20 s after dropout) windows; NIS of GPS
innovations (χ²₃, mean 3); NEES full-15 (mean 15) and position-only (mean 3); 2σ coverage per component.

**Monte Carlo.** Trial *i* uses seed 42 + *i* for *all* estimators (paired). Wilcoxon signed-rank test plus percentile
bootstrap 95 % CI (2000 resamples) of the mean paired difference. Consistency: per-epoch ANEES across the N runs,
N·ANEES ~ χ²(dof·N), reported as the fraction of epochs inside the two-sided 95 % bounds.

**NAV-04 Confidence Trap.** GPS bias ramps 0 → 8 m (direction [0.8, −0.6, 0]) over 30–60 s; the receiver claims
σ = 0.5 m. Four EKF designs process identical data: optimistic (σ = 0.5 m); inflated (σ = √(2²+8²), uses the simulated
bias size, reference only); honest σ = 2 m with per-epoch NIS gate; bias-state (18 states, above).

## SHM
**Model.** Cantilever, L = 1 m, Hermite Euler-Bernoulli elements, aluminium 50 × 5 mm, consistent mass.
Damage = EI·(1 − s) in one or more elements; environment = global E factor. **Truth** uses a 40-element mesh with a
root rotational spring (2×10⁴ N·m/rad); the **estimator** (frequency guesses, localization templates) uses a
20-element rigidly clamped mesh. `K φ = ω² M φ` via `scipy.linalg.eigh`; the estimator's first 3 frequencies match
closed-form cantilever theory within 0.2 % (tested); the truth model differs from it by about 0.4 %.

**Response.** Broadband Gaussian tip force (fs = 1 kHz, 60 s). Frequency-domain modal superposition (8 modes, ζ = 1 %),
FFT/IFFT (periodic assumption). Accelerometers at nodes 5, 10, 15, 20. Twenty long-gauge strain sensors (e.g. an FBG
array) measure mean curvature over each coarse element, `ε = (h/2)(θ_end − θ_start)/L_el`; additive noise. Under tip
loading the bending moment is statically determinate, so a gauge sees local EI loss only when it spans the damage.
AE: Poisson background hits, plus emission only from an *active* crack at a rate ∝ severity × (local strain RMS /
3×10⁻⁵)², attenuated as exp(−distance / 0.15 m). The AE model is phenomenological.

**Features (from signals, not eigenvalues).** Welch PSD of accelerometers → peak picking near the estimator model's
frequencies with parabolic interpolation. Strain RMS normalised to unit norm (removes excitation level). AE totals.
Damage indices: modal Σ(Δf/f), strain max|pattern/ref − 1|, AE total/ref − 1.

**Calibrated Dempster-Shafer.** Calibration set (separate seeds): 12 healthy + 12 random damaged runs.
Per source: z = (DI − μ_h)/σ_h; decision point z₀ = max(2, ½·median damaged z); p_D = logistic(4(z − z₀)/z₀);
reliability r = clip(2(AUC − 0.5), 0.05, 0.95); masses m(D) = r·p_D, m(H) = r(1 − p_D), m(Θ) = 1 − r.
AE is a one-sided source: its m(H) is moved to Θ, because silence is not evidence of health (dormant cracks emit
nothing). Sequential Dempster combination; if total conflict K > 0.5 the result switches to Yager's rule
(conflict → Θ) and is flagged. Damage declared if Bel(D) > 0.5. Ablation: each source alone declares damage if its
m(D) > 0.5.

**SVM.** RBF SVC (C = 10) on [3 DIs + 20 strain ratios], standardised. Groups = 9 operating conditions
(force 0.5/1/2 N × E factor 0.98/1/1.02); GroupKFold(3) holds out whole conditions.

**Localization.** Templates: estimator-model strain-pattern ratio for 20 % damage in each element (analytic PSD of
the modal transfer function). The measured ratio pattern is matched by centred correlation; argmax = element.

**Scenarios.** SHM-01 healthy; SHM-02 mid-span 30 %; SHM-03 near-root 20 %; SHM-04 10 % with high noise; SHM-05 faulty
gauge; SHM-06 −3 % stiffness (temperature); SHM-07 dormant crack (no AE); SHM-08 distributed damage over two elements.

## Decision layer (`msf01/decide.py`)
**Outage assessment.** N EKF runs (40 s lead-in, the outage, 20 s recovery). Worst error = maximum over runs (an
empirical figure, not a certified bound). NO-GO if the worst error crosses the user's limit during the outage (reports
when); CAUTION if the margin is under 30 % or truth sits inside the filter's claimed 2σ radius less than 90 % of the
time; otherwise GO. Two IMU grades: consumer MEMS (values above) and tactical (about 5–10× better).

**Structural advice.** NO-GO if fusion declares damage (inspect the located element). Otherwise CAUTION with a specific
action if exactly one source fires: strain only → check the most out-of-family gauge; modal only → environmental cause,
re-check at reference temperature; AE only → possible early crack, repeat soon. CAUTION if sources are mixed or
Bel(D) > 0.2; else GO. All thresholds are demonstrator design choices.

Limitations are listed in VALIDATION_REPORT.md.
