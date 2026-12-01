# Validation report (revision 2)

All numbers below were produced on 2026-12-01 by `python run_validation.py` (seed 42, 30 paired trials per navigation
scenario, 10 trials per SHM scenario; runtime 947 s) and `python -m pytest -q`, on Windows 11 / Python 3.13.5 /
numpy 2.2.6 / scipy 1.18.1 / scikit-learn 1.9.0 / streamlit 1.63.0.
Raw data: `results/mc_*.json|csv`, `results/shm_batch_*.json|csv`, `results/validation_summary.json`.

Revision 2 follows an expert critique of revision 1. What changed and why is listed in §Changes since revision 1;
revision-1 numbers are superseded and should not be quoted.

## Test suite
`python -m pytest -q` → **41 passed in 44.7 s** (0 failed, 0 skipped).

| Suite | Tests | Covers |
|---|---|---|
| test_nav.py | 9 | quaternion algebra; truth ≠ estimator model (no inverse crime); dropout; EKF vs fair baselines; EKF≈UKF nominal; NIS/NEES/coverage; bias-state consistency; windowed NIS monitor; UKF > EKF under large attitude error |
| test_shm.py | 10 | frequencies vs closed form; damage lowers frequencies; PSD frequency estimation; DS/Yager properties; detection + localization; dormant crack; distributed damage; truth ≠ estimator model; sensor fault → conflict; grouped SVM |
| test_stats.py | 6 | bootstrap CI; paired Wilcoxon; χ² bounds; per-epoch ANEES; JSON/CSV round trip; PDF export |
| test_decide.py | 7 | outage verdicts (camera turns NO-GO into GO; generous limit → GO); structure advice for 5 scenarios incl. identifying the faulted gauge |
| test_integration.py | 9 | all 6 screens render headless; rail navigation; outage planner produces a verdict; MC determinism and pairing |

One transient failure was seen and fixed during this revision: the status rail crashed when `results/pytest_log.txt`
was empty because it was being rewritten. The read is now tolerant. The UI was also reviewed visually in a browser at
1440×900 and 375×812 (screens: overview, outage planner incl. sensor comparison, airworthiness check, trust page).

## Navigation (30 paired trials, 3-D position)

Truth now comes from a higher-fidelity model than the estimators use (closed-form kinematics, attitude with 20 sub-steps
per IMU sample); perfect-IMU dead reckoning drifts 0.43 m in 30 s, so filters carry genuine model error.

| Scenario | Estimator | RMSE overall [m] | RMSE denied [m] | RMSE recovery [m] | NEES-15 | NEES-pos | NIS | 2σ coverage |
|---|---|---|---|---|---|---|---|---|
| NAV-01 | EKF | 0.559 | – | 0.453 | 15.43 | 2.93 | 3.00 | 0.949 |
| NAV-01 | UKF | 0.559 | – | 0.453 | 15.44 | 2.93 | 3.00 | 0.949 |
| NAV-01 | GPS-CV-KF | 5.21 | – | 3.08 | | | | |
| NAV-02 | EKF | 2.222 | 4.793 | 1.062 | 16.17 | 3.06 | 2.99 | 0.947 |
| NAV-02 | UKF | 2.212 | 4.764 | 1.063 | 16.22 | 3.06 | 2.99 | 0.946 |
| NAV-02 | GPS-CV-KF | 9.83 | 20.45 | 5.02 | | | | |
| NAV-03 | EKF | 0.661 | 0.838 | 0.598 | 15.17 | 2.92 | 2.99 | 0.959 |
| NAV-03 | UKF | 0.661 | 0.838 | 0.598 | 15.19 | 2.92 | 2.99 | 0.959 |
| NAV-03 | VO-coast | – | 0.927 | – | | | | |
| NAV-03 | INS-coast | – | 1.756 | – | | | | |
| NAV-03 | GPS-CV-KF | 9.83 | 20.45 | 5.02 | | | | |
| NAV-05 | EKF | 10.33 | 22.46 | 3.07 | 1148.7 | 35.70 | 9.80 | 0.604 |
| NAV-05 | UKF | **6.92** | **15.68** | **2.31** | 126.5 | **5.12** | 3.56 | 0.809 |

Fair baselines: *GPS-CV-KF* is a constant-velocity Kalman filter on GPS alone. *INS-coast* and *VO-coast* use the EKF
solution until GPS is lost, then navigate on IMU (or VO + gyro) alone using the EKF's bias estimates. Their denied-window
RMSE is the meaningful figure; they never re-acquire GPS, so their overall/recovery figures are not comparable. In
NAV-02 the EKF *is* an INS coasting during the outage, so the two denied figures coincide (4.793 m) — expected.
Raw IMU-DR / VO-only (no bias knowledge) are lower bounds only and omitted here (see the JSON).

**Per-epoch ANEES** (position, χ²₃ with 30 runs; 95 % bounds [2.19, 3.94]; Bar-Shalom's per-epoch test replaces the
revision-1 time-averaged bound, which was statistically wrong):

| Scenario | EKF mean / epochs inside / above | UKF mean / inside / above |
|---|---|---|
| NAV-01 | 2.93 / 98 % / 0 % | 2.93 / 98 % / 0 % |
| NAV-02 | 3.06 / 99 % / 1 % | 3.06 / 99 % / 1 % |
| NAV-03 | 2.92 / 99 % / 1 % | 2.92 / 99 % / 1 % |
| NAV-05 | 35.70 / 1 % / 99 % | 5.12 / 20 % / 80 % |

**Paired EKF − UKF (Wilcoxon; bootstrap 95 % CI):**
- NAV-01 RMSE −0.0000 m [−0.0004, 0.0003], p = 0.95; NAV-02 +0.0098 m [−0.0021, 0.0206], p = 0.092;
  NAV-03 −0.0002 m [−0.0008, 0.0004], p = 0.48. No significant difference in the near-linear regime.
- **NAV-05 (0.5 rad initial attitude error, 1 Hz GPS, 20 s outage): RMSE +3.41 m [1.92, 5.00], p = 9.9e-5;
  position NEES +30.6 [18.4, 45.3], p = 8.0e-8.** The UKF is significantly more accurate *and* far more consistent.

**Findings.**
- With realistic model error, the filters are now consistent in nominal and dropout scenarios: full NEES 15.2–16.2
  (ideal 15), position ANEES inside bounds at 98–99 % of epochs. Moving the VO prediction to mid-interval (VO is a
  frame-averaged velocity) removed most of revision 1's NEES excess.
- VO aiding cuts denied-window RMSE from 4.79 m to 0.84 m. IMU+VO fusion beats VO-coast (0.93 m) by about 10 % and
  INS-coast (1.76 m, VO-aided bias estimates) by 52 %.
- The EKF/UKF choice only matters with large attitude uncertainty. Even then the UKF is still overconfident
  (ANEES 5.1, 80 % of epochs above the bound).

## NAV-04 Confidence Trap (EKF, identical data, 30 trials)

| Design | RMSE [m] | NEES-pos | 2σ pos coverage | Windowed-NIS alarm rate | Median alarm time |
|---|---|---|---|---|---|
| Optimistic (trusts σ = 0.5 m) | 6.20 | 1403.8 | 0.217 | 100 % | 5.0 s |
| Inflated by true bias (oracle, reference only) | 6.39 | 12.07 | 0.626 | 0 % | – |
| Honest σ = 2 m + per-epoch NIS gate | 6.22 | 132.2 | 0.513 | 3 % | 5.4 s |
| **Bias state (3 Gauss-Markov states, 18-state EKF)** | 6.56 | **2.12** | **0.997** | 0 % | – |

Windowed-NIS false-alarm rate on 30 clean (bias-free) runs: **6.7 %** (2/30), against a 1 % design budget
(Bonferroni over independent windows). The excess is attributed to truth-model error inflating NIS slightly.

**Findings.**
- All designs have similar accuracy (~6 m): GPS+IMU cannot separate a slow bias from motion.
- The optimistic covariance is flagged by the windowed NIS monitor within 5 s in every run.
- **An honestly tuned filter does not detect the slow ramp.** The per-epoch gate rejected on average 0.6 updates per
  run, and the windowed monitor alarmed in only 1/30 runs. The filter follows the drift, so the fault hides inside
  the innovations. Detection is not a substitute for modelling.
- Modelling the bias as a Gauss-Markov state (τ = 60 s, σ = 5 m, chosen without knowing the true bias) restores
  consistency (NEES 2.12). The cost is conservatism: coverage 0.997 means the bars are wider than necessary
  (visible on the Trust page: claimed 2σ about 18 m vs about 8 m actual error).
- The inflated-R variant uses the simulated bias size, which no designer has. It is kept only as a reference and is
  still inconsistent.

## SHM (10 trials per scenario, seeds 42–51; calibration on separate seeds)

Truth now uses a 40-element mesh with a compliant root (rotational spring 2×10⁴ N·m/rad); the estimator, templates
and frequency guesses use a 20-element rigidly clamped model (about 0.4 % frequency mismatch).
AE is driven by local strain energy at an *active* crack (dormant cracks are silent), and AE evidence is one-sided:
it can support "damage" or "unknown", never "healthy".
Calibrated reliabilities: modal 0.90, strain 0.95, AE 0.95.

| Scenario | Truth | Fused declared | Modal alone | Strain alone | AE alone | Mean conflict | Loc exact / ±1 |
|---|---|---|---|---|---|---|---|
| SHM-01 healthy | H | 0.0 | 0.0 | 0.0 | 0.0 | 0.17 | – |
| SHM-02 el 10, 30 % | D | **1.0** | 1.0 | 1.0 | 1.0 | 0.08 | 1.0 / 1.0 |
| SHM-03 el 2, 20 % | D | **0.9** | 0.5 | 0.6 | 1.0 | 0.54 | 1.0 / 1.0 |
| SHM-04 el 14, 10 %, noisy | D | 0.1 | 0.2 | 0.2 | 0.0 | 0.36 | 0.0 / 0.0 |
| SHM-05 faulty gauge | H | **0.0** | 0.0 | 1.0 (false alarm) | 0.0 | 0.78 | – |
| SHM-06 −3 % E (temperature) | H | **0.0** | 1.0 (false alarm) | 0.0 | 0.0 | 0.77 | – |
| SHM-07 dormant crack el 10 | D | **1.0** | 1.0 | 1.0 | 0.0 | 0.08 | 1.0 / 1.0 |
| SHM-08 el 6–7, 15 % | D | 0.8 | 0.9 | 0.1 | 1.0 | 0.74 | 1.0 / 1.0 |

**Scenario-grouped SVM** (GroupKFold over 9 operating conditions, 144 runs): accuracy **0.931**, TP 62, FP 0,
FN 10, TN 72 (revision 1: 0.972, before the truth model was made more realistic).

**Findings (ablation).**
- Fusion earns its place where single sources fail: it rejects the strain-only false alarm from a faulty gauge
  (SHM-05) and the modal-only false alarm from temperature (SHM-06), and it beats modal and strain alone on
  near-root damage (SHM-03: 0.9 vs 0.5 / 0.6).
- With one-sided AE, a dormant crack (SHM-07) is detected 10/10. Before that change, AE silence outvoted modal and
  strain and the crack was missed 5/5 — a genuine flaw found by the ablation.
- **Fusion is not always best.** On distributed damage (SHM-08), AE alone detects 10/10 but the fusion only 8/10,
  because high conflict with strain (0.1) moves mass to ignorance under Yager's rule. On SHM-03, AE alone is also 10/10.
- SHM-04 (10 % with 4× noise) is at the detection limit: 1/10 detected and mislocalized.
- The decision layer (`msf01/decide.py`) maps these outputs to actions. SHM-05 is reported as "check gauge G4" (the
  gauge that was actually faulted) and SHM-06 as "repeat at reference temperature"; both are tested.

## Changes since revision 1 (response to critique)
1. Truth is generated with higher-fidelity models than the estimators (nav sub-stepping and closed form; SHM finer
   mesh and compliant root), removing the inverse crime.
2. AE is crack-activity driven and one-sided in the evidence fusion.
3. Baselines are fair (GPS-CV-KF, INS-coast, VO-coast); raw baselines are kept only as labelled lower bounds.
4. NAV-04: the oracle "corrected" covariance is relabelled; a bias-state EKF and a windowed NIS monitor were added.
5. NEES consistency is tested per epoch (ANEES); the revision-1 bound on time-averaged NEES was wrong.
6. A UKF stress scenario (NAV-05) was added, showing a significant, real difference.
7. Single-source ablation and two new SHM scenarios (dormant crack, distributed damage) were added.
8. Bugs fixed: Blind Analysis calibration seed; VO frame-averaging mismatch; NIS-monitor false-alarm control.

## Limitations / incomplete items
1. Python 3.11 not tested (3.13.5 used).
2. The UKF remains overconfident under large attitude error (NAV-05 ANEES 5.1). The EKF's spurious-information
   inconsistency in weakly observable directions is not addressed (no observability-constrained EKF).
3. The windowed NIS monitor's false-alarm rate is 6.7 % against a 1 % design.
4. Slow GNSS ramp faults (8 m over 30 s) were not detectable by innovation monitoring in this configuration.
5. Yager's rule hurts detection when one reliable source disagrees with the rest (SHM-08).
6. No environmental compensation: the modal source alone false-alarms on a 3 % temperature change.
7. Strain sensing assumes a long-gauge sensor on every element (an FBG array); sparse gauges were not evaluated.
8. AE is phenomenological; the FE response uses a periodic-FFT assumption.
9. Decision thresholds in `msf01/decide.py` are design choices for a demonstrator, not certified criteria.
10. Literature references cited from memory (see REFERENCES.md).
