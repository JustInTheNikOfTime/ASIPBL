# MSF01 — Multi-Sensor Fusion for Resilient Aircraft Systems

An offline student PBL demonstrator. It simulates an aircraft's navigation sensors (IMU, GPS, camera) and structural
sensors (strain, vibration, acoustic emission), fuses them, and turns the result into a verdict you can act on:
**GO, CAUTION or NO-GO**, with the action to take and the evidence behind it.

## Run (Windows 11, PowerShell)
```powershell
python -m pip install -r requirements.txt
streamlit run app.py
python -m pytest -q
python run_validation.py
```
`run_validation.py` reproduces every number in VALIDATION_REPORT.md (seed 42, 30 paired runs; about 16 minutes).

The spec targets Python 3.11; this build was developed and tested on **Python 3.13.5**. The code uses no 3.12+-only
syntax, but 3.11 itself was not tested.

## Using the app
The left rail is grouped by what you are trying to do.

| Rail item | Question it answers | How to use it |
|---|---|---|
| Outage planner | Will navigation stay inside my accuracy limit if GPS drops out? | Set outage length, required accuracy, IMU grade and whether a camera is available, then press *Run assessment*. Open *Which change would help most?* to compare sensor options. |
| Airworthiness check | Is the structure fit to fly, and where should I look? | Pick an incoming report (or build your own case) and press *Run check*. The beam diagram marks where to inspect; *Why the fusion reached this verdict* shows each sensor's evidence. |
| Trust the error bars | Can I rely on the accuracy the filter reports? | Switch between four filter designs on the same biased-GPS data and compare the actual error with what each design claims. |
| Practice case | Can I read the evidence myself? | Inspect a hidden case, commit a verdict, then compare with MSF01 and the ground truth. |
| Engineering lab | What do the full experiments say? | Scenario replays, paired Monte Carlo campaigns (with PDF export), SHM batches, stored JSON/CSV results. |

The status block at the foot of the rail shows the last test-suite result and validation run. *Simulation settings*
sets the random seed (same seed, same simulated data).

## Layout
| Path | Purpose |
|---|---|
| `app.py` | Flight-deck UI (rail navigation, decision tools, lab) |
| `msf01/nav.py` | Higher-fidelity truth, IMU/GPS/VO models, 15/18-state ES-EKF, quaternion UKF, fair baselines, NIS monitor, metrics, NAV-01..05 |
| `msf01/shm.py` | Euler-Bernoulli FE (truth and estimator meshes), sensors, signal features, calibrated DS fusion, SVM, localization, SHM-01..08 |
| `msf01/decide.py` | Turns results into verdicts and actions (outage assessment, structural advice) |
| `msf01/experiments.py` | Paired Monte Carlo, Wilcoxon + bootstrap, per-epoch ANEES, JSON/CSV persistence, ReportLab PDF |
| `run_validation.py` | Reproduces VALIDATION_REPORT.md |
| `tests/` | pytest: nav, shm, stats, decide, integration (headless AppTest of every screen) |

See METHODS.md, REFERENCES.md, IMPLEMENTATION_PLAN.md, STATUS.md and VALIDATION_REPORT.md.
