"""Runs the full seed-42, 30-trial paired Monte Carlo + SHM batch and writes results/validation_summary.json.
Usage: python run_validation.py [n_trials]"""
import json, sys, time
from dataclasses import replace
import numpy as np
from msf01 import experiments as ex, nav, shm

n = int(sys.argv[1]) if len(sys.argv) > 1 else ex.DEFAULT_TRIALS
t0 = time.time(); summary = dict(n_trials=n, seed=ex.DEFAULT_SEED)
METRICS = ("rmse_overall", "rmse_denied", "rmse_recovery", "mean_nees", "mean_nees_pos", "mean_nis", "coverage")


def drop_arrays(a):
    return {k: v for k, v in a.items() if k != "anees"}


for sid in ("NAV-01", "NAV-02", "NAV-03", "NAV-05"):
    series = {}
    rows = ex.nav_monte_carlo(sid, n, series=series)
    ex.save_run(f"mc_{sid}", rows)
    s = {m: ex.summarize_nav(rows, m) for m in METRICS}
    s["anees_pos_epochs"] = {k: drop_arrays(ex.anees_epochs(v)) for k, v in series.items()}
    s["ekf_vs_ukf_rmse"] = ex.paired_compare(ex.by(rows, "estimator", "EKF", "rmse_overall"),
                                             ex.by(rows, "estimator", "UKF", "rmse_overall"), "EKF", "UKF")
    s["ekf_vs_ukf_nees_pos"] = ex.paired_compare(ex.by(rows, "estimator", "EKF", "mean_nees_pos"),
                                                 ex.by(rows, "estimator", "UKF", "mean_nees_pos"), "EKF", "UKF")
    summary[sid] = s
    print(sid, "done", round(time.time()-t0), "s", flush=True)

series = {}
rows = ex.confidence_trap(n, series=series)
ex.save_run("mc_NAV-04_trap", rows)
trap = {}
for lab in nav.TRAP_VARIANTS:
    r = [x for x in rows if x["covariance"] == lab]
    trap[lab] = dict(rmse=float(np.mean([x["rmse_overall"] for x in r])),
                     nees_pos=float(np.mean([x["mean_nees_pos"] for x in r])),
                     coverage_pos=float(np.mean([x["coverage_pos"] for x in r])),
                     alarm_rate=float(np.mean([x["alarm_time"] is not None for x in r])),
                     median_alarm_time=(float(np.median([x["alarm_time"] for x in r if x["alarm_time"] is not None]))
                                        if any(x["alarm_time"] is not None for x in r) else None),
                     mean_rejected=float(np.mean([x["n_rejected"] for x in r])),
                     anees_pos_epochs=drop_arrays(ex.anees_epochs(series[lab])))
clean = replace(nav.scenario_config("NAV-04"), gps_bias_max=0.0, filter_gps_sigma=2.0)
fa = [nav.nis_window_alarm(nav.run_ekf(nav.simulate(clean, np.random.default_rng(ex.DEFAULT_SEED+i)), clean)["nis"])[0]
      for i in range(n)]
summary["NAV-04"] = dict(variants=trap, nis_window_false_alarm_rate_clean=float(np.mean([a is not None for a in fa])))
print("NAV-04 done", round(time.time()-t0), "s", flush=True)

srows, ref = ex.shm_batch(n_trials=10)
ex.save_run("shm_batch", srows)
sh = {}
for sid in shm.SCENARIOS:
    r = [x for x in srows if x["scenario"] == sid]
    d = dict(declared_rate=float(np.mean([x["declared"] for x in r])), mean_belief_D=float(np.mean([x["belief_D"] for x in r])),
             mean_conflict=float(np.mean([x["conflict"] for x in r])), yager_rate=float(np.mean([x["rule"] == "Yager" for x in r])),
             **{f"{s}_only_declared_rate": float(np.mean([x[f"declared_{s}_only"] for x in r])) for s in shm.SOURCES})
    if r[0]["truth_damaged"]:
        d["loc_exact"] = float(np.mean([x["loc_exact"] for x in r]))
        d["loc_within1"] = float(np.mean([x["loc_within1"] for x in r]))
    sh[sid] = d
X, y, g = shm.svm_dataset(shm.BeamConfig(), ref)
sv = shm.svm_grouped_cv(X, y, g); sv.pop("pred")
summary["SHM"] = dict(scenarios=sh, reliability=ref["cal"].reliability.tolist(), z0=ref["cal"].z0.tolist(), svm_grouped=sv)
summary["runtime_s"] = round(time.time()-t0, 1)
ex.RESULTS.mkdir(exist_ok=True)
with open(ex.RESULTS/"validation_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1, default=ex._jsonable)
print("ALL DONE", summary["runtime_s"], "s")
