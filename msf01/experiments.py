"""Experiment engine: paired Monte Carlo, statistics, JSON/CSV persistence, PDF export."""
from __future__ import annotations
import csv, json, time
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy import stats
from . import nav, shm

RESULTS = Path(__file__).resolve().parent.parent / "results"
DEFAULT_SEED = 42
DEFAULT_TRIALS = 30


# ---------------- statistics ----------------
def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=DEFAULT_SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return float(np.quantile(means, alpha/2)), float(np.quantile(means, 1-alpha/2))


def paired_compare(a, b, label_a="A", label_b="B"):
    """Paired comparison of per-trial metrics (same seeds). Wilcoxon signed-rank + bootstrap CI of mean diff."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = a - b
    try:
        p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    lo, hi = bootstrap_ci(d)
    return dict(a=label_a, b=label_b, n=len(d), mean_a=float(a.mean()), mean_b=float(b.mean()),
                mean_diff=float(d.mean()), ci95=(lo, hi), wilcoxon_p=p, a_better_frac=float((d < 0).mean()))


def nees_bounds(dof, n_trials, alpha=0.05):
    """Two-sided chi-square bounds for the trial-averaged NEES."""
    return (stats.chi2.ppf(alpha/2, dof*n_trials)/n_trials, stats.chi2.ppf(1-alpha/2, dof*n_trials)/n_trials)


# ---------------- navigation Monte Carlo ----------------
def nav_monte_carlo(sid, n_trials=DEFAULT_TRIALS, seed=DEFAULT_SEED, ukf=True, progress=None, series=None, **over):
    """Paired MC: trial i uses seed+i for every estimator. If `series` (dict) is given, per-epoch position NEES
    time series are collected into it per filter, for the per-epoch ANEES test."""
    cfg = nav.scenario_config(sid, **over)
    rows = []
    for i in range(n_trials):
        sim, res, m = nav.run_all(cfg, seed=seed+i, ukf=ukf)
        for est, mm in m.items():
            rows.append(dict(scenario=sid, trial=i, seed=seed+i, estimator=est, **mm))
            if series is not None and "Pfull" in res[est]:
                series.setdefault(est, []).append(nav.consistency(sim, res[est])["nees_pos"])
        if progress: progress((i+1)/n_trials)
    return rows


def anees_epochs(nees_runs, dof=3, alpha=0.05):
    """Per-epoch ANEES across N independent runs (Bar-Shalom): at each epoch N*ANEES ~ chi2(dof*N) if consistent.
    Returns per-epoch ANEES, the two-sided bounds, and the fraction of epochs inside them."""
    X = np.asarray(nees_runs); N = X.shape[0]
    a = X.mean(0)
    lo, hi = stats.chi2.ppf(alpha/2, dof*N)/N, stats.chi2.ppf(1-alpha/2, dof*N)/N
    inside = (a >= lo) & (a <= hi)
    return dict(anees=a, lo=float(lo), hi=float(hi), frac_inside=float(inside.mean()),
                frac_above=float((a > hi).mean()), frac_below=float((a < lo).mean()), mean=float(a.mean()))


def confidence_trap(n_trials=DEFAULT_TRIALS, seed=DEFAULT_SEED, progress=None, series=None):
    """NAV-04: identical biased-GPS data processed by each EKF design in nav.TRAP_VARIANTS.
    Also records the windowed-NIS alarm time (None = never alarmed)."""
    base = nav.scenario_config("NAV-04")
    rows = []
    for i in range(n_trials):
        sim = nav.simulate(base, np.random.default_rng(seed+i))   # same data for every variant
        for label, over in nav.TRAP_VARIANTS.items():
            c = replace(base, **over); est = nav.run_ekf(sim, c)
            alarm, _ = nav.nis_window_alarm(est["nis"])
            rows.append(dict(scenario="NAV-04", trial=i, seed=seed+i, covariance=label, alarm_time=alarm,
                             n_rejected=int(len(est["rejected"])), **nav.evaluate(sim, c, est)))
            if series is not None:
                series.setdefault(label, []).append(nav.consistency(sim, est)["nees_pos"])
        if progress: progress((i+1)/n_trials)
    return rows


def summarize_nav(rows, metric="rmse_overall"):
    out = {}
    for r in rows:
        if metric in r and not np.isnan(r[metric]):   # baselines carry no NEES; NAV-01 has no denied window
            out.setdefault(r["estimator"], []).append(r[metric])
    return {k: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, ci95=bootstrap_ci(v))
            for k, v in out.items()}


def by(rows, key, val, metric):
    return [r[metric] for r in rows if r[key] == val]


# ---------------- SHM batch ----------------
def shm_batch(n_trials=10, seed=DEFAULT_SEED, progress=None):
    base = shm.BeamConfig()
    ref = shm.build_reference(base, seed=seed)
    rows = []
    sids = list(shm.SCENARIOS); total = len(sids)*n_trials; k = 0
    for sid in sids:
        cfg = shm.scenario_config(sid)
        for i in range(n_trials):
            r = shm.analyse(cfg, ref, seed=seed+i)
            dmg = shm.damaged_elements(cfg)
            rows.append(dict(scenario=sid, trial=i, seed=seed+i, truth_damaged=bool(dmg),
                             truth_el=list(dmg) if dmg else None,
                             loc_exact=(r["loc"] in dmg) if dmg else None,
                             loc_within1=(min(abs(r["loc"]-e) for e in dmg) <= 1) if dmg else None,
                             **{f"declared_{k}_only": v for k, v in r["single_source_declared"].items()},
                             declared=bool(r["declared_damage"]), belief_D=r["fused"]["belief_D"],
                             conflict=r["fused"]["conflict"], rule=r["fused"]["rule"], loc=r["loc"],
                             di_modal=float(r["di"][0]), di_strain=float(r["di"][1]), di_ae=float(r["di"][2])))
            k += 1
            if progress: progress(k/total)
    return rows, ref


# ---------------- persistence ----------------
def _jsonable(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


def save_run(name, rows, meta=None, folder=RESULTS):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    base = folder/f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    with open(base.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(dict(name=name, created=base.name.split("_")[-1], meta=meta or {}, rows=rows), f, indent=1, default=_jsonable)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    return base


def load_run(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------- PDF export ----------------
def export_pdf(path, title, sections):
    """sections: list of (heading, paragraphs:list[str], table:list[list]|None)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    ss = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    flow = [Paragraph(title, ss["Title"]), Paragraph(time.strftime("Generated %Y-%m-%d %H:%M"), ss["Normal"]), Spacer(1, 12)]
    for head, paras, table in sections:
        flow.append(Paragraph(head, ss["Heading2"]))
        flow += [Paragraph(p, ss["BodyText"]) for p in paras]
        if table:
            t = Table([[str(c) for c in row] for row in table], repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#202023")),
                                   ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                                   ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#85858A")),
                                   ("FONTSIZE", (0, 0), (-1, -1), 8)]))
            flow.append(t)
        flow.append(Spacer(1, 10))
    doc.build(flow)
    return path


def fmt(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"
