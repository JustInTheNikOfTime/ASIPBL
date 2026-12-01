"""Decision layer: turns simulation output into a plain-language verdict (GO / CAUTION / NO-GO) and an action.
Thresholds here are design choices for a teaching demonstrator, not certified criteria."""
from __future__ import annotations
import numpy as np
from . import nav, shm

IMU_GRADES = {
    "Consumer MEMS": dict(acc_sigma=0.05, gyr_sigma=0.002, acc_bias0=0.05, gyr_bias0=0.002, acc_rw=2e-4, gyr_rw=2e-5),
    "Tactical": dict(acc_sigma=0.01, gyr_sigma=0.0005, acc_bias0=0.005, gyr_bias0=2e-4, acc_rw=5e-5, gyr_rw=5e-6),
}
LEAD_IN = 40.0     # s of normal GPS before the outage starts
RECOVERY = 20.0    # s of GPS after the outage


def assess_outage(outage_s: float, use_vo: bool, imu: str, limit_m: float, n_runs: int = 12, seed: int = 42,
                  progress=None):
    """Monte Carlo of the 15-state EKF through a GPS outage. Returns error envelopes and a verdict.
    'worst' is the maximum over n_runs (an empirical bound, not a certified one)."""
    cfg = nav.NavConfig(T=LEAD_IN + outage_s + RECOVERY, dropout=(LEAD_IN, LEAD_IN + outage_s), use_vo=use_vo,
                        **IMU_GRADES[imu])
    errs, bounds, covered = [], [], []
    for i in range(n_runs):
        sim = nav.simulate(cfg, np.random.default_rng(seed + i))
        est = nav.run_ekf(sim, cfg)
        e = np.linalg.norm(sim["p"] - est["p"], axis=1)
        b = 2*np.sqrt(np.einsum("nii->n", est["Pfull"][:, :3, :3]))   # filter-claimed 2-sigma radius
        errs.append(e); bounds.append(b); covered.append(e <= b)
        if progress: progress((i + 1)/n_runs)
    t = sim["t"] - LEAD_IN
    E = np.array(errs); B = np.array(bounds)
    win = (t >= 0) & (t < outage_s)
    worst = E.max(0); median = np.median(E, 0)
    worst_out = float(worst[win].max())
    over = np.where(win & (worst > limit_m))[0]
    time_to_limit = float(t[over[0]]) if len(over) else None
    honesty = float(np.array(covered)[:, win].mean())       # how often truth sits inside the claimed bound
    if time_to_limit is not None:
        state = "NO-GO"
        head = f"Position error passes your {limit_m:g} m limit {time_to_limit:.1f} s into the outage"
        action = ("Shorten the planned GPS-denied segment, add camera aiding, or use a better IMU. "
                  "The comparison below shows which change helps most.")
    elif worst_out > 0.7*limit_m or honesty < 0.9:
        state = "CAUTION"
        head = (f"Navigation stays inside {limit_m:g} m, with little margin" if worst_out > 0.7*limit_m else
                "Navigation stays inside the limit, but the filter understates its own error")
        action = ("Margin is under 30 %. Treat the outage length as a hard ceiling." if worst_out > 0.7*limit_m else
                  f"Truth sat inside the filter's claimed bound only {honesty:.0%} of the time. "
                  "Do not rely on the reported accuracy figure.")
    else:
        state = "GO"
        head = f"Navigation holds through a {outage_s:g} s outage"
        action = f"Worst error {worst_out:.1f} m against a {limit_m:g} m limit; the filter's error bars were honest."
    return dict(state=state, headline=head, action=action, worst=worst_out, time_to_limit=time_to_limit,
                honesty=honesty, t=t, worst_curve=worst, median_curve=median, bound_curve=np.median(B, 0),
                outage_s=outage_s, limit_m=limit_m, n_runs=n_runs, recovered=float(worst[t >= outage_s + 10].max()))


def compare_options(outage_s, limit_m, n_runs=6, seed=42):
    """Worst error for each IMU grade x camera combination, so the user can see which change matters."""
    out = []
    for g in IMU_GRADES:
        for vo in (False, True):
            r = assess_outage(outage_s, vo, g, limit_m, n_runs=n_runs, seed=seed)
            out.append(dict(imu=g, camera=vo, worst=r["worst"], state=r["state"]))
    return out


def element_span(cfg, e):
    Le = cfg.L/cfg.n_el
    return e*Le, (e + 1)*Le


def advise_structure(cfg: shm.BeamConfig, r: dict, ref: dict):
    """Plain-language airworthiness advice from the fused SHM result."""
    f = r["fused"]; single = r["single_source_declared"]
    ratio = r["features"]["strain_pattern"]/ref["cal"].ref["strain_pattern"]
    if r["declared_damage"]:
        a, b = element_span(cfg, r["loc"])
        return dict(state="NO-GO", headline=f"Stiffness loss found {a*1000:.0f}–{b*1000:.0f} mm from the root",
                    action=f"Ground the structure and inspect element {r['loc']} before the next flight. "
                           f"Fused belief in damage {f['belief_D']:.2f}.", location=(a, b))
    firing = [s for s, v in single.items() if v]
    if firing == ["strain"]:
        g = int(np.argmax(np.abs(ratio - 1)))
        return dict(state="CAUTION", headline=f"Strain gauge G{g} reads out of family; the other sensors see nothing",
                    action=f"Check gauge G{g} bonding and wiring, then re-run the check. "
                           "No structural action until it is confirmed.", location=None, suspect_gauge=g)
    if firing == ["modal"]:
        return dict(state="CAUTION", headline="Natural frequencies shifted, but no local strain change",
                    action="The pattern matches a temperature or mass change, not local damage. "
                           "Repeat the check at reference temperature.", location=None)
    if firing == ["AE"]:
        return dict(state="CAUTION", headline="Acoustic activity without measurable stiffness loss",
                    action="Possible early crack growth. Repeat the check within the next few flights.", location=None)
    if len(firing) >= 2 or f["belief_D"] > 0.2:
        return dict(state="CAUTION", headline="Evidence is mixed and below the damage threshold",
                    action=f"Sources disagree (conflict {f['conflict']:.2f}). Inspect conservatively, "
                           f"starting near element {r['loc']}.", location=element_span(cfg, r["loc"]))
    return dict(state="GO", headline="No evidence of structural damage",
                action="No action needed before the next scheduled check.", location=None)
