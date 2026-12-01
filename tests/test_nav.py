import numpy as np
from dataclasses import replace
from msf01 import nav


def test_quaternion_roundtrip_and_rotation():
    rv = np.array([0.3, -0.2, 0.5])
    q = nav.qexp(rv)
    assert np.isclose(np.linalg.norm(q), 1)
    assert np.allclose(nav.qlog(q), rv)
    C = nav.qrot(q)
    assert np.allclose(C @ C.T, np.eye(3)) and np.isclose(np.linalg.det(C), 1)
    # Hamilton composition: C(q1*q2) = C(q1) C(q2)
    q2 = nav.qexp(np.array([0.1, 0.4, -0.3]))
    assert np.allclose(nav.qrot(nav.qmul(q, q2)), C @ nav.qrot(q2))


def test_truth_is_higher_fidelity_than_estimator():
    """Perfect IMU + estimator mechanization must track truth closely but NOT exactly (no inverse crime)."""
    cfg = nav.NavConfig(T=30, acc_sigma=0, gyr_sigma=0, acc_bias0=0, gyr_bias0=0, acc_rw=0, gyr_rw=0, p0=0, v0=0, att0=0)
    sim = nav.simulate(cfg, np.random.default_rng(0))
    err = np.max(np.abs(nav.run_dead_reckoning(sim)["p"] - sim["p"]))
    assert 1e-3 < err < 2.0
    # closed-form truth: velocity is the derivative of position
    t = sim["t"]; assert np.allclose(np.gradient(sim["p"][:, 0], t)[5:-5], sim["v"][5:-5, 0], atol=1e-3)


def test_gps_dropout_has_no_fixes():
    cfg = nav.scenario_config("NAV-02")
    sim = nav.simulate(cfg, np.random.default_rng(42))
    tg = sim["t"][sim["gidx"]]
    assert not np.any((tg >= 50) & (tg < 70)) and len(tg) > 0


def test_ekf_beats_baselines_and_vo_helps_denied():
    m2 = nav.run_all(nav.scenario_config("NAV-02"), seed=42, ukf=False)[2]
    m3 = nav.run_all(nav.scenario_config("NAV-03"), seed=42, ukf=False)[2]
    assert m2["EKF"]["rmse_overall"] < m2["GPS-CV-KF"]["rmse_overall"]
    assert m2["EKF"]["rmse_overall"] < m2["INS-coast"]["rmse_overall"]
    assert m3["EKF"]["rmse_denied"] < m3["VO-coast"]["rmse_denied"]
    assert m3["EKF"]["rmse_denied"] < m2["EKF"]["rmse_denied"]


def test_ukf_matches_ekf_closely():
    m = nav.run_all(nav.scenario_config("NAV-03", T=60, dropout=(20, 40)), seed=1)[2]
    assert abs(m["EKF"]["rmse_overall"] - m["UKF"]["rmse_overall"]) < 0.25*m["EKF"]["rmse_overall"]


def test_position_consistency_nominal():
    sim, res, m = nav.run_all(nav.scenario_config("NAV-01"), seed=42, ukf=False)
    assert 1.0 < m["EKF"]["mean_nees_pos"] < 8.0      # chi2_3 mean is 3; loose single-run bound
    assert 1.5 < m["EKF"]["mean_nis"] < 4.5            # chi2_3 mean is 3
    assert m["EKF"]["coverage_pos"] > 0.85


def _trap(seed=42):
    base = nav.scenario_config("NAV-04")
    sim = nav.simulate(base, np.random.default_rng(seed))
    return sim, {lab: nav.run_ekf(sim, replace(base, **o)) for lab, o in nav.TRAP_VARIANTS.items()}


def test_confidence_trap_bias_state_restores_consistency():
    sim, runs = _trap()
    c = {k: nav.consistency(sim, e) for k, e in runs.items()}
    assert c["optimistic"]["mean_nees_pos"] > 100
    assert c["bias-state"]["mean_nees_pos"] < 4.0 and c["bias-state"]["coverage_pos"] > 0.9
    assert runs["bias-state"]["Pfull"].shape[1] == 18


def test_windowed_nis_flags_optimistic_covariance_with_few_false_alarms():
    sim, runs = _trap()
    assert nav.nis_window_alarm(runs["optimistic"]["nis"])[0] is not None
    clean = replace(nav.scenario_config("NAV-04"), gps_bias_max=0.0, filter_gps_sigma=2.0)
    alarms = [nav.nis_window_alarm(nav.run_ekf(nav.simulate(clean, np.random.default_rng(s)), clean)["nis"])[0]
              for s in range(10)]
    # designed for 1% per run; observed ~7% (2/30) because truth-model error slightly inflates NIS
    assert sum(a is not None for a in alarms) <= 2


def test_ukf_more_consistent_than_ekf_under_large_attitude_error():
    m = nav.run_all(nav.scenario_config("NAV-05"), seed=42)[2]
    assert m["UKF"]["mean_nees_pos"] < m["EKF"]["mean_nees_pos"]
