import numpy as np
import pytest
from dataclasses import replace
from msf01 import shm


def test_cantilever_frequencies_match_theory():
    cfg = shm.BeamConfig()
    f, _, _ = shm.modal(cfg)
    EI = cfg.E*cfg.b*cfg.h**3/12; mA = cfg.rho*cfg.b*cfg.h
    beta = np.array([1.875104, 4.694091, 7.854757])
    f_th = beta**2/(2*np.pi)*np.sqrt(EI/(mA*cfg.L**4))
    assert np.allclose(f[:3], f_th, rtol=2e-3)


def test_damage_lowers_frequencies():
    f0 = shm.modal(shm.BeamConfig())[0]
    f1 = shm.modal(shm.BeamConfig(damage_el=2, severity=0.3))[0]
    assert np.all(f1 <= f0 + 1e-9) and f1[0] < f0[0]


def test_frequencies_estimated_from_signals():
    cfg = shm.BeamConfig(T=60)
    sig = shm.simulate(cfg, np.random.default_rng(0))
    fe = shm.estimate_frequencies(sig["acc"], cfg.fs, shm.modal(cfg)[0][:3])   # guesses from estimator model
    assert np.allclose(fe, sig["f_true"][:3], rtol=0.02)


def test_dempster_combination_properties():
    m, K = shm.combine(np.array([0.6, 0.1, 0.3]), np.array([0.5, 0.2, 0.3]))
    assert np.isclose(m.sum() + K, 1)
    # vacuous mass is neutral
    m2, K2 = shm.combine(np.array([0.6, 0.1, 0.3]), np.array([0, 0, 1.0]))
    assert np.allclose(m2, [0.6, 0.1, 0.3]) and K2 == 0
    f = shm.fuse([np.array([0.9, 0.0, 0.1]), np.array([0.0, 0.9, 0.1])])
    assert f["flagged"] and f["rule"] == "Yager" and np.isclose(f["m"].sum(), 1)


@pytest.fixture(scope="module")
def ref():
    return shm.build_reference(shm.BeamConfig(), seed=42)


def test_detection_and_localization(ref):
    r = shm.analyse(shm.scenario_config("SHM-02"), ref, seed=42)
    assert r["declared_damage"] and abs(r["loc"] - 10) <= 1
    h = shm.analyse(shm.scenario_config("SHM-01"), ref, seed=42)
    assert not h["declared_damage"]


def test_dormant_crack_detected_despite_silent_ae(ref):
    r = shm.analyse(shm.scenario_config("SHM-07"), ref, seed=42)
    assert r["declared_damage"] and not r["single_source_declared"]["AE"]
    assert r["masses"][2][0] == 0.0          # AE never asserts "healthy"


def test_distributed_damage_localized(ref):
    rs = [shm.analyse(shm.scenario_config("SHM-08"), ref, seed=s) for s in range(42, 47)]
    assert sum(r["declared_damage"] for r in rs) >= 3          # observed 4/5: weaker split damage is missed sometimes
    assert all(r["loc"] in (6, 7) for r in rs)


def test_truth_model_differs_from_estimator_model():
    c = shm.BeamConfig()
    assert not np.allclose(shm.modal(c)[0], shm.modal(c, truth=True)[0], rtol=1e-3)


def test_sensor_fault_raises_conflict_not_alarm(ref):
    r = shm.analyse(shm.scenario_config("SHM-05"), ref, seed=42)
    assert not r["declared_damage"] and r["fused"]["conflict"] > 0.3


def test_grouped_svm_runs(ref):
    X, y, g = shm.svm_dataset(shm.BeamConfig(), ref, per_group=6)
    res = shm.svm_grouped_cv(X, y, g)
    assert res["n"] == 54 and res["accuracy"] > 0.7
