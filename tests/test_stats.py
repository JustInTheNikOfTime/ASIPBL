import json
import numpy as np
from msf01 import experiments as ex


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(5, 1, 100)
    lo, hi = ex.bootstrap_ci(x)
    assert lo < x.mean() < hi and hi - lo < 1


def test_paired_compare_detects_shift():
    rng = np.random.default_rng(1); a = rng.normal(0, 1, 30)
    pc = ex.paired_compare(a, a + 0.5)
    assert pc["wilcoxon_p"] < 0.01 and pc["ci95"][1] < 0 and pc["a_better_frac"] == 1.0
    assert ex.paired_compare(a, a)["wilcoxon_p"] == 1.0


def test_nees_bounds_bracket_dof():
    lo, hi = ex.nees_bounds(3, 30)
    assert lo < 3 < hi


def test_persistence_roundtrip(tmp_path):
    rows = [dict(a=1, b=np.float64(2.5)), dict(a=2, b=3.0)]
    base = ex.save_run("t", rows, meta=dict(seed=42), folder=tmp_path)
    d = ex.load_run(base.with_suffix(".json"))
    assert d["rows"][0]["b"] == 2.5 and d["meta"]["seed"] == 42
    assert base.with_suffix(".csv").read_text().splitlines()[0] == "a,b"


def test_pdf_export(tmp_path):
    p = ex.export_pdf(tmp_path/"r.pdf", "T", [("H", ["para"], [["x", "y"], [1, 2]])])
    assert p.read_bytes()[:4] == b"%PDF"


def test_anees_epochs_bounds_and_detection():
    rng = np.random.default_rng(0)
    ok = ex.anees_epochs(rng.chisquare(3, (30, 500)))
    assert ok["lo"] < 3 < ok["hi"] and ok["frac_inside"] > 0.9
    bad = ex.anees_epochs(3*rng.chisquare(3, (30, 500)))
    assert bad["frac_above"] > 0.9
