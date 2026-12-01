import pytest
from msf01 import decide, shm


def test_camera_aiding_turns_no_go_into_go():
    without = decide.assess_outage(20, False, "Consumer MEMS", 10, n_runs=4)
    with_vo = decide.assess_outage(20, True, "Consumer MEMS", 10, n_runs=4)
    assert without["state"] == "NO-GO" and without["time_to_limit"] is not None
    assert with_vo["state"] in ("GO", "CAUTION") and with_vo["worst"] < without["worst"]


def test_generous_limit_is_go():
    r = decide.assess_outage(10, True, "Tactical", 50, n_runs=3)
    assert r["state"] == "GO" and r["time_to_limit"] is None


@pytest.fixture(scope="module")
def ref():
    return shm.build_reference(shm.BeamConfig(), seed=42)


@pytest.mark.parametrize("sid,state", [("SHM-01", "GO"), ("SHM-02", "NO-GO"), ("SHM-05", "CAUTION"),
                                       ("SHM-06", "CAUTION"), ("SHM-07", "NO-GO")])
def test_structure_advice(ref, sid, state):
    cfg = shm.scenario_config(sid)
    adv = decide.advise_structure(cfg, shm.analyse(cfg, ref, seed=42), ref)
    assert adv["state"] == state
    if sid == "SHM-05":
        assert adv["suspect_gauge"] == 4          # the gauge that was actually faulted
    if sid == "SHM-02":
        assert adv["location"] == pytest.approx((0.5, 0.55))
