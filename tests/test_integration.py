import pathlib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from msf01 import experiments as ex

APP = str(pathlib.Path(__file__).resolve().parent.parent/"app.py")
PAGES = ["home", "outage", "structure", "trust", "practice", "lab"]


@pytest.mark.parametrize("page", PAGES)
def test_every_screen_renders(page):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.session_state["page"] = page
    at.run()
    assert not at.exception, at.exception


def test_rail_navigation_buttons_switch_pages():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.button(key="nav_trust").click().run()
    assert at.session_state["page"] == "trust" and not at.exception


def test_outage_planner_produces_verdict():
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["page"] = "outage"
    at.run()
    at.button(key="run_outage").click().run()
    assert not at.exception, at.exception
    assert at.session_state["outage_res"]["state"] in ("GO", "CAUTION", "NO-GO")


def test_monte_carlo_is_paired_and_deterministic():
    r1 = ex.nav_monte_carlo("NAV-03", n_trials=2, ukf=False, T=40, dropout=(15, 25))
    r2 = ex.nav_monte_carlo("NAV-03", n_trials=2, ukf=False, T=40, dropout=(15, 25))
    assert [r["rmse_overall"] for r in r1] == [r["rmse_overall"] for r in r2]
    assert {r["seed"] for r in r1} == {42, 43}
