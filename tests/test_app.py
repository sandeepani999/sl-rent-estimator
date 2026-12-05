"""The dashboard runs end to end in Streamlit's test runner (no browser needed)."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def at():
    return AppTest.from_file("../app.py", default_timeout=120).run()   # path relative to this file


def titles(at):
    return [t.value for t in at.title]


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_estimate_flow_visits_pages_1_2_3(at):
    assert titles(at) == ["Property details"] and not at.exception
    click(at, "Estimate rent")                       # page 1 -> page 2 (switch_page)
    assert titles(at) == ["How it's calculated"] and not at.exception
    assert "result" in at.session_state["bd"]
    click(at, "See your estimate →")                 # page 2 -> page 3
    assert titles(at) == ["Your estimate"] and not at.exception
    assert any(m.label == "Feb 2023 prices" for m in at.metric)


def test_invalid_input_stops_at_checks(at):
    at.number_input(key="land").set_value(0.0).run()
    click(at, "Estimate rent")
    assert "stopped" in at.session_state["bd"] and not at.exception
    assert any(b.label == "Fix the inputs" for b in at.button)   # no way on to an estimate


def test_performance_page_renders():
    # Page 4 has no button that leads to it, so render the page function directly
    at = AppTest.from_string("from app import page_performance\npage_performance()",
                             default_timeout=120).run()
    assert titles(at) == ["Model performance"] and not at.exception
    assert len(at.metric) == 3


def test_apartment_hides_land(at):
    at.radio(key="ptype").set_value("Apartment").run()
    assert not any(n.key == "land" for n in at.number_input)          # land field hidden
    click(at, "Estimate rent")
    assert at.session_state["raw"]["land_perches"] == 0.0 and "result" in at.session_state["bd"]


def test_changed_inputs_mark_estimate_outdated(at):
    click(at, "Estimate rent")                                        # now on page 2
    at.session_state["beds"] = 4                                      # the form changes afterwards
    at.run()
    assert any("Outdated" in w.value for w in at.warning)
    assert not any(b.label == "See your estimate →" for b in at.button)   # old result hidden
