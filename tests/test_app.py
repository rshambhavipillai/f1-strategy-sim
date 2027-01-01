"""Runs the Streamlit page itself."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app_streamlit.py")


def load(own=False):
    app = AppTest.from_file(APP, default_timeout=60).run()
    if own:
        widget(app.radio, "Start from").set_value("Your own setup").run()
    assert not app.exception
    return app


def widget(items, label):
    return next(w for w in items if w.label == label)


def headline(app):
    return "".join(x.value for x in [*app.success, *app.info])


def test_loads_with_a_recommendation():
    app = load()
    assert "Best plan" in headline(app) or "Too close" in headline(app)
    assert any("What really happened" in c.value for c in app.caption)


@pytest.mark.parametrize("race", range(0, 21, 4))
def test_real_races_at_start_and_end(race):
    app = load()
    box = widget(app.selectbox, "Race")
    box.set_value(box.options[race]).run()
    slider = widget(app.select_slider, "Laps completed")
    for lap in (slider.options[0], slider.options[-1]):
        widget(app.select_slider, "Laps completed").set_value(int(lap)).run()
        assert not app.exception, (race, lap)


def test_own_setup_at_its_limits():
    app = load(own=True)
    for label, value in [("Position", 1), ("Position", 22), ("Current lap", 56), ("Current lap", 30)]:
        widget(app.slider, label).set_value(value).run()
        assert not app.exception, (label, value)
    widget(app.selectbox, "Track").set_value("Monaco").run()
    assert not app.exception


def test_own_plan_is_compared():
    app = load(own=True)
    widget(app.radio, "Stops").set_value(2).run()
    assert not app.exception
    assert any("(yours)" in str(v) for d in app.dataframe if "Plan" in d.value for v in d.value["Plan"])


def test_illegal_own_plan_is_explained():
    app = load(own=True)
    widget(app.radio, "Stops").set_value(1).run()
    widget(app.selectbox, "Stop 1: change to").set_value("medium").run()
    assert not app.exception
    assert "two different tyre compounds" in app.warning[0].value
