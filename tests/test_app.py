"""Runs the Streamlit page itself."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app_streamlit.py")


def load():
    return AppTest.from_file(APP, default_timeout=60).run()


def widget(items, label):
    return next(w for w in items if w.label == label)


def test_loads_with_a_recommendation():
    app = load()
    assert not app.exception
    assert "Best plan" in app.success[0].value


def test_every_control_at_its_limits():
    app = load()
    for label, value in [("Position", 1), ("Position", 22), ("Current lap", 56), ("Current lap", 30)]:
        widget(app.slider, label).set_value(value).run()
        assert not app.exception, (label, value)
    widget(app.selectbox, "Track").set_value("Monaco").run()
    assert not app.exception


def test_own_plan_is_compared():
    app = load()
    widget(app.radio, "Stops").set_value(2).run()
    assert not app.exception
    assert any("(yours)" in str(v) for v in app.dataframe[-1].value["Plan"])


def test_illegal_own_plan_is_explained():
    app = load()
    widget(app.radio, "Stops").set_value(1).run()
    widget(app.selectbox, "Stop 1: change to").set_value("medium").run()
    assert not app.exception
    assert "two different tyre compounds" in app.warning[0].value
