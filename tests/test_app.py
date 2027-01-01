"""Runs the Streamlit host itself. What the page shows is checked in test_view.py."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent


def test_app_starts():
    app = AppTest.from_file(str(ROOT / "app_streamlit.py"), default_timeout=60).run()
    assert not app.exception


def test_page_files_are_there():
    for name in ("app.js", "app.css", "saira.woff2"):
        assert (ROOT / "web" / name).stat().st_size > 1000
