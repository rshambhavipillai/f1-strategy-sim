"""Streamlit host for the page in web/. All the work is in src/view.py."""

import base64
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from view import answer  # noqa: E402

KEY = "page"

st.set_page_config(page_title="Race Strategy Simulator", page_icon="🏁", layout="wide",
                   initial_sidebar_state="collapsed")
st.html("""<style>
  .stMainBlockContainer { padding: 0 !important; max-width: none !important; }
  .stAppHeader { background: transparent !important; pointer-events: none; }
  .stAppHeader * { pointer-events: auto; }
  .stElementContainer[data-stale=true], [data-stale=true] { opacity: 1 !important; }
</style>""")


@st.cache_data(show_spinner=False, max_entries=100)
def cached_answer(question: str) -> dict:
    return answer(json.loads(question))


@st.cache_data(show_spinner=False)
def page_files() -> dict:
    web = ROOT / "web"
    return {
        "css": (web / "app.css").read_text(encoding="utf-8") + TOOLBAR_ROOM,
        "js": (web / "app.js").read_text(encoding="utf-8") + FONT_JS
        % base64.b64encode((web / "saira.woff2").read_bytes()).decode(),
    }


# Streamlit's own buttons sit in the top right corner.
TOOLBAR_ROOM = ".app { padding-top: 26px; }"

# Fonts declared inside a component's own styles are ignored by browsers, so add it to the document.
FONT_JS = """
if (![...document.fonts].some(f => f.family === "Saira")) {
  const font = new FontFace("Saira", "url(data:font/woff2;base64,%s)", { weight: "100 900", stretch: "50%% 125%%" });
  document.fonts.add(font); font.load();
}
"""

page = st.components.v2.component("race_strategy_page", html='<div id="strategy"></div>', **page_files())

question = dict((st.session_state.get(KEY) or {}).get("ask") or {})
number = question.pop("id", None)   # lets the page ignore an answer to an older question
page(key=KEY, data={**cached_answer(json.dumps(question, sort_keys=True)), "id": number}, on_ask_change=lambda: None)
