"""Streamlit host for the page in web/. All the work is in src/view.py."""

import base64
import json
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from live import qualifying_grids  # noqa: E402
from share import from_query, to_query  # noqa: E402
from view import answer, coming_races  # noqa: E402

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
def cached_answer(question: str, grids: dict, today: str) -> dict:
    return answer(json.loads(question), grids)


@st.cache_data(show_spinner=False, ttl=1800)
def grids(today: str) -> dict:
    return qualifying_grids(coming_races(), date.fromisoformat(today))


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

asked = (st.session_state.get(KEY) or {}).get("ask")
# The address of the page holds the question, so a reload or a shared link opens the same scenario.
question = dict(asked or from_query(st.query_params.to_dict()))
number = question.pop("id", None)   # lets the page ignore an answer to an older question
today = str(date.today())
known = grids(today) if question.get("mode") == "next" else {}
reply = cached_answer(json.dumps(question, sort_keys=True), known, today)
link = to_query(reply["ask"])
if asked and st.query_params.to_dict() != link:
    st.query_params.from_dict(link)
page(key=KEY, data={**reply, "id": number, "link": urlencode(link)}, on_ask_change=lambda: None)
