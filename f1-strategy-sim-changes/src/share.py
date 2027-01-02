"""
Turns a question into the part of a web address after "?", and back.

Nothing is checked here: view.answer() checks every value it is given.
"""

import json

LETTERS = {"s": "soft", "m": "medium", "h": "hard"}
KEYS = {
    "real": {"race": "race", "done": "lap", "driver": "driver"},
    "next": {"race": "race", "driver": "driver", "start": "start", "compound": "tyre"},
    "own": {"track": "track", "lap": "lap", "position": "position", "gap": "gap", "compound": "tyre", "age": "age", "pace": "pace"},
}


def to_query(ask: dict) -> dict:
    mode = ask["mode"]
    q = {"mode": mode, **{name: str(ask[key]) for key, name in KEYS[mode].items() if ask.get(key) is not None}}
    if ask.get("plan"):
        q["plan"] = "-".join(f"{lap}{tyre[0]}" for lap, tyre in ask["plan"])
    if ask.get("grid"):
        q["grid"] = "-".join(ask["grid"])
    if ask.get("sc") is not None:
        q["sc"] = str(ask["sc"])
    if ask.get("sims", 500) != 500:
        q["sims"] = str(ask["sims"])
    if ask.get("two"):
        q["two"] = "1"
    if ask.get("rivals"):
        q["cars"] = json.dumps(ask["rivals"], separators=(",", ":"))
    return q


def from_query(q: dict) -> dict:
    mode = q.get("mode", "real")
    mode = mode if mode in KEYS else "real"
    ask = {"mode": mode, **{key: q[name] for key, name in KEYS[mode].items() if name in q}}
    try:
        if "plan" in q:
            ask["plan"] = [[int(s[:-1]), LETTERS[s[-1]]] for s in q["plan"].split("-")]
        if "sims" in q:
            ask["sims"] = int(q["sims"])
        if "cars" in q:
            ask["rivals"] = json.loads(q["cars"])
    except (ValueError, KeyError, IndexError, RecursionError):
        pass                                     # a damaged link opens without that part
    if "grid" in q:
        ask["grid"] = q["grid"].split("-")
    if "sc" in q:
        ask["sc"] = q["sc"]
    ask["two"] = q.get("two") == "1"
    return ask
