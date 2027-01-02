"""Qualifying results of the coming race, from OpenF1, as soon as they are out."""

import json
import urllib.request
from datetime import date, timedelta

API = "https://api.openf1.org/v1/"


def _get(path: str) -> list:
    with urllib.request.urlopen(API + path, timeout=4) as reply:
        rows = json.loads(reply.read(2_000_000))
    return rows if isinstance(rows, list) else []


def qualifying_grids(races: list, today: date, get=_get) -> dict:
    """
    {race: driver names in grid order} for a race in the next three days, or {}.
    Any trouble means no grid, and the forecast then uses the expected order.
    """
    near = [r for r in races if timedelta(0) <= date.fromisoformat(r["date"]) - today <= timedelta(3)]
    if not near:
        return {}
    try:
        sessions = get(f"sessions?meeting_key={int(near[0]['meeting'])}&session_name=Qualifying")
        key = int(sessions[0]["session_key"])
        names = {d["driver_number"]: d["name_acronym"] for d in get(f"drivers?session_key={key}")}
        rows = [r for r in get(f"starting_grid?session_key={key}") if r.get("position")]
        grid = [names[r["driver_number"]] for r in sorted(rows, key=lambda r: r["position"])]
        return {near[0]["slug"]: grid} if len(grid) > 1 else {}
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {}
