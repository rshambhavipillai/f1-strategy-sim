"""Loads real races from race_data/ (written by calibration/export.py)."""

import json
from functools import lru_cache
from pathlib import Path
from typing import List

from race_engine import Car, Plan

DATA = Path(__file__).parent.parent / "race_data"


@lru_cache(maxsize=None)
def race_names() -> dict:
    """Race title to file name, in calendar order."""
    return {load_race(slug)["title"]: slug for slug in json.loads((DATA / "index.json").read_text())}


@lru_cache(maxsize=None)
def load_race(slug: str) -> dict:
    return json.loads((DATA / f"{slug}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def season() -> dict:
    """The coming season: its races, and every driver's pace. Written by calibration/season.py."""
    return json.loads((DATA / "season.json").read_text(encoding="utf-8"))


def accuracy() -> dict:
    return json.loads((DATA / "accuracy.json").read_text(encoding="utf-8"))


def cars_at(race: dict, lap: int) -> List[Car]:
    """Every car still running at the end of `lap`, in race order."""
    return [Car(n, gap, tyre, age, pace, bool(two)) for n, gap, tyre, age, pace, two in race["states"][str(lap)]]


def real_plan(race: dict, driver: str, after_lap: int) -> Plan:
    """The stops the driver really made after `after_lap`."""
    return Plan([(lap, tyre) for lap, tyre in race["stops"][driver] if lap > after_lap])
