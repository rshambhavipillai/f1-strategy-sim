"""Checks the forecasts of races that have not been run."""

from datetime import date

import pytest

import view
from live import qualifying_grids
from races import season
from tracks import TRACKS
from view import answer, circuits

from tests.test_view import check

SPRING = date(2027, 2, 1)


@pytest.fixture(autouse=True)
def before_the_season(monkeypatch):
    every = list(season()["races"])
    monkeypatch.setattr(view, "coming_races", lambda today=None: every)


def test_first_race_is_forecast():
    a = answer({"mode": "next", "sims": 200})
    check(a)
    assert a["ask"]["race"] == a["coming"][0]["slug"] and a["lap"] == 1 and len(a["cars"]) == 22
    assert sum(r["win"] for r in a["forecast"]) == pytest.approx(1, abs=0.01)
    assert sum(r["podium"] for r in a["forecast"]) == pytest.approx(3, abs=0.01)
    assert a["replays"][0]["title"] == "Typical race"


@pytest.mark.parametrize("race", [r["slug"] for r in season()["races"]])
def test_every_race_works(race):
    a = answer({"mode": "next", "race": race, "sims": 200})
    check(a)
    assert a["plans"] and a["next"]["typical"] == (a["track"]["name"] not in TRACKS)
    assert bool(a["track"]["outline"]) == (a["track"]["name"] in circuits())


def test_starting_further_back_is_worse():
    at = lambda place: answer({"mode": "next", "driver": "VER", "start": place, "sims": 200})
    front, back = at(1), at(22)
    assert front["you"] == 0 and back["you"] == 21
    assert front["plans"][0]["average"] + 1 < back["plans"][0]["average"]


def test_grid_from_qualifying_and_from_you():
    slug = season()["races"][0]["slug"]
    names = [d["name"] for d in season()["drivers"]]
    a = answer({"mode": "next", "sims": 200}, {slug: names[::-1] + ["???"]})
    assert [c["name"] for c in a["cars"]] == names[::-1] and a["next"]["gridFrom"] == "qualifying"
    a = answer({"mode": "next", "sims": 200, "grid": names}, {slug: names[::-1]})
    assert [c["name"] for c in a["cars"]] == names and a["next"]["gridFrom"] == "you"


def test_coming_races_end_with_the_season(monkeypatch):
    monkeypatch.undo()
    assert len(view.coming_races(SPRING)) == len(season()["races"])
    assert view.coming_races(date(2028, 1, 1)) == []
    monkeypatch.setattr(view, "coming_races", lambda today=None: [])
    a = answer({"mode": "next", "sims": 200})
    assert a["ask"]["mode"] == "real" and a["coming"] == []


def test_qualifying_lookup():
    races = [{"slug": "r", "date": "2027-03-14", "meeting": 7}]
    replies = {"sessions": [{"session_key": 5}], "drivers": [{"driver_number": 1, "name_acronym": "AAA"}, {"driver_number": 2, "name_acronym": "BBB"}],
               "starting_grid": [{"position": 2, "driver_number": 1}, {"position": 1, "driver_number": 2}]}
    get = lambda path: replies[path.split("?")[0]]
    assert qualifying_grids(races, date(2027, 3, 13), get) == {"r": ["BBB", "AAA"]}
    assert qualifying_grids(races, date(2027, 3, 1), get) == {}

    def down(path):
        raise OSError

    assert qualifying_grids(races, date(2027, 3, 13), down) == {}
    assert qualifying_grids(races, date(2027, 3, 13), lambda path: []) == {}
