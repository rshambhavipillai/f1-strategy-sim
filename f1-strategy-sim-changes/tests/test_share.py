"""Checks that a link opens the scenario it was made from."""

from urllib.parse import parse_qsl, urlencode

import pytest

from share import from_query, to_query
from view import answer


def through_a_link(ask):
    return from_query(dict(parse_qsl(urlencode(to_query(ask)))))


@pytest.mark.parametrize("ask", [
    {}, {"race": "2026-monza", "done": 20, "driver": "VER", "sc": 0, "plan": [[30, "hard"], [41, "soft"]], "sims": 200},
    {"mode": "own", "track": "Monaco", "lap": 9, "position": 4, "gap": 7.5, "compound": "soft", "age": 3, "pace": -0.25, "two": True},
    {"mode": "own", "rivals": [{"name": "A&B=é", "gap": 2, "compound": "hard", "age": 4, "pace": 0.1, "two": True}], "gap": 0, "position": 2},
    {"mode": "next", "driver": "LEC", "start": 3, "compound": "hard"},
    {"mode": "next", "grid": ["LEC", "VER", "HAM"]},
])
def test_link_opens_the_same_scenario(ask):
    first = answer({"sims": 200, **ask})
    again = answer(through_a_link(first["ask"]))
    assert again["ask"] == first["ask"]
    assert again["plans"] == first["plans"]


@pytest.mark.parametrize("q", [
    {"mode": "x"}, {"plan": "abc"}, {"plan": "h"}, {"plan": "10x-"}, {"sims": "many"}, {"mode": "own", "cars": "[" * 5000}, {"mode": "own", "cars": "7"},
    {"mode": "next", "grid": "-", "start": "0", "race": "../x"}, {"race": "<script>", "lap": "1e999"},
])
def test_damaged_links_still_open(q):
    assert answer(from_query(q))["cars"]
