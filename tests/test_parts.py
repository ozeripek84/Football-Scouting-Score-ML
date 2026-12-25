"""The small parts, against numbers that can be worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from football_scouting_score import actions, link, metrics, ratings, value

COLUMNS = [*actions.SMALL, "game", "team", "player"]


def rows(*some) -> pd.DataFrame:
    """(team, type, result, x0, x1, minute)"""
    out = [
        dict.fromkeys(COLUMNS, 0)
        | {"game": 1, "action": i, "period": 1, "team": t, "player": 10 * t, "type": actions.T[k],
           "result": r, "x0": a, "y0": 34, "x1": b, "y1": 34, "minute": m, "shot": -1}
        for i, (t, k, r, a, b, m) in enumerate(some)
    ]  # fmt: skip
    return pd.DataFrame(out)


def test_labels_and_worth():
    a = rows((1, "pass", 1, 50, 80, 0.0), (1, "shot", 1, 95, 105, 0.05), (2, "pass", 1, 50, 60, 1))
    scores, concedes = value.labels(a)
    assert scores.tolist() == [True, True, False]
    assert concedes.tolist() == [False, False, False]
    worth = value.worth(a, np.array([0.1, 1.0, 0.02]), np.array([0.01, 0.0, 0.01]))
    # the first starts at zero, the shot takes the chance from 10% to 100%, after a goal it is zero
    assert worth == pytest.approx([0.09, 0.91, 0.01])


def test_an_own_goal_counts_for_the_other_team():
    a = rows((1, "pass", 1, 50, 80, 0.0), (2, "clearance", 3, 5, 0, 0.05))
    scores, concedes = value.labels(a)
    assert scores.tolist() == [True, False]
    assert concedes.tolist() == [False, True]


def test_no_label_crosses_the_end_of_a_match():
    a = rows((1, "pass", 1, 50, 80, 90), (1, "shot", 1, 95, 105, 0.05))
    a["game"] = [1, 2]
    assert value.labels(a)[0].tolist() == [False, True]


def test_the_angle_of_the_goal():
    distance, angle = value._goal([105 - 11], [34])
    assert distance[0] == 11
    assert angle[0] == pytest.approx(2 * np.arctan(3.66 / 11))


def test_noise_and_signal_are_found_again():
    r = np.random.default_rng(0)
    truth = r.normal(2, 0.5, 400)  # per 90 minutes
    m = pd.DataFrame(
        [
            {"player": p, "minutes": 90.0, "x": truth[p] + r.normal(0, 1.5)}
            for p in range(400)
            for _ in range(20)
        ]
    )
    jump = ratings.noise(m, "x")
    assert jump / 90 == pytest.approx(1.5**2, rel=0.05)
    p = m.groupby("player")[["x", "minutes"]].sum()
    middle, spread = ratings.signal((p["x"] / p["minutes"] * 90).to_numpy(), p["minutes"], jump)
    assert middle == pytest.approx(2, abs=0.1)
    assert spread == pytest.approx(0.25, rel=0.2)
    # half of a difference is real after noise / signal minutes: here 9 matches
    assert jump / spread / 90 == pytest.approx(9, rel=0.25)


def test_league_strength_reads_scores_and_penalties():
    text = """
    20:45  A (ESP)       v B (FRA)   4-0 (1-0)
           B (FRA)       v A (ESP)   8-7 pen. 0-3 a.e.t. (0-0)
           C (ENG)       v D (GER)   1-1
           D (ITA)       v C (ENG)   1-1 (0-0)
    """
    found = ratings.league_strength(text)
    assert max(found, key=found.get) == "Spain"
    assert min(found, key=found.get) == "France"
    assert sum(found.values()) == pytest.approx(0)


def person(names, clubs, born=None, country="Spain"):
    one = {"names": names, "clubs": set(clubs), "country": country, "countries": [country]}
    return one | ({"born": born} if born else {})


def test_links():
    now, before = [["A", "2014-01-01", ""]], [["A", "2001-01-01", "2004-01-01"]]
    people = [
        {"person": q, "born": born, "names": [name], "spells": spells}
        for q, born, name, spells in [
            ("Q1", "1990-01-02", "Juan Pérez", now),
            ("Q2", "1985-01-02", "Juan Pérez", before),
            ("Q3", "1992-05-05", "Dani Castellano", now),
        ]
    ]
    first = {
        1: person(["Juan Pérez Gómez"], "A"),  # moved, same date of birth
        2: person(["Dani Castellano"], "A"),  # his twin is there, too
        3: person(["Karl Heinz"], "A"),  # nobody
        4: person(["Rui Costa Lima"], "A"),  # two people with that name
    }
    second = {
        11: person(["Juan Pérez"], "B", "1990-01-02"),
        12: person(["Dani Castellano"], "A", "1992-05-05"),
        13: person(["Javi Castellano"], "A", "1992-05-05"),
        14: person(["Rui Costa Lima"], "B", "1991-01-01"),
        15: person(["Rui Costa Lima"], "C", "1993-01-01"),
    }
    found = link.link(first, second, people)
    assert found[1]["other"] == 11 and found[1]["born"] == "1990-01-02"
    assert found[2]["other"] == 12
    assert found[3]["status"] == "gone"
    assert found[4]["status"] == "unsure"


def test_measures():
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert metrics.spearman([1, 2, 3], [1, 8, 27]) == pytest.approx(1)
    assert metrics.ece([0, 1], [0.5, 0.5], 1) == 0
    assert metrics.psi(np.arange(1000), np.arange(1000)) == pytest.approx(0)
    assert metrics.psi(np.arange(1000), np.arange(1000) + 500) > 0.25
    assert metrics.within([5, 1, 9, 2], ["a", "b", "a", "b"]).tolist() == [0.25, 0.25, 0.75, 0.75]
