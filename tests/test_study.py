"""The whole path on the invented seasons: it has to find the talent that was put in."""

import numpy as np
import pytest

from football_scouting_score import actions, metrics, ratings, study


def test_goals_add_up_to_the_official_score(world):
    for name in ("first", "second"):
        found = actions.check(world[name])
        assert found["games with the official score"] == 1.0
        assert found["players on the pitch, mean"] == pytest.approx(22)


def test_the_score_finds_talent_and_follows_it(world, tables):
    t = tables["years"]
    talent = np.array([world["talent"][p] for p in t.index])
    found = metrics.spearman(metrics.within(t["action"], t["place"]), talent)
    assert found > 0.3
    # a control: the same with the talents dealt out to other players
    mixed = np.random.default_rng(0).permutation(talent)
    assert abs(metrics.spearman(metrics.within(t["action"], t["place"]), mixed)) < 0.15
    here = t[t["here"]]
    assert len(here) > 100
    r = metrics.spearman(
        metrics.within(here["action"], here["place"]),
        metrics.within(here["then_value"], here["place"]),
    )
    assert r > 0.15


def test_positions_are_found_again(tables):
    assert tables["about"]["right in 2015/16, cross-validated"] > 0.8


def test_the_first_half_knows_nothing_of_the_second(world, tables):
    part = ratings.halves(world["first"].games)
    dates = world["first"].games.set_index("game")["date"]
    for _, g in world["first"].games.groupby("league"):
        early = g["game"].map(part) == 0
        assert dates[g["game"][early]].max() < dates[g["game"][~early]].min()
    a = study.scored("first_half")
    assert set(a["game"]) == set(part.index[part == 0])


def test_ways_are_complete(tables):
    t = tables["years"]
    assert set(t["way"]) == {
        "same club", "other club, same league", "other league", "not a regular",
    }  # fmt: skip
    assert (t["way"] == "not a regular").eq(~t["here"]).all()
    assert not t.loc[~t["here"], "top"].any()
