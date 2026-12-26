"""The script of the test runs from end to end on the invented seasons, for both groups."""

import json

import numpy as np
import pytest


@pytest.fixture(scope="session")
def measured(world, tables, tmp_path_factory):
    import measure

    measure.TIMES, measure.TUNED_VALUE = 20, {"n_estimators": 20, "min_child_samples": 50}
    measure.providers = lambda: {}  # needs the real matches
    folder = tmp_path_factory.mktemp("results")
    out = {}
    for group in ("development", "test"):
        measure.run(group, folder)
        out[group] = json.loads((folder / f"{group}.json").read_text())
    return out


def test_no_player_is_in_both_groups(measured, tables):
    t = tables["years"]
    a, b = (measured[g]["years"]["ways"]["players"] for g in ("development", "test"))
    assert a + b == len(t)
    assert 0.15 < a / len(t) < 0.35


def test_the_controls_do_what_they_should(measured):
    c = measured["test"]["controls"]
    assert c["identities shuffled"]["low"] < 0 < c["identities shuffled"]["high"]
    assert "rank_in_2017_18" in c["leak found"]
    assert c["leak found without it"] == {}
    # an invented season has few goals, so the limit is wide; the real numbers are on the page
    found = [d["value"] for d in measured["test"]["shuffled labels"].values()]
    assert np.allclose(found, 0.5, atol=0.1)


def test_the_ceiling_is_a_share(measured):
    c = measured["test"]["ceiling"]
    assert 0 < c["value"] < 1


def test_the_past_ends_before_the_future_begins(measured):
    d = measured["test"]["data"]
    assert d["last match known"] < d["first match predicted"]


def test_every_table_and_chart_of_the_page_can_be_made(measured):
    import charts
    import readme

    m = measured["test"] | {"tuning": None}
    for name, made in readme.TABLES.items():
        if name not in ("providers", "tuning", "context", "card"):  # these need the real matches
            assert made(m).count("|") > 8, name
    assert all(s.startswith("<svg") for s in charts.draw(m).values())


def test_a_changed_number_is_noticed(measured):
    import readme

    page = "It is <!--=years/all/value/action:corr-->9.99<!--/-->.\n"
    page += "<!-- table main -->\n<!-- /table -->"
    good = readme.fill(page, measured["test"])
    assert "9.99" not in good
    assert readme.fill(good, measured["test"]) == good
    wrong = good.replace("0.", "1.", 1)
    assert wrong != good and readme.fill(wrong, measured["test"]) == good
