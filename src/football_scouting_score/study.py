"""The two tables that the whole study rests on: what was known about a player, and what came after.

half     known: first half of 2015/16      after: second half of 2015/16
years    known: 2015/16                    after: 2017/18, from another provider

Everything on the left side is learned from matches that were played before the right side begins.
"""

import json

import numpy as np
import pandas as pd

from . import actions, link, metrics, ratings, sources, value

ENOUGH = 900  # minutes in 2017/18 from which a player counts as a regular there
KNOWN = 300  # minutes from which a player is looked at at all
LATER = 450  # minutes in the second half of 2015/16
TOP = 0.75  # the top quarter of his position
RULERS = ["value", "xgxa", "ga", "minutes", "plus_minus"]
DEVELOPMENT = 0.25  # of the players: their 2017/18 may be looked at before the test
MILDEST = {"team": 0.25, "league": 1 / 11}  # a correction to show, should none at all be the best
TUNED = json.loads((sources.Path(__file__).with_name("tuned.json")).read_text())


def scored(name: str) -> pd.DataFrame:
    """Actions with their worth. first_half and second_half are parts of `first` with models of
    their own: what the first half knows must not come from the second."""
    file = sources.DATA / f"scored_{name}.parquet"
    about = sources.DATA / f"scored_{name}.json"
    if not file.exists():
        if name in ("first_half", "second_half"):
            season = actions.load("first")
            part = ratings.halves(season.games)
            keep = season.actions["game"].map(part) == (name == "second_half")
            rows = season.actions[keep]
        else:
            rows = actions.load(name).actions
        table, quality = value.score_season(rows, TUNED["value model"])
        table.to_parquet(file, index=False)
        about.write_text(json.dumps(quality))
    return pd.read_parquet(file)


def in_development(players) -> np.ndarray:
    """The same players every time, whatever else changes: a fixed function of the number."""
    n = np.asarray(players, dtype="uint64")
    return (n * np.uint64(2654435761) % np.uint64(2**32)) / 2**32 < DEVELOPMENT


def age_on(born: pd.Series, day: str) -> pd.Series:
    return (pd.Timestamp(day) - pd.to_datetime(born)).dt.days / 365.25


def linked() -> pd.DataFrame:
    """player of 2015/16 -> status, other (his number in 2017/18), how, born."""
    file = sources.DATA / "links.json"
    if not file.exists():
        first = sources.first_players(actions.load("first").spells)
        second = sources.second_players(actions.load("second").spells)
        found = link.link(first, second, sources.careers())
        file.write_text(json.dumps(found))
    t = pd.DataFrame(json.loads(file.read_text())).T
    t.index = t.index.astype(int)
    return t


def known(m: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """What a set of matches says about its outfield players, scores included."""
    p = ratings.players(m)
    p = p[p["place"].isin(ratings.GROUPS)]
    learned = ratings.learn(m, p, [*ratings.COUNTS, *ratings.SUMS])
    p = p.join(ratings.scores(p, learned))
    p["team_strength"] = ratings.team_strength(m, p)
    p["league_strength"] = p["league"].map(TUNED["league strength"])
    adjust = TUNED["context"] if any(TUNED["context"].values()) else MILDEST
    within = p["team_strength"] - p.groupby("league")["team_strength"].transform("mean")
    p["action, context"] = (
        p["action"] - adjust["team"] * within + adjust["league"] * p["league_strength"]
    )
    return p, learned


def after(m: pd.DataFrame, places: pd.Series | None = None) -> pd.DataFrame:
    p = ratings.players(m, places)
    out = p[["minutes", "team", "league", "place", "games"]].copy()
    for r in ("value", "xgxa", "ga"):
        out[r] = ratings.per_90(p, r)
    return out


def half() -> tuple[pd.DataFrame, dict]:
    season = actions.load("first")
    part = ratings.halves(season.games)
    tables = []
    for n, name in enumerate(("first_half", "second_half")):
        games = part.index[part == n]
        some = actions.Season(
            season.games[season.games["game"].isin(games)],
            season.spells[season.spells["game"].isin(games)],
            season.actions,
        )
        tables.append(ratings.matches(some, scored(name)))
    p, learned = known(tables[0])
    then = after(tables[1])
    t = p[p["minutes"] >= KNOWN].join(then.add_prefix("then_"))
    t["age"] = age_on(linked()["born"].reindex(t.index), "2016-01-01")
    t["here"] = t["then_minutes"] >= LATER
    t["moved"] = t["here"] & (t["team"] != t["then_team"])
    return t, learned


def second_places() -> tuple[pd.Series, dict]:
    """Positions in 2017/18, found with a model that learned them in 2015/16."""
    first, second = actions.load("first"), actions.load("second")
    a, b = scored("first"), scored("second")
    p = ratings.players(ratings.matches(first, a))
    model, x, y = ratings.train_places(a, p)
    from sklearn.model_selection import cross_val_score

    who = sources.second_players(second.spells)
    keepers = {k for k, v in who.items() if v["keeper"]}
    minutes = (second.spells["off"] - second.spells["on"]).groupby(second.spells["player"]).sum()
    found = ratings.find_places(model, b, keepers, minutes)
    role = pd.Series({k: v["role"] for k, v in who.items()}).reindex(found.index)
    regular = found.index.intersection(minutes.index[minutes >= ENOUGH])
    line = {"CB": "Defender", "FB": "Defender", "CM": "Midfielder", "CF": "Forward"}
    clear = [i for i in regular if found[i] in line]
    about = {
        "right in 2015/16, cross-validated": float(cross_val_score(model, x, y, cv=5).mean()),
        "agrees with the role that Wyscout gives": float(
            np.mean([line[found[i]] == role[i] for i in clear])
        ),
    }
    return found, about


def years() -> tuple[pd.DataFrame, dict, dict]:
    first, second = actions.load("first"), actions.load("second")
    m1, m2 = ratings.matches(first, scored("first")), ratings.matches(second, scored("second"))
    p, learned = known(m1)
    places, about = second_places()
    then = after(m2, places)
    then["plus_minus"] = ratings.plus_minus(second).reindex(then.index)
    regular = (then["minutes"] >= ENOUGH) & then["place"].isin(ratings.GROUPS)
    for r in ("value", "xgxa", "ga", "plus_minus"):
        rank = metrics.within(then.loc[regular, r], then.loc[regular, "place"])
        then.loc[regular, f"{r}_rank"] = rank
    links = linked()
    t = p[p["minutes"] >= KNOWN].join(links[["status", "other", "born"]])
    t = t[t["status"] != "unsure"]
    t["other"] = t["other"].astype("Int64")
    t = t.join(then.add_prefix("then_"), on="other")
    t["age"] = age_on(t["born"], "2016-07-01")
    t["then_minutes"] = t["then_minutes"].fillna(0)
    t["here"] = t["then_minutes"].ge(ENOUGH) & t["then_place"].isin(ratings.GROUPS)
    t["top"] = t["here"] & (t["then_value_rank"] >= TOP)
    club = sources.clubs()
    now = pd.Series([club["statsbomb", c] for c in t["team"]], index=t.index)
    new = pd.Series(
        [club["wyscout", int(c)] if c == c else None for c in t["then_team"]], index=t.index
    )
    t["way"] = np.select(
        [~t["here"], now == new, t["league"] == t["then_league"]],
        ["not a regular", "same club", "other club, same league"],
        "other league",
    )
    t["development"] = in_development(t.index)
    return t, learned, about
