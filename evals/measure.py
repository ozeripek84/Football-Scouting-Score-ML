"""The test. Reads nothing but data/ and tuned.json, writes evals/results/<group>.json.

uv run python evals/measure.py --group development   to find mistakes in this file
uv run python evals/measure.py --group test          once, after the plan was committed
"""

import argparse
import json
import resource
import time

import numpy as np
import pandas as pd

from football_scouting_score import (
    actions,
    boxscore,
    forecast,
    metrics,
    ratings,
    sources,
    study,
    value,
)

SCORES = {  # what a player is ranked by
    "minutes": "minutes",
    "age and minutes": "base",
    "team": "team_strength",
    "simple": "simple",
    "simple, pulled": "simple, pulled",
    "expected, raw": "expected, raw",
    "expected": "expected",
    "action, raw": "action, raw",
    "action": "action",
    "action, context": "action, context",
    "box score": "box",
    "age, minutes and action": "base_action",
}
PAIRS = [("expected", "simple"), ("action", "simple"), ("action", "expected"),
         ("action", "minutes"), ("action", "action, raw"), ("expected", "expected, raw"),
         ("action, context", "action"), ("action", "box score"),
         ("simple", "age and minutes"), ("expected", "age and minutes"),
         ("action", "age and minutes"), ("age, minutes and action", "age and minutes")]  # fmt: skip
TUNED_VALUE = study.TUNED["value model"]
WAYS = ["same club", "other club, same league", "other league"]
TIMES = 2000


def _ranks(t: pd.DataFrame, later: str) -> dict[str, np.ndarray]:
    out = {k: metrics.within(t[c], t["place"]) for k, c in SCORES.items()}
    out["later"] = metrics.within(t[later], t["place"])
    return out


def agreement(t: pd.DataFrame, later: str, pairs: bool = True) -> dict:
    """Spearman's correlation between every score and what came later, inside the positions, with
    differences on the same players."""
    if len(t) < 20:  # too few to say anything
        return {"players": len(t)}
    r = _ranks(t, later)

    def measure(rows) -> dict:
        one = {k: metrics.spearman(r[k][rows], r["later"][rows]) for k in SCORES}
        if pairs:
            one |= {f"{a} - {b}": one[a] - one[b] for a, b in PAIRS}
        return one

    return {"players": len(t)} | metrics.bootstrap(measure, len(t), TIMES)


def with_box(t: pd.DataFrame, weights: dict, learned: dict) -> pd.Series:
    model = {"places": {}}
    for g in ratings.GROUPS:
        model["places"][g] = weights[g] | {"numbers": {n: learned[n][g] for n in boxscore.NUMBERS}}
    return boxscore.score(model, t)


def with_forecasts(t: pd.DataFrame) -> pd.DataFrame:
    """The expected rank later, from age and minutes and with the score; both learned on the
    development group."""
    train = t[t["development"]]
    return t.assign(
        base=forecast.Expected(None).fit(train)(t),
        base_action=forecast.Expected("action").fit(train)(t),
    )


def half_season(t: pd.DataFrame) -> dict:
    here = t[t["here"]]
    out = {ruler: agreement(here, f"then_{ruler}") for ruler in ("value", "xgxa", "ga")}
    moved = here[here["moved"]]
    out["value, moved in January"] = agreement(moved, "then_value", pairs=False)
    return out


def lost_by_moving(here: pd.DataFrame) -> dict:
    """How much weaker is the agreement for those who changed the club or the league? Two groups of
    different players, so each is drawn again for itself."""
    r = _ranks(here, "then_value")
    way = here["way"].to_numpy()
    groups = {
        "other club - same club": (way != "same club", way == "same club"),
        "other league - same club": (way == "other league", way == "same club"),
    }
    out = {}
    for name, sides in groups.items():
        a, b = (np.flatnonzero(s) for s in sides)

        def measure(rows, a=a, b=b) -> dict:
            one, two = a[rows[rows < len(a)]], b[rows[rows >= len(a)] - len(a)]
            return {
                k: metrics.spearman(r[k][one], r["later"][one])
                - metrics.spearman(r[k][two], r["later"][two])
                for k in ("age and minutes", "simple", "expected", "action")
            }

        if min(len(a), len(b)) >= 10:
            out[name] = metrics.bootstrap(measure, len(a) + len(b), TIMES)
    return out


def two_years(t: pd.DataFrame) -> dict:
    here = t[t["here"]]
    out = {"all": {r: agreement(here, f"then_{r}") for r in study.RULERS}}
    for way in WAYS:
        some = here[here["way"] == way]
        out[way] = {r: agreement(some, f"then_{r}") for r in ("value", "xgxa", "ga", "plus_minus")}
    some = here[here["way"] != "same club"]
    out["any other club"] = {r: agreement(some, f"then_{r}") for r in ("value", "plus_minus")}
    out["lost by moving"] = lost_by_moving(here)
    out["by position"] = {
        g: agreement(here[here["place"] == g], "then_value", False) for g in ratings.GROUPS
    }
    out["by league"] = {
        g: agreement(here[here["league"] == g], "then_value", False) for g in sources.LEAGUES
    }
    young = here["age"] < 23
    out["by age"] = {
        "under 23": agreement(here[young], "then_value", False),
        "23 to 28": agreement(here[(here["age"] >= 23) & (here["age"] < 29)], "then_value", False),
        "29 and older": agreement(here[here["age"] >= 29], "then_value", False),
    }
    out["by minutes seen"] = {
        name: agreement(here[here["minutes"].between(a, b, inclusive="left")], "then_value", False)
        for name, a, b in (
            ("300 to 900", 300, 900),
            ("900 to 1800", 900, 1800),
            ("1800 and more", 1800, 9999),
        )  # fmt: skip
    }
    out["without Germany"] = agreement(here[here["league"] != "Germany"], "then_value")
    out["ways"] = t["way"].value_counts().to_dict() | {"players": len(t)}
    return out


def _weighted_spearman(x, y, w) -> float:
    def rank(v):
        order = np.argsort(v, kind="stable")
        out = np.empty(len(v))
        out[order] = np.cumsum(w[order]) - w[order] / 2
        return out

    c = np.cov(rank(x), rank(y), aweights=w)
    return float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))


def who_is_gone(t: pd.DataFrame) -> dict:
    """The players without a 2017/18 are no random sample. Who are they, and would the result be
    another one if those who can be followed looked like all of them?"""
    gone = t["status"] == "gone"
    fate = np.select(
        [gone, ~t["here"]], ["not in the five leagues", "there, but no regular"], "regular"
    )
    bands = {
        "minutes seen": pd.cut(t["minutes"], [0, 900, 1800, 9999], right=False,
                               labels=["300 to 900", "900 to 1800", "1800 and more"]),
        "age": pd.cut(t["age"], [0, 23, 29, 99], right=False,
                      labels=["under 23", "23 to 28", "29 and older"]),
        "action score": pd.cut(metrics.within(t["action"], t["place"]), [0, 0.25, 0.5, 0.75, 1],
                               labels=["last quarter", "third", "second", "first quarter"]),
        "league": t["league"],
        "all": pd.Series("all", index=t.index),
    }  # fmt: skip
    out = {}
    for name, band in bands.items():
        share = pd.crosstab(np.asarray(band), fate, normalize="index")
        size = pd.Series(np.asarray(band)).value_counts()
        out[name] = {str(k): {"players": int(size[k])} | r.to_dict() for k, r in share.iterrows()}
    out["median minutes"] = t["minutes"].groupby(fate).median().to_dict()

    from sklearn.linear_model import LogisticRegression

    x = forecast.inputs(t, "action").join(pd.get_dummies(t["league"], dtype=float))
    p = LogisticRegression(max_iter=1000).fit(x, t["here"]).predict_proba(x)[:, 1]
    here = t[t["here"]]
    w = 1 / np.clip(p[t["here"]], 0.05, None)
    r = _ranks(here, "then_value")
    out["can be told in advance, auc"] = metrics.auc(t["here"], p)
    out["weighted to look like all"] = {
        k: _weighted_spearman(r[k], r["later"], w)
        for k in ("minutes", "age and minutes", "simple", "expected", "action")
    }
    return out


def ceiling(t: pd.DataFrame, learned: dict, learned2: dict) -> dict:
    """The correlation that chance would leave if nobody changed at all between the seasons: the
    action value of both is seen through the noise of a limited number of matches."""

    def real(numbers: dict, place: pd.Series, minutes: pd.Series) -> np.ndarray:
        n = pd.DataFrame(numbers["value"]).T.loc[place]
        return n["signal"].to_numpy() / (n["signal"] + n["noise"] / minutes.to_numpy()).to_numpy()

    here = t[t["here"]]
    a = real(learned, here["place"], here["minutes"])
    b = real(learned2, here["then_place"], here["then_minutes"])
    return {
        "value": float(np.sqrt(a * b).mean()),
        "real in 2015/16": float(a.mean()),
        "real in 2017/18": float(b.mean()),
    }


CHANCES = {
    "minutes": (None, False),
    "age and minutes": (None, True),
    "age, minutes, simple": ("simple", True),
    "age, minutes, expected": ("expected", True),
    "age, minutes, action": ("action", True),
    "age, minutes, action, context": ("action, context", True),
    "age, minutes, box score": ("box", True),
}


def chances(everyone: pd.DataFrame, t: pd.DataFrame, group: str) -> tuple[dict, dict]:
    """P(top quarter in two years), trained on the development group."""
    train = everyone[everyone["development"]]
    models = {k: forecast.Chance(*a).fit(train) for k, a in CHANCES.items()}
    y = t["top"].to_numpy(bool)
    p = {k: m(t) for k, m in models.items()}
    p["always the mean"] = np.full(len(t), train["top"].mean())
    base = "age and minutes"

    def measure(rows) -> dict:
        one = {}
        for k in p:
            one[f"auc/{k}"] = metrics.auc(y[rows], p[k][rows]) if k != "always the mean" else 0.5
            one[f"brier/{k}"] = metrics.brier(y[rows], p[k][rows])
        for k in CHANCES:
            if k != base:
                one[f"auc/{k} - {base}"] = one[f"auc/{k}"] - one[f"auc/{base}"]
                one[f"brier/{k} - {base}"] = one[f"brier/{k}"] - one[f"brier/{base}"]
        return one

    out = {"players": len(t), "share": float(y.mean())}
    out |= metrics.bootstrap(measure, len(t), TIMES)
    out["ece"] = {k: metrics.ece(y, v, 8) for k, v in p.items() if k != "always the mean"}
    best = p["age, minutes, action"]
    groups = np.array_split(np.argsort(best, kind="stable"), 8)
    out["curve"] = [
        {"said": float(best[g].mean()), "happened": float(y[g].mean()), "players": len(g)}
        for g in groups
    ]
    order = {k: np.argsort(-v, kind="stable") for k, v in p.items() if k != "always the mean"}
    out["found among the first"] = {
        k: {str(n): int(y[o[:n]].sum()) for n in (20, 50, 100)} for k, o in order.items()
    }
    out["numbers"] = {k: m.numbers() for k, m in models.items()}
    # what the table looks like when those who are not there any more are left out in silence
    left = t[t["here"]]
    y_left = left["top"].to_numpy(bool)
    out["only those who are still there"] = {
        "players": len(left),
        "share": float(y_left.mean()),
        "auc": {k: metrics.auc(y_left, v[t["here"]]) for k, v in p.items() if k in models},
    }
    return out, models


def scout_list(t: pd.DataFrame) -> dict:
    """The first twenty under 23 by every score: how many are at the top two years later?"""
    out = {}
    for name, some in (
        ("all positions", t[(t["age"] < 23) & (t["minutes"] >= 900)]),
        ("attackers", t[(t["age"] < 23) & (t["minutes"] >= 900) & t["place"].isin(["AM", "CF"])]),
        ("all positions, from 300 minutes", t[t["age"] < 23]),
    ):
        columns = {k: some[SCORES[k]] for k in ("minutes", "simple", "expected", "action",
                                                "action, context", "box score")}  # fmt: skip
        size = min(20, len(some) // 2)
        found = {"candidates": len(some), "size": size, "share of all": float(some["top"].mean())}
        r = np.random.default_rng(0)
        for k, c in columns.items():
            chosen = forecast.shortlist(some, c, size)
            rank = metrics.within(c, some["place"])
            draws = []
            for _ in range(TIMES):
                rows = r.integers(0, len(some), len(some))
                first = rows[np.argsort(-rank[rows], kind="stable")[:size]]
                draws.append(some["top"].to_numpy()[first].mean() * size)
            hits = some.loc[chosen]
            found[k] = {
                "top quarter": int(hits["top"].sum()),
                "regular": int(hits["here"].sum()),
                "top quarter, goals and assists": int((hits["then_ga_rank"] >= 0.75).sum()),
                "minutes, median": float(hits["minutes"].median()),
            } | metrics.interval(draws)
        out[name] = found
    return out


def ranges(t_half, learned_half, everyone, t, noise_later) -> dict:
    a = t_half[t_half["here"]]
    middle, spread = forecast.range_half(a, learned_half)
    out = {"half a season": forecast.coverage(a["then_value"], middle, spread, a["minutes"])}
    model = forecast.RangeYears().fit(everyone, noise_later)
    b = t[t["here"]]
    for name, drift in (("two years, chance alone", False), ("two years", True)):
        middle, spread = model(b, drift)
        out[name] = forecast.coverage(b["then_value"], middle, spread, b["minutes"])
    out["trust"] = {
        str(n): float(
            np.mean([
                sum(learned_half[p][g]["signal"] / (learned_half[p][g]["signal"]
                    + learned_half[p][g]["noise"] / n) for p in ratings.PARTS) / len(ratings.PARTS)
                for g in ratings.GROUPS
            ])
        )
        for n in (300, 900, 1800, 3000)
    }  # fmt: skip
    return out


SIGNALS = {  # name on the page: (number, per what); None: per 90 minutes
    "Passes": ("passes", None),
    "Share of passes completed": ("passes_done", "passes"),
    "Passes that gain 10 m": ("forward", None),
    "Crosses": ("crosses", None),
    "Dribbles tried": ("take_ons", None),
    "Share of dribbles won": ("take_ons_done", "take_ons"),
    "Tackles and interceptions": ("defending", None),
    "Clearances": ("clearances", None),
    "Shots": ("shots", None),
    "Expected goals": ("xg", None),
    "Goals": ("goals", None),
    "Goals minus expected goals": ("v_finish", None),
    "Share of shots that go in": ("goals", "shots"),
    "Passes before a shot": ("key_passes", None),
    "Expected assists": ("xa", None),
    "Assists": ("assists", None),
    "Goals and assists": ("ga", None),
    "Expected goals and assists": ("xgxa", None),
    "Action value": ("value", None),
}


def _half_signal(m: pd.DataFrame, p: pd.DataFrame, what: str, per: str | None) -> float:
    """After how many minutes is half of the difference between two players real?"""
    out, weights = [], []
    for g in ratings.GROUPS:
        some = p[(p["place"] == g) & (p["minutes"] >= 450)]
        rows = m[m["player"].isin(some.index)]
        if per is None:
            jump = ratings.noise(rows, what)
            rate, seen = ratings.per_90(some, what).to_numpy(), some["minutes"].to_numpy()
            _, spread = ratings.signal(rate, seen, jump)
            minutes = jump / spread if spread > 0 else np.inf
        else:
            some = some[some[per] >= 5]
            rate, seen = (some[what] / some[per]).to_numpy(), some[per].to_numpy()
            if len(some) < 20:
                continue
            level = some[what].sum() / some[per].sum()
            _, spread = ratings.signal(rate, seen, level * (1 - level))
            tries = level * (1 - level) / spread if spread > 0 else np.inf
            minutes = tries / (some[per].sum() / some["minutes"].sum())
        out.append(1 / minutes if minutes > 0 else np.inf)
        weights.append(len(some))
    if not out:
        return float("inf")
    share = np.average(out, weights=weights)
    return float(1 / share) if share > 0 else float("inf")


def signal_table(m: pd.DataFrame, p: pd.DataFrame, times: int | None = None) -> dict:
    r = np.random.default_rng(0)
    p = p[p["place"].isin(ratings.GROUPS)]
    by_player = dict(list(m[m["player"].isin(p.index)].groupby("player")))
    names = np.array(sorted(by_player))
    # odd against even matches: a check that does not use the formula
    m = m.sort_values(["player", "date", "game"])
    odd = m.groupby("player").cumcount() % 2 == 1
    a, b = ratings.players(m[odd]), ratings.players(m[~odd])
    both = p.index[(p["minutes"] >= 1800)].intersection(a.index).intersection(b.index)
    a, b = a.loc[both], b.loc[both]
    out = {}
    for name, (what, per) in SIGNALS.items():
        found = _half_signal(m, p, what, per)
        base = per or "minutes"
        x = metrics.within((a[what] / a[base].clip(lower=1e-9)).fillna(0), p.loc[both, "place"])
        y = metrics.within((b[what] / b[base].clip(lower=1e-9)).fillna(0), p.loc[both, "place"])
        minutes = float((a["minutes"].mean() + b["minutes"].mean()) / 2)
        out[name] = {
            "minutes": found,
            "odd against even": metrics.spearman(x, y),
            "odd against even, by the formula": minutes / (minutes + found),
            "minutes per side": minutes,
        }
    # interval of the minutes: players drawn again
    draws: dict[str, list] = {name: [] for name in SIGNALS}
    for _ in range(times or TIMES // 10):
        chosen = r.choice(names, len(names))
        parts, copies = [], {}
        for i, k in enumerate(chosen):
            copies[i] = k
            parts.append(by_player[k])
        lengths = [len(x) for x in parts]
        again = pd.concat(parts, ignore_index=True)
        again["player"] = np.repeat(np.arange(len(chosen)), lengths)
        people = p.loc[chosen].reset_index(drop=True)
        for name, (what, per) in SIGNALS.items():
            draws[name].append(_half_signal(again, people, what, per))
    for name, d in draws.items():
        out[name] |= {"low": float(np.quantile(d, 0.025)), "high": float(np.quantile(d, 0.975))}
    return out


def alike(t: pd.DataFrame, everyone: pd.DataFrame, learned: dict, p2, learned2) -> dict:
    """Is a player who was like him still like him two years later?"""
    here = everyone[everyone["here"]]
    s1 = forecast.style(everyone, learned)
    regular = p2[(p2["minutes"] >= study.ENOUGH) & p2["place"].isin(ratings.GROUPS)]
    s2 = forecast.style(regular, learned2).loc[here["other"].astype(int)]
    s2.index = here.index
    found, mates_out, self_rank = [], [], []
    for g in ratings.GROUPS:
        some = here[here["place"] == g]
        if len(some) < 12:
            continue
        d1 = forecast.distances(s1.loc[some.index])
        d2 = forecast.distances(s2.loc[some.index])
        cross = np.sqrt(
            ((s2.loc[some.index].to_numpy()[:, None] - s1.loc[some.index].to_numpy()[None]) ** 2)
            .sum(axis=2)
        )  # fmt: skip
        age, team = some["age"].to_numpy(), some["team"].to_numpy()
        for i, player in enumerate(some.index):
            if player not in t.index:
                continue
            self_rank.append((cross[i] < cross[i, i]).sum() / (len(some) - 1))
            others = np.delete(d2[i], i)
            for store, allowed in (
                (found, age < age[i]),
                (mates_out, (age < age[i]) & (team != team[i])),
            ):
                near = np.flatnonzero(allowed)
                if len(near) < 5:
                    continue
                near = near[np.argsort(d1[i, near])[:5]]
                store.append(np.mean([(others < d2[i, j]).mean() for j in near]))
    r = np.random.default_rng(0)

    def describe(v) -> dict:
        v = np.array(v)
        draws = [v[r.integers(0, len(v), len(v))].mean() for _ in range(TIMES)]
        return {"value": float(v.mean()), "players": len(v)} | metrics.interval(draws)

    return {
        "place of the five among all, two years later": describe(found),
        "the same without team-mates": describe(mates_out),
        "place of the player himself": describe(self_rank),
        "himself among the nearest tenth": float(np.mean(np.array(self_rank) < 0.1)),
    }


def controls(t: pd.DataFrame, everyone: pd.DataFrame, half: pd.DataFrame, m1) -> dict:
    here = t[t["here"]]
    r = np.random.default_rng(0)
    score = metrics.within(here["action"], here["place"])
    later = metrics.within(here["then_value"], here["place"])
    place = here["place"].to_numpy()
    draws = []
    for _ in range(1000):
        order = np.arange(len(here))
        for g in np.unique(place):
            rows = np.flatnonzero(place == g)
            order[rows] = rows[r.permutation(len(rows))]
        draws.append(metrics.spearman(score, later[order]))
    out = {"identities shuffled": {"value": float(np.mean(draws))} | metrics.interval(draws)}
    # an input from the future
    x = forecast.inputs(everyone, "action").assign(
        rank_in_2017_18=everyone["then_value_rank"].fillna(-1)
    )
    out["leak found"] = forecast.leaks(x, everyone["top"])
    out["leak found without it"] = forecast.leaks(
        x.drop(columns="rank_in_2017_18"), everyone["top"]
    )
    # the order of time broken: odd against even matches of the same season
    m = m1.sort_values(["player", "date", "game"])
    odd = m.groupby("player").cumcount() % 2 == 1
    a, _ = study.known(m[odd])
    b = study.after(m[~odd])
    mixed = a[a["minutes"] >= study.KNOWN].join(b.add_prefix("then_"))
    mixed = mixed[(mixed["then_minutes"] >= study.LATER) & mixed.index.isin(half.index)]
    fair = half[half["here"]]
    for name, some in (("matches mixed", mixed), ("first half to second half", fair)):
        x = metrics.within(some["action"], some["place"])
        y = metrics.within(some["then_value"], some["place"])
        found = metrics.bootstrap(
            lambda rows, x=x, y=y: metrics.spearman(x[rows], y[rows]), len(some), TIMES
        )
        out[name] = {"players": len(some)} | found
    # those who are gone counted as last, or left out
    then = t["then_value_rank"].where(t["here"], -1)
    out["those who are gone counted as last"] = metrics.spearman(
        metrics.within(t["action"], t["place"]), then
    )
    out["those who are gone left out"] = metrics.spearman(score, here["then_value_rank"])
    for k in ("minutes", "team_strength", "simple", "expected"):
        out[f"gone as last, {k}"] = metrics.spearman(metrics.within(t[k], t["place"]), then)
    return out


def shuffled_labels(rows: pd.DataFrame) -> dict:
    """A model that learned from noise points in a direction of its own, so one AUC may lie a bit
    away from 0.5; the mean of several must not."""
    some = np.unique(rows["game"])[::4]
    rows = rows[rows["game"].isin(some)]
    found = [value.score_season(rows, {"n_estimators": 100}, 2, seed)[1] for seed in range(6)]
    out = {}
    for k in ("score", "concede"):
        auc = [f[k]["auc"] for f in found]
        out[k] = {"value": float(np.mean(auc)), "low": min(auc), "high": max(auc)}
    return out


def drift(first: actions.Season, second: actions.Season) -> dict:
    """A shot model of the first half of 2015/16, used from month to month until May 2018."""
    part = ratings.halves(first.games)
    early = first.actions[first.actions["game"].map(part) == 0]
    model = value.train_xg(early)
    base = value.shot_table(early)
    out = []
    for name, s in (("2015/16", first), ("2017/18", second)):
        a = s.actions
        month = a["game"].map(s.games.set_index("game")["date"].str[:7])
        for when in sorted(month.unique()):
            rows = a[(month == when)]
            if name == "2015/16":
                rows = rows[rows["game"].map(part) == 1]
            x = value.shot_table(rows)
            if len(x) < 300:
                continue
            y = (rows.loc[x.index, "result"] == actions.SUCCESS).to_numpy()
            p = model.predict_proba(x)[:, 1]
            out.append(
                {
                    "month": when,
                    "shots": len(x),
                    "goals": int(y.sum()),
                    "expected": float(p.sum()),
                    "auc": metrics.auc(y, p),
                    "log loss": metrics.log_loss(y, p),
                    "psi distance": metrics.psi(base["distance"], x["distance"]),
                    "psi angle": metrics.psi(base["angle"], x["angle"]),
                }
            )
    for o in out:
        # retrain if the inputs moved, or if goals and expectation are further apart than chance
        gap = (o["goals"] - o["expected"]) / max(o["expected"], 1) ** 0.5
        o["alarm"] = bool(max(o["psi distance"], o["psi angle"]) > 0.25 or abs(gap) > 3)
        o["gap in standard deviations"] = float(gap)
    new = value.train_xg(second.actions[second.actions["game"] % 2 == 0])
    rows = second.actions[second.actions["game"] % 2 == 1]
    x = value.shot_table(rows)
    y = (rows.loc[x.index, "result"] == actions.SUCCESS).to_numpy()
    same = {
        k: {
            "log loss": metrics.log_loss(y, m.predict_proba(x)[:, 1]),
            "auc": metrics.auc(y, m.predict_proba(x)[:, 1]),
            "goals per expected goal": float(y.sum() / m.predict_proba(x)[:, 1].sum()),
        }
        for k, m in (("model of 2015/16", model), ("trained again", new))
    }
    return {"months": out, "2017/18, odd matches": same}


def fading(t: pd.DataFrame, m2: pd.DataFrame, places: pd.Series) -> list[dict]:
    """Does the score of 2015/16 say less about May 2018 than about August 2017?"""
    here = t[t["here"]]
    dates = np.sort(m2["date"].unique())
    out = []
    for n, some in enumerate(np.array_split(dates, 4)):
        p = study.after(m2[m2["date"].isin(some)], places)
        j = here[["action", "expected", "place", "other", "minutes"]].join(
            p.add_prefix("q_"), on=here["other"].astype(int)
        )
        j = j[j["q_minutes"] >= 360]
        x, y = metrics.within(j["action"], j["place"]), metrics.within(j["q_value"], j["place"])
        found = metrics.bootstrap(
            lambda rows, x=x, y=y: metrics.spearman(x[rows], y[rows]), len(j), TIMES
        )
        out.append({"quarter": n + 1, "from": some[0], "to": some[-1], "players": len(j)} | found)
    return out


def providers() -> dict:
    """The same matches, written down twice: Spain 2017/18 (one club) and the World Cup 2018."""
    from scipy.optimize import linear_sum_assignment

    from football_scouting_score import link

    a, b = actions.load("both_statsbomb"), actions.load("both_wyscout")
    who_b = {}
    for p in json.loads((sources.wyscout() / "players.json").read_text()):
        n = [sources._text(p[k]) for k in ("firstName", "middleName", "lastName", "shortName")]
        who_b[p["wyId"]] = [link.plain(f"{n[0]} {n[2]}"), link.plain(" ".join(n[:3]))]
    who_a = {}
    games = {}
    for _, g in a.games.iterrows():
        same = b.games[
            (pd.to_datetime(b.games["date"]) - pd.Timestamp(g["date"])).dt.days.abs() <= 1
        ]
        same = same[
            (same["home_score"] == g["home_score"]) & (same["away_score"] == g["away_score"])
        ]
        lineups = sources.statsbomb(f"lineups/{g['game']}.json")
        for team in lineups:
            for p in team["lineup"]:
                names = [n for n in (p["player_name"], p["player_nickname"]) if n]
                who_a[p["player_id"]] = [link.plain(n) for n in names]
        mine = a.spells[a.spells["game"] == g["game"]]
        best = None
        for other in same["game"]:
            theirs = b.spells[b.spells["game"] == other]
            table = np.array(
                [
                    [link.alike(who_a[x], who_b.get(y, [""])) for y in theirs["player"]]
                    for x in mine["player"]
                ]
            )
            i, j = linear_sum_assignment(-table)
            if best is None or table[i, j].mean() > best[0]:
                best = (table[i, j].mean(), other, mine["player"].to_numpy()[i],
                        theirs["player"].to_numpy()[j], table[i, j])  # fmt: skip
        if best is not None and best[0] > 80:
            games[g["game"]] = best
    va, _ = value.score_season(a.actions[a.actions["game"].isin(list(games))], TUNED_VALUE)
    vb, _ = value.score_season(
        b.actions[b.actions["game"].isin([g[1] for g in games.values()])], TUNED_VALUE
    )
    ma, mb = ratings.matches(a, va), ratings.matches(b, vb)
    pairs = pd.concat(
        [
            pd.DataFrame({"game": k, "other_game": v[1], "player": v[2], "other": v[3], "s": v[4]})
            for k, v in games.items()
        ]
    )
    pairs = pairs[pairs["s"] >= 75]
    j = pairs.merge(ma, on=["game", "player"]).merge(
        mb, left_on=["other_game", "other"], right_on=["game", "player"], suffixes=("", "_w")
    )
    keeper = j["place"] == "GK"
    j = j[~keeper]
    what = [*ratings.COUNTS, *ratings.SUMS, "minutes"]
    total = j.groupby("player")[what + [f"{w}_w" for w in what]].sum()
    total = total[total["minutes"] >= 180]
    out = {"matches": len(games), "players": len(total), "rows": len(j)}
    for w in what:
        x, y = total[w], total[f"{w}_w"]
        if w != "minutes":
            x, y = x / total["minutes"], y / total["minutes_w"]
        out[w] = {
            "wyscout per statsbomb": float(j[f"{w}_w"].sum() / j[w].sum()) if j[w].sum() else None,
            "spearman": metrics.spearman(x, y),
        }
    return out


def cost(first, half: pd.DataFrame) -> dict:
    out = {}
    m = ratings.matches(first, study.scored("first"))
    start = time.perf_counter()
    p = ratings.players(m)
    ratings.per_90(p, "ga")
    out["simple"] = {"training, s": 0.0, "rating a season, s": time.perf_counter() - start}
    start = time.perf_counter()
    model = value.train_xg(first.actions)
    trained = time.perf_counter() - start
    start = time.perf_counter()
    value.xg(model, first.actions)
    ratings.learn(m, p[p["place"].isin(ratings.GROUPS)], ["xgxa"])
    out["expected"] = {"training, s": trained, "rating a season, s": time.perf_counter() - start}
    a = first.actions.sort_values(["game", "action"]).reset_index(drop=True)
    start = time.perf_counter()
    x = value.state(a)
    y1, y2 = value.labels(a)
    models = [value.train_value(x, y, TUNED_VALUE) for y in (y1, y2)]
    trained = time.perf_counter() - start
    start = time.perf_counter()
    q = [m_.predict_proba(x)[:, 1] for m_ in models]
    value.worth(a, *q)
    out["action"] = {
        "training, s": trained,
        "rating a season, s": time.perf_counter() - start,
        "size, MB": sum(len(m_.booster_.model_to_string()) for m_ in models) / 1e6,
    }
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["highest memory, GB"] = peak / 1e6
    out["actions"] = len(a)
    start = time.perf_counter()
    boxscore.train(half, study.half()[1])
    out["box score"] = {"training, s": time.perf_counter() - start}
    return out


def main() -> None:
    o = argparse.ArgumentParser()
    o.add_argument("--group", choices=["development", "test"], required=True)
    run(o.parse_args().group, sources.ROOT / "evals" / "results")


def run(group: str, folder) -> None:
    mine = group == "development"

    first, second = actions.load("first"), actions.load("second")
    half, learned_half = study.half()
    years, learned, places_about = study.years()
    m1 = ratings.matches(first, study.scored("first"))
    m2 = ratings.matches(second, study.scored("second"))
    places, _ = study.second_places()
    p2 = ratings.players(m2, places)
    outfield = p2[p2["place"].isin(ratings.GROUPS)]
    learned2 = ratings.learn(m2, outfield, [*ratings.COUNTS, *ratings.SUMS])

    # The small score learns from 2015/16 alone. Inside 2015/16 nobody is rated by a model that has
    # seen him; for 2017/18 it may have seen his 2015/16.
    half["development"] = chosen = study.in_development(half.index)
    here = half["here"]
    half.loc[here, "then_value_rank"] = metrics.within(
        half.loc[here, "then_value"], half.loc[here, "place"]
    )
    half["box"] = np.nan
    fold = value.fold_of(half.index, 5)
    for f in range(5):
        weights = boxscore.train(half[fold != f], learned_half)
        half.loc[fold == f, "box"] = with_box(half[fold == f], weights, learned_half)
    years["box"] = with_box(years, boxscore.train(half, learned_half), learned)
    half, years = with_forecasts(half), with_forecasts(years)
    t_half = half[chosen == mine]
    t = years[years["development"] == mine]
    forecast.check(
        forecast.inputs(years, "action"),
        years["top"],
        first.games["date"].max(),
        second.games["date"].min(),
    )

    out = {
        "group": group,
        "data": {
            "2015/16": actions.check(first) | {"players": int(first.spells["player"].nunique())},
            "2017/18": actions.check(second) | {"players": int(second.spells["player"].nunique())},
            "last match known": first.games["date"].max(),
            "first match predicted": second.games["date"].min(),
        },
        "links": study.linked()["status"].value_counts().to_dict()
        | {"how": study.linked()["how"].value_counts().to_dict()},
        "positions": places_about,
        "value models": {
            n: json.loads((sources.DATA / f"scored_{n}.json").read_text())
            for n in ("first_half", "second_half", "first", "second")
        },
    }

    def step(name: str, made) -> None:
        start = time.perf_counter()
        out[name] = made()
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)

    step("half", lambda: half_season(t_half))
    step("years", lambda: two_years(t))
    step("ceiling", lambda: ceiling(t, learned, learned2))
    step("who is gone", lambda: who_is_gone(t))
    found = {}

    def with_chances():
        result, found["models"] = chances(years, t, group)
        return result

    step("chances", with_chances)
    step("scout list", lambda: scout_list(t))
    noise_later = {g: learned2["value"][g]["noise"] for g in ratings.GROUPS}
    step("ranges", lambda: ranges(t_half, learned_half, years, t, noise_later))
    step("similar", lambda: alike(t, years, learned, p2, learned2))
    step("controls", lambda: controls(t, years, t_half, m1))
    step("fading", lambda: fading(t, m2, places))
    # what follows is about the data, not about players that were kept apart
    step("signal, 2015/16", lambda: signal_table(m1, ratings.players(m1)))
    step("signal, 2017/18", lambda: signal_table(m2, p2))
    step("drift", lambda: drift(first, second))
    step("providers", providers)
    step("shuffled labels", lambda: shuffled_labels(first.actions))
    step("cost", lambda: cost(first, half))
    (folder / f"{group}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
