"""The small score: from twelve numbers that anybody can look up, not from two million actions.
It runs in the service (service.py) and, as web/model.json, in a browser; both give the same number.

value per 90 = for every number: (his rate, pulled to the average of the position) * weight
"""

import json
from bisect import bisect_right

import numpy as np
import pandas as pd

from . import ratings, sources
from .forecast import EIGHTY

FILE = sources.ROOT / "web" / "model.json"
NUMBERS = {  # name in our tables: what a visitor is asked for
    "goals": "Goals",
    "assists": "Assists",
    "shots": "Shots",
    "key_passes": "Passes that led to a shot",
    "passes_done": "Completed passes",
    "forward": "Completed passes that gained 10 m or more, ending in the other half",
    "crosses": "Crosses, corners included",
    "take_ons_done": "Opponents dribbled past",
    "tackles": "Tackles won",
    "interceptions": "Interceptions",
    "clearances": "Clearances",
    "losses": "Balls lost by a bad touch",
}
PULLS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def _pulled(p: pd.DataFrame, learned: dict) -> pd.DataFrame:
    return pd.DataFrame({n: ratings.shrink(p, n, learned)[0] for n in NUMBERS})


def _solve(x, y, w, pull):
    """Weighted ridge regression; the columns are measured in their own standard deviations."""
    middle, spread = np.average(x, axis=0, weights=w), x.std(axis=0)
    spread = np.where(spread > 0, spread, 1)
    z = (x - middle) / spread
    level = np.average(y, weights=w)
    b = np.linalg.solve(
        (z * w[:, None]).T @ z + pull * np.eye(z.shape[1]), (z * w[:, None]).T @ (y - level)
    )
    return b / spread, level - (b / spread) @ middle


def train(t: pd.DataFrame, learned: dict) -> dict:
    """t: the table `half` of study.py. What he did in the first half of the season is used to
    predict what he was worth in the second: only 2015/16 is needed."""
    t = t[t["here"]]
    x = _pulled(t, learned)
    out = {}
    for place in ratings.GROUPS:
        m = (t["place"] == place).to_numpy()
        a, y = x[m].to_numpy(), t.loc[m, "then_value"].to_numpy()
        w = (t.loc[m, "then_minutes"] / 900).to_numpy()
        fold = np.random.default_rng(0).permutation(m.sum()) % 5
        errors = []
        for pull in PULLS:
            error = 0.0
            for f in range(5):
                b, c = _solve(a[fold != f], y[fold != f], w[fold != f], pull)
                error += np.sum(w[fold == f] * (a[fold == f] @ b + c - y[fold == f]) ** 2)
            errors.append(error)
        pull = PULLS[int(np.argmin(errors))]
        b, c = _solve(a, y, w, pull)
        rest = np.average((a @ b + c - y) ** 2, weights=w)
        jump = learned["value"][place]["noise"]
        chance = np.average(jump / t.loc[m, "then_minutes"], weights=w)
        out[place] = {
            "intercept": float(c),
            "weights": dict(zip(NUMBERS, b.tolist(), strict=True)),
            "pull": pull,
            "unexplained": float(max(rest - chance, 0)),  # what these twelve numbers do not see
        }
    return out


def finish(weights: dict, p: pd.DataFrame, learned: dict, chance: dict, plain: dict) -> dict:
    """Everything the browser needs. p: the players of the whole season 2015/16.
    chance, plain: the logistic regressions with the score and with age and minutes alone."""
    model = {"places": {}, "limits": {}, "chance": chance, "chance without score": plain}
    model["names"] = NUMBERS
    for place in ratings.GROUPS:
        model["places"][place] = weights[place] | {
            "numbers": {n: learned[n][place] for n in NUMBERS},
            "ranks": [],
        }
    value = score(model, p)
    known = p["minutes"] >= 300
    for place in ratings.GROUPS:
        here = value[(p["place"] == place) & known]
        model["places"][place]["ranks"] = np.quantile(here, np.linspace(0, 1, 201)).tolist()
    model["limits"] = {
        "age": [float(p.loc[known, "age"].min()), float(p.loc[known, "age"].max())],
        "minutes": [300.0, float(p["minutes"].max())],
    }
    for n in NUMBERS:
        model["limits"][n] = [0.0, float(p[n].max())]
    return model


def score(model: dict, p: pd.DataFrame) -> pd.Series:
    out = pd.Series(np.nan, index=p.index)
    for place, one in model["places"].items():
        t = p[p["place"] == place]
        total = pd.Series(one["intercept"], index=t.index)
        for name, weight in one["weights"].items():
            total += weight * ratings.shrink(t, name, {name: {place: one["numbers"][name]}})[0]
        out[t.index] = total
    return out


def predict(model: dict, one: dict) -> dict:
    """one: place, age, minutes and the twelve totals. The same steps as web/model.js."""
    place, minutes = model["places"][one["place"]], one["minutes"]
    total, doubt = place["intercept"], place["unexplained"]
    trust = {}
    for name, weight in place["weights"].items():
        n = place["numbers"][name]
        noise = n["noise"] / minutes
        part = n["signal"] / (n["signal"] + noise) if n["signal"] > 0 else 0.0
        guess = n["mean"] + part * (one[name] / minutes * 90 - n["mean"])
        total += weight * guess
        doubt += weight**2 * n["signal"] * (1 - part)
        trust[name] = part
    spread = EIGHTY * doubt**0.5

    def rank(v: float) -> float:
        r = place["ranks"]
        i = bisect_right(r, v)
        if i == 0:
            return 0.0
        if i == len(r):
            return 1.0
        return (i - 1 + (v - r[i - 1]) / (r[i] - r[i - 1])) / (len(r) - 1)

    age = (one["age"] - 25) / 4
    x = {"age": age, "age2": age**2, "minutes": float(np.log(minutes / 1500))}

    def chance(b: dict, more: dict) -> float:
        z = b["intercept"] + sum(b[k] * v for k, v in (x | more).items())
        return float(1 / (1 + np.exp(-z)))

    return {
        "value": total,
        "low": total - spread,
        "high": total + spread,
        "rank": rank(total),
        "rank_low": rank(total - spread),
        "rank_high": rank(total + spread),
        "chance": chance(model["chance"], {"score": rank(total) - 0.5}),
        "chance_without_score": chance(model["chance without score"], {}),
        "trust": trust,
        "outside": [
            k for k, (low, high) in model["limits"].items() if one[k] < low or one[k] > high
        ],
    }


def load() -> dict:
    return json.loads(FILE.read_text())
