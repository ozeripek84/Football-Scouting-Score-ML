"""From a score to a statement about two years later: a chance, and a range.

The chance ("in the top quarter of his position in 2017/18") is a logistic regression on age,
minutes and a score. It is trained on the players of the development group only.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import metrics, ratings

BASE = ["age", "age2", "minutes"]
EIGHTY = 1.2816  # standard deviations to each side that hold 80% of a normal distribution


def inputs(t: pd.DataFrame, score: str | None) -> pd.DataFrame:
    """Age, minutes and, if asked for, the rank of the score among the players of his position."""
    age = t["age"].fillna(t["age"].median())
    x = pd.DataFrame(
        {
            "age": (age - 25) / 4,
            "age2": ((age - 25) / 4) ** 2,
            "minutes": np.log(t["minutes"] / 1500),
        }
    )
    if score is not None:
        x["score"] = metrics.within(t[score], t["place"]) - 0.5
    return x


class Chance:
    """P(top quarter two years later)."""

    def __init__(self, score: str | None, age: bool = True):
        self.score, self.age = score, age

    def _x(self, t: pd.DataFrame) -> pd.DataFrame:
        x = inputs(t, self.score)
        return x if self.age else x.drop(columns=["age", "age2"])

    def fit(self, t: pd.DataFrame, y=None) -> "Chance":
        y = t["top"] if y is None else y
        self.model = LogisticRegression(max_iter=1000).fit(self._x(t), np.asarray(y, bool))
        return self

    def __call__(self, t: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._x(t))[:, 1]

    def numbers(self) -> dict:
        x = dict(zip(self.model.feature_names_in_, self.model.coef_[0].tolist(), strict=True))
        return x | {"intercept": float(self.model.intercept_[0])}


class Expected:
    """The expected rank within the position two years later, given that he is a regular there."""

    def __init__(self, score: str | None):
        self.score = score

    def fit(self, t: pd.DataFrame, goal: str = "then_value_rank") -> "Expected":
        here = t[t["here"]]
        x = np.column_stack([np.ones(len(here)), inputs(t, self.score).loc[here.index]])
        pull = np.eye(x.shape[1])
        pull[0, 0] = 0
        self.b = np.linalg.solve(x.T @ x + pull, x.T @ here[goal].to_numpy())
        return self

    def __call__(self, t: pd.DataFrame) -> np.ndarray:
        x = inputs(t, self.score).to_numpy()
        return np.column_stack([np.ones(len(x)), x]) @ self.b


# --- how sure ------------------------------------------------------------------------------------


def range_half(t: pd.DataFrame, learned: dict) -> tuple[pd.Series, pd.Series]:
    """Middle and standard deviation of what he should show in the second half of the season, if
    nothing about him changes: doubt about him, and the noise of the matches to come."""
    jump = t["place"].map(lambda g: learned["value"][g]["noise"])
    return t["action"], np.sqrt(t["action_variance"] + jump / t["then_minutes"])


class RangeYears:
    """The same over two years and to the scale of another provider. The line and the extra spread
    by which players really change are learned in the development group."""

    def fit(self, t: pd.DataFrame, noise: dict) -> "RangeYears":
        here = t[t["here"] & t["development"]]
        self.noise = noise
        self.line = {}
        for place, g in here.groupby("place"):
            slope = np.polyfit(g["action"], g["then_value"], 1) if len(g) > 10 else [1.0, 0.0]
            self.line[place] = [float(v) for v in slope]
        middle, spread = self(here, drift=False)
        over = np.mean((here["then_value"] - middle) ** 2 - spread**2)
        self.drift = float(max(over, 0))
        return self

    def __call__(self, t: pd.DataFrame, drift: bool = True) -> tuple[np.ndarray, np.ndarray]:
        slope = t["place"].map(lambda g: self.line.get(g, [1.0, 0.0])[0]).to_numpy(float)
        start = t["place"].map(lambda g: self.line.get(g, [1.0, 0.0])[1]).to_numpy(float)
        jump = t["place"].map(self.noise).to_numpy(float)
        spread = slope**2 * t["action_variance"] + jump / t["then_minutes"].clip(lower=1)
        extra = getattr(self, "drift", 0.0) if drift else 0.0
        return start + slope * t["action"].to_numpy(float), np.sqrt(spread.to_numpy(float) + extra)


def coverage(actual, middle, spread, minutes) -> list[dict]:
    """How often the 80% range held the truth, by how much of the player had been seen."""
    actual, middle = np.asarray(actual, float), np.asarray(middle, float)
    spread, minutes = np.asarray(spread, float), np.asarray(minutes, float)
    inside = np.abs(actual - middle) <= EIGHTY * spread
    out = []
    for low, high in ((300, 900), (900, 1800), (1800, np.inf), (300, np.inf)):
        m = (minutes >= low) & (minutes < high)
        if m.sum():
            out.append(
                {
                    "minutes from": low,
                    "minutes to": None if np.isinf(high) else high,
                    "players": int(m.sum()),
                    "inside": float(inside[m].mean()),
                    "width": float(np.median(2 * EIGHTY * spread[m])),
                }
            )
    return out


# --- a list for a scout --------------------------------------------------------------------------


def shortlist(t: pd.DataFrame, by, size: int = 20) -> pd.Index:
    """The first `size` players by a score; what counts is the rank within the position."""
    rank = metrics.within(by, t["place"]) if isinstance(by, pd.Series) else np.asarray(by)
    order = np.lexsort((-t["minutes"].to_numpy(), -rank))
    return t.index[order[:size]]


# --- controls ------------------------------------------------------------------------------------

LIMIT = 0.85


def leaks(x: pd.DataFrame, y) -> dict[str, float]:
    """Inputs that nearly tell the answer alone (AUC over LIMIT): probably written down later."""
    out = {}
    for column in x:
        found = metrics.auc(y, x[column].fillna(x[column].median()))
        if max(found, 1 - found) > LIMIT:
            out[column] = round(max(found, 1 - found), 3)
    return out


def check(x: pd.DataFrame, y, last_input: str, first_outcome: str) -> None:
    """Stops a training that could know the future: by date, and by how well one input does."""
    if last_input >= first_outcome:
        raise ValueError(f"The inputs end on {last_input}, the outcome begins on {first_outcome}.")
    found = leaks(x, y)
    if found:
        raise ValueError(f"These inputs tell the answer nearly alone: {found}. Known in time?")


# --- players like him ----------------------------------------------------------------------------

STYLE = [
    "shots", "xg", "xa", "key_passes", "passes_done", "forward", "crosses", "take_ons", "carried",
    "defending", "clearances", "fouls", "losses", "box",
]  # fmt: skip


def style(p: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """How he plays, not how well: 14 numbers per 90, each pulled by its noise and measured in
    standard deviations of his position."""
    out = {}
    for name in STYLE:
        guess, _ = ratings.shrink(p, name, learned)
        by = guess.groupby(p["place"])
        out[name] = ((guess - by.transform("mean")) / by.transform("std")).fillna(0)
    return pd.DataFrame(out)


def distances(s: pd.DataFrame) -> np.ndarray:
    v = s.to_numpy()
    square = (v**2).sum(axis=1)
    return np.sqrt(np.clip(square[:, None] + square[None] - 2 * v @ v.T, 0, None))


def similar(p: pd.DataFrame, s: pd.DataFrame, player: int, count: int = 5) -> pd.Index:
    """The nearest younger players of the same position."""
    one = p.loc[player]
    others = p.index[(p["place"] == one["place"]) & (p["age"] < one["age"]) & (p.index != player)]
    far = np.sqrt(((s.loc[others] - s.loc[player]) ** 2).sum(axis=1))
    return far.nsmallest(count).index


warnings.filterwarnings("ignore", message="X does not have valid feature names")
