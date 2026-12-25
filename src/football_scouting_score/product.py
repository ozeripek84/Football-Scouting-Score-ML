"""What `scout train` leaves in models/: the players of 2015/16 with their scores, and the small
model for the service and the browser. Everything is made from data/, nothing of it is published."""

import json
import unicodedata

import numpy as np
import pandas as pd

from . import actions, boxscore, forecast, metrics, ratings, sources, study

FOLDER = sources.ROOT / "models"
SIDES = {  # what a player card speaks about
    "passes_done": "completed passes",
    "forward": "passes that gain ground",
    "crosses": "crosses",
    "key_passes": "passes before a shot",
    "xa": "expected assists",
    "take_ons": "dribbles",
    "carried": "metres carried towards goal",
    "shots": "shots",
    "xg": "expected goals",
    "defending": "tackles and interceptions",
    "clearances": "clearances",
    "box": "actions in the box",
}


def train() -> dict:
    """The final models. The small one is written to web/model.json; it learned the score from
    2015/16 and the chance from the development group, as in the test."""
    half, learned_half = study.half()
    years, learned, _ = study.years()
    weights = boxscore.train(half, learned_half)
    model = {
        "places": {g: weights[g] | {"numbers": learned_of(learned, g)} for g in ratings.GROUPS}
    }
    years["box"] = boxscore.score(model, years)
    group = years[years["development"]]
    chance = forecast.Chance("box").fit(group).numbers()
    plain = forecast.Chance(None).fit(group).numbers()
    small = boxscore.finish(weights, years, learned, chance, plain)
    boxscore.FILE.write_text(json.dumps(small, separators=(",", ":")) + "\n")

    FOLDER.mkdir(exist_ok=True)
    everyone = _players(learned)
    everyone.to_parquet(FOLDER / "players.parquet")
    forecast.style(everyone, learned).to_parquet(FOLDER / "style.parquet")
    (FOLDER / "learned.json").write_text(json.dumps(learned))
    return {"players": len(everyone), "small model, kB": boxscore.FILE.stat().st_size / 1000}


def learned_of(learned: dict, place: str) -> dict:
    return {n: learned[n][place] for n in boxscore.NUMBERS}


def _players(learned: dict) -> pd.DataFrame:
    season = actions.load("first")
    p, _ = study.known(ratings.matches(season, study.scored("first")))
    p = p[p["minutes"] >= study.KNOWN].copy()
    p["age"] = study.age_on(study.linked()["born"].reindex(p.index), "2016-07-01")
    names = json.loads((sources.DATA / "first_names.json").read_text())
    p["name"] = [names[str(i)]["names"][-1] for i in p.index]
    p["full_name"] = [names[str(i)]["names"][0] for i in p.index]
    p["rank"] = metrics.within(p["action"], p["place"])
    return p


def _plain(name: str) -> str:
    name = unicodedata.normalize("NFKD", name.lower())
    return "".join(c for c in name if not unicodedata.combining(c))


def find(p: pd.DataFrame, name: str) -> int:
    asked = _plain(name)
    for exact in (True, False):
        hits = [
            i
            for i, a, b in zip(p.index, p["name"], p["full_name"], strict=True)
            if (asked in (_plain(a), _plain(b)) if exact else asked in _plain(f"{a} {b}"))
        ]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise LookupError("Which one? " + ", ".join(sorted(p.loc[hits, "full_name"])[:10]))
    raise LookupError(f"Nobody called {name} played {study.KNOWN} minutes or more in 2015/16.")


def card(name: str) -> dict:
    """One player: score, range, what stands out, and younger players like him."""
    p = pd.read_parquet(FOLDER / "players.parquet")
    s = pd.read_parquet(FOLDER / "style.parquet")
    learned = json.loads((FOLDER / "learned.json").read_text())
    i = find(p, name)
    one, peers = p.loc[i], p[p["place"] == p.at[i, "place"]]
    spread = forecast.EIGHTY * float(np.sqrt(one["action_variance"]))

    def rank(v: float) -> float:
        return float((peers["action"] < v).mean())

    sides = {}
    for what, words in SIDES.items():
        guess, _ = ratings.shrink(peers, what, learned)
        sides[words] = float((guess < guess[i]).mean())
    order = sorted(sides, key=sides.get, reverse=True)
    near = forecast.similar(p, s, i)
    return {
        "name": one["name"],
        "season": "2015/16",
        "position": one["place"],
        "age": round(float(one["age"]), 1),
        "minutes": round(float(one["minutes"])),
        "score": round(float(one["action"]), 3),
        "range": [round(float(one["action"]) - spread, 3), round(float(one["action"]) + spread, 3)],
        "ahead of": round(rank(one["action"]), 2),
        "ahead of, range": [round(rank(one["action"] + k * spread), 2) for k in (-1, 1)],
        "stands out": {w: round(sides[w], 2) for w in order[:3]},
        "does little of": {w: round(sides[w], 2) for w in order[:-4:-1]},
        "younger and like him": [f"{p.at[j, 'name']} ({p.at[j, 'age']:.0f})" for j in near],
    }
