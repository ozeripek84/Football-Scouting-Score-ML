"""Does the range of the small score hold what it promises? Checked inside 2015/16: every player is
rated by a model that has not seen him, and his second half has to lie in the range eight times in
ten, the noise of its matches included. Writes evals/results/small.json.

uv run python evals/small.py
"""

import json

import numpy as np
import pandas as pd

from football_scouting_score import boxscore, forecast, ratings, sources, study, value


def main() -> None:
    half, learned = study.half()
    here = half[half["here"]].copy()
    fold = value.fold_of(half.index, 5)
    found, spread = pd.Series(np.nan, here.index), pd.Series(0.0, here.index)
    for f in range(5):
        weights = boxscore.train(half[fold != f], learned)
        rows = here[value.fold_of(here.index, 5) == f]
        numbers = {g: {n: learned[n][g] for n in boxscore.NUMBERS} for g in ratings.GROUPS}
        model = {"places": {g: weights[g] | {"numbers": numbers[g]} for g in ratings.GROUPS}}
        found[rows.index] = boxscore.score(model, rows)
        doubt = rows["place"].map(lambda g, w=weights: w[g]["unexplained"])
        for n in boxscore.NUMBERS:
            weight = rows["place"].map(lambda g, n=n, w=weights: w[g]["weights"][n])
            doubt = doubt + weight**2 * ratings.shrink(rows, n, learned)[1]
        spread[rows.index] = doubt
    noise = here["place"].map(lambda g: learned["value"][g]["noise"]) / here["then_minutes"]
    inside = (here["then_value"] - found).abs() <= forecast.EIGHTY * np.sqrt(spread + noise)
    out = {"all": {"players": len(here), "inside": float(inside.mean())}}
    for g in ratings.GROUPS:
        m = here["place"] == g
        width = float(np.median(2 * forecast.EIGHTY * np.sqrt(spread[m])))
        out[g] = {"players": int(m.sum()), "inside": float(inside[m].mean()), "width": width}
    text = json.dumps(out, indent=1)
    (sources.ROOT / "evals" / "results" / "small.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
