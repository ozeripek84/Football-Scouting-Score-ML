"""Do two model files give the same answers? uv run python evals/same.py one.json other.json"""

import json
import sys
from pathlib import Path

import numpy as np

from football_scouting_score import boxscore, ratings


def main(one: str, other: str) -> None:
    models = [json.loads(Path(f).read_text()) for f in (one, other)]
    r = np.random.default_rng(0)
    apart = 0.0
    for _ in range(2000):
        minutes = float(r.uniform(300, 3400))
        x = {"place": str(r.choice(ratings.GROUPS)), "age": float(r.uniform(18, 35))}
        x |= {"minutes": minutes}
        for n in boxscore.NUMBERS:
            usual = models[0]["places"][x["place"]]["numbers"][n]["mean"]
            x[n] = int(r.poisson(max(usual, 0) * minutes / 90))
        a, b = (boxscore.predict(m, x) for m in models)
        apart = max(apart, abs(a["rank"] - b["rank"]), abs(a["chance"] - b["chance"]))
    print(f"largest difference in rank or chance: {apart:.4f}")
    if apart > 0.02:
        sys.exit("The model file is not the one that this code makes.")


if __name__ == "__main__":
    main(*sys.argv[1:])
