"""Do two model files give the same answers? Two builds never agree to the last digit: it depends on
the processor. So 95 of 100 invented players have to be within 0.05 in rank and chance.

uv run python evals/same.py one.json other.json
"""

import json
import sys
from pathlib import Path

import numpy as np

from football_scouting_score import boxscore, ratings

LIMIT = 0.05


def apart(one: dict, other: dict, times: int = 4000) -> np.ndarray:
    """The larger one of the differences in rank and in chance, for invented players."""
    r = np.random.default_rng(0)
    out = []
    for _ in range(times):
        minutes = float(r.uniform(300, 3400))
        x = {"place": str(r.choice(ratings.GROUPS)), "age": float(r.uniform(18, 35))}
        x |= {"minutes": minutes}
        for n in boxscore.NUMBERS:
            usual = one["places"][x["place"]]["numbers"][n]["mean"]
            x[n] = int(r.poisson(max(usual, 0) * minutes / 90))
        a, b = (boxscore.predict(m, x) for m in (one, other))
        out.append(max(abs(a["rank"] - b["rank"]), abs(a["chance"] - b["chance"])))
    return np.array(out)


def main(*files: str) -> None:
    found = apart(*(json.loads(Path(f).read_text()) for f in files))
    most = float(np.quantile(found, 0.95))
    print(f"difference in rank or chance: 95 of 100 under {most:.4f}, largest {found.max():.4f}")
    if most > LIMIT:
        sys.exit("The model file is not the one that this code makes.")


if __name__ == "__main__":
    main(*sys.argv[1:])
