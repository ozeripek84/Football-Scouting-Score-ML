"""Downloads both seasons and turns them into data/. About 5 GB pass through, 0.3 GB stay.

uv run python evals/data.py
"""

import json
import time

from football_scouting_score import actions, sources, study


def main() -> None:
    for name in actions.BUILD:
        start = time.perf_counter()
        season = actions.load(name)
        found = actions.check(season)
        print(name, json.dumps(found), f"{time.perf_counter() - start:.0f} s", flush=True)
    links = study.linked()
    print(links["status"].value_counts().to_dict(), flush=True)
    for file in (sources.DATA / "wyscout").glob("events_*.json"):
        file.unlink()  # over 1 GB, and not needed again
    for file in (sources.DATA / "wyscout").glob("*.zip"):
        file.unlink()


if __name__ == "__main__":
    main()
