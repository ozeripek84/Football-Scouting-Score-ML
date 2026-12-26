"""Everything that is chosen, chosen without the test: the settings of the value model on the first
half of 2015/16 alone, the correction for team and league on the development group (a quarter of the
players, whose 2017/18 may be looked at).

uv run python evals/tune.py
"""

import json

from football_scouting_score import actions, metrics, ratings, sources, study, value

FILE = sources.ROOT / "src" / "football_scouting_score" / "tuned.json"
RESULT = sources.ROOT / "evals" / "results" / "tuning.json"
CANDIDATES = {
    "tiny": {"num_leaves": 8, "n_estimators": 100},
    "tiny, longer": {"num_leaves": 8, "n_estimators": 200},
    "small": {"num_leaves": 15, "n_estimators": 200},
    "middle": {"num_leaves": 31, "n_estimators": 300},
    "large": {"num_leaves": 95, "n_estimators": 400, "learning_rate": 0.04},
}
TEAM, LEAGUE = [0.0, 0.25, 0.5, 1.0], [0.0, 1 / 11, 2 / 11]  # a team's goal is that of eleven


def value_model() -> tuple[str, dict]:
    season = actions.load("first")
    part = ratings.halves(season.games)
    rows = season.actions[season.actions["game"].map(part) == 0]
    found = {}
    for name, settings in CANDIDATES.items():
        _, about = value.score_season(rows, settings)
        found[name] = about | {"sum": about["score"]["log loss"] + about["concede"]["log loss"]}
        print(name, json.dumps(found[name]), flush=True)
    return min(found, key=lambda n: found[n]["sum"]), found


def context(t) -> tuple[dict, list]:
    """Only players who changed the club can show whether a score has to be corrected for it."""
    m = t[t["development"] & t["way"].isin(["other club, same league", "other league"])]
    strength = t["team_strength"] - t.groupby("league")["team_strength"].transform("mean")
    out = []
    for team in TEAM:
        for league in LEAGUE:
            s = m["action"] - team * strength[m.index] + league * m["league_strength"]
            r = metrics.spearman(metrics.within(s, m["place"]), m["then_value_rank"])
            out.append({"team": team, "league": league, "spearman": r, "players": len(m)})
    best = max(out, key=lambda o: round(o["spearman"], 6))
    return {k: best[k] for k in ("team", "league")}, out


def main() -> None:
    tuned = json.loads(FILE.read_text())
    name, candidates = value_model()
    tuned["value model"] = CANDIDATES[name]
    tuned["league strength"] = ratings.league_strength(ratings.champions_league())
    FILE.write_text(json.dumps(tuned, indent=1) + "\n")
    study.TUNED = tuned
    t, _, places = study.years()
    tuned["context"], tried = context(t)
    FILE.write_text(json.dumps(tuned, indent=1) + "\n")
    RESULT.parent.mkdir(exist_ok=True)
    result = {
        "value model": candidates,
        "chosen": name,
        "context": tried,
        "league strength": tuned["league strength"],
        "positions": places,
        "players": {
            "development": int(t["development"].sum()),
            "test": int((~t["development"]).sum()),
        },
        "checks": {n: actions.check(actions.load(n)) for n in ("first", "second")},
    }
    RESULT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "value model"}, indent=1))


if __name__ == "__main__":
    main()
