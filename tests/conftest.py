"""Two invented seasons in the format of the real ones: thirty clubs, players with a talent that
stays, and a second provider that knows them under other numbers. No real data is needed."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_scouting_score import actions, sources, study

LINE = ["Goalkeeper"] + ["Right Center Back", "Left Center Back"] + ["Right Back", "Left Back"]
LINE += ["Right Center Midfield", "Left Center Midfield", "Center Midfield"]
LINE += ["Right Wing", "Left Wing", "Center Forward"]
SPOT = {  # where they stand: metres from the own goal, metres from the right line
    "Goalkeeper": (8, 34), "Right Center Back": (30, 26), "Left Center Back": (30, 42),
    "Right Back": (45, 8), "Left Back": (45, 60), "Right Center Midfield": (52, 24),
    "Left Center Midfield": (52, 44), "Center Midfield": (50, 34), "Right Wing": (76, 12),
    "Left Wing": (76, 56), "Center Forward": (88, 34),
}  # fmt: skip


def clubs() -> dict[str, list[tuple[int, int]]]:
    """Six clubs per league that both providers know: (number there, number here)."""
    with open(Path(sources.__file__).with_name("clubs.csv")) as f:
        rows = list(csv.DictReader(f))
    by = {p: {r["club"]: int(r["number"]) for r in rows if r["provider"] == p}
          for p in ("statsbomb", "wyscout")}  # fmt: skip
    both = sorted(set(by["statsbomb"]) & set(by["wyscout"]))
    return {
        league: [(by["statsbomb"][c], by["wyscout"][c]) for c in both[6 * i : 6 * i + 6]]
        for i, league in enumerate(sources.LEAGUES)
    }


def season(squads: dict, talent: dict, start: str, seed: int, places: bool) -> actions.Season:
    r = np.random.default_rng(seed)
    games, spells, rows, number = [], [], [], 1000 * seed
    for league, teams in squads.items():
        names = list(teams)
        pairs = [(a, b) for a in names for b in names if a != b]
        for n, k in enumerate(r.permutation(len(pairs))):
            home, away = pairs[k]
            number += 1
            day = pd.Timestamp(start) + pd.Timedelta(days=int(n * 9))
            sides, score = {}, {home: 0, away: 0}
            for team in (home, away):
                eleven = []
                for spot, options in teams[team].items():
                    first = options[0] if r.random() < 0.75 else options[1]
                    eleven.append((first, spot))
                    spells.append((number, first, team, 0.0, 95.0, True, spot if places else None))
                sides[team] = eleven
            team, x, y, minute, k = home, 52.0, 34.0, 0.0, 0
            while minute < 94:
                eleven = sides[team]
                spots = np.array([SPOT[s] for _, s in eleven], float)
                near = np.exp(-np.hypot(spots[:, 0] - x, spots[:, 1] - y) / 14)
                player, _ = eleven[r.choice(len(eleven), p=near / near.sum())]
                skill = talent[player]
                period, half = (1, 0) if minute < 47 else (2, 47)
                row = [number, k, period, (minute - half) * 60, minute, team, player]
                far = np.hypot(105 - x, y - 34)
                if far < 28 and r.random() < 0.3:
                    goal = r.random() < 0.5 * np.exp(-far / 11) * np.exp(0.5 * skill)
                    if rows and rows[-1][5] == team and rows[-1][8] == 1 and rows[-1][0] == number:
                        rows[-1][13:15] = [2 if goal else 1, k]
                    rows.append([*row, 11, int(goal), 0, x, y, 105, 34, 0, -1])
                    score[team] += goal
                    team = away if team == home else home
                    x, y = 40.0, 34.0
                else:
                    kind = int(r.choice([0, 0, 0, 0, 1, 7, 9, 10, 18, 21, 21, 19]))
                    good = r.random() < 0.78 + 0.06 * skill
                    x1 = float(np.clip(x + r.normal(7 + 3 * skill, 12), 1, 104))
                    y1 = float(np.clip(y + r.normal(0, 12), 1, 67))
                    rows.append([*row, kind, int(good), 0, x, y, x1, y1, 0, -1])
                    x, y = x1, y1
                    if not good:
                        team = away if team == home else home
                        x, y = 105 - x, 68 - y
                minute += r.exponential(0.32)
                k += 1
            games.append((number, league, str(day.date()), home, away, score[home], score[away]))
    g = pd.DataFrame(
        games, columns=["game", "league", "date", "home", "away", "home_score", "away_score"]
    ).assign(first_half_minutes=47.0, minutes=95.0)
    s = pd.DataFrame(spells, columns=["game", "player", "team", "on", "off", "starter", "position"])
    a = pd.DataFrame(
        rows,
        columns=["game", "action", "period", "seconds", "minute", "team", "player", "type",
                 "result", "body", "x0", "y0", "x1", "y1", "assist", "shot"],
    ).assign(publisher_xg=np.nan)  # fmt: skip
    return actions.Season(g, s, a.astype(actions.SMALL))


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """Writes both seasons and the links between them where the real ones would be."""
    r = np.random.default_rng(7)
    folder = tmp_path_factory.mktemp("data")
    before, sources.DATA = sources.DATA, folder
    numbers = iter(range(10, 10**6))
    first, second, talent, links = {}, {}, {}, {}
    for league, pairs in clubs().items():
        first[league] = {a: {s: [next(numbers), next(numbers)] for s in LINE} for a, _ in pairs}
        second[league] = {b: {s: [None, None] for s in LINE} for _, b in pairs}
    places = [(g, b, s, i) for g in second for b in second[g] for s in LINE for i in (0, 1)]
    order = {s: [p for p in places if p[2] == s] for s in LINE}
    for s in LINE:
        r.shuffle(order[s])
    for league, pairs in clubs().items():
        for a, b in pairs:
            for s in LINE:
                for i in (0, 1):
                    one = first[league][a][s][i]
                    talent[one] = float(r.normal())
                    born = f"{int(r.integers(1984, 1998))}-03-0{int(r.integers(1, 9))}"
                    links[one] = {"status": "gone", "other": None, "how": "-", "born": born}
                    if r.random() < 0.7:  # still there: two of three with the same club
                        if r.random() < 0.67 and second[league][b][s][i] is None:
                            target = (league, b, s, i)
                        else:
                            free = [p for p in order[s] if second[p[0]][p[1]][s][p[3]] is None]
                            target = tuple(free[0]) if free else None
                        if target:
                            other = 500_000 + one
                            second[target[0]][target[1]][s][int(target[3])] = other
                            talent[other] = 0.9 * talent[one] + 0.3 * float(r.normal())
                            links[one] |= {"status": "linked", "other": other}
    for g in second:
        for b in second[g]:
            for s in LINE:
                for i in (0, 1):
                    if second[g][b][s][i] is None:
                        new = 900_000 + next(numbers)
                        second[g][b][s][i], talent[new] = new, float(r.normal())
    made = {
        "first": season(first, talent, "2015-08-10", 1, True),
        "second": season(second, talent, "2017-08-10", 2, False),
    }
    for name, one in made.items():
        (folder / name).mkdir()
        for k in actions.Season._fields:
            getattr(one, k).to_parquet(folder / name / f"{k}.parquet", index=False)
    (folder / "links.json").write_text(json.dumps(links))
    roles = {"Goalkeeper": "Goalkeeper", "Center Forward": "Forward"}
    people = {}
    for g in second:
        for b in second[g]:
            for s in LINE:
                role = roles.get(s, "Defender" if "Back" in s else "Midfielder")
                for p in second[g][b][s]:
                    people[p] = {"keeper": s == "Goalkeeper", "role": role}
    real, sources.second_players = sources.second_players, lambda spells: people
    yield {"talent": talent, "folder": folder, "links": links, **made}
    sources.DATA, sources.second_players = before, real


@pytest.fixture(scope="session")
def tables(world):
    study.TUNED["value model"] = {"n_estimators": 60, "min_child_samples": 50}
    study.ENOUGH, study.KNOWN, study.LATER = 400, 150, 200
    half, learned_half = study.half()
    years, learned, about = study.years()
    return {"half": half, "years": years, "learned": learned, "about": about,
            "learned_half": learned_half}  # fmt: skip
