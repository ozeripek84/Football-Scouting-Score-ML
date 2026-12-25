"""Both providers in one language: every pass, carry, tackle and shot as one row (SPADL, by way of
socceraction), and for every player when he came on and went off.

A season is three tables, kept as Parquet in data/<name>/:
games    game, league, date, home, away, home_score, away_score, first_half_minutes, minutes
spells   game, player, team, on, off (minutes since kick-off), starter, position (StatsBomb only)
actions  game, action, period, seconds, minute, team, player, type, result, body, x0, y0, x1, y1
         (metres, the team in question always attacks to the right), assist (0, 1: the pass before
         a shot, 2: before a goal), shot (the action it led to), publisher_xg (StatsBomb only)
"""

import os
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import sources

LENGTH, WIDTH = 105.0, 68.0
TYPES = [
    "pass", "cross", "throw_in", "freekick_crossed", "freekick_short", "corner_crossed",
    "corner_short", "take_on", "foul", "tackle", "interception", "shot", "shot_penalty",
    "shot_freekick", "keeper_save", "keeper_claim", "keeper_punch", "keeper_pick_up", "clearance",
    "bad_touch", "non_action", "dribble", "goalkick",
]  # fmt: skip
T = {name: n for n, name in enumerate(TYPES)}
SUCCESS, OWN_GOAL = 1, 3
SHOTS = [T["shot"], T["shot_penalty"], T["shot_freekick"]]
PASSES = [
    T[t] for t in ("pass", "cross", "throw_in", "freekick_crossed", "freekick_short",
                   "corner_crossed", "corner_short", "goalkick")
]  # fmt: skip
SMALL = {
    "action": "int16", "period": "int8", "seconds": "float32", "minute": "float32",
    "type": "int8", "result": "int8", "body": "int8", "x0": "float32", "y0": "float32",
    "x1": "float32", "y1": "float32", "assist": "int8", "shot": "int16", "publisher_xg": "float32",
}  # fmt: skip
WORKERS = int(os.environ.get("THREADS", "2"))


class Season(NamedTuple):
    games: pd.DataFrame
    spells: pd.DataFrame
    actions: pd.DataFrame


def tidy(actions: pd.DataFrame, home: int, half: float) -> pd.DataFrame:
    """socceraction's table in our columns, seen from the team that acts."""
    a = actions.sort_values(["period_id", "time_seconds", "action_id"], kind="stable")
    a = a[a["period_id"].isin([1, 2]) & a["player_id"].notna()].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "game": a["game_id"].astype("int64"),
            "action": np.arange(len(a)),
            "period": a["period_id"],
            "seconds": a["time_seconds"],
            "minute": a["time_seconds"] / 60 + np.where(a["period_id"] == 2, half, 0),
            "team": a["team_id"].astype("int64"),
            "player": a["player_id"].astype("int64"),
            "type": a["type_id"],
            "result": a["result_id"],
            "body": a["bodypart_id"],
        }
    )
    away = (a["team_id"] != home).to_numpy()
    for ours, theirs, size in (
        ("x0", "start_x", LENGTH), ("y0", "start_y", WIDTH),
        ("x1", "end_x", LENGTH), ("y1", "end_y", WIDTH),
    ):  # fmt: skip
        v = a[theirs].to_numpy(dtype=float)
        out[ours] = np.clip(np.where(away, size - v, v), 0, size)
    out["original"] = a["original_event_id"].to_numpy()
    out["assist"], out["shot"], out["publisher_xg"] = 0, -1, np.nan
    return out


def _clock(text: str) -> float:
    m, s = text.split(":")[-2:]
    return int(m) + float(s) / 60


def statsbomb_spells(lineups: list[dict], half: float, full: float) -> list[dict]:
    """On and off in minutes since kick-off; StatsBomb starts the second half at 45:00 again."""
    out = []
    for team in lineups:
        for p in team["lineup"]:
            if not p["positions"]:
                continue
            spells = []
            for s in p["positions"]:
                on, off = full, full  # extra time does not count
                if s["from_period"] <= 2:
                    on = _clock(s["from"]) + (half - 45 if s["from_period"] == 2 else 0)
                if s["to"] is not None and s["to_period"] <= 2:
                    off = _clock(s["to"]) + (half - 45 if s["to_period"] == 2 else 0)
                spells.append((max(off - on, 0), s["position"], on, off))
            by_place: dict[str, float] = {}
            for length, place, *_ in spells:
                by_place[place] = by_place.get(place, 0) + length
            out.append(
                {
                    "player": p["player_id"],
                    "team": team["team_id"],
                    "on": min(s[2] for s in spells),
                    "off": max(s[3] for s in spells),
                    "starter": p["positions"][0]["start_reason"] == "Starting XI",
                    "position": max(by_place, key=by_place.get),
                }
            )
    return out


def statsbomb_match(match: dict, league: str) -> tuple:
    """Downloads one match, turns it into rows and forgets the 3 MB it came from."""
    import json

    import socceraction.spadl as spadl
    from socceraction.data.statsbomb import StatsBombLoader

    warnings.filterwarnings("ignore")
    game, home = match["match_id"], match["home_team"]["home_team_id"]
    raw = sources.statsbomb(f"events/{game}.json")
    lineups = sources.statsbomb(f"lineups/{game}.json")
    with tempfile.TemporaryDirectory() as folder:
        for kind, content in (("events", raw), ("lineups", lineups)):
            (Path(folder) / kind).mkdir()
            (Path(folder) / kind / f"{game}.json").write_text(json.dumps(content))
        events = StatsBombLoader(getter="local", root=folder).events(game)
        found = spadl.statsbomb.convert_to_actions(events, home)
    ends = {1: 45.0, 2: 45.0}
    details, assists = {}, {}
    for e in raw:
        if e["period"] in ends:
            seconds = _clock(e["timestamp"]) + 60 * int(e["timestamp"].split(":")[0])
            ends[e["period"]] = max(ends[e["period"]], seconds)
        if "statsbomb_xg" in e.get("shot", {}):
            details[e["id"]] = e["shot"]["statsbomb_xg"]
        p = e.get("pass", {})
        if p.get("goal_assist") or p.get("shot_assist"):
            assists[e["id"]] = (2 if p.get("goal_assist") else 1, p.get("assisted_shot_id"))
    half, full = ends[1], ends[1] + ends[2]
    a = tidy(found, home, half)
    a["publisher_xg"] = a["original"].map(details).astype(float)
    where = dict(zip(a["original"], a["action"], strict=True))
    passes = a["type"].isin(PASSES)
    a.loc[passes, "assist"] = [assists.get(i, (0,))[0] for i in a.loc[passes, "original"]]
    a.loc[passes, "shot"] = [
        where.get(assists[i][1], -1) if i in assists else -1 for i in a.loc[passes, "original"]
    ]
    row = {
        "game": game,
        "league": league,
        "date": match["match_date"],
        "home": home,
        "away": match["away_team"]["away_team_id"],
        "home_score": match["home_score"],
        "away_score": match["away_score"],
        "first_half_minutes": half,
        "minutes": full,
    }
    spells = [{"game": game} | s for s in statsbomb_spells(lineups, half, full)]
    return row, spells, a.drop(columns="original").astype(SMALL)


def wyscout_spells(teams: dict, half: float, full: float) -> list[dict]:
    """The minute of a substitution counts from 45 in the second half, as on television."""

    def since_kick_off(minute: float) -> float:
        return min(minute if minute <= 45 else half + minute - 45, full)

    out = []
    for team in teams.values():
        f = team["formation"]
        ends = {
            p["playerId"]: since_kick_off(int(p["redCards"]))
            for p in f["lineup"] + f["bench"]
            if p.get("redCards", "0") not in ("0", 0)
        }
        here = {p["playerId"]: [0.0, True] for p in f["lineup"]}
        for s in f["substitutions"] if f["substitutions"] != "null" else []:
            minute = since_kick_off(int(s["minute"]))
            here[s["playerIn"]] = [minute, False]
            ends[s["playerOut"]] = minute
        for player, (on, starter) in here.items():
            if player:  # 0: Wyscout does not know who it was
                off = max(ends.get(player, full), on)
                one = {"player": player, "team": team["teamId"], "on": on, "off": off}
                out.append(one | {"starter": starter, "position": None})
    return out


def wyscout_league(league: str, only: set | None = None) -> Season:
    import json

    import socceraction.spadl as spadl
    from socceraction.data.wyscout import PublicWyscoutLoader

    warnings.filterwarnings("ignore")
    folder = sources.wyscout()
    loader = PublicWyscoutLoader(root=str(folder), download=False)
    matches = json.loads((folder / f"matches_{league}.json").read_text())
    games, spells, tables = [], [], []
    for m in matches:
        game = m["wyId"]
        if only is not None and game not in only:
            continue
        sides = {t["side"]: t for t in m["teamsData"].values()}
        home = sides["home"]["teamId"]
        events = loader.events(game)
        seconds = events.groupby("period_id")["milliseconds"].max() / 60000
        half, second = max(seconds.get(1, 45), 45), max(seconds.get(2, 45), 45)
        tags = {
            e: {t["id"] for t in tags}
            for e, tags in zip(events["event_id"], events["tags"], strict=True)
        }
        a = tidy(spadl.wyscout.convert_to_actions(events, home), home, half)
        passes = a["type"].isin(PASSES)
        kind = [
            2 if 301 in tags.get(i, ()) else 1 if 302 in tags.get(i, ()) else 0
            for i in a.loc[passes, "original"]
        ]
        a.loc[passes, "assist"] = kind
        # which shot: the next one of the same team, at most five actions later
        shots = a.loc[a["type"].isin(SHOTS), ["action", "team"]].to_numpy()
        for i in a.index[a["assist"] > 0]:
            n, team = a.at[i, "action"], a.at[i, "team"]
            later = [s for s, t in shots if n < s <= n + 5 and t == team]
            a.at[i, "shot"] = later[0] if later else -1
        tables.append(a.drop(columns="original").astype(SMALL))
        spells += [{"game": game} | s for s in wyscout_spells(m["teamsData"], half, half + second)]
        games.append(
            {
                "game": game,
                "league": league,
                "date": m["dateutc"][:10],
                "home": home,
                "away": sides["away"]["teamId"],
                "home_score": sides["home"]["score"],
                "away_score": sides["away"]["score"],
                "first_half_minutes": half,
                "minutes": half + second,
            }
        )
    return Season(pd.DataFrame(games), pd.DataFrame(spells), pd.concat(tables, ignore_index=True))


def _statsbomb(matches: list[tuple[dict, str]]) -> Season:
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(statsbomb_match, *zip(*matches, strict=True), chunksize=4))
    games, spells, tables = zip(*parts, strict=True)
    return Season(
        pd.DataFrame(list(games)),
        pd.DataFrame([s for some in spells for s in some]),
        pd.concat(tables, ignore_index=True),
    )


def _join(parts: list[Season]) -> Season:
    return Season(*(pd.concat(t, ignore_index=True) for t in zip(*parts, strict=True)))


def load(name: str) -> Season:
    """first: StatsBomb 2015/16 · second: Wyscout 2017/18 · both_statsbomb, both_wyscout: the
    matches of 2017/18 and of the World Cup 2018 that both providers wrote down."""
    folder = sources.DATA / name
    files = {k: folder / f"{k}.parquet" for k in Season._fields}
    if not all(f.exists() for f in files.values()):
        season = BUILD[name]()
        folder.mkdir(parents=True, exist_ok=True)
        for k, f in files.items():
            getattr(season, k).to_parquet(f, index=False)
    return Season(*(pd.read_parquet(f) for f in files.values()))


def _first() -> Season:
    return _statsbomb([(m, g) for g in sources.LEAGUES for m in sources.statsbomb_matches(g)])


def _second() -> Season:
    sources.wyscout()
    with ProcessPoolExecutor(min(WORKERS, 2)) as pool:  # a league takes a few GB of memory
        return _join(list(pool.map(wyscout_league, sources.LEAGUES)))


def _both_statsbomb() -> Season:
    matches = [(m, "Spain") for m in sources.statsbomb("matches/11/1.json")]
    return _statsbomb(matches + [(m, "World_Cup") for m in sources.statsbomb("matches/43/3.json")])


def _both_wyscout() -> Season:
    return _join([wyscout_league("Spain"), wyscout_league("World_Cup")])


BUILD = {
    "first": _first,
    "second": _second,
    "both_statsbomb": _both_statsbomb,
    "both_wyscout": _both_wyscout,
}


def check(season: Season) -> dict:
    """The goals that the rows add up to against the official result: a test of the whole path."""
    a, g = season.actions, season.games
    scored = a["type"].isin(SHOTS) & (a["result"] == SUCCESS)
    own = a["result"] == OWN_GOAL
    home = a["game"].map(g.set_index("game")["home"])
    for_home = np.where(scored, a["team"] == home, a["team"] != home) & (scored | own)
    for_away = (scored | own) & ~for_home
    found = pd.DataFrame({"game": a["game"], "h": for_home, "a": for_away}).groupby("game").sum()
    found = found.reindex(g["game"], fill_value=0)
    right = (found["h"].to_numpy() == g["home_score"]) & (found["a"].to_numpy() == g["away_score"])
    minutes = season.spells["off"] - season.spells["on"]
    eleven = minutes.groupby(season.spells["game"]).sum() / g.set_index("game")["minutes"]
    return {
        "games": len(g),
        "actions": len(a),
        "games with the official score": float(right.mean()),
        "players on the pitch, mean": float(eleven.mean()),
    }
