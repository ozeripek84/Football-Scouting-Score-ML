"""From actions to players: what each one did in each match, how much of it is him and how much is
chance, and the three scores.

simple     goals + assists per 90 minutes, as they are
expected   expected goals + expected assists per 90, pulled towards the average of the position
action     the value of everything he did per 90, taken apart into five parts; each part is pulled
           towards the average as hard as its own noise asks for
"""

import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import sources
from .actions import LENGTH, PASSES, SHOTS, SUCCESS, WIDTH, Season, T

PLACES = {  # StatsBomb's 25 positions in six groups
    "GK": ["Goalkeeper"],
    "CB": ["Right Center Back", "Left Center Back", "Center Back"],
    "FB": ["Right Back", "Left Back", "Right Wing Back", "Left Wing Back"],
    "CM": ["Right Defensive Midfield", "Center Defensive Midfield", "Left Defensive Midfield",
           "Right Center Midfield", "Center Midfield", "Left Center Midfield"],
    "AM": ["Right Midfield", "Left Midfield", "Right Wing", "Left Wing",
           "Right Attacking Midfield", "Center Attacking Midfield", "Left Attacking Midfield"],
    "CF": ["Right Center Forward", "Striker", "Center Forward", "Left Center Forward",
           "Secondary Striker"],
}  # fmt: skip
PLACE = {name: group for group, names in PLACES.items() for name in names}
GROUPS = ["CB", "FB", "CM", "AM", "CF"]  # goalkeepers are not rated
PARTS = ["v_pass", "v_carry", "v_defence", "v_chance", "v_finish"]
COUNTS = [
    "goals", "assists", "shots", "xg", "xa", "key_passes", "passes", "passes_done", "forward",
    "crosses", "take_ons", "take_ons_done", "carried", "tackles", "interceptions", "clearances",
    "fouls", "losses", "box", "actions", *PARTS,
]  # fmt: skip
SUMS = {  # built from the others
    "ga": ["goals", "assists"],
    "xgxa": ["xg", "xa"],
    "defending": ["tackles", "interceptions"],
    "value": PARTS,
}


def matches(season: Season, scored: pd.DataFrame) -> pd.DataFrame:
    """One row per player and match: minutes and what he did. `scored` comes from value.py."""
    a = scored
    kind, done = a["type"].to_numpy(), (a["result"] == SUCCESS).to_numpy()
    shot, passed = np.isin(kind, SHOTS), np.isin(kind, PASSES)
    carry = kind == T["dribble"]
    to_goal = [
        np.hypot(LENGTH - a[x].to_numpy(), a[y].to_numpy() - WIDTH / 2)
        for x, y in (("x0", "y0"), ("x1", "y1"))
    ]
    nearer = to_goal[0] - to_goal[1]
    # expected assist: the expected goal of the shot that the pass led to
    shots = a.loc[shot, ["game", "action", "xg"]]
    led = a.loc[a["shot"] >= 0, ["game", "shot"]].reset_index()
    led = led.merge(shots, left_on=["game", "shot"], right_on=["game", "action"], how="left")
    xa = pd.Series(led["xg"].to_numpy(), index=led["index"]).reindex(a.index).fillna(0).to_numpy()
    goal = shot & done
    luck = np.where(shot, goal - a["xg"].to_numpy(), 0)
    value = a["value"].to_numpy()
    defence = [T[t] for t in ("tackle", "interception", "clearance", "foul", "keeper_save",
                              "keeper_claim", "keeper_punch", "keeper_pick_up")]  # fmt: skip
    carrying = np.isin(kind, [T["dribble"], T["take_on"], T["bad_touch"], T["non_action"]])
    columns = {
        "goals": goal,
        "assists": a["assist"].to_numpy() == 2,
        "shots": shot,
        "xg": a["xg"].to_numpy(),
        "xa": xa,
        "key_passes": a["assist"].to_numpy() > 0,
        "passes": passed,
        "passes_done": passed & done,
        "forward": passed & done & (nearer >= 10) & (a["x1"].to_numpy() > LENGTH / 2),
        "crosses": np.isin(kind, [T["cross"], T["corner_crossed"], T["freekick_crossed"]]),
        "take_ons": kind == T["take_on"],
        "take_ons_done": (kind == T["take_on"]) & done,
        "carried": np.where(carry, np.clip(nearer, 0, None), 0),
        "tackles": (kind == T["tackle"]) & done,
        "interceptions": kind == T["interception"],
        "clearances": kind == T["clearance"],
        "fouls": kind == T["foul"],
        "losses": kind == T["bad_touch"],
        "box": (a["x0"].to_numpy() > LENGTH - 16.5)
        & (np.abs(a["y0"].to_numpy() - WIDTH / 2) < 20.16),
        "actions": np.ones(len(a)),
        "v_pass": np.where(passed, value, 0),
        "v_carry": np.where(carrying, value, 0),
        "v_defence": np.where(np.isin(kind, defence), value, 0),
        "v_chance": np.where(shot, value - luck, 0),
        "v_finish": luck,
    }
    done_by = pd.DataFrame({k: np.asarray(v, float) for k, v in columns.items()})
    keys = [a["game"].to_numpy(), a["player"].to_numpy()]
    done_by = done_by.groupby(keys).sum()
    done_by.index.names = ["game", "player"]
    s = season.spells.copy()
    s["minutes"] = (s["off"] - s["on"]).clip(lower=0)
    s = s[s["minutes"] > 0].drop_duplicates(["game", "player"])
    s["place"] = s["position"].map(PLACE)
    s = s[["game", "player", "team", "minutes", "starter", "place"]]
    out = s.merge(done_by.reset_index(), on=["game", "player"], how="left").fillna(
        dict.fromkeys(COUNTS, 0.0)
    )
    for name, parts in SUMS.items():
        out[name] = out[parts].sum(axis=1)
    return out.merge(season.games[["game", "league", "date"]], on="game")


def halves(games: pd.DataFrame) -> pd.Series:
    """0 for the first half of a league's matches, 1 for the second, cut at a date."""
    out = pd.Series(1, index=games["game"])
    for _, g in games.groupby("league"):
        cut = g["date"].sort_values().iloc[len(g) // 2]
        out[g.loc[g["date"] < cut, "game"]] = 0
    return out


def _most(m: pd.DataFrame, column: str) -> pd.Series:
    """The value of the column with the most minutes, for every player."""
    t = m.dropna(subset=[column]).groupby(["player", column])["minutes"].sum().reset_index()
    t = t.sort_values(["player", "minutes", column]).drop_duplicates("player", keep="last")
    return t.set_index("player")[column]


def players(m: pd.DataFrame, places: pd.Series | None = None) -> pd.DataFrame:
    """One row per player: minutes, totals, main club, league and position."""
    what = [*COUNTS, *SUMS]
    out = m.groupby("player")[["minutes", *what]].sum()
    out["games"] = m.groupby("player").size()
    out["team"], out["league"] = _most(m, "team"), _most(m, "league")
    out["place"] = _most(m, "place") if places is None else places.reindex(out.index)
    return out


def per_90(p: pd.DataFrame, what: str) -> pd.Series:
    return p[what] / p["minutes"] * 90


# --- where on the pitch: the second provider does not write positions down -----------------------


def _whereabouts(scored: pd.DataFrame) -> pd.DataFrame:
    a = scored[scored["type"].isin(PASSES + SHOTS + [T["dribble"], T["take_on"]])]
    x, wide = a["x0"], (a["y0"] - WIDTH / 2).abs()
    t = pd.DataFrame(
        {
            "player": a["player"],
            "x": x,
            "wide": wide,
            "side": a["y0"] - WIDTH / 2,
            "own": x < LENGTH / 3,
            "last": x > 2 * LENGTH / 3,
            "box": (x > LENGTH - 16.5) & (wide < 20.16),
        }
    )
    g = t.groupby("player")
    out = g[["x", "wide", "own", "last", "box"]].mean()
    out["x_spread"], out["y_spread"] = g["x"].std(), g["side"].std()
    return out.fillna(0)


def _alike(w: pd.DataFrame) -> pd.DataFrame:
    """In standard deviations of the season itself, so that a provider's habits cancel out."""
    return (w - w.mean()) / w.std()


def train_places(scored: pd.DataFrame, p: pd.DataFrame, least: float = 450):
    known = p.index[(p["minutes"] >= least) & p["place"].isin(GROUPS)]
    w = _alike(_whereabouts(scored).loc[known])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(w, p.loc[known, "place"]), w, p.loc[known, "place"]


def find_places(model, scored: pd.DataFrame, keepers: set, minutes: pd.Series) -> pd.Series:
    w = _whereabouts(scored)
    w = w[~w.index.isin(keepers)]
    enough = w.index.intersection(minutes.index[minutes >= 450])
    middle, spread = w.loc[enough].mean(), w.loc[enough].std()
    found = pd.Series(model.predict((w - middle) / spread), index=w.index)
    return pd.concat([found, pd.Series("GK", index=sorted(keepers))])


# --- signal and noise ----------------------------------------------------------------------------


def noise(m: pd.DataFrame, what: str) -> float:
    """How much a number jumps from match to match for one and the same player: the variance per
    minute, in units per 90 minutes squared."""
    rate = m.groupby("player")[what].transform("sum") / m.groupby("player")["minutes"].transform(
        "sum"
    )
    gap = (m[what] - rate * m["minutes"]) ** 2 / m["minutes"]
    free = len(m) - m["player"].nunique()
    return float(gap.sum() / max(free, 1)) * 90**2


def signal(rate: np.ndarray, minutes: np.ndarray, per_minute: float) -> tuple[float, float]:
    """(average, variance between players) after the noise is taken away (DerSimonian-Laird)."""
    if len(rate) < 3:
        return (float(np.average(rate, weights=minutes)) if len(rate) else 0.0), 0.0
    w = minutes / max(per_minute, 1e-12)
    middle = float(np.sum(w * rate) / np.sum(w))
    q = np.sum(w * (rate - middle) ** 2)
    spread = (q - (len(rate) - 1)) / (np.sum(w) - np.sum(w**2) / np.sum(w))
    return middle, float(max(spread, 0))


def learn(m: pd.DataFrame, p: pd.DataFrame, what: list[str], least: float = 90) -> dict:
    """For every number and position: the average, the signal, the noise. Learned on players with
    at least `least` minutes, used for all."""
    out: dict[str, dict] = {}
    for place in GROUPS:
        some = p[(p["place"] == place) & (p["minutes"] >= least)]
        rows = m[m["player"].isin(some.index)]
        for name in what:
            jump = noise(rows, name)
            middle, spread = signal(per_90(some, name).to_numpy(), some["minutes"].to_numpy(), jump)
            out.setdefault(name, {})[place] = {"mean": middle, "signal": spread, "noise": jump}
    return out


def shrink(p: pd.DataFrame, name: str, learned: dict) -> tuple[pd.Series, pd.Series]:
    """(best guess of the true number per 90, its variance): with few minutes close to the average
    of the position, with many close to what was seen."""
    t = pd.DataFrame(learned[name]).T.reindex(p["place"].to_numpy())
    t.index = p.index
    trust = (t["signal"] / (t["signal"] + t["noise"] / p["minutes"])).where(t["signal"] > 0, 0)
    return t["mean"] + trust * (per_90(p, name) - t["mean"]), t["signal"] * (1 - trust)


def scores(p: pd.DataFrame, learned: dict) -> pd.DataFrame:
    """The three scores and, for the third, how sure it is."""
    out = pd.DataFrame(index=p.index)
    out["simple"] = per_90(p, "ga")
    out["expected"], _ = shrink(p, "xgxa", learned)
    parts = {name: shrink(p, name, learned) for name in PARTS}
    out["action"] = sum(v for v, _ in parts.values())
    out["action_variance"] = sum(v for _, v in parts.values())
    for name, (v, _) in parts.items():
        out[f"{name}, pulled"] = v
    # for comparison: the same numbers without pulling, and the simple one with it
    out["simple, pulled"], _ = shrink(p, "ga", learned)
    out["expected, raw"] = per_90(p, "xgxa")
    out["action, raw"] = per_90(p, "value")
    return out


# --- the team and the league around him ----------------------------------------------------------


def team_strength(m: pd.DataFrame, p: pd.DataFrame) -> pd.Series:
    """What the team-mates of a player did per 90 minutes: his team without him."""
    team = m.groupby(["team", "player"])[["value", "minutes"]].sum()
    whole = team.groupby("team").sum()
    own = team.reset_index("team").set_index("team", append=True).swaplevel()
    here = pd.MultiIndex.from_arrays([p["team"], p.index])
    mine = own.reindex(here).fillna(0)
    rest = whole.reindex(p["team"]).to_numpy() - mine.to_numpy()
    return pd.Series(rest[:, 0] / rest[:, 1] * 90, index=p.index)


COUNTRY = {"England": "ENG", "France": "FRA", "Germany": "GER", "Italy": "ITA", "Spain": "ESP"}


def league_strength(text: str) -> dict[str, float]:
    """Goals per match against the average of the five, from four seasons of the Champions League
    (2012 to 2016, before anything that is predicted here)."""
    pattern = r"\((\w{3})\)\s+v .+?\((\w{3})\)\s+(?:\d+-\d+ pen\. )?(\d+)-(\d+)"
    found = [(a, b, int(x) - int(y)) for a, b, x, y in re.findall(pattern, text)]
    names = sorted({c for a, b, _ in found for c in (a, b)})
    x = np.zeros((len(found), len(names) + 1))
    for i, (a, b, _) in enumerate(found):
        x[i, names.index(a)] += 1
        x[i, names.index(b)] -= 1
        x[i, -1] = 1
    y = np.array([d for *_, d in found], float)
    pull = np.eye(len(names) + 1)
    pull[-1, -1] = 0
    b = np.linalg.solve(x.T @ x + pull, x.T @ y)
    ours = {league: b[names.index(c)] for league, c in COUNTRY.items()}
    middle = np.mean(list(ours.values()))
    return {league: float(v - middle) for league, v in ours.items()}


def champions_league() -> str:
    years = ("2012-13", "2013-14", "2014-15", "2015-16")
    base = sources.OPENFOOTBALL + sources.OPENFOOTBALL_VERSION
    return "\n".join(sources.fetch(f"{base}/{y}/cl.txt").decode() for y in years)


# --- a yardstick that belongs to none of the scores ----------------------------------------------


def plus_minus(season: Season, pull: float = 3000.0) -> pd.Series:
    """Goals for minus goals against while he was on the pitch, with team-mates and opponents taken
    into account (ridge regression over the stretches between substitutions and goals)."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve

    a = season.actions
    own = a["result"] == 3
    goal = (a["type"].isin(SHOTS) & (a["result"] == SUCCESS)) | own
    home_of = season.games.set_index("game")["home"]
    g = a.loc[goal, ["game", "minute", "team"]].assign(own=own[goal])
    g["home"] = (g["team"] == g["game"].map(home_of)) ^ g["own"]
    goals = dict(tuple(g.groupby("game")))
    names = np.sort(season.spells["player"].unique())
    place = {p: i for i, p in enumerate(names)}
    rows, columns, signs, results, lengths = [], [], [], [], []
    n = 0
    for game, s in season.spells.groupby("game"):
        cuts = np.unique(np.concatenate([s["on"], s["off"]]).round(3))
        at_home = (s["team"] == home_of[game]).to_numpy()
        on, off = s["on"].to_numpy(), s["off"].to_numpy()
        who = [place[p] for p in s["player"]]
        scored = goals.get(game)
        for start, end in zip(cuts[:-1], cuts[1:], strict=True):
            if end - start < 0.5:
                continue
            middle = (start + end) / 2
            here = np.flatnonzero((on <= middle) & (off >= middle))
            rows += [n] * len(here)
            columns += [who[i] for i in here]
            signs += [1 if at_home[i] else -1 for i in here]
            diff = 0
            if scored is not None:
                t = scored[(scored["minute"] > start) & (scored["minute"] <= end)]
                diff = int(t["home"].sum() - (~t["home"]).sum())
            results.append(diff / (end - start) * 90)
            lengths.append(end - start)
            n += 1
    x = csr_matrix((signs, (rows, columns)), shape=(n, len(names)), dtype=float)
    w = np.array(lengths)
    y = np.array(results) - np.average(results, weights=w)  # the advantage of playing at home
    b = spsolve((x.T @ diags(w) @ x + pull * diags(np.ones(len(names)))).tocsc(), x.T @ (w * y))
    return pd.Series(b, index=names)
