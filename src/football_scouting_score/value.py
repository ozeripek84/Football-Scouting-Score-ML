"""What was an action worth? Two models, both trained on actions and neither told who the player is.

Expected goals   the chance that a shot from there goes in (logistic regression)
Action value     how much an action changed the chance to score, and to concede, within the next ten
                 actions (Decroos et al., 2019, "VAEP"; gradient boosting)

Every match is scored by a model that has not seen that match.
"""

import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .actions import LENGTH, OWN_GOAL, SHOTS, SUCCESS, WIDTH, T

NEXT = 10  # actions
FOLDS = 4
THREADS = int(os.environ.get("THREADS", "2"))
HEAD = (1, 3)  # head, head/other
PENALTY = 0.7925  # the published share of penalties that go in (socceraction)
SETTINGS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,
    "colsample_bytree": 0.7,
    "subsample": 0.8,
    "subsample_freq": 1,
}


def _goal(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the middle of the goal, and the angle under which the goal is seen."""
    dx, dy = LENGTH - np.asarray(x, float), np.asarray(y, float) - WIDTH / 2
    distance = np.hypot(dx, dy)
    half = 7.32 / 2
    angle = np.arctan2(7.32 * dx, dx**2 + dy**2 - half**2)
    return distance, np.where(angle < 0, angle + np.pi, angle)


def shot_table(actions: pd.DataFrame) -> pd.DataFrame:
    """The shots without penalties, with inputs that both providers write down."""
    s = actions[actions["type"].isin(SHOTS) & (actions["type"] != T["shot_penalty"])]
    distance, angle = _goal(s["x0"], s["y0"])
    head = s["body"].isin(HEAD).to_numpy(float)
    kick = (s["type"] == T["shot_freekick"]).to_numpy(float)
    return pd.DataFrame(
        {
            "distance": distance,
            "log_distance": np.log(distance + 1),
            "angle": angle,
            "head": head,
            "head_distance": head * distance,
            "freekick": kick,
        },
        index=s.index,
    )


def train_xg(actions: pd.DataFrame):
    x = shot_table(actions)
    y = actions.loc[x.index, "result"] == SUCCESS
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)


def xg(model, actions: pd.DataFrame) -> np.ndarray:
    """One number for every action: 0 unless it is a shot."""
    out = np.zeros(len(actions), dtype="float32")
    x = shot_table(actions)
    if len(x):
        out[actions.index.get_indexer(x.index)] = model.predict_proba(x)[:, 1]
    out[(actions["type"] == T["shot_penalty"]).to_numpy()] = PENALTY
    return out


def _before(actions: pd.DataFrame, k: int) -> np.ndarray:
    """The row k actions earlier in the same match, or the first one of the match."""
    place = actions.groupby("game", sort=False).cumcount().to_numpy()
    return np.arange(len(actions)) - np.minimum(place, k)


def goals(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(the acting team scored with this action, the acting team put it into its own goal)"""
    shot = actions["type"].isin(SHOTS).to_numpy() & (actions["result"] == SUCCESS).to_numpy()
    return shot, (actions["result"] == OWN_GOAL).to_numpy()


def state(actions: pd.DataFrame) -> pd.DataFrame:
    """What the model sees: this action, the two before it, the score and the time. `actions` has
    to be sorted by match and action."""
    a = {c: actions[c].to_numpy() for c in ("type", "result", "body", "x0", "y0", "x1", "y1")}
    team, minute = actions["team"].to_numpy(), actions["minute"].to_numpy()
    out = {}
    for k in range(3):
        row = _before(actions, k)
        other = team[row] != team
        for c in ("type", "result", "body"):
            out[f"{c}_{k}"] = a[c][row].astype("float32")
        for c, size in (("x0", LENGTH), ("y0", WIDTH), ("x1", LENGTH), ("y1", WIDTH)):
            v = a[c][row]
            out[f"{c}_{k}"] = np.where(other, size - v, v).astype("float32")
        if k:
            out[f"same_team_{k}"] = (~other).astype("float32")
            out[f"seconds_{k}"] = ((minute - minute[row]) * 60).astype("float32")
        else:
            for end in "01":
                d, w = _goal(out[f"x{end}_0"], out[f"y{end}_0"])
                out[f"distance{end}"], out[f"angle{end}"] = d.astype("float32"), w.astype("float32")
            out["dx"], out["dy"] = out["x1_0"] - out["x0_0"], out["y1_0"] - out["y0_0"]
    shot, own = goals(actions)
    home = actions.groupby("game", sort=False)["team"].transform("first").to_numpy() == team
    for_home = (shot & home) | (own & ~home)
    for_away = (shot & ~home) | (own & home)
    game = actions["game"].to_numpy()
    before = []
    for g in (for_home, for_away):
        total = pd.Series(g.astype("float32")).groupby(game, sort=False).cumsum().to_numpy()
        before.append(total - g)
    lead = before[0] - before[1]
    out["lead"] = np.where(home, lead, -lead).astype("float32")
    out["minute"] = minute.astype("float32")
    return pd.DataFrame(out, index=actions.index)


def labels(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Does the acting team score, does it concede, with this action or within the next ones?"""
    shot, own = goals(actions)
    team, game = actions["team"].to_numpy(), actions["game"].to_numpy()
    n = len(actions)
    scores, concedes = np.zeros(n, bool), np.zeros(n, bool)
    for k in range(NEXT):
        now, later = np.arange(n - k), np.arange(k, n)
        same_game = game[now] == game[later]
        same_team = team[now] == team[later]
        scores[now] |= same_game & ((shot[later] & same_team) | (own[later] & ~same_team))
        concedes[now] |= same_game & ((shot[later] & ~same_team) | (own[later] & same_team))
    return scores, concedes


def train_value(x: pd.DataFrame, y: np.ndarray, settings: dict | None = None, seed: int = 0):
    model = lgb.LGBMClassifier(
        **(SETTINGS | (settings or {})), n_jobs=THREADS, random_state=seed, verbose=-1
    )
    return model.fit(x, y)


def worth(actions: pd.DataFrame, p_score: np.ndarray, p_concede: np.ndarray) -> np.ndarray:
    """The change in (chance to score - chance to concede). The rules are those of the paper: a
    chance that is older than ten seconds or was ended by a goal starts again at zero."""
    row = _before(actions, 1)
    team, seconds = actions["team"].to_numpy(), actions["minute"].to_numpy() * 60
    same = team[row] == team
    before = np.where(same, p_score[row], p_concede[row])
    against = np.where(same, p_concede[row], p_score[row])
    shot, own = goals(actions)
    fresh = (np.abs(seconds - seconds[row]) > 10) | shot[row] | own[row]
    fresh |= row == np.arange(len(actions))
    before, against = np.where(fresh, 0, before), np.where(fresh, 0, against)
    kind = actions["type"].to_numpy()
    before = np.where(kind == T["shot_penalty"], PENALTY, before)
    before = np.where(np.isin(kind, [T["corner_crossed"], T["corner_short"]]), 0.0465, before)
    return ((p_score - before) - (p_concede - against)).astype("float32")


def fold_of(games, folds: int = FOLDS, seed: int = 0) -> np.ndarray:
    unique = np.unique(games)
    order = np.random.default_rng(seed).permutation(len(unique))
    return pd.Series(order % folds, index=unique).loc[np.asarray(games)].to_numpy()


def score_season(
    actions: pd.DataFrame,
    settings: dict | None = None,
    folds: int = FOLDS,
    shuffled: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """xg and value for every action, each match by a model that has not seen it.
    `shuffled`: a control, the labels are dealt out at random with this seed."""
    actions = actions.sort_values(["game", "action"]).reset_index(drop=True)
    start = time.perf_counter()
    x = state(actions)
    y_score, y_concede = labels(actions)
    if shuffled is not None:
        order = np.random.default_rng(shuffled).permutation(len(actions))
        y_score, y_concede = y_score[order], y_concede[order]
    fold = fold_of(actions["game"], folds)
    p_score, p_concede = np.zeros(len(actions)), np.zeros(len(actions))
    expected = np.zeros(len(actions), dtype="float32")
    for f in range(folds):
        train, test = fold != f, fold == f
        for y, p in ((y_score, p_score), (y_concede, p_concede)):
            p[test] = train_value(x[train], y[train], settings).predict_proba(x[test])[:, 1]
        expected[test] = xg(train_xg(actions[train]), actions[test])
    out = actions.drop(columns=["publisher_xg"]).assign(
        xg=expected, value=worth(actions, p_score, p_concede)
    )
    truth_score, truth_concede = labels(actions)
    about = {
        "actions": len(actions),
        "seconds": time.perf_counter() - start,
        "score": _quality(truth_score, p_score),
        "concede": _quality(truth_concede, p_concede),
    }
    return out, about


def _quality(y: np.ndarray, p: np.ndarray) -> dict:
    from .metrics import auc, ece, log_loss

    base = log_loss(y, np.full(len(y), y.mean()))
    return {
        "share": float(y.mean()),
        "auc": auc(y, p),
        "log loss": log_loss(y, p),
        "log loss, always the mean": base,
        "ece": ece(y, p),
    }
