"""The measures, each in a few lines, with the interval that belongs to it."""

import numpy as np
from scipy.stats import rankdata

EPS = 1e-9


def auc(y, p) -> float:
    y = np.asarray(y, bool)
    n = y.sum()
    if n == 0 or n == len(y):
        return float("nan")
    return float((rankdata(p)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def log_loss(y, p) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(-np.mean(np.where(np.asarray(y, bool), np.log(p), np.log(1 - p))))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(y, p, bins: int = 10) -> float:
    """Mean gap between the probability and what happened, over groups of equal size."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(abs(y[g].mean() - p[g].mean()) * len(g) for g in groups if len(g)) / len(y))


def spearman(a, b) -> float:
    a, b = rankdata(a), rankdata(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def within(values, groups) -> np.ndarray:
    """Rank within the group, from 0 to 1: a defender is compared with defenders."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    out = np.empty(len(values))
    for g in np.unique(groups):
        m = groups == g
        out[m] = (rankdata(values[m]) - 0.5) / m.sum()
    return out


def psi(expected, found, bins: int = 10) -> float:
    """Population stability index; over 0.25 is by custom called a large shift."""
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(cuts, expected), minlength=len(cuts) + 1) / len(expected)
    b = np.bincount(np.searchsorted(cuts, found), minlength=len(cuts) + 1) / len(found)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def interval(draws) -> dict:
    draws = np.asarray(draws, float)
    draws = draws[~np.isnan(draws)]
    if not len(draws):
        return {"low": None, "high": None}
    return {"low": float(np.quantile(draws, 0.025)), "high": float(np.quantile(draws, 0.975))}


def bootstrap(measure, n: int, times: int = 2000, seed: int = 0) -> dict:
    """measure(rows) -> number or dict of numbers, over players drawn again and again."""
    r = np.random.default_rng(seed)
    draws = [measure(r.integers(0, n, n)) for _ in range(times)]
    if isinstance(draws[0], dict):
        full = measure(np.arange(n))
        return {k: {"value": full[k]} | interval([d[k] for d in draws]) for k in full}
    return {"value": measure(np.arange(n))} | interval(draws)
