"""Small statistics helpers: Wilson intervals and cluster bootstraps."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def boot_mean(values, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval of independent values (one value per question)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return (float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def cluster_boot(df: pd.DataFrame, cluster: str, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """stat(df) -> float; resample whole clusters (questions) with replacement."""
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    point = stat(df)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        b = pd.concat([groups[keys[i]] for i in pick], ignore_index=True)
        val = stat(b)
        if val is not None and not np.isnan(val):
            boots.append(val)
    if not boots:
        return (point, np.nan, np.nan)
    return (float(point), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def fmt_ci(t: tuple[float, float, float], d: int = 2) -> str:
    m, lo, hi = t
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def ols_cluster(df: pd.DataFrame, y: str, terms: list[str], cats: tuple[str, ...] = (), groups: str = "uid") -> dict:
    """OLS with cluster-robust (CR1) standard errors, clustered by `groups` (questions).

    terms: numeric columns (precompute interactions as columns). cats: categorical columns, entered as
    dummies (first level dropped). Returns {term: dict(coef, se, low, high, p)} for the numeric terms.
    """
    from math import erfc, sqrt
    d = df.dropna(subset=[y, *terms, *cats])
    X = [np.ones(len(d))] + [d[t].astype(float).to_numpy() for t in terms]
    for c in cats:
        for lvl in sorted(d[c].unique())[1:]:
            X.append((d[c] == lvl).astype(float).to_numpy())
    X = np.column_stack(X)
    Y = d[y].astype(float).to_numpy()
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    u = Y - X @ beta
    g = pd.factorize(d[groups])[0]
    G, (N, K) = g.max() + 1, X.shape
    meat = np.zeros((K, K))
    for k in range(G):
        s = X[g == k].T @ u[g == k]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1)) * ((N - 1) / max(N - K, 1))
    out = {}
    for i, t in enumerate(terms, start=1):
        se = float(np.sqrt(max(V[i, i], 0)))
        z = beta[i] / se if se > 0 else np.nan
        out[t] = dict(coef=float(beta[i]), se=se, low=float(beta[i] - 1.96 * se), high=float(beta[i] + 1.96 * se),
                      p=float(erfc(abs(z) / sqrt(2))) if se > 0 else np.nan)
    return out
