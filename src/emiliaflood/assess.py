"""Accuracy assessment and area estimation from a stratified random sample.

Follows the good-practice framework of Olofsson et al. (2014, RSE 148) with
the general estimators of Stehman (2014, IJRS 35), which stay valid when the
sampling strata are *not* the classes of the map being assessed. Here the strata
come from agreement between the methods, so one sample can assess all of them.

For a map class k, with sample units u in stratum h (N_h pixels, n_h samples):

    user's accuracy     UA = sum_h N_h mean(y_u) / sum_h N_h mean(x_u),  y = [map=k and ref=k], x = [map=k]
    producer's accuracy PA = same ratio with x = [ref=k]
    overall accuracy    OA = sum_h (N_h/N) mean([map = ref])
    reference area      A_k = N * sum_h (N_h/N) mean([ref=k]) * pixel area

with variances from the stratified ratio-estimator formula.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def strata_from_maps(maps: dict[str, np.ndarray], valid: np.ndarray) -> np.ndarray:
    """0 = no_flood (no method says flood), 1 = all_flood (every method), 2 = disagree, -1 = invalid."""
    stack = np.stack([maps[k] for k in maps])
    n_true = stack.sum(axis=0)
    s = np.full(valid.shape, -1, np.int8)
    s[valid & (n_true == 0)] = 0
    s[valid & (n_true == len(maps))] = 1
    s[valid & (n_true > 0) & (n_true < len(maps))] = 2
    return s


STRATUM_NAMES = {0: "no_flood", 1: "all_flood", 2: "disagree"}


def draw_sample(strata: np.ndarray, n_per: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for code, name in STRATUM_NAMES.items():
        cand = np.flatnonzero(strata.ravel() == code)
        pick = rng.choice(cand, size=min(n_per[name], len(cand)), replace=False)
        r, c = np.unravel_index(pick, strata.shape)
        rows += [{"stratum": name, "row": int(a), "col": int(b)} for a, b in zip(r, c)]
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)   # blind order
    df.insert(0, "point_id", [f"P{i:03d}" for i in range(len(df))])
    return df


def stratum_sizes(strata: np.ndarray) -> dict:
    return {name: int((strata == code).sum()) for code, name in STRATUM_NAMES.items()}


def _ratio(df, Nh, y, x):
    """Stratified ratio estimator R = Y/X and its standard error."""
    Y = X = 0.0
    parts = []
    for h, g in df.groupby("stratum"):
        N, n = Nh[h], len(g)
        yh, xh = y[g.index].astype(float), x[g.index].astype(float)
        Y += N * yh.mean()
        X += N * xh.mean()
        parts.append((N, n, yh, xh))
    if X == 0:
        return np.nan, np.nan
    R = Y / X
    var = 0.0
    for N, n, yh, xh in parts:
        if n < 2:
            continue
        s2y, s2x = yh.var(ddof=1), xh.var(ddof=1)
        sxy = np.cov(yh, xh, ddof=1)[0, 1]
        var += N**2 * (1 - n / N) * (s2y + R**2 * s2x - 2 * R * sxy) / n
    return float(R), float(np.sqrt(var) / X)


def _mean(df, Nh, y):
    N = sum(Nh.values())
    est = var = 0.0
    for h, g in df.groupby("stratum"):
        W, n = Nh[h] / N, len(g)
        yh = y[g.index].astype(float)
        est += W * yh.mean()
        if n > 1:
            var += W**2 * (1 - n / Nh[h]) * yh.var(ddof=1) / n
    return float(est), float(np.sqrt(var))


def evaluate(sample: pd.DataFrame, map_cols: list[str], Nh: dict, pixel_area_km2: float) -> pd.DataFrame:
    ref = sample["ref_flood"].astype(bool)
    N = sum(Nh.values())
    rows = []
    area, area_se = _mean(sample, Nh, ref)
    for m in map_cols:
        mp = sample[m].astype(bool)
        oa, oa_se = _mean(sample, Nh, mp == ref)
        ua, ua_se = _ratio(sample, Nh, mp & ref, mp)
        pa, pa_se = _ratio(sample, Nh, mp & ref, ref)
        f1 = 2 * ua * pa / (ua + pa) if (ua + pa) > 0 else np.nan
        mapped_km2 = float(sum(Nh[h] * sample.loc[sample.stratum == h, m].mean() for h in Nh)) * pixel_area_km2
        rows.append({"method": m, "overall_accuracy": oa, "oa_se": oa_se, "users_accuracy": ua, "ua_se": ua_se,
                     "producers_accuracy": pa, "pa_se": pa_se, "f1": f1, "mapped_flood_km2": mapped_km2})
    out = pd.DataFrame(rows)
    out.attrs["reference_flood_km2"] = area * N * pixel_area_km2
    out.attrs["reference_flood_km2_ci95"] = 1.96 * area_se * N * pixel_area_km2
    return out
