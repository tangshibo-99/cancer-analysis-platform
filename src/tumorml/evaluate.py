"""Binary outcomes are explicit: cancer = 1. No metric direction auto-selection."""

from math import sqrt

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_specificity(y, scores, target):
    """Choose >= cutoff on held-out calibration controls. Conservative at ties."""
    controls = np.sort(np.asarray(scores, dtype=float)[np.asarray(y) == 0])
    if not len(controls) or not 0 < target <= 1 or not np.isfinite(controls).all():
        raise ValueError("Valid target and calibration controls required")
    rank = int(np.ceil(len(controls) * target)) - 1
    return float(np.nextafter(controls[rank], np.inf))


def wilson(k, n):
    if not n:
        return None, None
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return max(0, center - radius), min(1, center + radius)


def discrimination(y, scores):
    y = np.asarray(y)
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid outcomes or scores")
    if len(np.unique(y)) != 2:
        return {"auroc": None, "ap": None}
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "ap": float(average_precision_score(y, scores)),
    }


def evaluate(y, scores, cutoff):
    res = discrimination(y, scores)
    y, positive = np.asarray(y) == 1, np.asarray(scores) >= cutoff
    for key, mask in {
        "tp": y & positive,
        "tn": ~y & ~positive,
        "fp": ~y & positive,
        "fn": y & ~positive,
    }.items():
        res[key] = int(mask.sum())
    for metric, k, n in [
        ("sensitivity", res["tp"], int(y.sum())),
        ("specificity", res["tn"], int((~y).sum())),
    ]:
        res[metric] = k / n if n else None
        res[metric + "_lo"], res[metric + "_hi"] = wilson(k, n)
    return res


def case_rates(meta, positive):
    cases = meta.assign(detected=positive).query("cancer == 1")
    results = []
    for key in ["type", "stage"]:
        for value, group in cases.groupby(key):
            n, k = len(group), int(group.detected.sum())
            lo, hi = wilson(k, n)
            results.append(
                dict(
                    group=key,
                    value=value,
                    n=n,
                    detected=k,
                    missed=n - k,
                    rate=k / n,
                    lo=lo,
                    hi=hi,
                )
            )
    return pd.DataFrame(results)


def paired_intervals(y, scores, seed, n_boot=1000):
    """Stratified patient bootstrap on a fixed set of held-out predictions."""
    rng = np.random.default_rng(seed)
    case, control = [np.flatnonzero(np.asarray(y) == v) for v in [1, 0]]
    comparisons = {
        "tree4": None,
        "tree6": None,
        "tree6_minus_age_sex": ("tree6", "age_sex"),
        "tree6_minus_tree4": ("tree6", "tree4"),
    }

    def compute(a, b):
        result = {}
        for name in ("tree4", "tree6", "age_sex"):
            pos, neg = scores[name][a], np.sort(scores[name][b])
            # Mann-Whitney with half-credit for ties.
            result[name] = float(
                (
                    np.searchsorted(neg, pos, "left")
                    + np.searchsorted(neg, pos, "right")
                ).mean()
                / (2 * len(neg))
            )
        return [
            result[pair[0]] - result[pair[1]] if pair else result[key]
            for key, pair in comparisons.items()
        ]

    estimates = compute(case, control)
    draws = [
        compute(rng.choice(case, len(case)), rng.choice(control, len(control)))
        for _ in range(n_boot)
    ]
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(metric=list(comparisons), estimate=estimates, lo=lo, hi=hi)
    )
