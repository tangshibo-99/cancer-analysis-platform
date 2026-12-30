"""Stage-specific summaries. Retrospective ROC cutoffs are never exported."""

import numpy as np
import pandas as pd

from .evaluate import threshold_at_specificity, wilson
from .models import PRIMARY


def counts(positive, reference, mask, prefix):
    n = int(mask.sum())
    k = int((positive & mask).sum())
    gain = int((positive & ~reference & mask).sum())
    loss = int((reference & ~positive & mask).sum())
    lo, hi = wilson(k, n)
    return {
        prefix + "_" + name: val
        for name, val in dict(
            k=k,
            n=n,
            rate=k / n,
            lo=lo,
            hi=hi,
            gain=gain,
            loss=loss,
            delta=(gain - loss) / n,
        ).items()
    }


def summarize(meta, scores, cuts):
    if not scores.index.equals(meta.index) or not np.isfinite(scores).all().all():
        raise ValueError("Missing or misaligned test scores")
    if (
        set(meta.stage) != {"NA", "I", "II"}
        or not (meta.stage.ne("NA") == meta.cancer).all()
    ):
        raise ValueError("Expected controls and both early stages")
    neg = meta.cancer.eq(0)
    groups = {"I": meta.stage.eq("I"), "II": meta.stage.eq("II"), "early": ~neg}
    rng = np.random.default_rng(1234)
    draws = {
        s: rng.integers(0, int(groups[s].sum()), size=(5000, int(groups[s].sum())))
        for s in ("I", "II")
    }
    rows = []
    for key in cuts[PRIMARY]:
        target = float(key)
        for mode in ("locked", "roc"):
            thresholds = {
                m: cuts[m][key]
                if mode == "locked"
                else threshold_at_specificity(meta.cancer, scores[m], target)
                for m in scores
            }
            positive = scores.astype(float).ge(pd.Series(thresholds), axis="columns")
            for model in scores:
                pred = positive[model]
                ref = positive[PRIMARY]
                fp = int(pred[neg].sum())
                n = int(neg.sum())
                lo, hi = wilson(n - fp, n)
                row = dict(
                    mode=mode,
                    target=target,
                    model=model,
                    fp=fp,
                    controls=n,
                    specificity=1 - fp / n,
                    spec_lo=lo,
                    spec_hi=hi,
                )
                for group, mask in groups.items():
                    row.update(counts(pred, ref, mask, group))
                if mode == "locked":
                    # Resample the same patients for both classifiers within each stage.
                    diff = pred.astype(int) - ref.astype(int)
                    paired = [
                        diff[groups[s]].to_numpy()[indices]
                        for s, indices in draws.items()
                    ]
                    for group, arr in zip(groups, [*paired, np.column_stack(paired)]):
                        row[group + "_delta_lo"], row[group + "_delta_hi"] = (
                            np.quantile(arr.mean(axis=1), [0.025, 0.975])
                        )
                rows.append(row)
    return pd.DataFrame(rows)
