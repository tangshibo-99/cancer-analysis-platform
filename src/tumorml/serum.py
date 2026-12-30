"""Post hoc serum-only comparison with nested batch splits."""

import numpy as np
import pandas as pd

from .early_models import probability
from .evaluate import threshold_at_specificity

THREE = ("CA19-9", "CA15-3", "HGF")
SERUM_PANELS = {
    "three": THREE,
    "four_CEA": (*THREE, "CEA"),
    "five_betaHCG": (*THREE, "CEA", "betaHCG"),
}


def upper_cut(scores, target):
    """Conservative order statistic, strict above the selected control score."""
    values = np.asarray(scores, dtype=float)
    if not values.size or not np.isfinite(values).all() or not 0 < target <= 1:
        raise ValueError("Invalid control scores or target")
    rank = int(np.ceil((values.size + 1) * target))
    return (
        np.inf
        if rank > values.size
        else np.nextafter(np.sort(values)[rank - 1], np.inf)
    )


def nested_predictions(data, features, targets, *, hgf_tail=False):
    from .hospital import PositiveLogit

    raw = data[list(features)]
    if not np.isfinite(raw).all().all() or (raw < 0).any().any():
        raise ValueError("Incomplete or negative measurements")
    x = np.log1p(raw)
    y = data.stage.ne("control").astype(int)
    weights = pd.Series(np.where(data.stage == "I", 2.0, 1.0), index=data.index)

    def predict(train, test):
        design = x
        if hgf_tail:
            floor = x.loc[train & y.eq(0), "HGF"].quantile(0.90)
            design = x.assign(HGF=x.HGF.clip(lower=floor))
        model = PositiveLogit().fit(
            design.loc[train], y.loc[train], weights.loc[train].to_numpy()
        )
        return probability(model, design.loc[test])

    scores = pd.Series(index=data.index, dtype=float)
    decision = {
        (mode, t): pd.Series(index=data.index, dtype="boolean")
        for mode in ("serum", "serum_conservative")
        for t in targets
    }
    for batch in sorted(data.batch.unique()):
        outer = data.batch.eq(batch)
        scores.loc[outer] = predict(~outer, outer)
        controls = []
        for other in sorted(data.loc[~outer, "batch"].unique()):
            inner = data.batch.eq(other)
            controls.extend(predict(~(outer | inner), inner & y.eq(0)))
        if len(controls) != int((~outer & y.eq(0)).sum()):
            raise ValueError("Incomplete calibration control predictions")
        for t in targets:
            cut = threshold_at_specificity(np.zeros(len(controls)), controls, float(t))
            decision["serum", t].loc[outer] = scores.loc[outer] >= cut
            decision["serum_conservative", t].loc[outer] = scores.loc[
                outer
            ] >= upper_cut(controls, float(t))
    if scores.isna().any() or any(s.isna().any() for s in decision.values()):
        raise ValueError("Incomplete serum predictions")
    return scores, decision
