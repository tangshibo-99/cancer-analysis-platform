"""TreeSHAP for a specific fitted fold. Units: raw margin, not risk percentage."""

import numpy as np
import pandas as pd
import shap
from scipy.special import expit

from .models import columns


def explain(pipeline, inputs, scores):
    adapter, tree = pipeline["assay"], pipeline["model"]
    x = inputs[columns(adapter.features)]
    z = adapter.transform(x)
    output = shap.TreeExplainer(
        tree, feature_perturbation="tree_path_dependent", model_output="raw"
    )(z, check_additivity=True)
    values = output.values
    baseline = output.base_values.reshape(-1)
    margin = baseline + values.sum(axis=1)
    if not np.isfinite(margin).all():
        raise ValueError("SHAP reconstruction failed")
    np.testing.assert_allclose(margin, tree.decision_function(z), atol=1e-7, rtol=0)
    np.testing.assert_allclose(expit(margin), scores, atol=1e-7, rtol=0)
    frame = pd.DataFrame(
        {
            "base": baseline,
            "margin": margin,
            "score": scores,
            "error": np.abs(expit(margin) - scores),
        },
        index=x.index,
    )
    for m, flag in adapter._parse(x)[1].items():
        frame["flag_" + m] = flag
    return pd.concat(
        [
            frame,
            adapter.concentrations(x).add_prefix("value_"),
            pd.DataFrame(values, index=x.index, columns=z.columns).add_prefix("phi_"),
        ],
        axis=1,
    )


def importance(frame):
    phi = frame.filter(regex="^phi_").abs().rename(columns=lambda c: c[4:])
    by_fold = phi.groupby(frame.fold).mean()
    rank = by_fold.rank(axis=1, ascending=False, method="min")
    return pd.DataFrame(
        {"mean_abs": phi.mean(), "best_rank": rank.min(), "worst_rank": rank.max()}
    ).sort_values("mean_abs", ascending=False)
