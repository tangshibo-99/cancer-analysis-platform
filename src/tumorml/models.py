"""Explicit model inputs, train-only transformations and fixed study comparisons."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from .data import DEMOGRAPHICS, EXTENDED, MARKERS, marker_values

PRIMARY = "tree4"
# Each entry is pre-specified. No choice is made using held-out scores.
MODELS = {
    **{m: ("single", (m,)) for m in MARKERS},
    "age_sex": ("tree", DEMOGRAPHICS),
    "logistic4": ("linear", MARKERS),
    "spline4": ("spline", MARKERS),
    PRIMARY: ("tree", MARKERS),
    "tree6": ("tree", MARKERS + DEMOGRAPHICS),
    "limits_as_values": ("stress", MARKERS),
}
EXPLAIN = (PRIMARY, "tree6", "limits_as_values")


def columns(features):
    return [EXTENDED[m][0] if m in EXTENDED else m for m in features]


class AssayTransform(TransformerMixin, BaseEstimator):
    """Collapse censored values to shared fold-specific boundaries, including ties."""

    def __init__(self, features=MARKERS, stress=False):
        self.features = features
        self.stress = stress

    def _parse(self, x):
        if not isinstance(x, pd.DataFrame) or not x.columns.is_unique:
            raise ValueError("Expected a DataFrame with unique columns")
        if not set(self.features) <= set(tuple(EXTENDED) + DEMOGRAPHICS):
            raise ValueError("Feature is not on the allowlist")
        if set(x.columns) != set(columns(self.features)):
            raise ValueError(
                f"Input schema mismatch. Required: {columns(self.features)}"
            )
        values = pd.DataFrame(index=x.index)
        flags = {}
        for m in self.features:
            if m in EXTENDED:
                key, scale = EXTENDED[m]
                values[m], flags[m] = marker_values(x[key], scale)
            else:
                v = pd.to_numeric(x[m])
                valid = v.between(0, 120) if m == "age" else v.isin([0, 1])
                if v.isna().any() or not valid.all():
                    raise ValueError(f"Invalid {m}")
                values[m] = v
        return values, flags

    def fit(self, x, y=None):
        values, flags = self._parse(x)
        self.bounds_ = {}
        for name, status in flags.items():
            v = values[name]
            observed = v[status == 0]
            if observed.empty:
                raise ValueError(f"No uncensored training measurements for {name}")
            # If a limit is absent in training, use the training observed extreme.
            low = v[status == 1].max() if (status == 1).any() else observed.min()
            high = v[status == 2].min() if (status == 2).any() else observed.max()
            if low >= high:
                raise ValueError(f"No common training range for {name}")
            self.bounds_[name] = [float(low), float(high)]
        return self

    def concentrations(self, x):
        values, flags = self._parse(x)
        if not self.stress:
            for name, status in flags.items():
                low, high = self.bounds_[name]
                values[name] = (
                    values[name]
                    .clip(low, high)
                    .mask(status == 1, low)
                    .mask(status == 2, high)
                )
        return values

    def transform(self, x):
        values = self.concentrations(x)
        for name in self.bounds_:
            values[name] = np.log(values[name])
        return values


def fit_model(name, x, y, seed):
    kind, features = MODELS[name]
    x = x[columns(features)]
    steps = [("assay", AssayTransform(features, stress=kind == "stress"))]
    if kind == "single":
        return Pipeline(steps).fit(x, y)
    if kind in ("tree", "stress"):
        steps.append(
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=2,
                    min_samples_leaf=20,
                    random_state=seed,
                ),
            )
        )
        return Pipeline(steps).fit(x, y)
    if kind == "spline":
        steps.append(
            ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False))
        )
    steps += [
        ("scale", StandardScaler()),
        ("sparse", FunctionTransformer(csr_matrix)),
        (
            "model",
            LogisticRegression(solver="liblinear", max_iter=1500, random_state=seed),
        ),
    ]
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    search = GridSearchCV(
        Pipeline(steps),
        {"model__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="roc_auc",
        cv=inner,
        error_score="raise",
        n_jobs=1,
    )
    return search.fit(x, y).best_estimator_


def score(model, x):
    adapter = model.named_steps["assay"]
    subset = x[columns(adapter.features)]
    if "model" not in model.named_steps:
        result = adapter.concentrations(subset).iloc[:, 0].to_numpy()
    else:
        (pos,) = np.flatnonzero(model.classes_ == 1)
        result = model.predict_proba(subset)[:, pos]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite score")
    return result
