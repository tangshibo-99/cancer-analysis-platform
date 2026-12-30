"""Local, CPU-only phase II models and additive feature contributions."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.special import expit

TREES = ("XGBoost", "LightGBM", "CatBoost")
METHODS = TREES + ("TabPFN",)
WEIGHTS = Path("data/tabpfn-v2.ckpt")
URL = (
    "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/"
    "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"
)
DIGEST = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"


def check_weights(download=False, path=WEIGHTS):
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(URL, timeout=120) as response:
            raw = response.read(31_000_000)
    else:
        raise FileNotFoundError(
            f"Missing {path}. See the model license and --download."
        )
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected TabPFN checkpoint checksum")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(raw)


def estimator(name, seed):
    common = dict(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            **common, n_jobs=1, min_child_weight=4, reg_lambda=3, tree_method="hist"
        )
    if name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            **common,
            num_leaves=7,
            min_child_samples=18,
            reg_lambda=3,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    if name == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            **common,
            l2_leaf_reg=3,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    if name == "TabPFN":
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(
            n_estimators=2,
            device="cpu",
            model_path=str(WEIGHTS),
            random_state=seed,
            n_jobs=1,
        )
    raise ValueError(name)


def probability(model, x):
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected target encoding")
    prob = np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)
    if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
        raise ValueError("Invalid predictions")
    return prob


def tree_shap(name, model, x):
    """Exact native TreeSHAP on raw margin. Last column is the expected value."""
    if name == "XGBoost":
        from xgboost import DMatrix

        values = model.get_booster().predict(DMatrix(x), pred_contribs=True)
    elif name == "LightGBM":
        values = model.booster_.predict(x, pred_contrib=True)
    elif name == "CatBoost":
        from catboost import Pool

        values = model.get_feature_importance(
            Pool(x), type="ShapValues", thread_count=1
        )
    else:
        raise ValueError(name)
    np.testing.assert_allclose(
        expit(values.sum(axis=1)), probability(model, x), atol=2e-6
    )
    return pd.DataFrame(values, index=x.index, columns=[*x.columns, "base"])


def tabpfn_shap(model, controls, cases):
    return exact_shap(model, controls, cases)


def exact_shap(model, controls, cases):
    """Exact single-reference SHAP, in probability units, for small panels.

    Batch masked inputs across subjects. Each coalition compares the same
    reference (training-control medians) to the observed features of one case.
    """
    from math import comb

    d = cases.shape[1]
    if not 1 <= d <= 11 or not controls.columns.equals(cases.columns) or controls.empty:
        raise ValueError("Expected matched controls and cases with 1 to 11 markers")
    # Row s of mask represents the subset encoded by the bits of s.
    bits = 1 << np.arange(d)
    mask = (np.arange(1 << d)[:, None] & bits) != 0
    background = controls.median().to_numpy()
    masked = np.where(mask, cases.to_numpy()[:, None, :], background)
    unique, inverse = np.unique(masked.reshape(-1, d), axis=0, return_inverse=True)
    inputs = pd.DataFrame(unique, columns=cases.columns)
    scores = np.concatenate(
        [
            probability(model, inputs.iloc[i : i + 256])
            for i in range(0, len(inputs), 256)
        ]
    )
    game = scores[inverse].reshape(len(cases), -1)
    np.testing.assert_allclose(game[:, -1], probability(model, cases), atol=2e-5)
    weights = np.array([1 / (d * comb(d - 1, k)) for k in range(d)])
    result = pd.DataFrame(index=cases.index)
    for j, marker in enumerate(cases.columns):
        without = np.flatnonzero(~mask[:, j])
        differences = game[:, without + bits[j]] - game[:, without]
        result[marker] = (differences * weights[mask[without].sum(axis=1)]).sum(axis=1)
    result["base"] = game[:, 0]
    np.testing.assert_allclose(result.sum(axis=1), game[:, -1], atol=1e-10)
    return result
