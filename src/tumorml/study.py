"""Locked four-marker tree, comparators and a separate measurement-limit stress test."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import MARKERS, SHA256, URL
from .evaluate import (
    case_rates,
    discrimination,
    evaluate,
    paired_intervals,
    threshold_at_specificity,
)
from .explain import explain, importance
from .models import EXPLAIN, MODELS, PRIMARY, columns, fit_model, score

TARGET = 0.95
FOLDS = 5


def plan(meta, seed):
    if not meta.index.is_unique:
        raise ValueError("Duplicate patient keys")
    strata = meta["stage"]
    dev, test = train_test_split(
        meta.index, test_size=0.25, random_state=seed, stratify=strata
    )
    train, threshold = train_test_split(
        dev, test_size=0.25, random_state=seed + 1, stratify=strata.loc[dev]
    )
    parts = pd.DataFrame(index=meta.index)
    parts["set"] = "train"
    parts.loc[test, "set"] = "test"
    parts.loc[threshold, "set"] = "threshold"
    parts["fold"] = -1
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for fold, (_, val) in enumerate(cv.split(train, strata.loc[train])):
        parts.loc[train[val], "fold"] = fold
    return parts


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def fit_development(x, y, fold, out, seed):
    results = pd.DataFrame(index=x.index)
    meta, summary, fitted = [], [], {}
    for name in MODELS:
        expl = []
        for i in range(FOLDS):
            tr, va = fold.index[fold != i], fold.index[fold == i]
            estimator = fit_model(name, x.loc[tr], y.loc[tr], seed)
            preds = score(estimator, x.loc[va])
            results.loc[va, name] = preds
            meta.append(
                {
                    "model": name,
                    "fold": i,
                    "bounds": estimator["assay"].bounds_,
                    "C": estimator.get_params().get("model__C"),
                    **discrimination(y.loc[va], preds),
                }
            )
            if name in EXPLAIN:
                expl.append(explain(estimator, x.loc[va], preds).assign(fold=i))
        if results[name].isna().any():
            raise ValueError("Incomplete fold coverage")
        if expl:
            frame = pd.concat(expl, verify_integrity=True).loc[x.index]
            frame.to_csv(out / f"oof_shap_{name}.csv")
            importance(frame).to_csv(
                out / f"importance_{name}.csv", index_label="feature"
            )
        summary.append(dict(model=name, **discrimination(y, results[name])))
        if name != "limits_as_values":
            fitted[name] = fit_model(name, x, y, seed)
    save_json(out / "folds.json", meta)
    pd.concat([fold, y, results], axis=1).to_csv(out / "oof_predictions.csv")
    comparison = pd.DataFrame(summary).set_index("model")
    comparison.to_csv(out / "development.csv")
    return fitted, comparison


def lock_models(fitted, x, y, seed, out):
    # Threshold controls never enter preprocessing, tuning or estimator fitting.
    scores = {k: score(model, x) for k, model in fitted.items()}
    pd.concat([y, pd.DataFrame(scores, index=x.index)], axis=1).to_csv(
        out / "threshold_predictions.csv"
    )
    thresholds = {k: threshold_at_specificity(y, s, TARGET) for k, s in scores.items()}
    bundle = {
        "model": fitted[PRIMARY],
        "cutoff": thresholds[PRIMARY],
        "features": columns(MARKERS),
        "positive": 1,
        "source": SHA256,
        "seed": seed,
        "target_specificity": TARGET,
    }
    joblib.dump(bundle, out / "tree4.joblib", compress=3)
    save_json(
        out / "locked.json",
        {
            "primary": PRIMARY,
            "seed": seed,
            "cutoffs": thresholds,
            "features": columns(MARKERS),
            "rule": "score >= cutoff",
            "target_specificity": TARGET,
            "positive": "cancer = 1",
            "input_units": ["pg/mL", "pg/mL", "U/mL", "U/mL"],
            "processed_units": ["ng/mL", "ng/mL", "U/mL", "U/mL"],
            "model_params": fitted[PRIMARY]["model"].get_params(),
            "bounds": fitted[PRIMARY]["assay"].bounds_,
            "logistic_C": {
                k: t.get_params()["model__C"]
                for k, t in fitted.items()
                if "model__C" in t.get_params()
            },
        },
    )
    return thresholds


def test_models(fitted, thresholds, x, meta, seed, out):
    preds = {k: score(model, x) for k, model in fitted.items()}
    y = meta.cancer
    metrics = pd.DataFrame(
        {k: evaluate(y, p, thresholds[k]) for k, p in preds.items()}
    ).T
    for key in ("tp", "tn", "fp", "fn"):
        metrics[key] = metrics[key].astype(int)
    metrics.index.name = "model"
    metrics.to_csv(out / "holdout.csv")
    ci = paired_intervals(y, preds, seed)
    ci.to_csv(out / "paired_auc.csv", index=False)
    pred_frame = pd.DataFrame(preds, index=x.index)
    pd.concat([meta, pred_frame], axis=1).to_csv(out / "test_predictions.csv")
    # Only reload the artifact just created in this fresh run directory.
    locked = joblib.load(out / "tree4.joblib")
    model = locked["model"]
    scores = score(model, x)
    np.testing.assert_allclose(scores, preds[PRIMARY], atol=1e-12, rtol=0)
    np.testing.assert_allclose(score(model, x.iloc[:1]), scores[:1], atol=1e-12, rtol=0)
    positive = scores >= locked["cutoff"]
    rates = case_rates(meta, positive)
    rates.to_csv(out / "case_rates.csv", index=False)
    frame = explain(model, x, scores)
    frame["outcome"] = np.where(
        positive, np.where(y, "TP", "FP"), np.where(y, "FN", "TN")
    )
    frame.to_csv(out / "test_shap.csv")
    frame.filter(regex="^phi_").abs().groupby(frame.outcome).mean().to_csv(
        out / "error_shap.csv"
    )
    return metrics, ci, pred_frame, rates, frame


def run(cohort, out, seed=1234):
    from .report import render

    x, meta = cohort.inputs, cohort.meta
    parts = plan(meta, seed)
    pd.concat([parts, meta], axis=1).to_csv(out / "splits.csv")
    tr, cal, te = [parts.index[parts.set == s] for s in ("train", "threshold", "test")]
    print(
        f"Patients: train={len(tr)}, threshold={len(cal)}, test={len(te)}", flush=True
    )
    fitted, comparison = fit_development(
        x.loc[tr], meta.cancer.loc[tr], parts.fold.loc[tr], out, seed
    )
    thresholds = lock_models(fitted, x.loc[cal], meta.cancer.loc[cal], seed, out)
    metrics, ci, preds, rates, frame = test_models(
        fitted, thresholds, x.loc[te], meta.loc[te], seed, out
    )
    render(
        out,
        cohort.audit,
        parts,
        comparison,
        metrics,
        ci,
        preds,
        meta.loc[te],
        rates,
        frame,
        seed,
        thresholds[PRIMARY],
    )
    audit = dict(
        cohort.audit,
        archive=URL,
        sha256=SHA256,
        seed=seed,
        python=platform.python_version(),
        shap_scale="log-odds",
        shap_background="tree_path_dependent",
        versions={
            p: version(p)
            for p in [
                "pandas",
                "numpy",
                "scipy",
                "scikit-learn",
                "joblib",
                "shap",
                "numba",
                "matplotlib",
            ]
        },
        code={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(Path(__file__).parent.glob("*.py"))
        },
    )
    save_json(out / "manifest.json", audit)
    print(metrics.loc[PRIMARY].to_string())
