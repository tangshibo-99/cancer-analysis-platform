"""Hospital panels: select on development only, then lock and assess transfer."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .data import MARKERS, SHA256, load
from .early import FOLDS, SEED, TARGETS, objective
from .early_models import (
    METHODS,
    TREES,
    estimator,
    probability,
    check_weights,
    exact_shap,
)
from .early_metrics import summarize
from .evaluate import threshold_at_specificity
from .models import PRIMARY, AssayTransform, columns, fit_model, score
from .study import plan, save_json

# Concentrations: ng/mL for AFP, CEA and HGF; U/mL for CA antigens.
PANELS = {
    "core4": MARKERS,
    "common5": MARKERS + ("CA15-3",),
    "coreHGF": MARKERS + ("HGF",),
    "six": MARKERS + ("CA15-3", "HGF"),
    "compact": ("CA19-9", "CA15-3", "HGF"),
}
FEATURES = PANELS["six"]
ALGORITHMS = METHODS + ("positive_logit",)
ARCHIVE = Path("data/cancerseek.zip")


class PositiveLogit:
    """Increasing log concentrations and positive excess above training-control P90."""

    classes_ = np.array([0, 1])

    def design(self, x):
        z = x.to_numpy() - self.center
        return np.column_stack([np.ones(len(z)), z, np.maximum(z, 0)])

    def fit(self, x, y, sample_weight):
        self.center = x.loc[y == 0].quantile(0.9).to_numpy()
        design = self.design(x)

        def loss(b):
            linear = np.einsum("ij,j->i", design, b)
            dev = sample_weight * (np.logaddexp(0, linear) - y.to_numpy() * linear)
            reg = b.copy()
            reg[0] = 0
            gradient = (
                np.einsum(
                    "ij,i->j", design, sample_weight * (expit(linear) - y.to_numpy())
                )
                + reg
            )
            return dev.sum() + 0.5 * (reg @ reg), gradient

        fit = minimize(
            loss,
            np.zeros(design.shape[1]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] + [(0, None)] * (design.shape[1] - 1),
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        self.coef = fit.x
        return self

    def predict_proba(self, x):
        p = expit(np.einsum("ij,j->i", self.design(x), self.coef))
        return np.column_stack([1 - p, p])


def fit(name, x, meta):
    if not x.index.equals(meta.index) or not set(x.columns) <= set(FEATURES):
        raise ValueError("Unexpected panel or patient order")
    if name == "TabPFN":
        return estimator(name, SEED).fit(x, meta.cancer)
    weights = np.where(meta.stage == "I", 2.0, 1.0)
    if name == "positive_logit":
        model = PositiveLogit()
    else:
        if name not in TREES:
            raise ValueError(name)
        model = estimator(name, SEED)
        signs = [1] * x.shape[1]
        model.set_params(
            monotone_constraints=tuple(signs) if name == "XGBoost" else signs
        )
    return model.fit(x, meta.cancer, sample_weight=weights)


def develop(raw, meta, folds, out):
    if not meta.stage.isin(["NA", "I", "II"]).all() or not folds.index.equals(
        meta.index
    ):
        raise ValueError("Unexpected development records")
    scores = pd.DataFrame(index=meta.index)
    for i in range(FOLDS):
        tr, va = folds.index[folds != i], folds.index[folds == i]
        assay = AssayTransform(FEATURES).fit(raw.loc[tr, columns(FEATURES)])
        x = assay.transform(raw.loc[tr, columns(FEATURES)])
        v = assay.transform(raw.loc[va, columns(FEATURES)])
        for panel, features in PANELS.items():
            cols = list(features)
            for method in ALGORITHMS:
                model = fit(method, x[cols], meta.loc[tr])
                scores.loc[va, panel + "/" + method] = probability(model, v[cols])
        print(f"Development {i + 1}/{FOLDS}", flush=True)
    if not np.isfinite(scores).all().all():
        raise ValueError("Incomplete OOF coverage")
    rows = []
    for key, values in scores.items():
        panel, method = key.split("/")
        rows.append(
            dict(
                panel=panel,
                method=method,
                size=len(PANELS[panel]),
                **objective(meta, values),
            )
        )
    ranking = pd.DataFrame(rows).sort_values(
        ["objective", "size", "panel", "method"], ascending=[False, True, True, True]
    )
    ranking.to_csv(out / "development.csv", index=False)
    scores.to_csv(out / "oof.csv")
    winners = {p: ranking.loc[ranking.panel == p, "method"].iloc[0] for p in PANELS}
    selected = dict(
        winners=winners,
        best=ranking.panel.iloc[0],
        panels=PANELS,
        seed=SEED,
        archive=SHA256,
    )
    save_json(out / "selection.json", selected)
    print(selected)
    return selected


def thresholds(calibration):
    return {
        name: {
            str(t): threshold_at_specificity(np.zeros(len(values)), values, t)
            for t in TARGETS
        }
        for name, values in calibration.items()
    }


def run(out, download, external):
    import torch

    torch.set_num_threads(4)
    check_weights(download)
    data = load(ARCHIVE, download, panel=FEATURES)
    out.mkdir(exist_ok=False, parents=True)
    raw, meta = data.inputs, data.meta
    parts = plan(meta, SEED)
    train = parts.index[parts.set == "train"]
    dev = train[meta.stage.loc[train] != "III"]
    cal = parts.index[(parts.set == "threshold") & (meta.cancer == 0)]
    test = parts.index[(parts.set == "test") & (meta.stage != "III")]
    selected = develop(raw.loc[dev], meta.loc[dev], parts.fold.loc[dev], out)
    base = fit_model(PRIMARY, raw.loc[train], meta.cancer.loc[train], SEED)
    assay = AssayTransform(FEATURES).fit(raw.loc[dev, columns(FEATURES)])
    x = assay.transform(raw.loc[dev, columns(FEATURES)])
    models = {
        p: fit(method, x[list(PANELS[p])], meta.loc[dev])
        for p, method in selected["winners"].items()
    }
    models["phase2_four"] = fit("TabPFN", x[list(MARKERS)], meta.loc[dev])

    def predict(idx):
        features = assay.transform(raw.loc[idx, columns(FEATURES)])
        preds = pd.DataFrame({PRIMARY: score(base, raw.loc[idx])}, index=idx)
        for key, m in models.items():
            cols = PANELS.get(key, MARKERS)
            preds[key] = probability(m, features[list(cols)])
        for key in ["CA125", "CA19-9", "AFP"]:
            preds[key] = features[key]
        return preds, features

    calibration, _ = predict(cal)
    cuts = thresholds(calibration)
    save_json(out / "locked.json", dict(cuts=cuts, bounds=assay.bounds_))
    calibration.to_csv(out / "calibration.csv")
    preds, v = predict(test)
    preds.to_csv(out / "predictions.csv")
    metrics = summarize(meta.loc[test], preds, cuts)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(
        metrics[["mode", "target", "model", "fp", "I_k", "II_k"]].to_string(index=False)
    )
    rows = []
    for p in dict.fromkeys(["core4", selected["best"]]):
        features = list(PANELS[p])
        cases = v.loc[meta.loc[test].cancer == 1, features]
        values = exact_shap(
            models[p], x.loc[meta.loc[dev].cancer == 0, features], cases
        )
        np.testing.assert_allclose(
            values.sum(axis=1), preds.loc[cases.index, p], atol=2e-5
        )
        values.to_csv(out / f"shap_{p}.csv")
        summary = values[features].abs().groupby(meta.loc[cases.index].stage).mean().T
        rows.append(summary.assign(panel=p))
    pd.concat(rows).to_csv(out / "shap.csv", index_label="marker")
    from .hospital_audit import audit

    audit(data, dev, cal, test, assay, preds, cuts, out)
    if external:
        from .transfer import validate

        from .batch_validation import validate_batches

        validate(out, models["core4"], assay.bounds_, cuts, download)
        training_controls = x.loc[meta.loc[dev].cancer.eq(0), list(PANELS["compact"])]
        validate_batches(
            out, models["compact"], training_controls, assay.bounds_, cuts, download
        )
    print("Complete", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    run(args.out, args.download, args.external)
