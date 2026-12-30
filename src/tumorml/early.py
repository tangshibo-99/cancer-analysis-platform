"""Phase II. Select panels inside development, lock thresholds, then evaluate."""

import argparse
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .data import EXTENDED, MARKERS, ROUTINE, SHA256, load
from .early_models import (
    DIGEST,
    METHODS,
    TREES,
    check_weights,
    estimator,
    probability,
    tabpfn_shap,
    tree_shap,
)
from .early_metrics import summarize
from .evaluate import threshold_at_specificity
from .models import PRIMARY, AssayTransform, columns, fit_model, score
from .study import FOLDS, plan, save_json

SEED = 1234
TARGETS = (0.95, 0.99)
STAGES = ("I", "II")
ALL = tuple(EXTENDED)


def transform(raw, train, other):
    assay = AssayTransform(ALL).fit(raw.loc[train, columns(ALL)])
    return (
        assay.transform(raw.loc[train, columns(ALL)]),
        assay.transform(raw.loc[other, columns(ALL)]),
        assay.bounds_,
    )


def importance(contributions, stage):
    """Equal weight for I and II, then equal weight for each tree algorithm."""
    frame = {}
    for name, values in contributions.items():
        absolute = values.loc[:, list(ALL)].abs()
        means = absolute.groupby(stage.loc[values.index]).mean().loc[list(STAGES)]
        for s in STAGES:
            frame[f"{name}_{s}"] = means.loc[s]
        frame[name] = means.mean()
    table = pd.DataFrame(frame)
    raw = table[list(TREES)]
    if (raw.sum() <= 0).any():
        raise ValueError("Degenerate model in SHAP ranking")
    table["share"] = raw.div(raw.sum()).mean(axis=1)
    return table.sort_values("share", ascending=False, kind="stable")


def panels(ranking):
    # Preserve measurement order across folds, including for TabPFN.
    def select(pool, k):
        names = [m for m in ranking if m in pool][:k]
        return tuple(m for m in ALL if m in names)

    return {
        "core4": MARKERS,
        "routine8": tuple(ROUTINE),
        "routine_top4": select(ROUTINE, 4),
        "routine_top6": select(ROUTINE, 6),
        **{f"top{k}": select(ALL, k) for k in (2, 3, 4, 5, 6, 8, 10)},
        "all11": ALL,
    }


def rank_training(x, meta):
    models = {name: estimator(name, SEED).fit(x, meta.cancer) for name in TREES}
    values = {name: tree_shap(name, m, x) for name, m in models.items()}
    return models, importance(values, meta.stage)


def objective(meta, scores):
    """Pooled OOF ROC summaries used only for development selection."""
    result = {}
    for target in TARGETS:
        cut = threshold_at_specificity(meta.cancer, scores, target)
        for s in STAGES:
            result[f"{s}_{int(target * 100)}"] = float(
                (scores[meta.stage == s] >= cut).mean()
            )
    result["objective"] = float(np.mean(list(result.values())))
    return result


def develop(raw, meta, folds, out):
    if not meta.stage.isin(["NA", *STAGES]).all() or set(folds) != set(range(FOLDS)):
        raise ValueError("Expected only early cases and controls in development folds")
    raw = raw.loc[meta.index]
    preds = pd.DataFrame(index=meta.index)
    shap_rows = {n: [] for n in TREES}
    audit = []
    for i in range(FOLDS):
        tr, va = folds.index[folds != i], folds.index[folds == i]
        x, v, bounds = transform(raw, tr, va)
        trees, ranks = rank_training(x, meta.loc[tr])
        candidates = panels(ranks.index)
        audit.append(dict(fold=i, panels=candidates, bounds=bounds))
        for name in METHODS:
            print(f"Fold {i + 1}/{FOLDS}  {name}", flush=True)
            if name in trees:
                shap_rows[name].append(tree_shap(name, trees[name], v))
            cache = {}
            for label, panel in candidates.items():
                if panel not in cache:
                    model = (
                        trees[name]
                        if panel == ALL and name in trees
                        else estimator(name, SEED).fit(
                            x[list(panel)], meta.cancer.loc[tr]
                        )
                    )
                    cache[panel] = probability(model, v[list(panel)])
                preds.loc[va, f"{name}/{label}"] = cache[panel]
    if preds.isna().any().any():
        raise ValueError("Incomplete OOF predictions")
    preds.to_csv(out / "development_predictions.csv")
    save_json(out / "folds.json", audit)
    oof = {
        n: pd.concat(rows, verify_integrity=True).loc[meta.index]
        for n, rows in shap_rows.items()
    }
    for n, values in oof.items():
        values.to_csv(out / f"oof_shap_{n}.csv")
    importance(oof, meta.stage).to_csv(out / "shap_oof.csv", index_label="marker")
    x, _, bounds = transform(raw, meta.index, meta.index)
    _, ranks = rank_training(x, meta)
    ranks.to_csv(out / "shap_fit.csv", index_label="marker")
    final = panels(ranks.index)
    rows = []
    for col in preds:
        name, label = col.split("/")
        rows.append(
            dict(
                model=name,
                panel=label,
                size=len(final[label]),
                features="|".join(final[label]),
                **objective(meta, preds[col]),
            )
        )
    table = pd.DataFrame(rows).sort_values(
        ["objective", "size", "model", "panel"], ascending=[False, True, True, True]
    )
    table.to_csv(out / "development.csv", index=False)
    selected = {n: table.loc[table.model == n, "panel"].iloc[0] for n in METHODS}
    routine = table[table.panel.str.startswith(("core", "routine"))].iloc[0]
    selection = dict(
        winner=table.iloc[0].model,
        selected=selected,
        panels=final,
        bounds=bounds,
        routine_model=routine.model,
        routine_panel=routine.panel,
    )
    save_json(out / "selection.json", selection)
    print("Locked selection", selected, selection["winner"])
    return selection


def lock(raw, meta, parts, selection, out):
    tr = parts.index[parts.set == "train"]
    early = tr[meta.stage.loc[tr] != "III"]
    cal = parts.index[(parts.set == "threshold") & meta.cancer.eq(0)]
    x, c, bounds = transform(raw, early, cal)
    if bounds != selection["bounds"]:
        raise ValueError("Training assay limits changed")
    base = fit_model(PRIMARY, raw.loc[tr], meta.cancer.loc[tr], SEED)
    scores = pd.DataFrame({PRIMARY: score(base, raw.loc[cal])}, index=cal)
    fitted = {}
    choices = {n: (n, selection["selected"][n]) for n in METHODS}
    choices.update({n + "_core": (n, "core4") for n in METHODS})
    choices["routine"] = (selection["routine_model"], selection["routine_panel"])
    for key, (name, label) in choices.items():
        panel = list(selection["panels"][label])
        m = estimator(name, SEED).fit(x[panel], meta.cancer.loc[early])
        fitted[key] = (m, panel)
        scores[key] = probability(m, c[panel])
    cuts = {
        name: {
            str(t): threshold_at_specificity(meta.cancer.loc[cal], scores[name], t)
            for t in TARGETS
        }
        for name in scores
    }
    scores.to_csv(out / "threshold_controls.csv")
    save_json(out / "thresholds.json", cuts)
    return base, fitted, cuts


def run(out, download=False):
    import torch

    torch.set_num_threads(4)
    check_weights(download)
    cohort = load("data/cancerseek.zip", download, extended=True)
    out.mkdir(exist_ok=False, parents=True)
    save_json(
        out / "manifest.json",
        dict(
            python=platform.python_version(),
            seed=SEED,
            archive=SHA256,
            weights=DIGEST,
            audit=cohort.audit,
            packages={
                p: version(p)
                for p in (
                    "xgboost",
                    "lightgbm",
                    "catboost",
                    "tabpfn",
                    "torch",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "shap",
                )
            },
        ),
    )
    raw, meta = cohort.inputs, cohort.meta
    parts = plan(meta, SEED)
    parts.to_csv(out / "split.csv")
    early = parts.index[(parts.set == "train") & meta.stage.ne("III")]
    selected = develop(raw.loc[early], meta.loc[early], parts.fold.loc[early], out)
    base, fitted, cuts = lock(raw, meta, parts, selected, out)
    test = parts.index[(parts.set == "test") & meta.stage.ne("III")]
    x, v, _ = transform(raw, early, test)
    preds = pd.DataFrame({PRIMARY: score(base, raw.loc[test])}, index=test)
    for key, (model, panel) in fitted.items():
        preds[key] = probability(model, v[panel])
        if key in TREES:
            tree_shap(key, model, v[panel]).to_csv(out / f"test_shap_{key}.csv")
    pd.concat([meta.loc[test], preds], axis=1).to_csv(out / "test_predictions.csv")

    summary = summarize(meta.loc[test], preds, cuts)
    summary.to_csv(out / "metrics.csv", index=False)
    print(
        summary[["mode", "model", "target", "fp", "I_k", "II_k"]].to_string(index=False)
    )
    model, panel = fitted["TabPFN"]
    cases = meta.loc[test].query("cancer == 1")
    values = tabpfn_shap(
        model, x.loc[meta.cancer.loc[early].eq(0), panel], v.loc[cases.index, panel]
    )
    np.testing.assert_allclose(
        values.sum(axis=1), preds.loc[cases.index, "TabPFN"], atol=2e-5
    )
    values.to_csv(out / "test_shap_TabPFN.csv")
    values.drop(columns="base").abs().groupby(cases.stage).mean().T.to_csv(
        out / "tabpfn_shap.csv", index_label="marker"
    )
    print(f"Complete: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public data and Prior Labs checkpoint",
    )
    args = parser.parse_args()
    run(args.out, args.download)
