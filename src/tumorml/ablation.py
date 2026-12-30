"""Exploratory fixed-panel ablations. Uses only phase II development rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load
from .early import FOLDS, SEED, objective, plan, transform
from .early_models import check_weights, estimator, probability


def audit(out):
    import torch

    torch.set_num_threads(4)
    check_weights()
    selected = json.loads((out / "selection.json").read_text())
    name = selected["winner"]
    panel = list(selected["panels"][selected["selected"][name]])
    data = load("data/cancerseek.zip", extended=True)
    parts = plan(data.meta, SEED)
    dev = parts.index[(parts.set == "train") & data.meta.stage.ne("III")]
    raw, meta, folds = data.inputs.loc[dev], data.meta.loc[dev], parts.fold.loc[dev]
    x, _, bounds = transform(raw, dev, dev)
    if bounds != selected["bounds"]:
        raise ValueError("Mismatched development cohort")
    medians = np.exp(x[panel]).groupby(meta.stage).median().T
    medians.rename(columns={"NA": "control"}).to_csv(
        out / "development_medians.csv", index_label="marker"
    )
    scores = pd.DataFrame(index=dev)
    for i in range(FOLDS):
        tr, va = folds.index[folds != i], folds.index[folds == i]
        x, v, _ = transform(raw, tr, va)
        for omit in ["none", *panel]:
            keep = [m for m in panel if m != omit]
            model = estimator(name, SEED).fit(x[keep], meta.cancer.loc[tr])
            scores.loc[va, omit] = probability(model, v[keep])
        print(f"Ablation fold {i + 1}/{FOLDS}", flush=True)
    if scores.isna().any().any():
        raise ValueError("Incomplete ablation coverage")
    table = pd.DataFrame(
        [dict(omitted=m, **objective(meta, scores[m])) for m in scores]
    )
    table["change"] = table.objective - table.objective.iloc[0]
    table.to_csv(out / "ablation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="Existing run with selection.json"
    )
    audit(parser.parse_args().out)
