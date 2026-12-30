"""Paired HGF ablation across plasma, serum and eight serum assay batches."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .batch_validation import seoul
from .data import SHA256, load
from .early import SEED, TARGETS
from .early_models import probability
from .evaluate import threshold_at_specificity
from .hospital import ARCHIVE, fit
from .models import AssayTransform, columns
from .serum import nested_predictions, upper_cut
from .study import plan, save_json
from .transfer import SOURCES, apply_bounds

FOUR = ("CA19-9", "CA15-3", "HGF", "CEA")
THREE = tuple(m for m in FOUR if m != "HGF")
TARGET_KEYS = tuple(str(t) for t in TARGETS)


def references(data, seed=SEED):
    """Use preassigned five-way splits within each batch, independent of labels."""
    if not data.index.is_unique or data.batch.isna().any():
        raise ValueError("Expected unique rows and complete batch identifiers")
    if not np.isfinite(data.HGF).all() or (data.HGF < 0).any():
        raise ValueError("HGF must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(index=data.index)
    for batch, d in data.groupby("batch"):
        fold = pd.Series(rng.permutation(len(d)) % 5, index=d.index)
        for k in range(5):
            query = fold.index[fold == k]
            ref = d.loc[(fold != k) & d.stage.eq("control"), "HGF"]
            if len(ref) < 5 or ref.quantile(0.75) <= 0:
                raise ValueError("Insufficient independent batch references")
            frame.loc[query, ["fold", "local_n", "local_q75"]] = [
                k,
                len(ref),
                ref.quantile(0.75),
            ]
        other = data.loc[data.batch.ne(batch) & data.stage.eq("control"), "HGF"]
        if other.empty or other.quantile(0.75) <= 0:
            raise ValueError("Missing other-batch controls")
        frame.loc[d.index, "other_q75"] = other.quantile(0.75)
    return frame


def rescale(data, denominator, anchor):
    if (
        not data.index.equals(denominator.index)
        or not np.isfinite(denominator).all()
        or (denominator <= 0).any()
        or not np.isfinite(anchor)
        or anchor <= 0
    ):
        raise ValueError("Invalid HGF reference")
    return data.assign(HGF=data.HGF * anchor / denominator)


def held_batch_cuts(d, scores, *, method=None, audit=None):
    """A target batch never contributes to its scoring threshold."""
    if not scores.index.equals(d.index) or not np.isfinite(scores).all():
        raise ValueError("Invalid serum score alignment")
    flags = {
        (mode, t): pd.Series(index=d.index, dtype="boolean")
        for t in TARGET_KEYS
        for mode in ("recalibrated", "conservative")
    }
    for batch in sorted(d.batch.unique()):
        test = d.batch.eq(batch)
        ref = scores.loc[~test & d.stage.eq("control")]
        for t in TARGET_KEYS:
            cut = threshold_at_specificity(np.zeros(len(ref)), ref, float(t))
            flags["recalibrated", t].loc[test] = scores.loc[test] >= cut
            conservative = upper_cut(ref, float(t))
            flags["conservative", t].loc[test] = scores.loc[test] >= conservative
            if audit is not None:
                audit.append(
                    dict(
                        method=method,
                        batch=batch,
                        target=t,
                        controls=len(ref),
                        recalibrated=cut,
                        conservative=conservative,
                    )
                )
    return flags


def repeat_reference_splits(out, d, model, bounds, anchor, locked):
    """Assess sensitivity to the reference assignment. Never select a seed."""
    rows = []
    for seed in range(SEED, SEED + 50):
        frame = rescale(d, references(d, seed).local_q75, anchor)
        features = apply_bounds(frame[list(FOUR)], bounds)
        scores = pd.Series(probability(model, features), index=d.index)
        flags = held_batch_cuts(d, scores)
        for t in TARGET_KEYS:
            flags["locked", t] = scores >= locked[t]
            flags["roc", t] = scores >= threshold_at_specificity(
                d.stage.ne("control"), scores, float(t)
            )
        for (mode, t), pos in flags.items():
            counts = pos.groupby(d.stage).sum()
            rows.append(
                dict(
                    seed=seed,
                    mode=mode,
                    target=t,
                    fp=counts["control"],
                    I=counts["I"],
                    II=counts["II"],
                    early=counts["I"] + counts["II"],
                )
            )
    pd.DataFrame(rows).to_csv(out / "reference_stability.csv", index=False)


def transfer(out, download):
    plasma = load(ARCHIVE, download, panel=FOUR)
    parts = plan(plasma.meta, SEED)
    tr = parts.index[(parts.set == "train") & plasma.meta.stage.ne("III")]
    cal = parts.index[(parts.set == "threshold") & plasma.meta.cancer.eq(0)]
    raw = plasma.inputs[columns(FOUR)]
    assay = AssayTransform(FOUR).fit(raw.loc[tr])
    x = assay.transform(raw.loc[tr])
    c = assay.transform(raw.loc[cal])
    train = plasma.meta.loc[tr]
    q75 = assay.concentrations(raw.loc[tr]).loc[train.cancer == 0, "HGF"].quantile(0.75)
    models = {}
    locked = {}
    for key, features in [("without", THREE), ("four", FOUR)]:
        panel = list(features)
        model = fit("positive_logit", x[panel], train)
        pred = probability(model, c[panel])
        models[key] = (model, panel)
        locked[key] = dict(
            panel=panel,
            center=model.center.tolist(),
            coef=model.coef.tolist(),
            cuts={
                str(t): threshold_at_specificity(np.zeros(len(cal)), pred, t)
                for t in TARGETS
            },
        )
    save_json(
        out / "locked.json",
        dict(
            seed=SEED,
            plasma=SHA256,
            serum=SOURCES["seoul.xlsx"][1],
            training=len(tr),
            calibration=len(cal),
            bounds=assay.bounds_,
            HGF_q75=q75,
            models=locked,
        ),
    )

    d = seoul(download, include_hcg=False)[[*FOUR, "stage", "batch"]]
    ref = references(d)
    ref.to_csv(out / "reference_splits.csv")
    versions = {
        "without": d,
        "four": d,
        "other": rescale(d, ref.other_q75, q75),
        "local": rescale(d, ref.local_q75, q75),
    }
    scores = {}
    decisions = {}
    audit = []
    for key, frame in versions.items():
        source = "without" if key == "without" else "four"
        model, panel = models[source]
        test = apply_bounds(frame[panel], assay.bounds_)
        scores[key] = pd.Series(probability(model, test), index=d.index)
        decisions[key] = {
            ("locked", t): scores[key] >= cut
            for t, cut in locked[source]["cuts"].items()
        }
        # "other" already uses the other batches for feature scaling. Do not
        # allow their calibration scores to depend on the evaluation batch.
        if key != "other":
            decisions[key].update(
                held_batch_cuts(d, scores[key], method=key, audit=audit)
            )
    pd.DataFrame(audit).to_csv(out / "cutoffs.csv", index=False)
    repeat_reference_splits(
        out, d, models["four"][0], assay.bounds_, q75, locked["four"]["cuts"]
    )
    return d, ref, versions, scores, decisions


def serum(d, versions):
    scores = {}
    decisions = {}
    for key in ("without", "four", "local", "tail"):
        features = THREE if key == "without" else FOUR
        scores[key], decisions[key] = nested_predictions(
            versions.get(key, d), features, TARGET_KEYS, hgf_tail=key == "tail"
        )
    return scores, decisions


def run(out, download=False):
    from .hgf_metrics import results, drift

    out.mkdir(exist_ok=False, parents=True)
    d, ref, versions, scores, decisions = transfer(out, download)
    drift(d, ref, versions, out)
    records = []
    for study in ("transfer", "serum"):
        if study == "serum":
            scores, decisions = serum(d, versions)
        pd.DataFrame(scores).to_csv(out / f"{study}_scores.csv")
        for method, p in scores.items():
            for t in TARGETS:
                cut = threshold_at_specificity(d.stage.ne("control"), p, t)
                decisions[method]["roc", str(t)] = p >= cut
        for method, flags in decisions.items():
            for (mode, t), positive in flags.items():
                records.append(
                    (study, method, mode, float(t), positive, scores[method])
                )
    results(d, records, out)
    print(f"Complete: {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    run(args.out, args.download)
