"""Direct transport and held-batch calibration in the Seoul serum cohort."""

import numpy as np
import pandas as pd
from scipy.stats import kruskal, false_discovery_control

from .early_models import probability
from .evaluate import threshold_at_specificity, wilson
from .serum import SERUM_PANELS, nested_predictions, upper_cut
from .transfer import apply_bounds, workbook


def seoul(download, *, include_hcg=True):
    mapping = {
        "CA19-9 (U/ml)": "CA19-9",
        "CA15-3 (U/ml)": "CA15-3",
        "HGF (pg/ml)": "HGF",
        "CEA (pg/ml)": "CEA",
        "βHCG (mU/ml)": "betaHCG",
        "Luminex Batch ID": "batch",
        "AJCC Stage": "stage",
        "Patient ID": "patient",
        "Type of Malignancy": "type",
    }
    if not include_hcg:
        del mapping["βHCG (mU/ml)"]
    d = pd.read_excel(
        workbook("seoul.xlsx", download),
        sheet_name="Table S3",
        header=2,
        usecols=list(mapping),
    ).rename(columns=mapping)
    if (
        not d.patient.is_unique
        or d.patient.isna().any()
        or not d.stage.eq("Healthy Control").equals(d.type.eq("Healthy Control"))
    ):
        raise ValueError("Unexpected Seoul subjects")
    d = d[d.stage.isin(["Healthy Control", "I", "II"])].copy()
    d["stage"] = d.stage.replace({"Healthy Control": "control"})
    if d.stage.value_counts().to_dict() != {"control": 181, "I": 89, "II": 95} or set(
        d.batch
    ) != set(range(1, 9)):
        raise ValueError("Unexpected Seoul stage/batch counts")
    d["HGF"] /= 1000
    d["CEA"] /= 1000
    return d.drop(columns="patient")


def align(controls, reference, values):
    """Mid-rank transport using only controls from the other batches."""
    result = pd.DataFrame(index=values.index)
    for marker in reference:
        source = np.sort(controls[marker].to_numpy())
        ranks = (
            np.searchsorted(source, values[marker], "left")
            + np.searchsorted(source, values[marker], "right")
        ) / (2 * len(source))
        result[marker] = np.quantile(reference[marker], ranks)
    return result


def batch_masks(data):
    for batch in sorted(data.batch.unique()):
        validation = data.batch == batch
        calibration = (~validation) & data.stage.eq("control")
        if not calibration.any():
            raise ValueError("Empty calibration set")
        yield calibration, validation


def positive_by_batch(data, x, reference, model, scores, targets):
    result = {}
    for cal, val in batch_masks(data):
        transformed = align(
            data.loc[cal, reference.columns],
            reference,
            data.loc[cal | val, reference.columns],
        )
        aligned = pd.Series(probability(model, transformed), index=transformed.index)
        for name, p in [*scores.items(), ("aligned", aligned)]:
            for t in targets:
                other = p.loc[data.index[cal]]
                cut = threshold_at_specificity(np.zeros(len(other)), other, float(t))
                safe = (name + "_conservative", t)
                if safe not in result:
                    result[safe] = pd.Series(index=x.index, dtype="boolean")
                result[safe].loc[val] = p.loc[data.index[val]] >= upper_cut(
                    other, float(t)
                )
                key = (name, t)
                if key not in result:
                    result[key] = pd.Series(index=x.index, dtype="boolean")
                result[key].loc[val] = p.loc[data.index[val]] >= cut
    if any(s.isna().any() for s in result.values()):
        raise ValueError("Incomplete batch predictions")
    return result


def validate_batches(out, model, reference, bounds, cuts, download):
    d = seoul(download)
    raw = d[reference.columns]
    x = apply_bounds(raw, bounds)
    scores = {
        "compact": pd.Series(probability(model, x), index=x.index),
        "CA19-9": x["CA19-9"],
    }
    targets = cuts["compact"].keys()
    ctrl = d.stage.eq("control")
    groups = d.loc[ctrl].groupby("batch")
    markers = []
    for marker in SERUM_PANELS["five_betaHCG"]:
        arrays = [g[marker].to_numpy() for _, g in groups]
        h, p = kruskal(*arrays)
        markers.append(
            dict(
                marker=marker,
                H=h,
                p=p,
                minimum_median=min(map(np.median, arrays)),
                maximum_median=max(map(np.median, arrays)),
                zero_count=int(d[marker].eq(0).sum()),
            )
        )
    tests = pd.DataFrame(markers)
    tests["q"] = false_discovery_control(tests.p)
    tests.to_csv(out / "batch_markers.csv", index=False)
    groups[list(SERUM_PANELS["five_betaHCG"])].median().to_csv(
        out / "batch_medians.csv"
    )
    batch_results = positive_by_batch(d, x, reference, model, scores, targets)
    rows = []
    by_batch = []

    def record(mode, key, t, pos):
        pos = pos.astype(bool)
        row = dict(mode=mode, method=key, target=t)
        for label, mask in [
            ("specificity", ctrl),
            ("I", d.stage.eq("I")),
            ("II", d.stage.eq("II")),
            ("early", ~ctrl),
        ]:
            n = int(mask.sum())
            k = int((pos & mask).sum())
            if label == "specificity":
                row["fp"] = k
                k = n - k
            lo, hi = wilson(k, n)
            row.update(
                {
                    label + "_n": n,
                    label + "_k": k,
                    label + "_rate": k / n,
                    label + "_lo": lo,
                    label + "_hi": hi,
                }
            )
        rows.append(row)
        for batch, g in d.assign(detected=pos).groupby("batch"):
            neg = g.stage == "control"
            by_batch.append(
                dict(
                    mode=mode,
                    method=key,
                    target=t,
                    batch=batch,
                    n_control=int(neg.sum()),
                    fp=int(g.detected[neg].sum()),
                    n_early=int((~neg).sum()),
                    tp=int(g.detected[~neg].sum()),
                )
            )

    for t in targets:
        for name, p in scores.items():
            record("locked", name, t, p >= cuts[name][t])
            record("other_batches", name, t, batch_results[name, t])
            record(
                "other_conservative", name, t, batch_results[name + "_conservative", t]
            )
            threshold = threshold_at_specificity((~ctrl).astype(int), p, float(t))
            record("roc", name, t, p >= threshold)
        record("other_batches", "aligned", t, batch_results["aligned", t])
        record(
            "other_conservative", "aligned", t, batch_results["aligned_conservative", t]
        )
    for name, markers in SERUM_PANELS.items():
        oof, decisions = nested_predictions(d, markers, targets)
        for (mode, t), positive in decisions.items():
            record(mode, name, t, positive)
        for t in targets:
            cut = threshold_at_specificity((~ctrl).astype(int), oof, float(t))
            record("serum_roc", name, t, oof >= cut)
    pd.DataFrame(rows).to_csv(out / "seoul.csv", index=False)
    pd.DataFrame(by_batch).to_csv(out / "batches.csv", index=False)
