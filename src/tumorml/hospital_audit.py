"""Source proxies for diagnostics only. No identifiers enter model inputs."""

from zipfile import ZipFile

import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import EXTENDED, marker_values
from .models import columns
from .evaluate import wilson


def prefixes(archive):
    with ZipFile(archive) as z, z.open("cancerseek_data/table4.csv") as table:
        ids = pd.read_csv(
            table, encoding="utf-8-sig", usecols=["Plasma sample ID #"]
        ).iloc[:, 0]
    return ids.sort_values(ignore_index=True).str.extract(r"^([A-Za-z]+)", expand=False)


def audit(data, dev, cal, test, assay, preds, cuts, out):
    from .hospital import ARCHIVE, FEATURES

    group = prefixes(ARCHIVE)
    meta = data.meta
    if (
        len(group) != len(meta)
        or group.isna().any()
        or set(group[meta.cancer == 0]) != {"LCR", "NL"}
    ):
        raise ValueError("Unexpected source proxies")
    raw = data.inputs.loc[dev, columns(FEATURES)]
    concentrations = assay.concentrations(raw)
    neg = dev[meta.cancer.loc[dev] == 0]
    rows = []
    for marker in FEATURES:
        field, scale = EXTENDED[marker]
        _, flags = marker_values(raw[field], scale)
        values = concentrations[marker]
        auc = roc_auc_score(group.loc[neg] == "LCR", values.loc[neg])
        row = dict(marker=marker, LCR_vs_NL_auc=auc)
        for key in ["LCR", "NL", "I", "II"]:
            idx = (
                neg[group.loc[neg] == key]
                if key in ("LCR", "NL")
                else dev[meta.stage.loc[dev] == key]
            )
            row[key + "_n"] = len(idx)
            row[key + "_median"] = values.loc[idx].median()
            row[key + "_censored"] = flags.loc[idx].ne(0).mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "source_markers.csv", index=False)
    rows = []
    for key in ["LCR", "NL"]:
        idx = test[(meta.cancer.loc[test] == 0) & (group.loc[test] == key)]
        for model in preds:
            for t, cut in cuts[model].items():
                fp = int((preds.loc[idx, model] >= cut).sum())
                n = len(idx)
                lo, hi = wilson(n - fp, n)
                rows.append(
                    dict(
                        model=model,
                        target=t,
                        group=key,
                        calibration_n=int((group.loc[cal] == key).sum()),
                        test_n=n,
                        fp=fp,
                        specificity=1 - fp / n,
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "source_specificity.csv", index=False)
