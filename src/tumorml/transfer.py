"""Locked public-cohort transport checks. No local patient files or refitting."""

import hashlib
import io
from pathlib import Path
from subprocess import run
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import MARKERS
from .early_models import probability
from .evaluate import threshold_at_specificity, wilson
from .study import save_json

CACHE = Path("data/public-phase3")
SOURCES = {
    "seoul.xlsx": (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9794896.1/mmc2.xlsx",
        "20506630796c8a46ab3ea6ea84653c4994bbe7e51314408ee09da2b91425bcb4",
    ),
    "mi.zip": (
        "https://data.mendeley.com/public-api/zip/th7fztbrv9/download/11",
        "ace6b9a0d42f08de5669c6ebc2e2eb88bf29485e47a9ce2455007820d97be693",
    ),
    "li.xlsx": (
        "https://ndownloader.figshare.com/files/53851109",
        "5d472c91697cac9e5fa0c23d196e0cfd756f16f92df65234396ebb9928e1e547",
    ),
    "pdac.xlsx": (
        "https://journals.plos.org/plosmedicine/article/file?type=supplementary&id=10.1371/journal.pmed.1003489.s009",
        "ff06f003587b57bb3502ce4278050e8ddff970d1ec0c2620ddc6c6a29f8b66af",
    ),
}


def workbook(name, download):
    path = CACHE / name
    url, digest = SOURCES[name]
    if path.exists():
        blob = path.read_bytes()
    elif download:
        blob = run(
            [
                "curl",
                "--proto",
                "=https",
                "--max-filesize",
                "3000000",
                "--max-time",
                "120",
                "-fsSL",
                url,
            ],
            check=True,
            capture_output=True,
        ).stdout
    else:
        raise FileNotFoundError(
            f"{path} missing. See public data terms and --download."
        )
    raw = blob
    if name == "mi.zip":
        # ZIP timestamps may change. Verify the original workbook inside.
        with ZipFile(io.BytesIO(blob)) as z:
            (entry,) = [
                f
                for f in z.infolist()
                if f.filename.endswith("/Supplementary data 1.xlsx")
            ]
            if entry.file_size > 500000:
                raise ValueError("Unexpected workbook size")
            raw = z.read(entry)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected workbook checksum: {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(blob)
    return io.BytesIO(raw)


def stage(series):
    s = series.str.normalize("NFKC").str.strip().str.upper()
    result = s.str.extract(r"^(IV|III|II|I)(?=[ABC0-9 (]|$)", expand=False)
    if result.isna().any():
        raise ValueError("Unrecognized stage")
    return result


def mi_data(download):
    d = pd.read_excel(workbook("mi.zip", download), sheet_name="All Raw Data")
    if not d.SUBJECT_ID.is_unique or d.TYPE.value_counts().to_dict() != {
        0: 171,
        1: 178,
    }:
        raise ValueError("Unexpected Mi label counts")
    # The original paper specifies 171 cancers and 178 benign tumors.
    result = pd.DataFrame({"stage": d.TYPE.map({0: "unstaged", 1: "control"})})
    for m in [*MARKERS, "HE4"]:
        result[m] = pd.to_numeric(d[m].astype("string").str.strip().str.lstrip("<>"))
    return result


def li_data(download):
    sheets = pd.read_excel(
        workbook("li.xlsx", download), sheet_name=["Ovarian Cancer", "Ovarian Cysts"]
    )
    groups = []
    for name, d in sheets.items():
        if not d.ID.is_unique:
            raise ValueError("Duplicate ovarian ID within group")
        s = (
            stage(d["FIGO staging of ovarian cancer"])
            if name == "Ovarian Cancer"
            else "control"
        )
        groups.append(
            pd.DataFrame(
                {
                    "stage": s,
                    "CA125": d["Preoperative serum CA125 (U/ML)"],
                    "HE4": d["Preoperative serum HE4 (pmol/L)"],
                }
            )
        )
    return pd.concat(groups, ignore_index=True)


def pdac_data(download):
    d = pd.read_excel(workbook("pdac.xlsx", download), sheet_name="SAMPLES")
    diagnosis = "Diagnosis (1=Control, 2=Benign, 3=PDAC)"
    d = d.dropna(subset=[diagnosis])
    if not d["Sample ID"].is_unique or d[diagnosis].value_counts().to_dict() != {
        1: 183,
        2: 208,
        3: 199,
    }:
        raise ValueError("Unexpected PDAC cohort")
    s = d[diagnosis].map({1: "control", 2: "benign", 3: "unstaged"})
    graded = d[diagnosis].eq(3) & d.Stage.notna()
    s.loc[graded] = stage(d.loc[graded, "Stage"])
    return pd.DataFrame({"stage": s, "CA19-9": d["Plasma CA19-9 U/ml"]})


def apply_bounds(frame, bounds):
    """External measurements already use ng/mL or U/mL. Zero maps to lower bound."""
    if (
        frame.isna().any().any()
        or (frame < 0).any().any()
        or not np.isfinite(frame).all().all()
    ):
        raise ValueError("Expected complete, nonnegative external panel")
    return pd.DataFrame(
        {name: np.log(frame[name].astype(float).clip(*bounds[name])) for name in frame}
    )


def evaluate_external(name, method, stages, scores, cuts):
    values = np.asarray(scores, dtype=float)
    groups = stages.to_numpy()
    if values.shape != groups.shape or not np.isfinite(values).all():
        raise ValueError("Invalid external scores")
    ctrl = np.isin(groups, ["control", "benign"])
    case = np.isin(groups, ["unstaged", "I", "II"])
    if not ctrl.any() or not case.any():
        raise ValueError("Missing case/control group")
    rows = []
    for target, cut in cuts.items():
        positive = values >= cut
        for group, mask in [
            ("negative", ctrl),
            ("cases", case),
            ("I", groups == "I"),
            ("II", groups == "II"),
        ]:
            n = int(mask.sum())
            if not n:
                continue
            k = int(positive[mask].sum())
            rate_count = n - k if group == "negative" else k
            lo, hi = wilson(rate_count, n)
            rows.append(
                dict(
                    cohort=name,
                    method=method,
                    target=target,
                    group=group,
                    n=n,
                    positive=k,
                    rate=rate_count / n,
                    lo=lo,
                    hi=hi,
                    auc=roc_auc_score(case[ctrl | case], values[ctrl | case]),
                )
            )
    return rows


def serum_rules(d):
    # Dimensionless ratios use Mi supplementary table 2 upper limits as fixed scales.
    return {
        "CA125_serum": d.CA125 / 35,
        "CA125_HE4": np.maximum(d.CA125 / 35, d.HE4 / 140),
    }


def validate(out, core, bounds, cuts, download):
    rows = []
    mi = mi_data(download)
    complete = mi.dropna(subset=list(MARKERS))
    x = apply_bounds(complete[list(MARKERS)], bounds)
    rows += evaluate_external(
        "Mi", "core4", complete.stage, probability(core, x), cuts["core4"]
    )
    # Independent serum-to-serum comparison using the same Mi controls for both rules.
    ref = mi.loc[mi.stage == "control"].dropna(subset=["CA125", "HE4"])
    serum_cuts = {
        key: {
            t: threshold_at_specificity(np.zeros(len(score)), score, float(t))
            for t in cuts["core4"]
        }
        for key, score in serum_rules(ref).items()
    }
    save_json(out / "serum_thresholds.json", serum_cuts)
    li = li_data(download)
    early = li[li.stage.isin(["I", "II", "control"])]
    x = apply_bounds(early[["CA125"]], bounds)
    rows += evaluate_external("Li", "CA125", early.stage, x.CA125, cuts["CA125"])
    paired = early.dropna(subset=["HE4", "CA125"])
    for key, score in serum_rules(paired).items():
        rows += evaluate_external(
            "Li_paired", key, paired.stage, score, serum_cuts[key]
        )
    rows += evaluate_external(
        "Li", "CA125_serum", early.stage, early.CA125 / 35, serum_cuts["CA125_serum"]
    )
    pdac = pdac_data(download)
    eligible = pdac[pdac.stage.isin(["I", "II", "control", "benign"])].dropna()
    for label, controls in [
        ("PDAC", ["control", "benign"]),
        ("PDAC_controls", ["control"]),
        ("PDAC_benign", ["benign"]),
    ]:
        d = eligible[eligible.stage.isin(["I", "II", *controls])]
        values = apply_bounds(d[["CA19-9"]], bounds)
        rows += evaluate_external(
            label, "CA19-9", d.stage, values["CA19-9"], cuts["CA19-9"]
        )
    pd.DataFrame(rows).to_csv(out / "external.csv", index=False)
    flow = []
    for name, d, markers in [
        ("Mi", mi, MARKERS),
        ("Li", li, ["CA125"]),
        ("Li_paired", li, ["CA125", "HE4"]),
        ("PDAC", pdac, ["CA19-9"]),
    ]:
        for s, g in d.groupby("stage"):
            flow.append(
                dict(
                    cohort=name,
                    stage=s,
                    total=len(g),
                    complete=len(g.dropna(subset=list(markers))),
                )
            )
    pd.DataFrame(flow).to_csv(out / "coverage.csv", index=False)
