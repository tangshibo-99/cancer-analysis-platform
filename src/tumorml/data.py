"""Read the pinned CancerSEEK tables. Never infer the outcome or join on S6 patient ID."""

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

URL = "https://zenodo.org/api/records/7544181/files/DEcancer_datasets.zip/content"
SHA256 = "9bb7d47ee28c9d3c232d4bd87bd3cd6c45f33e9356031606d38ba168f6fa0a5b"
SOURCE = {
    "AFP": ("AFP (pg/ml)", 1000),
    "CEA": ("CEA (pg/ml)", 1000),
    "CA19-9": ("CA19-9 (U/ml)", 1),
    "CA125": ("CA-125 (U/ml)", 1),
}
MARKERS = tuple(SOURCE)
ROUTINE = {
    **SOURCE,
    "CA15-3": ("CA 15-3 (U/ml)", 1),
    "CYFRA21-1": ("CYFRA 21-1 (pg/ml)", 1000),
    "HE4": ("HE4 (pg/ml)", 1),
    "NSE": ("NSE (ng/ml)", 1),
}
EXTENDED = {
    **ROUTINE,
    "GDF15": ("GDF15 (ng/ml)", 1),
    "OPN": ("OPN (pg/ml)", 1000),
    "HGF": ("HGF (pg/ml)", 1000),
}
DEMOGRAPHICS = ("age", "male")
CANCERS = {
    "Breast",
    "Colorectum",
    "Esophagus",
    "Liver",
    "Lung",
    "Ovary",
    "Pancreas",
    "Stomach",
}
NUMERIC = re.compile(r"(\*{0,2})(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")


@dataclass
class Cohort:
    inputs: pd.DataFrame
    meta: pd.DataFrame
    audit: dict


def verify(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected archive checksum. Use Zenodo 7544181, version 1.0.0."
        )


def archive(path: Path, download: bool):
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"{path} missing. Supply --download or a local --archive."
            )
        with urlopen(URL, timeout=60) as r:
            raw = r.read(3_000_000)
        verify(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    raw = path.read_bytes()
    verify(raw)
    return raw


def marker_values(series, divisor=1):
    """S6: one star indicates below the lower limit, two above the upper limit."""
    if series.isna().any() or not series.astype(str).str.fullmatch(NUMERIC).all():
        raise ValueError(f"Missing or invalid value in {series.name}")
    parts = series.astype(str).str.extract(NUMERIC)
    v = (
        pd.to_numeric(parts[1].str.replace(",", "", regex=False) + parts[2].fillna(""))
        / divisor
    )
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError(f"Expected positive concentrations in {series.name}")
    return v, parts[0].str.len()


def assemble(clinical, protein, *, extended=False, panel=None):
    source = EXTENDED if extended else SOURCE
    if panel is not None:
        source = {m: EXTENDED[m] for m in panel}
    for table, key in [
        (clinical, "Plasma sample ID #"),
        (protein, "Sample ID #"),
        (clinical, "Patient ID #"),
    ]:
        ids = table[key].astype("string").str.strip()
        if ids.isna().any() or ids.isin(["", "NA"]).any() or not ids.is_unique:
            raise ValueError(
                f"Invalid or duplicate {key}. One index sample per patient required."
            )
    p = protein.set_index("Sample ID #").sort_index()
    c = clinical.set_index("Plasma sample ID #").sort_index()
    if not c.index.equals(p.index):
        raise ValueError("Unmatched sample keys")
    for key in ["Tumor type", "AJCC Stage"]:
        if not c[key].equals(p[key]):
            raise ValueError("Inconsistent labels: " + key)
    cancer, stage = c["Tumor type"], c["AJCC Stage"]
    y = cancer.ne("Normal").astype(int)
    if (
        not cancer.isin(CANCERS | {"Normal"}).all()
        or not stage[y.eq(1)].isin(["I", "II", "III"]).all()
        or not stage[y.eq(0)].eq("NA").all()
    ):
        raise ValueError("Unknown histology or inconsistent stage")
    age = pd.to_numeric(c["Age"])
    male = c["Sex"].map({"Male": 1, "Female": 0})
    if male.isna().any() or not age.between(0, 120).all():
        raise ValueError("Invalid age or sex")
    # Keep the S6 strings with their units until the estimator's input adapter.
    x = p[[col for col, _ in source.values()]].copy()
    x["age"], x["male"] = age, male
    flags = pd.DataFrame(
        {m: marker_values(x[col], divisor)[1] for m, (col, divisor) in source.items()}
    )
    audit = {
        "n": len(c),
        "cancer": int(y.sum()),
        "controls": int((1 - y).sum()),
        "patient_key_mismatches": int((p["Patient ID #"] != c["Patient ID #"]).sum()),
        "any_censored": int(flags.gt(0).any(axis=1).sum()),
        "below": flags.eq(1).sum().to_dict(),
        "above": flags.eq(2).sum().to_dict(),
        "stage_by_type": pd.crosstab(cancer, stage).to_dict(),
    }
    # Clinical patient IDs are verified unique. Export only a deterministic local row code.
    meta = pd.DataFrame({"cancer": y, "type": cancer, "stage": stage})
    x.index = meta.index = pd.RangeIndex(len(x), name="row")
    return Cohort(x, meta, audit)


def load(path, download=False, *, extended=False, panel=None):
    with ZipFile(io.BytesIO(archive(Path(path), download))) as z:

        def table(number):
            with z.open(f"cancerseek_data/table{number}.csv") as f:
                return pd.read_csv(
                    f, dtype=str, keep_default_na=False, encoding="utf-8-sig"
                )

        return assemble(table(4), table(6), extended=extended, panel=panel)
