from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from tumorml.hgf import FOUR, THREE, held_batch_cuts, references, rescale, run
from tumorml.hgf_metrics import bootstrap_rates
from tumorml.transfer import CACHE

TABLES = Path(__file__).resolve().parents[1] / "docs" / "phase4"


def example():
    return pd.DataFrame(
        dict(
            batch=np.repeat([1, 2, 3], 40),
            stage=(["control"] * 30 + ["I"] * 5 + ["II"] * 5) * 3,
            HGF=np.linspace(0.05, 0.8, 120),
            CEA=2.0,
            **{"CA19-9": 11.0, "CA15-3": 9.0},
        )
    )


def test_panels_and_reference_isolation():
    assert FOUR == ("CA19-9", "CA15-3", "HGF", "CEA")
    assert THREE == ("CA19-9", "CA15-3", "CEA")
    d = example()
    ref = references(d)
    idx = d.index[0]
    fold = (d.batch == d.batch.loc[idx]) & ref.fold.eq(ref.fold.loc[idx])
    modified = d.copy()
    modified.loc[fold, "HGF"] = 99
    modified.loc[fold, "stage"] = "II"
    pd.testing.assert_frame_equal(ref.loc[fold], references(modified).loc[fold])
    changed_cases = d.copy()
    changed_cases.loc[d.stage != "control", "HGF"] = 0
    pd.testing.assert_frame_equal(ref, references(changed_cases))
    with pytest.raises(ValueError, match="Insufficient"):
        references(d.assign(stage="I"))


def test_correct_only_hgf_and_remove_multiplicative_batch_shift():
    d = example()
    shifted = d.copy()
    shifted.loc[d.batch == 1, "HGF"] *= 4.0
    a = rescale(d, references(d).local_q75, 0.2)
    b = rescale(shifted, references(shifted).local_q75, 0.2)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a[list(THREE)], d[list(THREE)])
    with pytest.raises(ValueError):
        rescale(d, pd.Series(0, index=d.index), 0.2)
    with pytest.raises(ValueError):
        references(d.assign(HGF=np.nan))


def test_held_batch_threshold_does_not_use_held_labels_or_scores():
    d = example()
    records = []
    held_batch_cuts(d, d.HGF, audit=records)
    d.loc[d.batch == 2, ["stage", "HGF"]] = ["I", 1e8]
    other = []
    held_batch_cuts(d, d.HGF, audit=other)
    for rows in [records, other]:
        assert len(rows) == 6
    assert [r for r in records if r["batch"] == 2] == [
        r for r in other if r["batch"] == 2
    ]
    with pytest.raises(ValueError):
        held_batch_cuts(d, d.HGF.iloc[::-1])


def test_roc_resampling_recomputes_tied_thresholds():
    stage = np.array(["control", "control", "I", "II"] * 2)
    score = np.array([0.2, 0.2, 0.2, 0.9, 0.1, 0.8, 0.6, 0.9])
    weights = np.array([[1] * 8, [2] * 4 + [0] * 4])
    rates = bootstrap_rates(stage, score, score > 0.2, weights, 0.75, True)
    np.testing.assert_allclose(rates["control"], [0.75, 1])
    np.testing.assert_allclose(rates["I"], [0.5, 0])
    np.testing.assert_allclose(rates["II"], [1, 1])


def test_aggregates_reconcile_and_reproduce_phase3():
    metrics = pd.read_csv(TABLES / "metrics.csv")
    batches = pd.read_csv(TABLES / "batches.csv")
    keys = ["study", "mode", "target", "method"]
    table = metrics.set_index(keys).sort_index()
    groups = batches.groupby(keys)
    assert groups.size().eq(8).all()
    for name, field in [("control", "fp"), ("I", "I_k"), ("II", "II_k")]:
        np.testing.assert_array_equal(groups[name + "_positive"].sum(), table[field])
    for row in pd.read_csv(TABLES / "paired.csv").itertuples():
        key = (row.study, row.mode, row.target)
        field = "specificity_k" if row.group == "control" else row.group + "_k"
        diff = (
            table.loc[(*key, row.method), field]
            - table.loc[(*key, row.reference), field]
        )
        assert diff == row.gain - row.loss
        assert row.delta == pytest.approx(diff / row.n)
    prior = pd.read_csv(TABLES.parent / "phase3" / "seoul.csv")
    for row in prior[prior.method == "four_CEA"].itertuples():
        mode = "roc" if row.mode == "serum_roc" else row.mode
        actual = table.loc[("serum", mode, row.target, "four")]
        assert (actual.fp, actual.I_k, actual.II_k) == (row.fp, row.I_k, row.II_k)


@pytest.mark.skipif(
    not ((CACHE / "seoul.xlsx").is_file() and Path("data/cancerseek.zip").is_file()),
    reason="Needs both public datasets",
)
def test_phase4_end_to_end(tmp_path):
    pytest.importorskip("openpyxl")
    out = tmp_path / "run"
    run(out)
    for file in TABLES.glob("*.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(out / file.name), pd.read_csv(file), atol=1e-7, rtol=1e-7
        )
    audit = pd.read_csv(out / "cutoffs.csv")
    assert len(audit) == 3 * 8 * 2 and audit.controls.between(153, 162).all()
    assert (audit.conservative >= audit.recalibrated).all()
