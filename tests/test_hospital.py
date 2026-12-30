from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from tumorml.batch_validation import align, batch_masks, seoul
from tumorml.hospital import FEATURES, PANELS, fit, thresholds
from tumorml.serum import SERUM_PANELS, nested_predictions, upper_cut
from tumorml.transfer import (
    apply_bounds,
    evaluate_external,
    li_data,
    mi_data,
    pdac_data,
    stage,
    workbook,
    CACHE,
    SOURCES,
)


def test_restricted_panels_and_units():
    assert set(FEATURES) == {"AFP", "CEA", "CA19-9", "CA125", "CA15-3", "HGF"}
    assert all(set(p) <= set(FEATURES) for p in PANELS.values())
    assert set().union(*SERUM_PANELS.values()) == {
        "CA19-9",
        "CA15-3",
        "HGF",
        "CEA",
        "betaHCG",
    }
    meta = pd.DataFrame({"stage": ["I", "NA"], "cancer": [1, 0]})
    with pytest.raises(ValueError, match="Unexpected panel"):
        fit("positive_logit", pd.DataFrame({"batch": [1, 2]}), meta)
    x = pd.DataFrame({"HGF": [0.0, 0.3, 12.0]})
    np.testing.assert_allclose(
        apply_bounds(x, {"HGF": [0.2, 10]}).HGF, np.log([0.2, 0.3, 10])
    )
    with pytest.raises(ValueError):
        apply_bounds(x.replace(0.3, np.nan), {"HGF": [0.2, 10]})


def test_strict_cuts_ties_and_finite_sample():
    p = np.arange(153, dtype=float)
    cuts = thresholds(pd.DataFrame({"m": p}))["m"]
    assert (p >= cuts["0.95"]).sum() == 7 and (p >= cuts["0.99"]).sum() == 1
    assert (p >= upper_cut(p, 0.99)).sum() == 0
    assert np.isinf(upper_cut([1.0, 2.0], 0.99))
    assert upper_cut([0.1] * 100, 0.95) > 0.1
    with pytest.raises(ValueError):
        upper_cut([np.nan], 0.99)


def test_parse_stages_and_reject_unknown():
    labels = pd.Series(["IA", "ⅠC3 (T1cN0M0)", "ⅡB (T2bN0M0)", "IIIA1", "ⅣB"])
    assert list(stage(labels)) == ["I", "I", "II", "III", "IV"]
    with pytest.raises(ValueError):
        stage(pd.Series(["IS_UNKNOWN"]))


def test_external_locked_not_recalibrated():
    y = pd.Series(["control", "benign", "I", "II"])
    values = np.array([0.5, 0.8, 0.4, 0.6])
    rows = evaluate_external("set", "marker", y, values, {"0.99": 0.6})
    assert [(r["group"], r["positive"]) for r in rows] == [
        ("negative", 1),
        ("cases", 1),
        ("I", 0),
        ("II", 1),
    ]
    assert rows[0]["rate"] == 0.5


def test_batch_isolation_and_midrank():
    d = pd.DataFrame(
        {
            "stage": ["control", "I", "II", "control"] * 5,
            "batch": np.repeat(np.arange(5), 4),
            "CEA": np.arange(20, dtype=float),
        }
    )
    for cal, val in batch_masks(d):
        assert not (cal & val).any() and d.stage[cal].eq("control").all()
        assert not set(d.batch[cal]) & set(d.batch[val])
    fit1 = nested_predictions(d, ["CEA"], ["0.95"])
    d.loc[d.batch == 1, "stage"] = "I"
    fit2 = nested_predictions(d, ["CEA"], ["0.95"])
    for scores1, scores2 in [
        (fit1[0], fit2[0]),
        (fit1[1]["serum", "0.95"], fit2[1]["serum", "0.95"]),
    ]:
        pd.testing.assert_series_equal(scores1[d.batch == 1], scores2[d.batch == 1])
    aligned = align(
        pd.DataFrame({"m": [1, 1, 2, 3]}),
        pd.DataFrame({"m": [0, 4]}),
        pd.DataFrame({"m": [1, 3, 4]}),
    )
    np.testing.assert_allclose(aligned.m, [1.0, 3.5, 4.0])


def test_reject_unverified_external(tmp_path, monkeypatch):
    import tumorml.transfer as transfer

    monkeypatch.setattr(transfer, "CACHE", tmp_path)
    (tmp_path / "seoul.xlsx").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="checksum"):
        workbook("seoul.xlsx", False)


@pytest.mark.skipif(
    not all((CACHE / name).is_file() for name in SOURCES),
    reason="Requires public external workbooks",
)
def test_verified_external_cohorts():
    pytest.importorskip("openpyxl")
    d = seoul(False)
    assert len(d) == 365 and d.batch.nunique() == 8
    assert d.HGF.max() <= 3.1 and d.CEA.max() == 126
    assert d.stage.value_counts().to_dict() == {"control": 181, "I": 89, "II": 95}
    assert mi_data(False).dropna(
        subset=list(PANELS["core4"])
    ).stage.value_counts().to_dict() == {"unstaged": 146, "control": 177}
    assert li_data(False).stage.value_counts()["I"] == 57
    assert pdac_data(False).dropna().stage.value_counts()["II"] == 71


def test_published_tables():
    folder = Path(__file__).resolve().parents[1] / "docs" / "phase3"
    scores = pd.read_csv(folder / "seoul.csv")
    batches = pd.read_csv(folder / "batches.csv")
    keys = ["mode", "method", "target"]
    groups = batches.groupby(keys)
    assert groups.size().eq(8).all()
    check = scores.set_index(keys).sort_index()
    np.testing.assert_array_equal(groups.fp.sum(), check.fp)
    np.testing.assert_array_equal(groups.tp.sum(), check.early_k)
    np.testing.assert_array_equal(check.I_k + check.II_k, check.early_k)
    np.testing.assert_allclose(check.specificity_rate, 1 - check.fp / 181)
