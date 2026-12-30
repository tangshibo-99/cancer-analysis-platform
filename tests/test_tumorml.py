import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from tumorml.data import MARKERS, SOURCE, assemble, load, marker_values, verify
from tumorml.evaluate import (
    discrimination,
    evaluate,
    paired_intervals,
    threshold_at_specificity,
)
from tumorml.explain import explain
from tumorml.models import AssayTransform, columns, fit_model, score
from tumorml.study import plan, run


def sample(n=120):
    rng = np.random.default_rng(3)
    values = pd.DataFrame(
        {key: rng.integers(10, 300, n).astype(str) for key, _ in SOURCE.values()}
    )
    values["age"] = rng.integers(30, 80, n)
    values["male"] = rng.integers(0, 2, n)
    return values


def paired_tables():
    p = sample(2).drop(columns=["age", "male"])
    p["Tumor type"] = ["Breast", "Normal"]
    p["AJCC Stage"] = ["I", "NA"]
    p["Sample ID #"] = ["b", "a"]
    p["Patient ID #"] = ["NL", "NL"]
    c = p[["Sample ID #", "Tumor type", "AJCC Stage"]].rename(
        columns={"Sample ID #": "Plasma sample ID #"}
    )
    c["Patient ID #"] = ["p1", "p2"]
    c["Age"], c["Sex"] = ["55", "50"], ["Female", "Male"]
    return c, p


def test_data_alignment():
    c, p = paired_tables()
    cohort = assemble(c.iloc[::-1], p)
    assert list(cohort.meta.cancer) == [0, 1]
    assert cohort.inputs.iloc[0, 0] == p.iloc[1, 0]
    assert not set(cohort.inputs).intersection(c.columns)
    with pytest.raises(ValueError, match="duplicate"):
        assemble(c.assign(**{"Patient ID #": ["p1", "p1"]}), p)
    with pytest.raises(ValueError, match="Unmatched"):
        assemble(c, p.iloc[:1])
    with pytest.raises(ValueError, match="Inconsistent"):
        assemble(c, p.assign(**{"AJCC Stage": ["II", "NA"]}))


def test_bad_download():
    with pytest.raises(ValueError, match="checksum"):
        verify(b"not the public study")


@pytest.mark.parametrize("raw", ["nan", None, "0", "-10", "1,2", "***3", ">4", "4 mg"])
def test_invalid_measurement(raw):
    with pytest.raises(ValueError):
        marker_values(pd.Series([raw]))


def test_units_and_heldout_limits():
    key = SOURCE["AFP"][0]
    train = pd.DataFrame(
        {key: ["*750", "*850", "800", "1,000.00", "**5,000", "**6,000"]}
    )
    test = pd.DataFrame({key: ["*900", "**8,000", "500", "900", "40,000"]})
    a = AssayTransform(("AFP",)).fit(train)
    assert a.bounds_ == {"AFP": [0.85, 5.0]}
    np.testing.assert_allclose(np.exp(a.transform(test).AFP), [0.85, 5, 0.85, 0.9, 5])
    assert a.bounds_ == {"AFP": [0.85, 5.0]}
    b = AssayTransform(("AFP",), stress=True).fit(train)
    np.testing.assert_allclose(np.exp(b.transform(test).AFP), [0.9, 8, 0.5, 0.9, 40])
    with pytest.raises(ValueError, match="schema"):
        a.transform(train.rename(columns={key: "AFP (ng/ml)"}))
    with pytest.raises(ValueError, match="allowlist"):
        AssayTransform(("cancer",)).fit(train)


def test_no_leakage_reordered_inference_and_real_heldout_shap(tmp_path):
    x = sample(200)
    y = (x.iloc[:, 0].astype(int) > 155).astype(int)
    model = fit_model("tree4", x.iloc[:160].assign(cancer=y[:160]), y[:160], 42)
    new = x.iloc[160:][columns(MARKERS)]
    p = score(model, new)
    joblib.dump(model, tmp_path / "tree.joblib")
    restored = joblib.load(tmp_path / "tree.joblib")
    np.testing.assert_allclose(restored.predict_proba(new.iloc[:, ::-1])[:, 1], p)
    with pytest.raises(ValueError, match="schema"):
        restored.predict_proba(new.assign(Target=1))
    with pytest.raises(ValueError, match="schema"):
        restored.predict_proba(new.iloc[:, 1:])
    e = explain(restored, new, p)
    assert len(e) == 40 and e.filter(regex="^phi_").shape == (40, 4)
    np.testing.assert_allclose(expit(e.base + e.filter(regex="^phi_").sum(axis=1)), p)
    with pytest.raises(AssertionError):
        explain(restored, new, 1 - p)


def test_specificity_ties_and_positive_class():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.4, 0.9, 0.3, 0.6])
    cutoff = threshold_at_specificity(y, s, 0.75)
    assert 0.4 < cutoff < 0.6
    out = evaluate(y, s, cutoff)
    assert out["sensitivity"] == 0.5 and out["specificity"] == 0.75
    assert out["tp"] == out["fn"] == out["fp"] == 1
    assert discrimination([0, 1], [1, 0])["auroc"] == 0
    assert evaluate([1, 1], [0.1, 0.2], 0.5)["specificity"] is None
    assert evaluate([0, 0], [0.1, 0.2], 0.5)["sensitivity"] is None
    assert discrimination([1, 1], [0.1, 0.2])["auroc"] is None
    with pytest.raises(ValueError):
        threshold_at_specificity([1, 1], [0.1, 0.2], 0.95)
    ci = paired_intervals(y, dict.fromkeys(["tree4", "tree6", "age_sex"], s), 42, 10)
    assert ci.estimate.iloc[0] == pytest.approx(roc_auc_score(y, s))
    assert ci.estimate.iloc[-1] == 0


def test_split_deterministic_no_overlap():
    meta = pd.DataFrame({"stage": ["I", "II", "III", "NA"] * 60})
    p = plan(meta, 123)
    pd.testing.assert_frame_equal(plan(meta, 123), p)
    assert set(p["set"]) == {"train", "threshold", "test"}
    assert (p.fold.ge(0) == p["set"].eq("train")).all()
    assert set(p.fold) == {-1, 0, 1, 2, 3, 4}
    with pytest.raises(ValueError):
        plan(pd.concat([meta, meta]), 123)


ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "cancerseek.zip"


@pytest.mark.skipif(
    not ARCHIVE.exists(), reason="Fetch the public archive with bash run.sh first"
)
def test_complete_public_workflow(tmp_path):
    d = load(ARCHIVE)
    assert (d.audit["n"], d.audit["cancer"], d.audit["any_censored"]) == (
        1817,
        1005,
        1645,
    )
    run(d, tmp_path)
    splits = pd.read_csv(tmp_path / "splits.csv", index_col="row")
    oof = pd.read_csv(tmp_path / "oof_predictions.csv", index_col="row")
    test = pd.read_csv(tmp_path / "test_predictions.csv", index_col="row")
    assert set(oof.index) == set(splits.index[splits["set"] == "train"])
    assert set(test.index) == set(splits.index[splits["set"] == "test"])
    assert "limits_as_values" not in test
    bundle = joblib.load(tmp_path / "tree4.joblib")
    threshold = pd.read_csv(
        tmp_path / "threshold_predictions.csv",
        index_col="row",
        float_precision="round_trip",
    )
    assert set(threshold.index) == set(splits.index[splits["set"] == "threshold"])
    assert bundle["cutoff"] == threshold_at_specificity(
        threshold.cancer, threshold.tree4, 0.95
    )
    assert not set(threshold.index).intersection(test.index)
    assert bundle["features"] == list(columns(MARKERS))
    x = d.inputs.loc[test.index, bundle["features"]]
    p = bundle["model"].predict_proba(x)[:, 1]
    np.testing.assert_allclose(p, test.tree4)
    for key in ["tree4", "tree6", "limits_as_values"]:
        frame = pd.read_csv(tmp_path / f"oof_shap_{key}.csv", index_col="row")
        np.testing.assert_allclose(
            expit(frame.base + frame.filter(regex="^phi_").sum(axis=1)), oof[key]
        )
    assert json.loads((tmp_path / "locked.json").read_text())["primary"] == "tree4"
    assert (tmp_path / "report.html").read_text().count("data:image/png;base64,") >= 4
    assert (tmp_path / "manifest.json").exists()


def test_test_rows_cannot_affect_training_or_threshold(tmp_path):
    from tumorml.study import lock_models

    x = sample(220)
    y = (x["CEA (pg/ml)"].astype(int) > 160).astype(int).rename("cancer")

    def learn():
        fitted = fit_model("tree4", x.iloc[:140], y.iloc[:140], 1234)
        threshold = lock_models(
            {"tree4": fitted}, x.iloc[140:180], y.iloc[140:180], 1234, tmp_path
        )
        return threshold, score(fitted, x.iloc[:140])

    first, baseline = learn()
    y.iloc[180:] = 1 - y.iloc[180:]
    x.loc[180:, "CEA (pg/ml)"] = "*12345"
    second, new = learn()
    assert first == second
    np.testing.assert_array_equal(baseline, new)
