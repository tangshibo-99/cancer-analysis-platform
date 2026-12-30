from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tumorml.data import MARKERS, ROUTINE, load
from tumorml.early import ALL, SEED, importance, objective, panels, transform
from tumorml.early_metrics import summarize
from tumorml.early_models import (
    TREES,
    check_weights,
    estimator,
    tabpfn_shap,
    tree_shap,
)
from tumorml.study import plan


def test_exact_shap_probability_interaction():
    import shap

    class Product:
        classes_ = [0, 1]

        def predict_proba(self, x):
            p = x.a * x.b
            return np.column_stack([1 - p, p])

    x = pd.DataFrame(
        {"a": [1.0, 0.0, 0.4], "b": [1.0, 1.0, 0.5], "dummy": [0.0, 0.0, 1.0]}
    )
    bg = x.iloc[:1] * 0
    result = tabpfn_shap(Product(), bg, x)
    np.testing.assert_allclose(result.a, [0.5, 0, 0.1])
    np.testing.assert_allclose(result.b, result.a)
    assert (result.dummy == 0).all() and (result.base == 0).all()
    reference = shap.ExactExplainer(lambda a: a[:, 0] * a[:, 1], bg.to_numpy())(
        x.to_numpy()
    )
    np.testing.assert_allclose(result[x.columns], reference.values, atol=1e-12)


def test_consensus_and_candidate_sets():
    stage = pd.Series(["I", "II", "II", "NA"])
    frame = pd.DataFrame(0.0, index=stage.index, columns=ALL)
    frame["AFP"] = [-2.0, 0.0, 0.0, 100.0]
    frame["CEA"] = [0.0, 1.0, 1.0, 0.0]
    ranks = importance({n: frame * (i + 1) for i, n in enumerate(TREES)}, stage)
    assert ranks.loc["AFP", "share"] == pytest.approx(2 / 3)
    choices = panels(ranks.index)
    assert choices["top2"] == ("AFP", "CEA")
    assert choices["core4"] == MARKERS
    assert set(choices["routine_top6"]) <= set(ROUTINE)
    assert len(choices) == 12


def test_locked_and_descriptive_roc_are_separate():
    meta = pd.DataFrame(
        {"stage": ["NA"] * 100 + ["I", "II", "II"], "cancer": [0] * 100 + [1] * 3}
    )
    p = np.arange(100) / 100
    scores = pd.DataFrame(
        {"tree4": np.r_[p, 0.91, 0.97, 0.98], "new": np.r_[p, 0.96, 0.95, 0.99]}
    )
    cuts = {m: {"0.95": 0.96, "0.99": 1.0} for m in scores}
    metrics = summarize(meta, scores, cuts).set_index(["mode", "target", "model"])
    row = metrics.loc["locked", 0.95, "new"]
    assert (row.fp, row.I_k, row.II_k, row.early_gain, row.early_loss) == (
        4,
        1,
        1,
        1,
        1,
    )
    assert row.early_delta == 0 and row.early_n == 3
    assert metrics.loc[("roc", 0.95, "new"), "fp"] == 5
    assert metrics.loc[("roc", 0.99, "new"), "fp"] == 1
    assert objective(meta, scores.new)["objective"] == pytest.approx(0.625)
    assert cuts["new"]["0.95"] == 0.96
    with pytest.raises(ValueError, match="misaligned"):
        summarize(meta, scores.iloc[::-1], cuts)
    with pytest.raises(ValueError, match="early stages"):
        summarize(meta.replace("II", "III"), scores, cuts)


def test_reject_unexpected_checkpoint(tmp_path):
    path = tmp_path / "bad.ckpt"
    path.write_bytes(b"not model weights")
    with pytest.raises(ValueError, match="checksum"):
        check_weights(path=path)


@pytest.mark.parametrize("name", TREES)
def test_native_shap_reconstructs(name):
    pytest.importorskip(name.lower())
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(200, 4)), columns=MARKERS)
    m = estimator(name, SEED).fit(x.iloc[:160], (x.CEA.iloc[:160] > 0).astype(int))
    values = tree_shap(name, m, x.iloc[160:])
    assert values.CEA.abs().mean() > 0
    assert values.shape == (40, 5)


ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "cancerseek.zip"


@pytest.mark.skipif(
    not ARCHIVE.exists(), reason="Requires local public CancerSEEK archive"
)
def test_extended_cohort_preserves_split_and_excludes_holdout_limits():
    c = load(ARCHIVE, extended=True)
    first = load(ARCHIVE)
    pd.testing.assert_frame_equal(first.inputs, c.inputs[first.inputs.columns])
    pd.testing.assert_frame_equal(first.meta, c.meta)
    parts = plan(c.meta, SEED)
    tr = parts.index[(parts.set == "train") & c.meta.stage.ne("III")]
    cal = parts.index[(parts.set == "threshold") & c.meta.cancer.eq(0)]
    test = parts.index[(parts.set == "test") & c.meta.stage.ne("III")]
    assert len(tr) == 847 and len(cal) == 153
    assert c.meta.stage.loc[test].value_counts().to_dict() == {
        "NA": 203,
        "I": 50,
        "II": 125,
    }
    a, _, bounds = transform(c.inputs, tr, cal)
    c.inputs.loc[cal, "OPN (pg/ml)"] = "*999999"
    b, _, new_bounds = transform(c.inputs, tr, cal)
    assert bounds == new_bounds
    pd.testing.assert_frame_equal(a, b)
