"""Patient pairing and batch-level resampling for phase IV."""

import numpy as np
import pandas as pd

from .evaluate import wilson

GROUPS = ("control", "I", "II", "early")


def drift(d, ref, versions, out):
    rows = []
    for batch, controls in d[d.stage == "control"].groupby("batch"):
        idx = controls.index
        row = dict(
            batch=batch,
            controls=len(idx),
            reference_min=int(ref.local_n.loc[idx].min()),
            reference_max=int(ref.local_n.loc[idx].max()),
        )
        for key in ("four", "other", "local"):
            v = versions[key].loc[idx, "HGF"]
            row[key + "_median"] = v.median()
            row[key + "_q75"] = v.quantile(0.75)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "hgf_by_batch.csv", index=False)


def bootstrap_rates(stages, score, positive, weights, target, recompute):
    """Each weight row counts how often each patient's entire batch was drawn."""
    neg = stages == "control"
    if recompute:
        order = np.flatnonzero(neg)[np.argsort(score[neg])]
        counts = np.cumsum(weights[:, order], axis=1)
        ranks = np.ceil(counts[:, -1] * target)
        cut = score[order[np.argmax(counts >= ranks[:, None], axis=1)]]
        flags = score[None, :] > cut[:, None]
    else:
        flags = positive[None, :]
    hits = weights * flags
    rates = {}
    for s in GROUPS:
        mask = ~neg if s == "early" else stages == s
        n = weights[:, mask].sum(axis=1)
        rate = hits[:, mask].sum(axis=1) / n
        rates[s] = 1 - rate if s == "control" else rate
    return rates


def results(data, records, out):
    stage = data.stage.to_numpy()
    groups = {s: stage == s for s in GROUPS}
    groups["early"] = ~groups["control"]
    batches, codes = np.unique(data.batch, return_inverse=True)
    rng = np.random.default_rng(1234)
    counts = rng.multinomial(
        len(batches), np.full(len(batches), 1 / len(batches)), size=5000
    )
    weights = counts[:, codes].astype(np.int16)
    metrics = []
    per_batch = []
    cache = {}
    for study, method, mode, t, positive, scores in records:
        if (
            not positive.index.equals(data.index)
            or not scores.index.equals(data.index)
            or positive.isna().any()
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid or misaligned held-out predictions")
        flags = positive.to_numpy(dtype=bool)
        key = dict(study=study, method=method, mode=mode, target=t)
        row = dict(key)
        for s, mask in groups.items():
            n = int(mask.sum())
            k = int(flags[mask].sum())
            label = s
            if s == "control":
                label = "specificity"
                row["fp"] = k
                k = n - k
            lo, hi = wilson(k, n)
            row.update(
                {
                    f"{label}_n": n,
                    f"{label}_k": k,
                    f"{label}_rate": k / n,
                    f"{label}_lo": lo,
                    f"{label}_hi": hi,
                }
            )
        metrics.append(row)
        for batch in batches:
            subset = data.batch.to_numpy() == batch
            by = dict(**key, batch=batch)
            for s in ("control", "I", "II"):
                mask = groups[s] & subset
                by[s + "_n"] = int(mask.sum())
                by[s + "_positive"] = int(flags[mask].sum())
            per_batch.append(by)
        draws = bootstrap_rates(
            stage, scores.to_numpy(), flags, weights, t, mode == "roc"
        )
        cache[study, mode, t, method] = (flags, draws)
    paired = []
    for (study, mode, t, method), (flags, draws) in cache.items():
        if method == "without":
            continue
        for ref in ["without"] if method == "four" else ["without", "four"]:
            baseline, base_draws = cache[study, mode, t, ref]
            for group, mask in groups.items():
                current, previous = flags[mask], baseline[mask]
                if group == "control":
                    current, previous = ~current, ~previous
                gain = int((current & ~previous).sum())
                loss = int((previous & ~current).sum())
                lo, hi = np.quantile(draws[group] - base_draws[group], [0.025, 0.975])
                paired.append(
                    dict(
                        study=study,
                        mode=mode,
                        target=t,
                        method=method,
                        reference=ref,
                        group=group,
                        n=len(current),
                        gain=gain,
                        loss=loss,
                        delta=(gain - loss) / len(current),
                        lo=lo,
                        hi=hi,
                    )
                )
    for name, rows in [
        ("metrics", metrics),
        ("paired", paired),
        ("batches", per_batch),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
