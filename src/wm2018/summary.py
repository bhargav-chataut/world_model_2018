"""Average within track first. Bootstrap paired track differences, never isolated windows."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def csv_rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def paired(x, y):
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    assert d.shape == (12,)
    draws = (
        np.random.default_rng(22124).choice(d, (10000, len(d)), replace=True).mean(1)
    )
    return dict(
        diff=float(d.mean()),
        low=float(np.quantile(draws, 0.025)),
        high=float(np.quantile(draws, 0.975)),
        higher=int((d > 1e-10).sum()),
        tied=int((np.abs(d) <= 1e-10).sum()),
    )


def forecast_summary(run):
    base = run / "metrics"
    data = csv_rows(base / "windows.csv")
    seeds = list(range(8000, 8012))
    keys = [k for k in data[0] if k.startswith(("latent_", "rgb_"))]
    likelihood = csv_rows(base / "likelihood.csv")
    result = {}
    for drive in ["random", "moving"]:
        result[drive] = {}
        nll = [
            float(r["mdn_one_step_nll_per_coordinate"])
            for r in likelihood
            if r["drive"] == drive
        ]
        assert len(nll) == 12
        result[drive]["nll_per_dimension"] = float(np.mean(nll))
        for h in [1, 5, 10]:
            scores = []
            for seed in seeds:
                rows = [
                    r
                    for r in data
                    if (r["drive"], int(r["horizon"]), int(r["seed"]))
                    == (drive, h, seed)
                ]
                assert len(rows) == 30 and len(set(r["anchor"] for r in rows)) == 30
                scores.append([np.mean([float(r[k]) for r in rows]) for k in keys])
            scores = np.asarray(scores)
            assert np.isfinite(scores).all()
            s = {k: scores[:, i] for i, k in enumerate(keys)}
            out = {k: float(s[k].mean()) for k in keys}
            for model in ["lstm", "mdn"]:
                for metric in ["latent", "rgb"]:
                    k = metric + "_" + model
                    out[k + "_vs_hold"] = paired(s[k], s[metric + "_hold"])
                out[model + "_wrong_actions_cost"] = paired(
                    s["latent_" + model + "_shifted"], s["latent_" + model]
                )
            result[drive][str(h)] = out
    (base / "prediction_summary.json").write_text(json.dumps(result, indent=2))
    return result


def controller_summary(run):
    base = run / "metrics"
    data = csv_rows(base / "driving_test.csv")
    series = {}
    out = {}
    for m in ["memory", "vision", "reservoir", "random", "moving"]:
        records = sorted(
            [r for r in data if r["driver"] == m], key=lambda x: int(x["seed"])
        )
        assert [int(r["seed"]) for r in records] == list(range(8000, 8012))
        x = np.array([float(r["return"]) for r in records])
        assert np.isfinite(x).all()
        series[m] = x
        out[m] = {
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)),
            "median": float(np.median(x)),
            "min": float(x.min()),
            "max": float(x.max()),
            "per_seed": x.tolist(),
        }
        if m in ("memory", "vision", "reservoir"):
            for r in records:
                with np.load(
                    run / "driving_test" / (m + "_" + r["seed"] + ".npz")
                ) as d:
                    assert len(d["actions"]) == len(d["rewards"]) == int(r["steps"])
                    assert np.isclose(d["rewards"].sum(), float(r["return"]))
                    assert np.isfinite(d["actions"]).all()
                    assert np.all(
                        (d["actions"] >= [-1, 0, 0]) & (d["actions"] <= [1, 1, 1])
                    )
                    assert d["terminated"] or d["truncated"]
    for m in ["vision", "reservoir", "random"]:
        out["vs_" + m] = paired(series["memory"], series[m])
    (base / "driving_summary.json").write_text(json.dumps(out, indent=2))
    return out


def archive_summary(run, archive):
    data = np.stack(
        [np.load(archive / f"episode_{i:04d}.npz")["mu"] for i in range(100)]
    )
    assert data.shape == (100, 1000, 32)
    dz = np.diff(data, axis=1)
    zoom = float(np.mean(dz[:, :49] ** 2))
    late = float(np.mean(dz[:, 100:] ** 2))
    out = {"early_change_mse": zoom, "late_change_mse": late, "ratio": zoom / late}
    (run / "metrics/archive_summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if args.archive:
        print(archive_summary(args.run, args.archive))
    result = forecast_summary(args.run)
    for ds in ["random", "moving"]:
        for horizon in ["1", "5", "10"]:
            r = result[ds][horizon]
            print(
                ds,
                horizon,
                "hold, LSTM, MDN",
                *[round(r["latent_" + k], 7) for k in ("hold", "lstm", "mdn")],
            )
    control = controller_summary(args.run)
    for k in control:
        print(k, control[k].get("mean", control[k]))
