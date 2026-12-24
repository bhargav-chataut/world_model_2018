"""Check the published weights against the actual numbers in the report."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from src.wm2018.replay import replay, verify_weights
from src.wm2018.summary import paired


class TestRelease(unittest.TestCase):
    def test_examples(self):
        torch.set_num_threads(1)
        verify_weights(Path("weights"))
        for pct in [50, 90]:
            images = replay(pct)
            self.assertEqual(len(images), 4)
            self.assertTrue(all(i.shape == (3, 64, 64, 3) for i in images))

    def test_returns(self):
        file = Path("results/driving_test.csv")
        with file.open() as f:
            rows = list(csv.DictReader(f))
        ref = json.loads(Path("results/driving_summary.json").read_text())
        series = {}
        self.assertEqual(len(rows), 60)
        with np.load("results/control_traces.npz") as traces:
            for mode in ["random", "moving", "vision", "memory", "reservoir"]:
                trials = sorted(
                    (r for r in rows if r["driver"] == mode),
                    key=lambda r: int(r["seed"]),
                )
                self.assertEqual(
                    [int(r["seed"]) for r in trials], list(range(8000, 8012))
                )
                x = np.array([float(r["return"]) for r in trials])
                np.testing.assert_allclose(x, ref[mode]["per_seed"])
                np.testing.assert_allclose(traces[mode + "_rewards"].sum(1), x)
                self.assertAlmostEqual(x.mean(), ref[mode]["mean"])
                series[mode] = x
        for k in ["random", "vision", "reservoir"]:
            agreement = paired(series["memory"], series[k])
            for key, val in agreement.items():
                self.assertAlmostEqual(val, ref["vs_" + k][key])

    def test_window_means(self):
        with open("results/windows.csv") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 2160)
        ref = json.loads(Path("results/prediction_summary.json").read_text())
        for drive in ("moving", "random"):
            for horizon in ("1", "5", "10"):
                rows = [
                    r for r in data if (r["drive"], r["horizon"]) == (drive, horizon)
                ]
                self.assertEqual(len(rows), 360)
                for key in (
                    "latent_hold",
                    "latent_lstm",
                    "latent_mdn",
                    "rgb_mdn",
                    "rgb_last_rgb",
                ):
                    self.assertAlmostEqual(
                        np.mean([float(r[key]) for r in rows]), ref[drive][horizon][key]
                    )


if __name__ == "__main__":
    unittest.main()
