"""Portable, offline replay. Only the two supplied test windows are required."""

import csv
from pathlib import Path

import numpy as np
import torch

from .common import digest, encode_frames, load_vae, mixture, original, read
from .evaluate import STEPS, decode, errors, predict


def verify_weights(weights):
    for line in (weights / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if digest(weights / name) != sha:
            raise RuntimeError(f"Checksum mismatch for {name}")
    assert digest(weights / "vae_epoch_10.pt") == read(weights / "mdnrnn.pt")["vae_sha"]
    for mode in ["memory", "vision", "reservoir"]:
        p = read(weights / (mode + ".pt"))
        model = "reservoir_net" if mode == "reservoir" else "mdnrnn"
        assert p["mdn_sha"] == digest(weights / (model + ".pt"))
        assert p["vae_sha"] == digest(weights / "vae_epoch_10.pt")


@torch.inference_mode()
def replay(pct=90, root=Path("."), out=None):
    weights = root / "weights"
    vae = load_vae(weights / "vae_epoch_10.pt", "cpu")
    rnn = original(weights / "rnn_epoch_5.pt")
    mdn = mixture(weights / "mdnrnn.pt")
    with np.load(root / "results/examples" / f"drive_{pct}.npz") as e:
        seed, t = int(e["seed"]), int(e["anchor"])
        past = torch.from_numpy(encode_frames(vae, e["context"], "cpu")[0])[None]
        a = torch.from_numpy(e["past_actions"])[None]
        controls = torch.from_numpy(e["controls"])[None]
        truth = e["truth"]
    ranks = np.array(STEPS) - 1
    lstm = predict(rnn, past, a, controls)[:, ranks]
    mean = predict(mdn, past, a, controls, True)[:, ranks]
    target = torch.from_numpy(encode_frames(vae, truth, "cpu")[0])[None]
    imgs = [truth] + [
        (decode(vae, z)[0].permute(0, 2, 3, 1) * 255).round().byte().numpy()
        for z in (target, lstm, mean)
    ]
    with (root / "results/windows.csv").open() as f:
        recorded = [
            r
            for r in csv.DictReader(f)
            if r["drive"] == "moving"
            and (int(r["seed"]), int(r["anchor"])) == (seed, t)
        ]
    assert [int(r["horizon"]) for r in recorded] == STEPS
    print(f"Track {seed} at t={t}     +1        +5       +10")
    for name, z in [("hold", past[:, -1:]), ("lstm", lstm), ("mdn", mean)]:
        err = errors(z, target)[0]
        expected = np.array([float(r["latent_" + name]) for r in recorded])
        np.testing.assert_allclose(err, expected, rtol=3.0e-4, atol=3.0e-6)
        print(f"{name:>17}  " + " ".join(f"{x:.6f}" for x in err))
    if out:
        from .figures import frame_panel

        Path(out).parent.mkdir(exist_ok=True, parents=True)
        frame_panel(imgs, seed, t, pct, out)
    return imgs
