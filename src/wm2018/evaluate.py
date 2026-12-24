"""Closed-loop latent feedback with known controls. Future images enter only the scoring pass."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.models.rnn import RNNModel

from .common import (
    archive_check,
    cache_split,
    digest,
    load_vae,
    mixture,
    original,
    read,
)

STEPS = [1, 5, 10]
CONTEXT = 32


def predict(model, past, prior_controls, future_controls, probabilistic=False):
    """Past is [B,32,32]. Controls are [B,31,3] then [B,10,3], beginning at a_t."""
    assert past.shape[1] == prior_controls.shape[1] + 1
    context = past[:, :-1]
    if probabilistic:
        _, state = model.history(context, prior_controls)
    else:
        _, state = model.rnn(torch.cat([context, prior_controls], -1))
    z = past[:, -1:]
    predictions = []
    for a in future_controls.split(1, dim=1):
        if probabilistic:
            params, state = model(z, a, state)
            z = model.mean(params, z)
        else:
            hidden, state = model.rnn(torch.cat([z, a], -1), state)
            z = model.output_layer(hidden)
        predictions.append(z)
    return torch.cat(predictions, 1)


def errors(x, y):
    return (x - y).square().flatten(start_dim=2).mean(-1).numpy()


def decode(vae, z):
    batch, length, dim = z.shape
    return torch.cat([vae.decode(part) for part in z.reshape(-1, dim).split(64)]).view(
        batch, length, 3, 64, 64
    )


@torch.inference_mode()
def evaluate(
    root, checkpoints, verify=False, archive=Path("latent_data"), raw=Path("data")
):
    test = root / "challenge"
    vae_path = checkpoints / "vae_epoch_10.pt"
    rnn_path = checkpoints / "rnn_epoch_5.pt"
    mdn_path = root / "models/mdnrnn.pt"
    assert read(mdn_path)["vae_sha"] == digest(vae_path)
    cache_split(root, "challenge", vae_path)
    baseline = original(rnn_path)
    mdn = mixture(mdn_path)
    vae = load_vae(vae_path, "cpu").requires_grad_(False)
    torch.manual_seed(1224)
    blank = RNNModel().eval()
    metrics = root / "metrics"
    metrics.mkdir(exist_ok=True, parents=True)
    metadata = {
        "project_vae": digest(vae_path),
        "project_lstm": digest(rnn_path),
        "mdn": digest(mdn_path),
        "lstm_epochs": read(rnn_path)["num_epochs"],
        "lstm_reported_val": read(rnn_path)["val_loss"],
        "mdn_best_epoch": read(mdn_path)["best_epoch"],
        "context": CONTEXT,
        "test_seeds": list(range(8000, 8012)),
    }
    if verify:
        metadata["archive_check"] = archive_check(
            vae_path, archive / "episode_0099.npz", raw / "episode_0099.npz"
        )
    (metrics / "checkpoint_check.json").write_text(json.dumps(metadata, indent=2))
    rows = []
    likelihood = []
    examples = []
    for seed in range(8000, 8012):
        for kind in ("random", "moving"):
            filename = f"{kind}_{seed}.npz"
            with np.load(root / "features/challenge" / filename) as data:
                z = torch.from_numpy(data["mu"])
                a = torch.from_numpy(data["actions"])
            # The first second of Gymnasium's camera zoom is excluded even from history.
            at = torch.arange(100, len(z) - max(STEPS), 30)
            assert len(at) > 1
            history = at[:, None] + torch.arange(1 - CONTEXT, 1)
            past = z[history]
            prior = a[history[:, :-1]]
            future = a[at[:, None] + torch.arange(max(STEPS))]
            take = torch.tensor(STEPS) - 1
            saved = predict(baseline, past, prior, future)
            mix = predict(mdn, past, prior, future, True)
            # Force alignment with the published one-step forward method.
            first_input = torch.cat([past, torch.cat([prior, future[:, :1]], 1)], -1)
            torch.testing.assert_close(
                saved[:, 0], baseline(first_input)[:, -1], atol=1e-5, rtol=1e-5
            )
            shifted = future.roll(len(at) // 2, dims=0)
            forecasts = {
                "hold": past[:, -1:].expand(-1, len(STEPS), -1),
                "lstm": saved[:, take],
                "mdn": mix[:, take],
                "lstm_shifted": predict(baseline, past, prior, shifted)[:, take],
                "mdn_shifted": predict(mdn, past, prior, shifted, True)[:, take],
                "untrained": predict(blank, past, prior, future)[:, take],
            }
            # No subsequent state is used by the predictors.
            truth_idx = at[:, None] + torch.tensor(STEPS)
            target = z[truth_idx]
            params, _ = mdn(first_input[:, :, :32], first_input[:, :, 32:])
            nll = mdn.nll(tuple(p[:, -1:] for p in params), past[:, -1:], target[:, :1])
            likelihood.append((kind, seed, len(at), float(nll)))
            with np.load(test / filename) as d:
                real = torch.from_numpy(d["frames"])
                assert torch.equal(a, torch.from_numpy(d["actions"]))
            target_rgb = real[truth_idx].permute(0, 1, 4, 2, 3).float() / 255.0
            initial_rgb = real[at].permute(0, 3, 1, 2).float()[:, None] / 255.0
            latent = {k: errors(v, target) for k, v in forecasts.items()}
            visual = {"last_rgb": errors(initial_rgb, target_rgb)}
            imgs = {}
            for name, seq in {
                "hold": past[:, -1:],
                "lstm": forecasts["lstm"],
                "mdn": forecasts["mdn"],
                "reconstruction": target,
            }.items():
                rgb = decode(vae, seq)
                visual[name] = errors(rgb, target_rgb)
                imgs[name] = (rgb.permute(0, 1, 3, 4, 2) * 255).round().byte().numpy()
            for i, t in enumerate(at.tolist()):
                for j, h in enumerate(STEPS):
                    rows.append(
                        {
                            "drive": kind,
                            "seed": seed,
                            "anchor": t,
                            "horizon": h,
                            **{
                                "latent_" + k: float(v[i, j]) for k, v in latent.items()
                            },
                            **{"rgb_" + k: float(v[i, j]) for k, v in visual.items()},
                        }
                    )
                if kind == "moving":
                    examples.append(
                        (
                            float(latent["hold"][i, -1]),
                            seed,
                            t,
                            real[t].numpy(),
                            real[truth_idx[i]].numpy(),
                            imgs["reconstruction"][i],
                            imgs["lstm"][i],
                            imgs["mdn"][i],
                            future[i].numpy(),
                        )
                    )
            print("evaluated", kind, seed, len(at), "windows", flush=True)
    with (metrics / "windows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (metrics / "likelihood.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drive", "seed", "windows", "mdn_one_step_nll_per_coordinate"])
        w.writerows(likelihood)
    # Predefined choices by true motion. Neither model's error selects an illustration.
    examples.sort(key=lambda x: (x[0], x[1], x[2]))
    for rank in (50, 90):
        ex = examples[int((len(examples) - 1) * rank / 100)]
        names = [
            "change",
            "seed",
            "anchor",
            "current",
            "actual",
            "reconstruction",
            "lstm",
            "mdn",
            "actions",
        ]
        np.savez_compressed(metrics / f"example_{rank}.npz", **dict(zip(names, ex)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--archive", type=Path, default=Path("latent_data"))
    p.add_argument("--raw", type=Path, default=Path("data"))
    args = p.parse_args()
    evaluate(args.run, args.checkpoints, args.verify, args.archive, args.raw)
