"""Train a probabilistic dynamics model on whole-episode train splits."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .common import cache_split, digest, episodes
from .mixture import MixtureRNN


def chunks(data, epoch=0, length=32):
    # A new start offset on each pass covers internal chunk boundaries without concatenating tracks.
    offset = (epoch * 11) % length
    return torch.cat(
        [
            e[offset:].unfold(0, length + 1, length).transpose(1, 2)
            for e in data
            if len(e) - offset > length
        ]
    ).contiguous()


def run_epoch(net, blocks, opt, batch_size, device):
    training = opt is not None
    net.train(training)
    total = 0.0
    if training:
        blocks = blocks[torch.randperm(len(blocks))]
    with torch.set_grad_enabled(training):
        for block in blocks.split(batch_size):
            block = block.to(device)
            z, a, y = block[:, :-1, :32], block[:, :-1, 32:], block[:, 1:, :32]
            params, _ = net(z, a)
            loss = net.nll(params, z, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite likelihood")
            if training:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            total += loss.item() * len(block)
    return total / len(blocks)


def train(run, archive, vae, epochs=14, device="cpu", seed=1224):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    modeldir = run / "models"
    modeldir.mkdir(parents=True, exist_ok=True)
    (run / "metrics").mkdir(parents=True, exist_ok=True)
    cache_split(run, "expert", vae, device)
    old = [archive / f"episode_{i:04d}.npz" for i in range(100)]
    new = [run / "features/expert" / f"demo_{i}.npz" for i in range(1000, 1024)]
    train_files = old[:90] + new[:20]
    val_files = old[90:] + new[20:]
    assert not set(train_files).intersection(val_files)
    manifest = {
        name: {f.name: digest(f) for f in files}
        for name, files in (("train", train_files), ("validation", val_files))
    }
    (run / "metrics/split.json").write_text(json.dumps(manifest, indent=2))
    data = episodes(train_files)
    validation = episodes(val_files)
    val = (chunks(validation[:10]), chunks(validation[10:]))
    config = dict(latent_dim=32, hidden_size=256, mixtures=5)
    model = MixtureRNN(**config)
    model.fit_scaling(data)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    best = float("inf")
    print(
        "transitions",
        sum(len(x) - 1 for x in data),
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    with (run / "metrics/training.csv").open("w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(
            [
                "epoch",
                "train_nll",
                "archive_dev_nll",
                "demo_dev_nll",
                "dev_average",
                "seconds",
            ]
        )
        for epoch in range(epochs):
            t0 = time.time()
            if epoch == int(0.7 * epochs):
                opt.param_groups[0]["lr"] = 0.0006
            nll = run_epoch(model, chunks(data, epoch), opt, 96, device)
            small, large = (run_epoch(model, s, None, 96, device) for s in val)
            average = (small + large) / 2
            if average < best:
                best = average
                torch.save(
                    dict(
                        config=config,
                        model_state_dict=model.state_dict(),
                        seed=seed,
                        best_epoch=epoch + 1,
                        validation_nll=best,
                        vae_sha=digest(vae),
                    ),
                    modeldir / "mdnrnn.pt",
                )
            row = (epoch + 1, nll, small, large, average, time.time() - t0)
            out.writerow(row)
            fp.flush()
            print(
                "epoch %d train %.4f old %.4f drives %.4f balanced %.4f (%.2fs)" % row,
                flush=True,
            )
    print("Best balanced validation NLL", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--archive", type=Path, default=Path("latent_data"))
    p.add_argument("--vae", type=Path, default=Path("checkpoints/vae_epoch_10.pt"))
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    train(**vars(args))
