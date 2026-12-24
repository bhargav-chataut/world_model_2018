"""One small reproducible audit of the project files, without retraining."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import archive_check, digest, original, read
from .summary import archive_summary


def verify(root, checkpoints, latent, raw):
    (root / "metrics").mkdir(exist_ok=True, parents=True)
    rnn = checkpoints / "rnn_epoch_5.pt"
    vae = checkpoints / "vae_epoch_10.pt"
    l = latent / "episode_0099.npz"
    test = archive_check(vae, l, raw / l.name)
    z = torch.from_numpy(np.load(l)["mu"])
    a = torch.from_numpy(np.load(l)["actions"])
    with torch.no_grad():
        m = original(rnn)
        y = m(torch.cat((z, a), dim=1).unsqueeze(0))[0, :-1]
        test.update(
            lstm_epochs=read(rnn)["num_epochs"],
            lstm_sha=digest(rnn),
            lstm_parameters=sum(p.numel() for p in m.parameters()),
            vae_sha=digest(vae),
            teacher_forced_mse=float((y - z[1:]).square().mean()),
        )
    test["all_episodes"] = archive_summary(root, latent)
    (root / "metrics/archive_check.json").write_text(json.dumps(test, indent=2))
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--archive", type=Path, default=Path("latent_data"))
    p.add_argument("--raw", type=Path, default=Path("data"))
    args = p.parse_args()
    verify(args.run, args.checkpoints, args.archive, args.raw)
