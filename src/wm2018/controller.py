"""Train small controllers from demonstrations. Policy inputs at test time are pixels only."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import digest, mixture, read


def design(m, paths, memory):
    xx = []
    yy = []
    for path in paths:
        with np.load(path) as d:
            z = torch.from_numpy(d["mu"])
            a = torch.from_numpy(d["actions"])
            if memory:
                # h_t summarizes inputs through t-1. Using h after a_t would leak the answer.
                hidden, _ = m.history(z[None, :-1], a[None, :-1])
                h = torch.cat([torch.zeros_like(hidden[0, :1]), hidden[0]], dim=0)
                z = torch.cat((z, h), dim=-1)
            xx.append(z)
            yy.append(torch.from_numpy(d["labels"]))
    return torch.cat(xx).double(), torch.cat(yy).double()


def solve(train, dev):
    # Ridge on standardized features. Fold scaling into the affine map for inference.
    x, y = train
    offset = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    u = (x - offset) / scale
    alpha = torch.eye(u.shape[1], dtype=torch.float64)
    yy = y.mean(0)
    gram = u.T @ u
    rhs = u.T @ (y - yy)
    best = float("inf")
    candidates = []
    for lam in [0.03, 0.3, 3.0, 30.0, 300.0, 3000.0]:
        w = torch.linalg.solve(gram + lam * alpha, rhs) / scale[:, None]
        b = yy - offset @ w
        error = ((dev[0] @ w + b - dev[1]) ** 2).mean(0).sqrt()
        # Balance the three actions by their training variability.
        score = float((error / y.std(0).clamp_min(0.01)).mean())
        candidates.append([lam, score, *error.tolist()])
        if score < best:
            best = score
            chosen = {
                "weight": w.T.contiguous().float(),
                "bias": b.float(),
                "ridge": lam,
            }
    return chosen, candidates


def fit(root):
    mdn = root / "models/mdnrnn.pt"
    m = mixture(mdn)
    paths = [root / "features/expert" / f"demo_{s}.npz" for s in range(1000, 1024)]
    # Match feature dimensions and scalers, but leave the recurrent weights untrained.
    from .mixture import MixtureRNN

    torch.manual_seed(1337)
    control = MixtureRNN()
    for key in ["center", "scale", "step"]:
        getattr(control, key).copy_(getattr(m, key))
    torch.save(
        {
            "config": read(mdn)["config"],
            "model_state_dict": control.state_dict(),
            "seed": 1337,
            "vae_sha": read(mdn)["vae_sha"],
        },
        root / "models/reservoir_net.pt",
    )
    rows = []
    for memory, name in [(False, "vision"), (True, "memory"), (True, "reservoir")]:
        if name == "reservoir":
            mdn = root / "models/reservoir_net.pt"
            m = mixture(mdn)
        with torch.inference_mode():
            x, y = design(m, paths[:20], memory)
            dev = design(m, paths[20:], memory)
            best, records = solve((x, y), dev)
        best.update(memory=memory, mdn_sha=digest(mdn), vae_sha=read(mdn)["vae_sha"])
        torch.save(best, root / "models" / (name + ".pt"))
        print(name, x.shape, "selected ridge", best["ridge"], flush=True)
        rows.extend([[name, *rec] for rec in records])
    with (root / "metrics/controller_fit.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "policy",
                "ridge",
                "normalized_error",
                "dev_steer_rmse",
                "dev_gas_rmse",
                "dev_brake_rmse",
            ]
        )
        w.writerows(rows)


class Driver:
    def __init__(self, vae, m, policy):
        self.vae = vae
        self.m = m
        self.policy = policy
        self.state = None

    @torch.inference_mode()
    def act(self, frame):
        # Per-episode driver. No reward, car pose, velocity or track information is read here.
        x = (
            torch.tensor(frame, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            / 255.0
        )
        z, _ = self.vae.encode(x)
        obs = z[0]
        if self.policy["memory"]:
            h = (
                torch.zeros(self.m.rnn.hidden_size)
                if self.state is None
                else self.state[0][0, 0]
            )
            obs = torch.cat([obs, h])
        raw = self.policy["weight"] @ obs + self.policy["bias"]
        action = torch.cat((raw[:1].clamp(-1, 1), raw[1:].clamp(0, 1)))
        if self.policy["memory"]:
            _, self.state = self.m.history(z[:, None], action[None, None], self.state)
        return action.numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    fit(p.parse_args().run)
