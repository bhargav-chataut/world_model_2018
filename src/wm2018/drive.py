"""Closed-loop evaluation on the actual Gymnasium environment, separate from latent prediction."""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tracks import resize


def load_agent(ck, weights):
    global nets
    import torch

    from .common import digest, load_vae, mixture, read

    torch.set_num_threads(1)
    vae = load_vae(ck, "cpu").requires_grad_(False)
    files = {
        k: weights / ("reservoir_net.pt" if k == "reservoir" else "mdnrnn.pt")
        for k in ("memory", "vision", "reservoir")
    }
    m = {k: mixture(f) for k, f in files.items()}
    policies = {name: read(weights / (name + ".pt")) for name in files}
    assert all(
        p["vae_sha"] == digest(ck) and p["mdn_sha"] == digest(files[k])
        for k, p in policies.items()
    )
    nets = vae, m, policies


def drive(job):
    import gymnasium as gym

    from .controller import Driver

    seed, mode, dest, limit = job
    vae, m, policies = nets
    player = Driver(vae, m[mode], policies[mode])
    env = gym.make("CarRacing-v3", continuous=True)
    o, _ = env.reset(seed=seed)
    rewards = []
    actions = []
    keyframes = []
    try:
        for t in range(limit):
            frame = resize(o)
            if t % 25 == 0:
                keyframes.append(frame)
            action = player.act(frame)
            assert env.action_space.contains(action)
            o, r, term, trunc, _ = env.step(action)
            actions.append(action)
            rewards.append(r)
            if term or trunc:
                break
    finally:
        env.close()
    np.savez_compressed(
        dest / f"{mode}_{seed}.npz",
        actions=actions,
        rewards=rewards,
        frames_every_25=keyframes,
        terminated=term,
        truncated=trunc,
    )
    return seed, mode, len(rewards), sum(rewards)


def run(root, ck, workers=4, split="test"):
    test = split == "test"
    seeds = range(8000, 8012) if test else range(2000, 2004)
    limit = 1000 if test else 500
    dest = root / ("driving_" + split)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [
        (s, m, dest, limit) for s in seeds for m in ["memory", "vision", "reservoir"]
    ]
    rows = []
    if test:
        for s in seeds:
            for name in ("random", "moving"):
                with np.load(root / "challenge" / f"{name}_{s}.npz") as data:
                    rewards = data["rewards"]
                    rows.append((s, name, len(rewards), float(rewards.sum())))
    start = time.time()
    with ProcessPoolExecutor(
        workers, initializer=load_agent, initargs=(ck, root / "models")
    ) as pool:
        for r in pool.map(drive, jobs):
            rows.append(r)
            print(r, round(time.time() - start, 1), flush=True)
    with (root / "metrics" / f"driving_{split}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "driver", "steps", "return"])
        w.writerows(sorted(rows))
    for mode in sorted({r[1] for r in rows}):
        g = np.asarray([r[3] for r in rows if r[1] == mode])
        print(mode, len(g), "mean", g.mean(), "sample std", g.std(ddof=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--vae", type=Path, default=Path("checkpoints/vae_epoch_10.pt"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--split", choices=["dev", "test"], default="test")
    a = p.parse_args()
    run(a.run, a.vae, a.workers, a.split)
