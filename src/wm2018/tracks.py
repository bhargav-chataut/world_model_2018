"""Reproducible CarRacing-v3 collection. Only the demonstration driver gets track state."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import math

import numpy as np
from PIL import Image


def resize(frame):
    return np.asarray(
        Image.fromarray(frame).resize((64, 64), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )


class Demonstrator:
    """Pure pursuit with a target speed. Exposes no track features to the student."""

    def __init__(self, env, pace=1.0):
        self.xy = np.asarray(env.unwrapped.track)[:, 2:4]
        self.body = env.unwrapped.car.hull
        self.pace = pace

    def __call__(self):
        b = self.body
        xy = np.asarray(b.position)
        velocity = np.asarray(b.linearVelocity)
        speed = float(np.linalg.norm(velocity))
        delta = self.xy - xy
        i = int(np.argmin(np.sum(delta * delta, axis=1)))

        def bearing(ahead):
            dx, dy = delta[(i + ahead) % len(delta)]
            q = math.atan2(dx, dy) + b.angle
            return math.atan2(math.sin(q), math.cos(q))

        near = bearing(3)
        curve = abs(bearing(8) - near)
        steer = near * 0.53 + b.angularVelocity * 0.055
        desired = self.pace * np.clip(50 - 62 * curve - 24 * abs(near), 19, 48)
        gas = np.clip(0.08 + 0.13 * (desired - speed), 0, 0.76)
        brake = np.clip(0.045 * (speed - desired - 1), 0, 0.35)
        return np.asarray([np.clip(steer, -1, 1), gas, brake], np.float32)


def collect(job):
    from pathlib import Path

    import gymnasium as gym

    mode, seed, root = job
    rng = np.random.default_rng(seed + 35000)
    env = gym.make("CarRacing-v3", continuous=True)
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed + 71000)
    policy = Demonstrator(
        env, [0.76, 0.89, 1.0, 0.96][seed % 4] if mode == "demo" else 1.0
    )
    frames, actions, labels, rewards = [], [], [], []
    try:
        for t in range(1000):
            frames.append(resize(obs))
            label = policy() if mode != "random" else np.zeros(3, np.float32)
            if mode == "random":
                a = env.action_space.sample()
            elif mode == "demo":
                if t % 6 == 0:
                    bias = rng.normal(0, [0.0, 0.045, 0.09, 0.14][(seed // 4) % 4])
                    throttle = rng.normal(0, 0.10)
                a = label.copy()
                a[0] = np.clip(label[0] + bias, -1, 1)
                a[1] = np.clip(label[1] + throttle, 0, 1)
            else:
                a = label
            actions.append(a)
            labels.append(label)
            obs, reward, terminated, truncated, _ = env.step(a)
            rewards.append(reward)
            if terminated or truncated:
                break
    finally:
        env.close()
    name = Path(root) / f"{mode}_{seed}.npz"
    np.savez(
        name,
        frames=np.array(frames),
        actions=np.array(actions),
        labels=np.array(labels),
        rewards=np.array(rewards),
        seed=seed,
    )
    return mode, seed, len(actions), round(sum(rewards), 2)


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--split", choices=["demo", "test", "all"], default="all")
    args = p.parse_args()
    jobs = []
    if args.split != "test":
        jobs.extend(("demo", i, args.run / "expert") for i in range(1000, 1024))
    if args.split != "demo":
        jobs.extend(
            (m, i, args.run / "challenge")
            for i in range(8000, 8012)
            for m in ["random", "moving"]
        )
    for _, _, d in jobs:
        d.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(collect, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
