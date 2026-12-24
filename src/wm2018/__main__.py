"""Run the checked-in experiment with no Google Drive or external checkpoint paths."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from .replay import replay, verify_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--drive",
        type=int,
        metavar="SEED",
        help="Drive a full track using the learned memory.",
    )
    g.add_argument(
        "--benchmark",
        action="store_true",
        help="Regenerate the complete 12-track evaluation.",
    )
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("run"))
    args = p.parse_args()
    if args.workers < 1:
        p.error("At least one worker is needed.")
    if not Path("weights/SHA256SUMS").is_file():
        p.error("Run from the repository root.")
    torch.set_num_threads(1)
    weights = Path("weights")
    verify_weights(weights)
    print("Checked all published weights.", flush=True)
    if args.drive is not None:
        from .drive import drive, load_agent

        dest = args.out / "single"
        dest.mkdir(exist_ok=True, parents=True)
        load_agent(weights / "vae_epoch_10.pt", weights)
        seed, _, n, score = drive((args.drive, "memory", dest, 1000))
        print(f"Track {seed}  |  {n} steps  |  return {score:.2f}")
        print(dest / f"memory_{seed}.npz")
    elif args.benchmark:
        from .drive import run as evaluate_drivers
        from .evaluate import evaluate
        from .figures import publish
        from .summary import controller_summary, forecast_summary

        root = args.out / "benchmark"
        if root.exists():
            p.error(f"{root} already exists. Supply a fresh --out directory.")
        (root / "metrics").mkdir(parents=True)
        shutil.copytree(weights, root / "models")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.wm2018.tracks",
                "--run",
                str(root),
                "--workers",
                str(args.workers),
                "--split",
                "test",
            ],
            check=True,
        )
        evaluate(root, weights)
        evaluate_drivers(root, weights / "vae_epoch_10.pt", args.workers)
        pred = forecast_summary(root)
        ctr = controller_summary(root)
        publish(root, root / "figures")
        print("Moving-window MDN MSE at +10", pred["moving"]["10"]["latent_mdn"])
        print("Memory controller mean", ctr["memory"]["mean"])
        print("Results", root.resolve())
    else:
        for pct in [50, 90]:
            replay(pct, out=args.out / f"forecast_{pct}.png")
        print(
            f"Both windows matched the published errors. Figures in {args.out.resolve()}."
        )


if __name__ == "__main__":
    main()
