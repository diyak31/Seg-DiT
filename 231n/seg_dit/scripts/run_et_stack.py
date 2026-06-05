"""
Orchestrate ET>0.90 stack: calibrate -> train ROI -> eval pipeline.
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_args():
    p = argparse.ArgumentParser(description="Run ET stack phases")
    p.add_argument("--phase", type=str, default="all", choices=("calibrate", "roi", "eval", "all"))
    p.add_argument("--coarse_cache", type=str, default="/checkpoints/coarse_cache")
    p.add_argument("--ckpt_dir", type=str, default="/checkpoints")
    p.add_argument("--roi_epochs", type=int, default=40)
    p.add_argument("--skip_roi_train", action="store_true")
    return p.parse_args()


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}\n", flush=True)
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    py = sys.executable
    root = Path(__file__).parent.parent

    if args.phase in ("calibrate", "all"):
        run([
            py, "-u", str(root / "scripts/eval_nnunet_full.py"),
            "--tta", "--calibrate",
            "--thresholds_out", f"{args.ckpt_dir}/et_thresholds.json",
        ])

    if args.phase in ("roi", "all") and not args.skip_roi_train:
        run([
            py, "-u", str(root / "scripts/train_roi_et.py"),
            "--coarse_cache", args.coarse_cache,
            "--ckpt_dir", args.ckpt_dir,
            "--epochs", str(args.roi_epochs),
        ])

    if args.phase in ("eval", "all"):
        run([
            py, "-u", str(root / "scripts/eval_et_pipeline.py"),
            "--coarse_cache", args.coarse_cache,
            "--roi_ckpt", f"{args.ckpt_dir}/roi_et_best.pth",
            "--thresholds", f"{args.ckpt_dir}/et_thresholds.json",
        ])


if __name__ == "__main__":
    main()
