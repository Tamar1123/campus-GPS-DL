"""Train one model from a config file.

  python scripts/train.py configs/center.yaml
  python scripts/train.py configs/my_model.yaml --tiny 10     bug check: can it memorize 10 photos?
  python scripts/train.py --resume runs/0105_1430_my_model    continue a run that was cut off
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from campus_gps import evaluation, runs  # noqa: E402
from campus_gps.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--tiny", type=int, default=0, metavar="N")
    ap.add_argument("--resume", metavar="RUN_FOLDER")
    a = ap.parse_args()
    if bool(a.config) == bool(a.resume):
        ap.error("give a config file or --resume")
    folder, metrics = runs.train(load_config(a.config) if a.config else None, tiny=a.tiny, resume=a.resume)
    print(f"\n{evaluation.report(metrics)}\n\nSaved: {folder}")
    if a.tiny:
        print("Bug check: these are the photos it trained on, so a neural network should be close to 0 m.")


if __name__ == "__main__":
    main()
