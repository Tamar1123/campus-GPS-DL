"""Evaluate a finished run again.

  python scripts/evaluate.py --run runs/0105_1430_my_model                     validation
  python scripts/evaluate.py --run ... --split test --final-test --who NAME    the final test, once
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from campus_gps import evaluation  # noqa: E402
from campus_gps.dataset import TestSetLocked, load_photos  # noqa: E402
from campus_gps.predictor import Predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--final-test", action="store_true", help="open the locked test set")
    ap.add_argument("--who", help="your name, for the test log")
    a = ap.parse_args()
    if a.split == "test" and a.final_test and not a.who:
        ap.error("--final-test needs --who")
    try:
        photos = load_photos(a.split, final_test=a.final_test)
    except TestSetLocked as e:
        sys.exit(f"Error: {e}")
    predictor = Predictor.load(Path(a.run) / "model")
    if a.split == "test":
        earlier = evaluation.record_test_use(a.who, Path(a.run).name)
        if earlier:
            print(f"WARNING: the test set was already opened {len(earlier)} time(s): {earlier}")
    metrics = evaluation.evaluate(predictor, photos, a.run, a.split)
    print(f"{a.split}\n{evaluation.report(metrics)}\n\nSaved in {a.run}")


if __name__ == "__main__":
    main()
