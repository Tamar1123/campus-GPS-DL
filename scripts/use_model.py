"""Choose the run that predict_gps uses: python scripts/use_model.py runs/0105_1430_my_model"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from campus_gps import WEIGHTS_DIR  # noqa: E402
from campus_gps.predictor import Predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    a = ap.parse_args()
    predictor = Predictor.load(Path(a.run) / "model")  # fails here if the run is broken, before replacing anything
    for old in WEIGHTS_DIR.glob("*"):
        if old.name in ("model.json", "model.pt", "center.json"):
            old.unlink()
    predictor.save(WEIGHTS_DIR)
    mb = sum(f.stat().st_size for f in WEIGHTS_DIR.glob("*")) / 1e6
    print(f"predict_gps now uses {Path(a.run).name} ({mb:.1f} MB)")
    if mb > 100:
        print("WARNING: GitHub refuses files above 100 MB.")


if __name__ == "__main__":
    main()
