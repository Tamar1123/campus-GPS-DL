"""Collect all finished runs into runs/runs.csv and print them, best first."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from campus_gps import RUNS_DIR, runs  # noqa: E402

if __name__ == "__main__":
    df = runs.compare()
    if df.empty:
        sys.exit("No finished runs yet.")
    print(df.drop(columns=["settings", "train_data", "val_data", "code"]).to_string(index=False))
    if df.val_data.nunique() > 1 or df.train_data.nunique() > 1:
        print("\nNote: these runs used different data (see train_data and val_data), so compare with care.")
    print(f"\nSaved: {RUNS_DIR / 'runs.csv'}")
