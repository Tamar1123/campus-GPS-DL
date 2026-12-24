"""Campus Image-to-GPS: everything around the model (data, training, evaluation, predict_gps)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
WEIGHTS_DIR = ROOT / "weights"
