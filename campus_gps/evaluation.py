"""Part 8: how good is a model? Every model is scored here, on its final answer (after post-processing)."""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ROOT, geo

WITHIN_M = (5, 10, 20)
GROUPS = ("condition", "phone", "zone")
TEST_LOG = ROOT / "test_set_log.csv"


def summarize(errors):
    e = np.asarray(errors, dtype=np.float64)
    return {"photos": int(len(e)), "median_m": round(float(np.median(e)), 2), "mean_m": round(float(e.mean()), 2),
            **{f"within_{w}m_pct": round(float((e <= w).mean() * 100), 1) for w in WITHIN_M}}


def score(photos, latlon):
    """(metrics, one row per photo) for predicted (lat, lon) in degrees."""
    t = photos.table[["image_name", "session_id", *GROUPS, "latitude", "longitude"]].copy()
    t["pred_latitude"], t["pred_longitude"] = latlon[:, 0], latlon[:, 1]
    t["error_m"] = geo.haversine_m(photos.latlon, latlon).round(2)
    metrics = {"overall": summarize(t.error_m)}
    for g in GROUPS:
        metrics[g] = {str(k): summarize(v) for k, v in t.groupby(g).error_m}
    return metrics, t


def evaluate(predictor, photos, folder, split):
    """Score a model on a split and write metrics, predictions and pictures into `folder`."""
    from . import plots
    folder = Path(folder)
    metrics, table = score(photos, predictor.locate(photos))
    center = np.tile(predictor.to_latlon(predictor.fallback_xy), (len(photos), 1))
    metrics["center_baseline"] = score(photos, center)[0]["overall"]
    tag = "" if split == "val" else f"_{split}"
    (folder / f"metrics{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    table.to_csv(folder / f"predictions{tag}.csv", index=False, encoding="utf-8")
    plots.prediction_map(table, folder / f"map{tag}.png", split)
    plots.worst_photos(table, photos, folder / f"worst{tag}.jpg")
    return metrics


def report(metrics):
    """The metrics as a small text table."""
    rows = [("all photos", metrics["overall"]), ("always the center", metrics["center_baseline"])]
    rows += [(f"{g}: {k}", m) for g in GROUPS for k, m in metrics[g].items()]
    head = f"{'':20s}{'photos':>7s}{'median':>9s}{'mean':>9s}" + "".join(f"{f'<={w} m':>8s}" for w in WITHIN_M)
    return "\n".join([head] + [
        f"{n:20s}{m['photos']:7d}{m['median_m']:7.1f} m{m['mean_m']:7.1f} m"
        + "".join(f"{m[f'within_{w}m_pct']:7.0f}%" for w in WITHIN_M) for n, m in rows])


def record_test_use(who, run, log=TEST_LOG):
    """Write down that the test set was opened. Returns the earlier uses."""
    log = Path(log)
    earlier = []
    if log.exists():
        with open(log, encoding="utf-8", newline="") as f:
            earlier = list(csv.DictReader(f))
    with open(log, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not earlier and f.tell() == 0:
            w.writerow(["date", "who", "run"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), who, run])
    return earlier
