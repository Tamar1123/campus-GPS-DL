"""Parts 1-2: build the dataset from the raw photos, and read it back by split.

data/
  images_1024/           upright copies used for training (long side 1024 px)
  metadata.csv           everything we know about each photo (one row per photo)
  dataset_root/gt.csv    the official label file (image_name, Latitude, Longitude)
  dataset_root/images/   full-size originals, only with --official
"""
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from . import DATA_DIR, ROOT, geo
from .exif import read_photo_info
from .images import COPY_LONG_SIDE, read_rgb, shrink_long_side, upright_rgb

SPLITS = ("train", "train_optional", "val", "test", "passage")
TRAINABLE = ("train", "train_optional")
PHOTO_EXT = (".jpg", ".jpeg")
COLUMNS = ["image_name", "session_id", "original_name", "split", "latitude", "longitude", "east_m", "north_m",
           "phone", "phone_model", "session_type", "datetime", "condition", "heading", "gps_source",
           "gps_accuracy_m", "fix_age_s", "warnings", "nearest_pin", "distance_to_pin_m", "zone"]


# ---------- building ----------

def read_sessions(path=ROOT / "sessions.csv"):
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    s["session_id"], s["split"] = s["session_id"].str.strip(), s["split"].str.strip()
    if s["session_id"].duplicated().any():
        raise ValueError(f"sessions.csv lists a session twice: {s[s.session_id.duplicated()].session_id.tolist()}")
    if not s["split"].isin(SPLITS).all():
        raise ValueError(f"sessions.csv has an unknown split: {set(s.split) - set(SPLITS)}; allowed: {SPLITS}")
    bad = [i for i in s.session_id if len(i.split("_")) < 4]
    if bad:
        raise ValueError(f"session IDs must look like MMDD_PHONE_TYPE_SLOT: {bad}")
    return s


def find_folders(session_ids, raw_roots, folders=None, may_be_missing=()):
    """Session ID -> its photo folder. Stops if one is missing (unless allowed) or found twice."""
    folders, out, problems = dict(folders or {}), {}, []
    for sid in session_ids:
        found = [Path(folders[sid])] if sid in folders else [Path(r) / sid for r in raw_roots]
        found = [f for f in found if f.is_dir()]
        if not found and sid in may_be_missing:
            print(f"Note: {sid} was skipped (optional session, folder not found)")
        elif len(found) != 1:
            problems.append(f"{sid}: " + ("folder not found" if not found else f"found twice: {found}"))
        else:
            out[sid] = found[0]
    if problems:
        raise FileNotFoundError("\n".join(problems))
    return out


def load_local_paths(path):
    """raw_roots and folders from local_paths.yaml; relative paths start at that file."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent
    return [base / r for r in cfg.get("raw_roots") or []], {k: base / v for k, v in (cfg.get("folders") or {}).items()}


def _write_atomic(target, write):
    tmp = target.with_name(target.name + ".tmp")
    write(tmp)
    os.replace(tmp, target)


def _process(job):
    src, name, session, split, copy_path, original_path = job
    try:
        with Image.open(src) as im:
            info = read_photo_info(im)
            if not copy_path.exists() or copy_path.stat().st_mtime < src.stat().st_mtime:
                small = shrink_long_side(upright_rgb(im))
                # no EXIF in the copies: they are upright, and the label lives in metadata.csv
                _write_atomic(copy_path, lambda p: small.save(p, "JPEG", quality=92))
        if original_path is not None and not (
                original_path.exists() and original_path.stat().st_size == src.stat().st_size):
            _write_atomic(original_path, lambda p: shutil.copyfile(src, p))
    except (OSError, ValueError) as e:
        return None, f"{session}/{src.name}: {e}"
    parts = session.split("_")
    return {"image_name": name, "session_id": session, "original_name": src.name, "split": split,
            "phone": parts[1], "session_type": parts[2], **info}, None


def build(raw_roots, folders=None, sessions_csv=ROOT / "sessions.csv", data_dir=DATA_DIR, official=False, workers=4):
    """Create the dataset. Raw photos are only read. Nothing is written to the CSVs if any photo fails."""
    data_dir = Path(data_dir)
    sessions = read_sessions(sessions_csv)
    where = find_folders(sessions.session_id, raw_roots, folders,
                         may_be_missing=set(sessions.session_id[sessions.split == "train_optional"]))
    sessions = sessions[sessions.session_id.isin(list(where))]
    listed = {p.name for p in where.values()}
    for extra in sorted(p.name for r in raw_roots if Path(r).is_dir() for p in Path(r).iterdir()
                        if p.is_dir() and p.name not in listed):
        print(f"Note: folder {extra} is not in sessions.csv, so it was not used")
    copies, root = data_dir / f"images_{COPY_LONG_SIDE}", data_dir / "dataset_root"
    copies.mkdir(parents=True, exist_ok=True)
    (root / "images" if official else root).mkdir(parents=True, exist_ok=True)

    jobs, problems, names = [], [], {}
    for sid, split in zip(sessions.session_id, sessions.split):
        files = sorted(p for p in where[sid].iterdir() if p.is_file() and not p.name.startswith("."))
        photos = [p for p in files if p.suffix.lower() in PHOTO_EXT]
        problems += [f"{sid}/{p.name}: not a JPEG photo" for p in files if p.suffix.lower() in (".heic", ".png")]
        if not photos:
            problems.append(f"{sid}: no photos in {where[sid]}")
        for p in photos:
            name = f"{sid}_{p.stem}.jpg"
            if name.lower() in names:
                problems.append(f"{name}: two photos get this name ({names[name.lower()]}, {p})")
            names[name.lower()] = p
            # passage labels are known to be wrong (D69), so they stay out of the official dataset
            original = root / "images" / name if official and split != "passage" else None
            jobs.append((p, name, sid, split, copies / name, original))
    if problems:
        raise ValueError("Fix these first:\n" + "\n".join(problems))

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(_process, jobs))
    problems = [e for _, e in results if e]
    if problems:
        raise ValueError("Fix these photos first:\n" + "\n".join(problems))

    df = pd.DataFrame([r for r, _ in results])
    xy = geo.degrees_to_meters(df[["latitude", "longitude"]].to_numpy())
    pins, pin_xy = geo.load_stations()
    dist = np.linalg.norm(xy[:, None] - pin_xy[None], axis=2)
    near = dist.argmin(1)
    df["east_m"], df["north_m"] = xy[:, 0].round(3), xy[:, 1].round(3)
    df["nearest_pin"] = [pins[i][0] for i in near]
    df["zone"] = [pins[i][1] for i in near]
    df["distance_to_pin_m"] = dist.min(1).round(1)
    df = df[COLUMNS]
    gt = df[df.split != "passage"][["image_name", "latitude", "longitude"]]
    gt = gt.rename(columns={"latitude": "Latitude", "longitude": "Longitude"})
    _write_atomic(root / "gt.csv", lambda p: gt.to_csv(p, index=False, float_format="%.8f", encoding="utf-8"))
    _write_atomic(data_dir / "metadata.csv", lambda p: df.to_csv(p, index=False, encoding="utf-8"))
    return df


# ---------- reading ----------

class TestSetLocked(RuntimeError):
    """Raised when code asks for the test split without opening it on purpose."""
    __test__ = False  # not a pytest class


def load_metadata(splits, data_dir=DATA_DIR, final_test=False):
    """The one place the code reads metadata from. `splits`: a split name or a list of names."""
    splits = [splits] if isinstance(splits, str) else list(splits)
    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split {sorted(unknown)}; choose from {SPLITS}")
    if "test" in splits and not final_test:
        raise TestSetLocked("The test set is locked until the final model is chosen. Add --final-test to open it.")
    path = Path(data_dir) / "metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/build_dataset.py first")
    df = pd.read_csv(path, dtype={"original_name": str}, keep_default_na=True)
    df["warnings"] = df["warnings"].fillna("")
    return df[df.split.isin(splits)].reset_index(drop=True)


class Photos:
    """A list of photos with their locations. Images are read from disk only when asked for."""

    def __init__(self, table, data_dir=DATA_DIR):
        self.table = table.reset_index(drop=True)
        self.folder = Path(data_dir) / f"images_{COPY_LONG_SIDE}"

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return read_rgb(self.folder / self.table.image_name.iloc[i])

    @property
    def latlon(self):
        return self.table[["latitude", "longitude"]].to_numpy(np.float64)

    @property
    def xy(self):
        """True locations in local meters (east, north)."""
        return geo.degrees_to_meters(self.latlon)

    def spread_subset(self, n):
        """n photos spread evenly over the list."""
        keep = np.unique(np.linspace(0, len(self) - 1, min(n, len(self))).round().astype(int))
        out = Photos(self.table.iloc[keep])
        out.folder = self.folder
        return out


def load_photos(splits, data_dir=DATA_DIR, final_test=False):
    return Photos(load_metadata(splits, data_dir, final_test), data_dir)
