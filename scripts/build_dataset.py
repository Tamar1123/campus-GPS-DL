"""Build the dataset from the raw photos.

  python scripts/build_dataset.py --raw "path/to/raw photos"     one flat folder with a sub-folder per session
  python scripts/build_dataset.py                                folders listed in local_paths.yaml
  add --official to also copy the full-size originals into data/dataset_root/images
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from campus_gps import DATA_DIR, ROOT, dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", help="folder that holds one sub-folder per session")
    ap.add_argument("--official", action="store_true", help="also copy the full-size originals")
    ap.add_argument("--map", action="store_true", help="also draw all photo locations to data/locations.png")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    local = ROOT / "local_paths.yaml"
    if a.raw:
        roots, folders = [Path(a.raw)], {}
    elif local.exists():
        roots, folders = dataset.load_local_paths(local)
    else:
        ap.error("give --raw, or create local_paths.yaml (see local_paths.example.yaml)")
    try:
        df = dataset.build(roots, folders, official=a.official, workers=a.workers)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"Dataset not built.\n{e}")
    print(f"{len(df)} photos -> {DATA_DIR}\n")
    print(df.groupby(["split", "session_id"], sort=False).agg(
        photos=("image_name", "size"), phone=("phone_model", "first"), condition=("condition", "first"),
        warnings=("warnings", lambda w: (w != "").sum())).to_string())
    print("\nPhotos per zone:")
    print(df.pivot_table(index="split", columns="zone", values="image_name", aggfunc="count", fill_value=0).to_string())
    if a.map:
        from campus_gps.plots import locations_map
        locations_map(df, DATA_DIR / "locations.png")
        print(f"\nMap: {DATA_DIR / 'locations.png'}")


if __name__ == "__main__":
    main()
