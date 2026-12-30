"""QA check for one photo session (Campus Image-to-GPS project).

Usage:
    python qa_check.py <session_folder> [--expected N] [--area stations.kml] [--csv report.csv]
                       [--per-circle 8|4] [--pins "A01-A03,A06,B01"] [--landscape-ok]
                       [--summary sessions_qa.csv]

Checks every photo in the folder and prints PASS / WARN / FAIL per photo and for the session.
FAIL = the session must not enter the dataset until fixed. WARN = look at it.
All photos must be vertical (3:4): a landscape photo gets a WARN (--landscape-ok turns this off for old sessions).

Station and passage sessions: add --per-circle (8 = day, 4 = night; old landscape sessions: 6 or 3)
to also check every circle:
  - GPS spread inside one circle (the feet do not move, so the points should stay close),
  - two circles at the same place (same nearest pin, or almost the same GPS point),
  - missing directions (largest gap between headings) and photo count,
  - nearest pin and its distance (needs --area with the stations map KML); with --pins, also
    pins of the session that got no circle and pins that got two circles.
A circle WARN means: look at that circle's photos; a bad circle is left out of training, not the session.

--summary adds one row per session to a CSV (phone, day/night, warnings, GPS numbers), to compare phones later.
PASS means the file is valid. It does NOT prove the GPS is right: compare the photos with the buildings too.
Needs: Pillow  (pip install pillow; for iPhone HEIC files also: pip install pillow-heif)
"""
import argparse, csv, math, os, re, statistics, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from PIL import Image, ImageFilter, ImageOps, ImageStat

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

EXT = (".jpg", ".jpeg", ".png", ".heic")
GPS_IFD, EXIF_IFD = 0x8825, 0x8769
MAX_ERR_M = 10.0       # iPhone accuracy tag above this -> WARN
MAX_ERR_BY_MODEL = {r"iPhone 11$": 20.0}  # iPhone 11 tags ~14 m on almost every photo (pilot 8, D51)
MAX_AGE_S = 10.0       # GPS fix older than the shot by more than this -> WARN
DEFAULT_TZ = "+02:00"  # Israel winter time, used when the photo has no offset tag
# Circle checks (station / passage sessions)
NEW_CIRCLE_GAP_S = 120   # a pause longer than this always starts a new circle
MOVE_GAP_S, MOVE_M = 30, 8.0  # a pause > 30 s together with a GPS jump > 8 m also starts one
MAX_SPREAD_M = 10.0      # GPS points of one circle farther apart than this -> WARN
MAX_SPREAD_BY_MODEL = {r"iPhone 11$": 12.0}  # its good circles reach ~11 m (slot 02, 22.12)
MIN_CIRCLE_DIST_M = 7.0  # no pins known: two circles closer than this (half the 14 m spacing) -> WARN
SAME_PLACE_M = 4.0       # pins known: some courtyard pins are only 8 m apart, so only this close -> WARN
MAX_PIN_DIST_M = 8.0     # circle centre farther than this from its nearest pin -> WARN


def clean(v):
    if isinstance(v, bytes):
        v = v.decode("ascii", "ignore")
    v = str(v or "").replace("\x00", " ")
    return re.sub(r"\s+", " ", v.replace("ASCII", "")).strip()


def dms(v, ref):
    d, m, s = (float(x) for x in v)
    x = d + m / 60 + s / 3600
    return -x if clean(ref) in ("S", "W") else x


def read_kml_polygon(path):
    txt = open(path, encoding="utf-8").read()
    m = re.search(r"<Polygon>.*?<coordinates>(.*?)</coordinates>", txt, re.S)
    if not m:
        return None
    pts = [tuple(map(float, c.split(",")[:2])) for c in m.group(1).split()]
    return [(lat, lon) for lon, lat in pts]


def dist_to_polygon_m(lat, lon, poly):
    """0 if inside, else the distance (m) to the polygon edge (local flat approximation)."""
    lat0 = poly[0][0]
    kx, ky = 111195 * math.cos(math.radians(lat0)), 111195
    P = [((b - poly[0][1]) * kx, (a - lat0) * ky) for a, b in poly]
    x, y = (lon - poly[0][1]) * kx, (lat - lat0) * ky
    inside, best = False, float("inf")
    for (x1, y1), (x2, y2) in zip(P, P[1:] + P[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
        dx, dy = x2 - x1, y2 - y1
        t = max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy or 1)))
        best = min(best, math.hypot(x - x1 - t * dx, y - y1 - t * dy))
    return 0.0 if inside else best


def read_kml_pins(path):
    """Station pins (Point placemarks named like A01, D06, L1) from the stations map KML."""
    txt = open(path, encoding="utf-8").read()
    pins = {}
    for pm in re.findall(r"<Placemark>.*?</Placemark>", txt, re.S):
        name = re.search(r"<name>(.*?)</name>", pm, re.S)
        pt = re.search(r"<Point>.*?<coordinates>\s*([-\d.]+),([-\d.]+)", pm, re.S)
        if name and pt and re.fullmatch(r"[A-Z]\d{1,2}", name.group(1).strip()):
            pins[name.group(1).strip()] = (float(pt.group(2)), float(pt.group(1)))
    return pins


def expand_pins(spec):
    """'A01-A03, A06, B05–B06' -> ['A01', 'A02', 'A03', 'A06', 'B05', 'B06']"""
    out = []
    for part in re.split(r"[,\s]+", spec.replace("–", "-").strip()):
        m = re.fullmatch(r"([A-Z])(\d{1,2})(?:-([A-Z])?(\d{1,2}))?", part)
        if not m:
            continue
        if m.group(4):
            out += [f"{m.group(1)}{n:0{len(m.group(2))}d}" for n in range(int(m.group(2)), int(m.group(4)) + 1)]
        else:
            out.append(part)
    return out


def limit_for(phone, by_model, default):
    return next((v for k, v in by_model.items() if re.search(k, phone)), default)


def local_m(lat, lon, lat0, lon0):
    """(east, north) in meters from (lat0, lon0), flat approximation (fine over a few hundred m)."""
    return (lon - lon0) * 111195 * math.cos(math.radians(lat0)), (lat - lat0) * 111195


def parse_time(r):
    try:
        return datetime.strptime(r["time"], "%Y:%m:%d %H:%M:%S")
    except (KeyError, ValueError):
        return None


def circle_checks(rows, per_circle, pins, expected_pins):
    """Group the photos into circles and check each circle. Returns the circle list and session warnings."""
    geo = [r for r in rows if r.get("lat") is not None and parse_time(r)]
    if not geo:
        return [], []
    lat0, lon0 = geo[0]["lat"], geo[0]["lon"]
    for r in geo:
        r["x"], r["y"] = local_m(r["lat"], r["lon"], lat0, lon0)
    circles = [[geo[0]]]
    for prev, r in zip(geo, geo[1:]):
        gap = (parse_time(r) - parse_time(prev)).total_seconds()
        jump = math.hypot(r["x"] - prev["x"], r["y"] - prev["y"])
        full = len(circles[-1]) >= per_circle  # after a full circle, a jump alone means the next pin
        if gap > NEW_CIRCLE_GAP_S or (jump > MOVE_M and (gap > MOVE_GAP_S or full)):
            circles.append([])
        circles[-1].append(r)

    out, warn = [], []
    for i, ph in enumerate(circles, 1):
        xs, ys = sorted(p["x"] for p in ph), sorted(p["y"] for p in ph)
        c = {"n": i, "photos": ph, "x": xs[len(xs) // 2], "y": ys[len(ys) // 2], "issues": [],
             "first": ph[0]["file"], "last": ph[-1]["file"], "pin": "", "pin_m": ""}
        c["spread"] = max(math.hypot(a["x"] - b["x"], a["y"] - b["y"]) for a in ph for b in ph)
        if c["spread"] > limit_for(ph[0].get("phone", ""), MAX_SPREAD_BY_MODEL, MAX_SPREAD_M):
            c["issues"].append(f"GPS spread {c['spread']:.0f} m inside one circle (bad GPS, e.g. under a roof?)")
        heads = sorted(float(p["heading"]) % 360 for p in ph if p.get("heading") != "")
        c["max_gap"] = ""
        if len(heads) >= 2:
            c["max_gap"] = max((b - a) % 360 or 360 for a, b in zip(heads, heads[1:] + heads[:1]))
            if c["max_gap"] > 360 / per_circle + 30:
                c["issues"].append(f"missing direction: largest gap between headings {c['max_gap']:.0f}°")
        if len(ph) < per_circle:
            c["issues"].append(f"only {len(ph)} photos (expected {per_circle})")
        elif len(ph) >= 2 * per_circle:
            c["issues"].append(f"{len(ph)} photos: two circles merged? (look at the times)")
        if pins:
            d, name = min((math.hypot(c["x"] - px, c["y"] - py), n) for n, (px, py) in
                          ((n, local_m(la, lo, lat0, lon0)) for n, (la, lo) in pins.items()))
            c["pin"], c["pin_m"] = name, d
            if d > MAX_PIN_DIST_M:
                c["issues"].append(f"{d:.0f} m from the nearest pin {name}")
        out.append(c)

    for a in out:
        for b in out:
            if a["n"] >= b["n"]:
                continue
            d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            same_pin = bool(pins) and a["pin"] == b["pin"]
            if same_pin or d < (SAME_PLACE_M if pins else MIN_CIRCLE_DIST_M):
                why = f"same nearest pin {a['pin']} as" if same_pin else f"only {d:.0f} m from"
                for c, o in ((a, b), (b, a)):
                    c["issues"].append(f"{why} circle {o['n']} (same place twice, or wrong GPS)")
    if expected_pins:
        got = [c["pin"] for c in out]
        missing = [p for p in expected_pins if p not in got]
        double = sorted({p for p in got if got.count(p) > 1})
        if missing:
            warn.append(f"pins of this session with no circle: {', '.join(missing)}")
        if double:
            warn.append(f"pins with more than one circle: {', '.join(double)}")
    for c in out:
        for p in c["photos"]:
            p["circle"] = c["n"]
            p["warn"] += [f"circle {c['n']}: {m}" for m in c["issues"]]
    return out, warn


def sharpness(im):
    g = ImageOps.exif_transpose(im).convert("L")
    g.thumbnail((800, 800))
    return ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).var[0]


def inspect(path):
    r = {"file": os.path.basename(path), "fail": [], "warn": []}
    with Image.open(path) as im:
        ex = im.getexif()
        gps, sub = ex.get_ifd(GPS_IFD), ex.get_ifd(EXIF_IFD)
        w, h = im.size
        r["sharp"] = sharpness(im)
    r["phone"] = clean(f"{clean(ex.get(271))} {clean(ex.get(272))}")
    r["app"] = clean(ex.get(305))
    r["size"] = f"{w}x{h}"
    r["orientation"] = ex.get(274, "")
    turned = r["orientation"] in (5, 6, 7, 8)  # EXIF says: rotate 90° to display
    r["vertical"] = (h > w) != turned
    r["focal35"] = sub.get(41989, "")
    r["time"] = clean(sub.get(36867) or ex.get(306))
    if abs(max(w, h) / min(w, h) - 4 / 3) > 0.02:
        r["fail"].append("not 4:3")
    try:
        if r["focal35"] and not 22 <= float(r["focal35"]) <= 30:
            r["fail"].append(f"not 1x lens ({r['focal35']} mm)")
    except (TypeError, ValueError):
        pass
    if not all(k in gps for k in (1, 2, 3, 4)):
        r["fail"].append("no GPS")
        r["lat"] = r["lon"] = None
        return r
    r["lat"], r["lon"] = dms(gps[2], gps[1]), dms(gps[4], gps[3])
    r["source"] = clean(gps.get(27)).lower()
    r["h_err_m"] = round(float(gps[31]), 1) if 31 in gps else ""
    r["heading"] = round(float(gps[17]), 1) if 17 in gps else ""
    r["heading_ref"] = clean(gps.get(16))
    # a detail the phone did not save cannot be checked, so it must not look like a PASS
    iphone = "iphone" in r["phone"].lower()  # iPhones never store the GPS source, but store an accuracy value
    missing = [n for n, v in (("lens", r["focal35"]), ("capture time", r["time"]), ("compass heading", r["heading"]),
                              ("GPS accuracy" if iphone else "GPS source", r["h_err_m"] if iphone else r["source"]))
               if v in ("", None)]
    if r["source"] == "network":
        r["warn"].append("network fix (not satellite)")
    max_err = limit_for(r["phone"], MAX_ERR_BY_MODEL, MAX_ERR_M)
    if r["h_err_m"] != "" and r["h_err_m"] > max_err:
        r["warn"].append(f"GPS accuracy {r['h_err_m']} m")
    try:  # age of the GPS fix relative to the shot
        tz = clean(sub.get(36881)) or DEFAULT_TZ
        sign = -1 if tz.startswith("-") else 1
        hh, mm = (int(x) for x in tz[1:].split(":"))
        shot_utc = datetime.strptime(r["time"], "%Y:%m:%d %H:%M:%S") - sign * timedelta(hours=hh, minutes=mm)
        hms = [float(x) for x in gps[7]]
        fix = datetime.strptime(clean(gps[29]), "%Y:%m:%d") + timedelta(hours=hms[0], minutes=hms[1], seconds=hms[2])
        r["fix_age_s"] = round((shot_utc - fix).total_seconds(), 1)
        if abs(r["fix_age_s"]) > MAX_AGE_S:
            r["warn"].append(f"stale GPS fix ({r['fix_age_s']} s)")
    except Exception:
        r["fix_age_s"] = ""
        missing.append("GPS fix time")
    if missing:
        r["warn"].append("not saved by the phone, so not checked: " + ", ".join(missing))
    return r


def write_summary(path, folder, rows, circles, verdict):
    """One row per session. Running the same session again replaces its row."""
    def med(values):
        v = [float(x) for x in values if x not in ("", None)]
        return round(statistics.median(v), 1) if v else ""
    hours = {("night" if int(r["time"][11:13]) >= 17 else "day") for r in rows if parse_time(r)}
    n = len(rows)
    row = {"session": os.path.basename(os.path.normpath(folder)), "phone": " + ".join(sorted({r["phone"] for r in rows})),
           "condition": " + ".join(sorted(hours)), "photos": n,
           "pass": sum(r["status"] == "PASS" for r in rows), "warn": sum(r["status"] == "WARN" for r in rows),
           "fail": sum(r["status"] == "FAIL" for r in rows), "verdict": verdict,
           "median_accuracy_tag_m": med(r.get("h_err_m") for r in rows),
           "max_fix_age_s": max((abs(r["fix_age_s"]) for r in rows if r.get("fix_age_s") not in ("", None)), default=""),
           "circles": len(circles) or "", "circles_warned": sum(bool(c["issues"]) for c in circles) if circles else "",
           "median_circle_spread_m": med(c["spread"] for c in circles),
           "median_circle_to_pin_m": med(c["pin_m"] for c in circles)}
    old = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["session"] != row["session"]]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
        w.writeheader()
        w.writerows(old + [row])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--expected", type=int, help="number of photos written in the slots sheet")
    ap.add_argument("--area", help="KML with the project area polygon")
    ap.add_argument("--csv", help="write a per-photo report here")
    ap.add_argument("--per-circle", type=int, choices=(8, 4, 6, 3),
                    help="station/passage session: photos per circle (8 = day, 4 = night; "
                         "old landscape sessions: 6 or 3); turns on the circle checks")
    ap.add_argument("--pins", help='pins of this session, as in the slots sheet, e.g. "A01-A03, A06, B01-B03"')
    ap.add_argument("--landscape-ok", action="store_true",
                    help="do not warn on landscape photos (only for sessions shot before 15.12.2026)")
    ap.add_argument("--summary", help="CSV with one row per session; this session's row is added or replaced")
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.folder) if f.lower().endswith(EXT))
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(inspect, [os.path.join(a.folder, f) for f in files]))
    session_fail, session_warn = [], []
    if not a.landscape_ok:
        for r in rows:
            if not r["vertical"]:
                r["warn"].append("landscape photo (all photos must be vertical)")

    poly = read_kml_polygon(a.area) if a.area else None
    for r in rows:
        if poly and r.get("lat") is not None:
            d = dist_to_polygon_m(r["lat"], r["lon"], poly)
            if d > 50:
                r["fail"].append(f"{d:.0f} m outside the area")
            elif d > 10:
                r["warn"].append(f"{d:.0f} m outside the area")
    for prev, r in zip(rows, rows[1:]):  # same coordinates reused after a move?
        try:
            gap = (datetime.strptime(r["time"], "%Y:%m:%d %H:%M:%S") - datetime.strptime(prev["time"], "%Y:%m:%d %H:%M:%S")).total_seconds()
        except ValueError:
            continue
        if r.get("lat") is not None and (r["lat"], r["lon"]) == (prev.get("lat"), prev.get("lon")) and gap > 40:
            r["warn"].append("same GPS point as previous photo after a long gap")
        if gap > 20 * 60:
            session_warn.append(f"time gap of {gap / 60:.0f} min before {r['file']} (two sessions mixed?)")

    circles = []
    if a.per_circle:
        pins = read_kml_pins(a.area) if a.area else {}
        if a.pins and not pins:
            session_warn.append("--pins needs --area with the stations map KML; pin checks skipped")
        circles, cw = circle_checks(rows, a.per_circle, pins, expand_pins(a.pins) if a.pins and pins else [])
        session_warn += cw

    sharp = sorted(r["sharp"] for r in rows)
    if len(sharp) >= 10:
        cut = sharp[max(0, len(sharp) // 20 - 1)]
        for r in rows:
            if r["sharp"] <= cut and r["sharp"] < 0.5 * sharp[len(sharp) // 2]:
                r["warn"].append("possibly blurry")

    phones = {r["phone"] for r in rows}
    if len(phones) > 1:
        session_fail.append(f"more than one phone in the session: {sorted(phones)}")
    if a.expected is not None and a.expected != len(rows):
        session_fail.append(f"{len(rows)} photos in folder, sheet says {a.expected}")
    if not rows:
        session_fail.append("no photos found")

    for r in rows:
        status = "FAIL" if r["fail"] else "WARN" if r["warn"] else "PASS"
        r["status"] = status
        own = r["fail"] + [w for w in r["warn"] if not w.startswith("circle ")]
        if own:
            print(f"{status}  {r['file']}: " + "; ".join(own))
    if circles:
        print(f"\nCircles: {len(circles)}")
        print(f"{'#':>3} {'photos':>6}  {'first photo':<26} {'pin':<4} {'pin m':>5} {'spread m':>8} {'max gap':>7}  issues")
        for c in circles:
            pm = f"{c['pin_m']:.0f}" if c["pin_m"] != "" else "-"
            mg = f"{c['max_gap']:.0f}°" if c["max_gap"] != "" else "-"
            print(f"{c['n']:>3} {len(c['photos']):>6}  {c['first']:<26} {c['pin'] or '-':<4} {pm:>5} "
                  f"{c['spread']:>8.0f} {mg:>7}  {'WARN: ' + '; '.join(c['issues']) if c['issues'] else 'ok'}")
    n_fail = sum(r["status"] == "FAIL" for r in rows)
    n_warn = sum(r["status"] == "WARN" for r in rows)
    print(f"\nSession: {a.folder}\nPhone: {', '.join(sorted(phones)) or '-'}   photos: {len(rows)}   "
          f"PASS {len(rows) - n_fail - n_warn}   WARN {n_warn}   FAIL {n_fail}")
    for m in session_fail:
        print("FAIL  session: " + m)
    for m in session_warn:
        print("WARN  session: " + m)
    verdict = "FAIL" if (n_fail or session_fail) else "WARN" if (n_warn or session_warn) else "PASS"
    print(f"VERDICT: {verdict}" + ("  (review the warnings, then mark 'checked' in the sheet)" if verdict == "WARN" else ""))

    if a.csv:
        cols = ["file", "status", "circle", "phone", "app", "time", "lat", "lon", "source", "h_err_m", "fix_age_s",
                "heading", "heading_ref", "size", "orientation", "focal35", "sharp", "issues"]
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({**r, "issues": "; ".join(r["fail"] + r["warn"])})
    if a.summary:
        write_summary(a.summary, a.folder, rows, circles, verdict)
    sys.exit(1 if verdict == "FAIL" else 0)


if __name__ == "__main__":
    main()
