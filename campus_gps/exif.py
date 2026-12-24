"""Read what a phone stored inside a photo (EXIF). Same rules as the session QA script."""
import re
from datetime import datetime, timedelta

GPS_IFD, EXIF_IFD = 0x8825, 0x8769
DEFAULT_TZ = "+02:00"         # Israel winter time, for photos without a time-zone tag
MAX_FIX_AGE_S = 10.0
MAX_ACCURACY_M = 10.0
MAX_ACCURACY_BY_PHONE = {"iPhone 11": 20.0}  # it reports ~14 m on almost every photo
MAGNETIC_DECLINATION = 5.0    # degrees; Open Camera stores magnetic north, iPhones true north
NIGHT_STARTS = (17, 0)        # no session is shot between 16:30 and 17:30


def clean(v):
    if isinstance(v, bytes):
        v = v.decode("ascii", "ignore")
    v = str(v if v is not None else "").replace("\x00", " ")
    return re.sub(r"\s+", " ", v.replace("ASCII", "")).strip()


def _degrees(v, ref):
    d, m, s = (float(x) for x in v)
    x = d + m / 60 + s / 3600
    return -x if clean(ref) in ("S", "W") else x


def _fix_age(shot, tz, gps):
    try:
        sign = -1 if tz.startswith("-") else 1
        hh, mm = (int(x) for x in tz[1:].split(":"))
        h, m, s = (float(x) for x in gps[7])
        fix = datetime.strptime(clean(gps[29]), "%Y:%m:%d") + timedelta(hours=h, minutes=m, seconds=s)
        return round((shot - sign * timedelta(hours=hh, minutes=mm) - fix).total_seconds(), 1)
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
        return None


def read_photo_info(im):
    """Label and conditions of an open PIL image. Raises ValueError if the photo cannot be used."""
    ex = im.getexif()
    gps, sub = ex.get_ifd(GPS_IFD), ex.get_ifd(EXIF_IFD)
    if not all(k in gps for k in (1, 2, 3, 4)):
        raise ValueError("no GPS")
    lat, lon = _degrees(gps[2], gps[1]), _degrees(gps[4], gps[3])
    if not (abs(lat) <= 90 and abs(lon) <= 180) or (lat == 0 and lon == 0):
        raise ValueError(f"invalid GPS ({lat}, {lon})")
    try:
        shot = datetime.strptime(clean(sub.get(36867) or ex.get(306)), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        raise ValueError("no capture time") from None

    model = clean(ex.get(272))
    source = clean(gps.get(27)).lower()
    accuracy = round(float(gps[31]), 1) if 31 in gps else None
    age = _fix_age(shot, clean(sub.get(36881)) or DEFAULT_TZ, gps)
    heading = None
    if 17 in gps:
        heading = float(gps[17]) + (MAGNETIC_DECLINATION if clean(gps.get(16)) == "M" else 0.0)
        heading = round(heading % 360, 1)

    warnings = []
    if source == "network":
        warnings.append("network fix")
    if accuracy is not None and accuracy > MAX_ACCURACY_BY_PHONE.get(model, MAX_ACCURACY_M):
        warnings.append(f"GPS accuracy {accuracy} m")
    if age is not None and abs(age) > MAX_FIX_AGE_S:
        warnings.append(f"old GPS fix ({age} s)")
    long, short = max(im.size), min(im.size)
    if abs(long / short - 4 / 3) > 0.02:
        warnings.append("not 4:3")
    return {"latitude": lat, "longitude": lon, "phone_model": model, "datetime": shot.isoformat(sep=" "),
            "condition": "night" if (shot.hour, shot.minute) >= NIGHT_STARTS else "day",
            "heading": heading, "gps_source": source, "gps_accuracy_m": accuracy, "fix_age_s": age,
            "warnings": "; ".join(warnings)}
