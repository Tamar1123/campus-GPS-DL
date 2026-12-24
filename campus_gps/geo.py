"""Part 3: coordinates. Degrees <-> local meters, scaling, distances, and the campus outline.

Local meters = (east, north) from one fixed point, the origin of the station grid (east wall of building 26).
Arrays are always float64, shape (N, 2): degrees as (latitude, longitude), meters as (east, north).
"""
import csv

import numpy as np

from . import ROOT

LAT0, LON0 = 31.261967, 34.802470
EARTH_RADIUS_M = 6371000.0
SCALE_M = 100.0  # one constant for both axes, so 1 m east and 1 m north count the same
_M_PER_DEG = np.radians(1.0) * EARTH_RADIUS_M
_M_PER_DEG_LON = _M_PER_DEG * np.cos(np.radians(LAT0))


def _points(a):
    return np.asarray(a, dtype=np.float64).reshape(-1, 2)


def degrees_to_meters(latlon):
    p = _points(latlon)
    return np.stack([(p[:, 1] - LON0) * _M_PER_DEG_LON, (p[:, 0] - LAT0) * _M_PER_DEG], axis=1)


def meters_to_degrees(xy):
    p = _points(xy)
    return np.stack([LAT0 + p[:, 1] / _M_PER_DEG, LON0 + p[:, 0] / _M_PER_DEG_LON], axis=1)


def scale(xy):
    """Meters -> the small numbers a network learns."""
    return xy / SCALE_M


def unscale(z):
    """Network numbers -> meters."""
    return z * SCALE_M


def haversine_m(latlon_a, latlon_b):
    """Distance in meters between matching rows of two (lat, lon) arrays."""
    a, b = np.radians(_points(latlon_a)), np.radians(_points(latlon_b))
    d = b - a
    h = np.sin(d[:, 0] / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin(d[:, 1] / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(h))


def _read_rows(name):
    with open(ROOT / "geo" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_stations():
    """[(name, zone)], (N, 2) meters."""
    rows = _read_rows("stations.csv")
    return [(r["name"], r["zone"]) for r in rows], _points([(r["east_m"], r["north_m"]) for r in rows])


def load_outline():
    """Corners of the campus area in meters (closed: the last one connects to the first)."""
    return _points([(r["east_m"], r["north_m"]) for r in _read_rows("outline.csv")])


def _nearest_on_outline(p, poly):
    a, b = poly, np.roll(poly, -1, axis=0)
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / (d * d).sum(1), 0, 1)
    q = a + t[:, None] * d
    return q[np.argmin(((p - q) ** 2).sum(1))]


def _inside(p, poly):
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < (x2 - x1) * (p[1] - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def clamp_to_area(xy, margin_m, poly=None):
    """Points more than margin_m outside the outline move to margin_m from its nearest edge."""
    poly = load_outline() if poly is None else poly
    out = _points(xy).copy()
    for i, p in enumerate(out):
        if not np.isfinite(p).all() or _inside(p, poly):
            continue
        q = _nearest_on_outline(p, poly)
        dist = np.linalg.norm(p - q)
        if dist > margin_m:
            out[i] = q + (p - q) * (margin_m / dist)
    return out
