"""
Reference tables: CIE illuminants, RGB colour spaces and print conditions (CSV files next to this module).
"""

from __future__ import annotations

import csv
from pathlib import Path

_HERE = Path(__file__).parent


def _rows(name: str) -> list[dict[str, str]]:
    with open(_HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _illuminants() -> dict[int, dict[str, dict]]:
    out: dict[int, dict[str, dict]] = {2: {}, 10: {}}
    for r in _rows("illuminants.csv"):
        for degrees, x, y in ((2, r["x2"], r["y2"]), (10, r["x10"], r["y10"])):
            if x:
                out[degrees][r["name"]] = {
                    "xyY": (float(x), float(y), 1.0),
                    "CCT": float(r["cct"]),
                    "description": r["description"],
                }
    return out


def _rgb_spaces() -> dict[str, dict]:
    out = {}
    for r in _rows("rgb_spaces.csv"):
        white = r["white"]
        if " " in white:
            white = tuple(float(v) for v in white.split()) + (1.0,)
        out[r["name"]] = {
            "white_point": white,
            "primaries": tuple(
                (float(r[f"{c}_x"]), float(r[f"{c}_y"]), 1.0) for c in ("red", "green", "blue")
            ),
            "curve": (int(r["curve_type"]), tuple(float(v) for v in r["curve_params"].split())),
        }
    return out


_INKS = ("paper", "c", "m", "y", "k", "my", "cy", "cm", "cmy")


def _cmyk_spaces() -> dict[str, dict]:
    out = {}
    for r in _rows("cmyk_spaces.csv"):
        out[r["name"]] = {
            "primaries": {ink: tuple(float(v) for v in r[ink].split()) for ink in _INKS},
            "tvi": tuple(float(v) for v in r["tvi"].split()),
            "yule_nielsen": float(r["yule_nielsen"]),
            "tac": float(r["tac"]),
            "gcr": float(r["gcr"]),
            "black_start": float(r["black_start"]),
            "black_max": float(r["black_max"]),
            "description": r["description"],
        }
    return out


#: ``WHITE_POINTS[degrees][name]`` -> ``{"xyY", "CCT", "description"}`` for 2° and 10° observers.
WHITE_POINTS = _illuminants()

#: ``RGB_SPACES[name]`` -> ``{"white_point", "primaries", "curve"}``; curve is a LittleCMS
#: parametric ``(type, params)`` pair. Private entries (``"_sRGB"``) are only in `ALL_RGB_SPACES`.
ALL_RGB_SPACES = _rgb_spaces()
RGB_SPACES = {name: spec for name, spec in ALL_RGB_SPACES.items() if not name.startswith("_")}

#: ``CMYK_SPACES[name]`` -> ``{"primaries", "tvi", "yule_nielsen", "tac", "gcr", "black_start", "black_max",
#: "description"}``; primaries map paper, solids and overprints to absolute D50 Lab.
CMYK_SPACES = _cmyk_spaces()

__all__ = ["ALL_RGB_SPACES", "CMYK_SPACES", "RGB_SPACES", "WHITE_POINTS"]
