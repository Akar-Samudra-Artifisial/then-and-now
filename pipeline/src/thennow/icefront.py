"""Suggest the ice front (foot of the glacier terminus) in a historic photo with the VLM.

The model sees the photo on a normalised 0–1000 grid (x left→right, y top→bottom) and answers
`{"visible": bool, "points": [[x, y], ...], "confidence": 0..1, "note": str}`. The answer is
untrusted input and validated strictly (schema, 4–12 points, range, strictly increasing x,
finite numbers, sanitised and length-capped note). Each point is then snapped vertically to the
strongest image gradient within ±3 % of the image height. An invalid answer is retried once; the
caller gets `invalid`/`failed` after that and the user draws the front by hand.

Without `NEBIUS_API_KEY` `suggest_ice_front` returns status `skipped` (no heuristic fallback).
The suggestion is only a starting point for the user's own polyline (`POST /retreat`).
"""

from __future__ import annotations

import logging
import math
import re
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from . import vlm

log = logging.getLogger(__name__)

GRID = 1000
MIN_POINTS = 4
MAX_POINTS = 12
MAX_NOTE_CHARS = 200
SNAP_FRAC = 0.03  # vertical snap window: ± this share of the image height
MAX_ATTEMPTS = 2  # VLM calls per suggestion (first answer + one retry)
DEADLINE_S = 45.0  # total time for one suggestion request (all calls together)
MIN_CALL_S = 5.0  # no new call is started with less time than this left
# eval gate (scripts/eval_ice_front.py): per item Chamfer ≤ 2 % of the image diagonal and
# |Δretreat| ≤ 100 m; auto-suggest is enabled when at least 60 % of the items pass
GATE_CHAMFER_FRAC = 0.02
GATE_DRETREAT_M = 100.0
GATE_PASS_SHARE = 0.6

Status = Literal["ok", "not_visible", "invalid", "failed", "skipped"]

SYSTEM = (
    "You trace glacier ice fronts in historical photographs of Glacier National Park, Montana. "
    "The image is overlaid with an imaginary grid: x from 0 (left edge) to 1000 (right edge), "
    "y from 0 (top edge) to 1000 (bottom edge). Trace the FOOT of the ice front: the lower "
    "edge of the glacier tongue where ice meets rock, moraine or water (not the skyline, not "
    "snow patches on far slopes). Reply with ONLY a JSON object: "
    '{"visible": boolean, "points": [[x, y], ...], "confidence": number between 0 and 1, '
    '"note": string}. points: 4 to 12 integer grid points ordered strictly left to right '
    "(increasing x) along that edge. If no glacier ice front is visible, reply "
    '{"visible": false, "points": [], "confidence": 0, "note": "<why>"}. note: at most one '
    "short sentence."
)
USER_TEXT = "Trace the foot of the glacier ice front. JSON only."


class InvalidSuggestion(ValueError):
    """The model answer does not satisfy the ice-front schema."""


_CTRL_RE = re.compile(r"[<>`]")


def sanitize_note(v: Any) -> str:
    """Plain one-line text, control/format characters and markup brackets removed, capped."""
    if not isinstance(v, str):
        return ""
    s = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in v)
    s = " ".join(_CTRL_RE.sub("", s).split())
    return s[:MAX_NOTE_CHARS]


def _num(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise InvalidSuggestion(f"{what} is not a number")
    f = float(v)
    if not math.isfinite(f):
        raise InvalidSuggestion(f"{what} is not finite")
    return f


def _point(p: Any, i: int) -> tuple[float, float]:
    if isinstance(p, dict) and set(p) >= {"x", "y"}:
        p = [p["x"], p["y"]]
    if not isinstance(p, list | tuple) or len(p) != 2:
        raise InvalidSuggestion(f"point {i} is not an [x, y] pair")
    x, y = _num(p[0], f"point {i} x"), _num(p[1], f"point {i} y")
    if not (0 <= x <= GRID and 0 <= y <= GRID):
        raise InvalidSuggestion(f"point {i} lies outside the 0–{GRID} grid")
    return x, y


def parse_suggestion(text: str) -> dict[str, Any]:
    """Validated `{visible, points (grid units), confidence, note}`; raises InvalidSuggestion."""
    try:
        d = vlm.extract_json_object(text)
    except ValueError as e:
        raise InvalidSuggestion(str(e)) from e
    visible = d.get("visible")
    if not isinstance(visible, bool):
        raise InvalidSuggestion("`visible` must be a boolean")
    conf = _num(d.get("confidence"), "confidence")
    if not 0 <= conf <= 1:
        raise InvalidSuggestion("confidence must lie in 0..1")
    note = sanitize_note(d.get("note"))
    if not visible:
        return {"visible": False, "points": [], "confidence": conf, "note": note}
    raw = d.get("points")
    if not isinstance(raw, list):
        raise InvalidSuggestion("`points` must be a list")
    if not MIN_POINTS <= len(raw) <= MAX_POINTS:
        raise InvalidSuggestion(
            f"expected {MIN_POINTS}–{MAX_POINTS} points, got {len(raw)}"
        )
    pts = [_point(p, i) for i, p in enumerate(raw)]
    if any(b[0] <= a[0] for a, b in zip(pts, pts[1:], strict=False)):
        raise InvalidSuggestion("points are not ordered strictly left to right")
    return {"visible": True, "points": [list(p) for p in pts], "confidence": conf,
            "note": note}  # fmt: skip


def grid_to_px(points: list[list[float]], width: int, height: int) -> list[list[float]]:
    """Grid units (0–1000) → original-size pixels inside the photo (0..w−1, 0..h−1)."""
    sx, sy = (width - 1) / GRID, (height - 1) / GRID
    return [[round(x * sx, 1), round(y * sy, 1)] for x, y in points]


def snap_to_gradient(
    gray: np.ndarray, points_px: list[list[float]], frac: float = SNAP_FRAC
) -> list[list[float]]:
    """Move each point vertically (±`frac`·height) to the strongest vertical intensity gradient
    of a 5-px-wide column band; a flat band (no gradient) leaves the point where it is."""
    h, w = gray.shape
    r = max(1, round(frac * h))
    out: list[list[float]] = []
    for x, y in points_px:
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - 2), min(w, xi + 3)
        y0, y1 = max(0, yi - r - 2), min(h, yi + r + 3)
        prof = gray[y0:y1, x0:x1].astype(np.float64).mean(axis=1)
        if prof.size < 3:
            out.append([x, y])
            continue
        prof = np.convolve(np.pad(prof, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        g = np.abs(np.gradient(prof))
        lo, hi = max(0, yi - r) - y0, min(h - 1, yi + r) - y0 + 1
        win = g[lo:hi]
        if win.size == 0 or float(win.max()) <= 1e-6:
            out.append([x, y])
            continue
        out.append([x, float(y0 + lo + int(np.argmax(win)))])
    return out


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


# ask(image_path, timeout_s) -> raw answer text
AskFn = Callable[[Path, float], str]
# called before every VLM call; returns None to go ahead or a reason to stop (no call made)
ReserveFn = Callable[[], str | None]


def _ask(image_path: Path, key: str, timeout_s: float) -> str:
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": vlm.encode_image(image_path)}},
        {"type": "text", "text": USER_TEXT},
    ]
    return vlm.chat(SYSTEM, content, key=key, max_tokens=500, timeout_s=timeout_s)


def _empty(
    status: Status, calls: int, note: str | None = None, reason: str | None = None
) -> dict[str, Any]:
    return {"status": status, "points_px": [], "points_norm": [], "confidence": None,
            "note": note, "model": None if status == "skipped" else vlm.model_name(),
            "vlm_calls": calls, "reason": reason}  # fmt: skip


def suggest_ice_front(
    image_path: Path,
    ask: AskFn | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    reserve: ReserveFn | None = None,
    deadline_s: float = DEADLINE_S,
) -> dict[str, Any]:
    """Ice-front suggestion for the photo, at most `max_attempts` VLM calls within `deadline_s`.

    Only an invalid answer is retried here; a failed call (network/API error, timeout) ends
    the request with `failed` so the caller may let the user ask again. `reserve` is called
    before each call (per-photo / global VLM budget); when it refuses before the first call the
    result is `skipped` with that `reason`.

    Returns `{status, points_px, points_norm, confidence, note, model, vlm_calls, reason}`:
    `ok` (points in original pixels, snapped, and grid units as answered), `not_visible`
    (model sees no ice front), `invalid` (answers failed validation), `failed` (call raised or
    no time left for an answer), `skipped` (no API key → reason `no_api_key`, or `reserve`
    refused).
    """
    if ask is None:
        key = vlm.api_key()
        if key is None:
            return _empty("skipped", 0, reason="no_api_key")

        def ask(p: Path, timeout_s: float) -> str:
            return _ask(p, key, timeout_s)

    t_end = time.monotonic() + deadline_s
    calls = 0
    last: Status = "failed"
    for _ in range(max_attempts):
        remaining = t_end - time.monotonic()
        if remaining < MIN_CALL_S:
            break
        if reserve is not None:
            why = reserve()
            if why is not None:
                if calls == 0:
                    return _empty("skipped", 0, reason=why)
                break
        calls += 1
        try:
            text = ask(image_path, min(vlm.TIMEOUT_S, remaining))
        except (
            Exception
        ) as e:  # network/API errors: never echo details (may hold request data)
            log.warning("ice-front VLM call failed: %s", type(e).__name__)
            return _empty("failed", calls)
        try:
            ans = parse_suggestion(text)
        except InvalidSuggestion as e:
            log.info("ice-front VLM answer rejected (%s)", type(e).__name__)
            last = "invalid"
            continue
        if not ans["visible"]:
            out = _empty("not_visible", calls, ans["note"])
            out["confidence"] = ans["confidence"]
            return out
        gray = load_gray(image_path)
        h, w = gray.shape
        px = snap_to_gradient(gray, grid_to_px(ans["points"], w, h))
        return {"status": "ok", "points_px": px, "points_norm": ans["points"],
                "confidence": ans["confidence"], "note": ans["note"],
                "model": vlm.model_name(), "vlm_calls": calls, "reason": None}  # fmt: skip
    return _empty(last, calls)


# -- evaluation helpers (scripts/eval_ice_front.py) ------------------------------------------
def resample_polyline(pts: np.ndarray, n: int = 100) -> np.ndarray:
    """`n` points evenly spaced along the polyline (arc length)."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def chamfer_px(a: np.ndarray, b: np.ndarray, n: int = 100) -> float:
    """Symmetric Chamfer distance (mean of both directed mean nearest distances), pixels."""
    pa, pb = resample_polyline(a, n), resample_polyline(b, n)
    d = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def item_passes(chamfer_frac: float | None, d_retreat_m: float | None) -> bool:
    return (chamfer_frac is not None and d_retreat_m is not None
            and chamfer_frac <= GATE_CHAMFER_FRAC
            and abs(d_retreat_m) <= GATE_DRETREAT_M)  # fmt: skip


def gate_enabled(passes: list[bool]) -> bool:
    return bool(passes) and sum(passes) / len(passes) >= GATE_PASS_SHARE
