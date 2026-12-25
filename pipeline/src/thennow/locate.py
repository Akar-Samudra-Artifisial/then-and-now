"""Guess the camera location from a photo (+ optional caption) with a VLM on Nebius Token Factory.

Moved from the spike's `locate.py`. Calls go only to Nebius Token Factory (OpenAI-compatible
API, shared client in `thennow.vlm`); the key comes from env `NEBIUS_API_KEY`. Without a key
`locate()` returns None (skipped).
Coordinate numbers are stripped from the caption so the model cannot simply copy them.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .vlm import (  # noqa: F401  (re-exported: the API calls locate.api_key)
    BASE_URL,
    DEFAULT_MODEL,
    MAX_RETRIES,
    MAX_SIDE,
    TIMEOUT_S,
    api_key,
    chat,
    encode_image,
)

KEYS = ("lat", "lon", "radius_km", "place_names", "view_direction_deg", "confidence")

SYSTEM = (
    "You geolocate historical and modern photographs of glaciers in Glacier National Park, "
    "Montana, USA. Estimate where the CAMERA stood (not the glacier). Reply with ONLY a JSON "
    'object: {"lat": number, "lon": number, "radius_km": number, "place_names": [string], '
    '"view_direction_deg": number|null, "confidence": number between 0 and 1}. '
    "radius_km = radius you are ~90% sure contains the camera. view_direction_deg = compass "
    "azimuth the camera faces, or null if unknown."
)

_COORD_RE = re.compile(r"-?\d{2,3}\.\d{3,}|\d{1,3}\s*°\s*\d{1,2}\s*['′]")


def clean_caption(text: str) -> str:
    return _COORD_RE.sub("[…]", text)


def parse_answer(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"no JSON object in the model answer: {text[:200]!r}")
    d = json.loads(m.group(0))
    missing = [k for k in KEYS if k not in d]
    if missing:
        raise ValueError(f"model answer is missing keys {missing}")
    return {
        "lat": float(d["lat"]),
        "lon": float(d["lon"]),
        "radius_km": float(d["radius_km"]),
        "place_names": [str(x) for x in d["place_names"] or []],
        "view_direction_deg": None
        if d["view_direction_deg"] is None
        else float(d["view_direction_deg"]),
        "confidence": float(d["confidence"]),
    }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def locate(image_path: Path, caption: str | None = None) -> dict[str, Any] | None:
    """Parsed VLM answer, or None when NEBIUS_API_KEY is not set."""
    key = api_key()
    if key is None:
        return None
    content: list[dict[str, Any]] = []
    if caption:
        content.append(
            {"type": "text", "text": f"Archive caption: {clean_caption(caption)}"}
        )
    content.append(
        {"type": "image_url", "image_url": {"url": encode_image(image_path)}}
    )
    content.append({"type": "text", "text": "Where was the camera? JSON only."})
    return parse_answer(chat(SYSTEM, content, key=key, max_tokens=600))
