"""Shared client for the vision-language model on Nebius Token Factory (OpenAI-compatible API).

Calls go only to Nebius Token Factory; the key comes from env `NEBIUS_API_KEY` (never logged)
and the model from env `NEBIUS_MODEL` (default `nvidia/Nemotron-3.5-Super-VL`). Images are
downscaled to at most `MAX_SIDE` px and re-encoded as JPEG before they are sent. Model output is
untrusted input: callers validate everything they read from it.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image

BASE_URL = (
    "https://api.tokenfactory.nebius.com/v1/"  # docs.tokenfactory.nebius.com/quickstart
)
DEFAULT_MODEL = "nvidia/Nemotron-3.5-Super-VL"
MAX_SIDE = 1568
TIMEOUT_S = 30.0
# no SDK-level retries: callers decide (API: ≤ 2 VLM calls per photo, ice-front retry on an
# invalid answer only), so one request never holds a VLM slot for several timeouts
MAX_RETRIES = 0
# answers longer than this are not parsed (a JSON reply of a few hundred bytes is expected)
MAX_ANSWER_CHARS = 20_000


def api_key() -> str | None:
    return os.environ.get("NEBIUS_API_KEY") or None


def model_name() -> str:
    return os.environ.get("NEBIUS_MODEL", DEFAULT_MODEL)


def encode_image(path: Path, max_side: int = MAX_SIDE) -> str:
    """JPEG data URL of the image, longest side capped at `max_side` px."""
    with Image.open(path) as im:
        img = im.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(
    system: str,
    content: list[dict[str, Any]],
    *,
    key: str,
    max_tokens: int,
    json_mode: bool = True,
    timeout_s: float = TIMEOUT_S,
) -> str:
    """One chat completion (temperature 0, no retries); returns the raw answer text."""
    from openai import OpenAI

    client = OpenAI(
        base_url=BASE_URL, api_key=key, timeout=timeout_s, max_retries=MAX_RETRIES
    )
    extra: dict[str, Any] = (
        {"response_format": {"type": "json_object"}} if json_mode else {}
    )
    resp = client.chat.completions.create(
        model=model_name(),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        **extra,
    )
    return resp.choices[0].message.content or ""


def _no_constants(name: str) -> Any:
    raise ValueError(f"non-finite number {name} in the model answer")


def extract_json_object(text: str) -> dict[str, Any]:
    """First JSON object in a model answer (tolerates code fences and prose around it).

    Raises ValueError when there is none, the answer is too long, or it holds NaN/Infinity.
    """
    if len(text) > MAX_ANSWER_CHARS:
        raise ValueError(f"model answer too long ({len(text)} chars)")
    dec = json.JSONDecoder(parse_constant=_no_constants)
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = dec.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict):
            return obj
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in the model answer")
