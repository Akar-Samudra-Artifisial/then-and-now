"""Local upload storage: data/uploads/<32 hex>/{image.jpg, meta.json, overlay.png, render.jpg,
render_outline.png}.

Ids are random (uuid4 hex) and validated by regex before being used in a path → no path
traversal. Uploads older than the configured TTL are removed by `purge_expired`.
"""

from __future__ import annotations

import fcntl
import io
import json
import logging
import re
import shutil
import time
import uuid
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)
T = TypeVar("T")

ALLOWED_FORMATS = {
    "JPEG",
    "MPO",
    "PNG",
    "TIFF",
}  # MPO = multi-picture JPEG from cameras
# Pillow decoders tried on upload; MPO files are opened by the JPEG decoder
DECODERS = ("JPEG", "PNG", "TIFF")
PHOTO_ID_RE = re.compile(r"^[0-9a-f]{32}$")
MAX_IMAGE_PIXELS = 60_000_000
# Process-wide decoder cap (Pillow's default is ~89 Mpx): any image opened in this process
# above it warns (turned into a rejection on upload), above twice it fails to open.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class UploadRejected(ValueError):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class StoredPhoto:
    photo_id: str
    dir: Path
    width: int
    height: int
    caption: str | None
    locate: dict[str, Any] | None = None
    ice_front: dict[str, Any] | None = None  # cached VLM ice-front suggestion
    ice_front_calls: int = 0  # VLM calls spent on the ice-front suggestion (≤ 2)
    # pin-stability results keyed by snapped station ("x_y", thennow.pose.station_key)
    stability: dict[str, Any] | None = None
    stability_calls: int = (
        0  # pin-stability checks computed for this photo (quota counter)
    )
    # snapped stations whose pose this server confirmed by /pose/clicks (status `clicked`)
    clicked_pins: tuple[str, ...] = ()

    @property
    def image(self) -> Path:
        return self.dir / "image.jpg"

    @property
    def overlay(self) -> Path:
        return self.dir / "overlay.png"

    @property
    def render(self) -> Path:
        return self.dir / "render.jpg"

    @property
    def render_outline(self) -> Path:
        return self.dir / "render_outline.png"

    @property
    def meta_file(self) -> Path:
        return self.dir / "meta.json"

    def load_rgb(self) -> np.ndarray:
        with Image.open(self.image, formats=["JPEG"]) as im:
            return np.asarray(im.convert("RGB"))


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    tmp = path.with_name(
        f"{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    )  # concurrent writers
    tmp.write_text(json.dumps(doc, ensure_ascii=False))
    tmp.replace(path)


def save_upload(
    root: Path, data: bytes, caption: str | None, max_pixels: int
) -> StoredPhoto:
    """Validate the content (not the client extension/MIME), store as upright RGB JPEG (EXIF)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            # only the allowed decoders are tried (no other Pillow plugin sees the bytes)
            with Image.open(io.BytesIO(data), formats=DECODERS) as probe:
                fmt = probe.format
                w0, h0 = probe.size
                if fmt not in ALLOWED_FORMATS:
                    raise UploadRejected(
                        415, "Unsupported image format; use JPEG, PNG or TIFF"
                    )
                if w0 * h0 > max_pixels:
                    raise UploadRejected(
                        413, f"Image resolution exceeds {max_pixels} pixels"
                    )
                probe.verify()
            with Image.open(io.BytesIO(data), formats=DECODERS) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
    except UploadRejected:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        log.info("upload rejected as decompression bomb: %s", e)
        raise UploadRejected(413, "Image is too large") from e
    except (OSError, SyntaxError, ValueError) as e:
        log.info("upload rejected as invalid image: %s", e)
        raise UploadRejected(415, "File is not a valid image") from e
    if min(img.size) < 64:
        raise UploadRejected(422, "Image is too small (minimum 64 px per side)")
    pid = uuid.uuid4().hex
    d = root / pid
    d.mkdir(parents=True, exist_ok=False)
    tmp = d / f"image.jpg.{uuid.uuid4().hex[:8]}.tmp"
    img.save(tmp, format="JPEG", quality=92)
    tmp.replace(d / "image.jpg")
    meta = {"width": img.width, "height": img.height, "caption": caption, "format": fmt}
    _write_json(d / "meta.json", meta)
    return StoredPhoto(pid, d, img.width, img.height, caption)


def get_photo(root: Path, photo_id: str) -> StoredPhoto | None:
    if not PHOTO_ID_RE.fullmatch(photo_id):
        return None
    d = root / photo_id
    meta_f = d / "meta.json"
    if not meta_f.is_file():
        return None
    m = json.loads(meta_f.read_text())
    return StoredPhoto(photo_id, d, int(m["width"]), int(m["height"]), m.get("caption"),
                       m.get("locate"), m.get("ice_front"), ice_front_calls(m),
                       m.get("stability") if isinstance(m.get("stability"), dict) else None,
                       stability_calls(m), clicked_pins(m))  # fmt: skip


@contextmanager
def _meta_lock(photo_dir: Path) -> Iterator[None]:
    """Exclusive per-photo lock (flock on <dir>/.meta.lock): serialises meta.json updates
    across threads and worker processes."""
    with open(photo_dir / ".meta.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def update_meta(photo: StoredPhoto, fn: Callable[[dict[str, Any]], T]) -> T:
    """Read-modify-write of meta.json under the photo lock; `fn` mutates the dict in place
    and its return value is passed through (no lost updates between /locate and /ice-front)."""
    with _meta_lock(photo.dir):
        m = json.loads(photo.meta_file.read_text())
        out = fn(m)
        _write_json(photo.meta_file, m)
        return out


def save_locate(photo: StoredPhoto, result: dict[str, Any]) -> None:
    """Cache the latest VLM locate outcome (success, or failure + attempt count) in meta.json."""
    update_meta(photo, lambda m: m.__setitem__("locate", result))


def save_ice_front(photo: StoredPhoto, result: dict[str, Any]) -> None:
    """Cache a final VLM ice-front outcome (`ok`, `not_visible`, `invalid`) in meta.json."""
    update_meta(photo, lambda m: m.__setitem__("ice_front", result))


MAX_STABILITY_PINS = 4  # pin-stability results kept per photo (oldest dropped beyond)


def save_stability(photo: StoredPhoto, key: str, result: dict[str, Any]) -> None:
    """Cache a pin-stability result for the snapped station `key` in meta.json."""

    def put(m: dict[str, Any]) -> None:
        cache = m.get("stability")
        cache = dict(cache) if isinstance(cache, dict) else {}
        cache.pop(key, None)
        cache[key] = result  # insertion order = age
        while len(cache) > MAX_STABILITY_PINS:
            cache.pop(next(iter(cache)))
        m["stability"] = cache

    update_meta(photo, put)


def stability_calls(m: dict[str, Any]) -> int:
    """Pin-stability checks already computed for the photo (meta.json counter)."""
    n = m.get("stability_calls", 0)
    return n if isinstance(n, int) and n >= 0 else 0


def clicked_pins(m: dict[str, Any]) -> tuple[str, ...]:
    """Snapped stations with a server-side `clicked` pose (meta.json, newest last)."""
    v = m.get("clicked_pins")
    return tuple(k for k in v if isinstance(k, str)) if isinstance(v, list) else ()


def save_clicked_pin(photo: StoredPhoto, key: str) -> None:
    """Record that /pose/clicks produced a `clicked` pose for the snapped station `key`."""

    def put(m: dict[str, Any]) -> None:
        pins = [k for k in clicked_pins(m) if k != key] + [key]
        m["clicked_pins"] = pins[-MAX_STABILITY_PINS:]

    update_meta(photo, put)


def ice_front_calls(m: dict[str, Any]) -> int:
    """VLM calls already spent on the photo's ice-front suggestion (meta.json counter)."""
    n = m.get("ice_front_calls", 0)
    return n if isinstance(n, int) and n >= 0 else 0


def purge_expired(root: Path, ttl_s: float, now: float | None = None) -> int:
    """Delete upload directories whose image is older than `ttl_s`; returns the count."""
    if ttl_s <= 0 or not root.is_dir():
        return 0
    cutoff = (time.time() if now is None else now) - ttl_s
    n = 0
    for d in root.iterdir():
        if not (d.is_dir() and PHOTO_ID_RE.fullmatch(d.name)):
            continue
        ref = d / "image.jpg" if (d / "image.jpg").exists() else d
        try:
            if ref.stat().st_mtime < cutoff:
                shutil.rmtree(d)
                n += 1
        except FileNotFoundError:
            continue
    return n
