"""Settings from environment variables (no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .storage import MAX_IMAGE_PIXELS

REPO = Path(__file__).resolve().parents[3]


def _origins() -> list[str]:
    raw = os.environ.get("TN_CORS_ORIGINS", "http://localhost:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    v = raw.strip().lower()
    if v in {"1", "true", "yes", "on"}:
        return True
    if v in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, got {raw!r}")


def _trusted_proxies() -> tuple[str, ...]:
    raw = os.environ.get("TN_TRUSTED_PROXIES", "127.0.0.1")
    return tuple(p.strip() for p in raw.split(",") if p.strip())


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("TN_DATA_DIR", REPO / "data")
        ).resolve()
    )
    cors_origins: list[str] = field(default_factory=_origins)
    # pose: seconds of computation allowed per request (queue wait is not counted)
    pose_timeout_s: float = field(
        default_factory=lambda: _float("TN_POSE_TIMEOUT_S", 60)
    )
    max_concurrent_pose: int = field(
        default_factory=lambda: _int("TN_POSE_CONCURRENCY", 2)
    )
    # pose requests allowed to wait for a slot; beyond this → 429
    pose_max_queue: int = field(default_factory=lambda: _int("TN_POSE_MAX_QUEUE", 4))
    # locate: concurrent VLM calls; when all are busy → 429 (no queue)
    max_concurrent_locate: int = field(
        default_factory=lambda: _int("TN_LOCATE_CONCURRENCY", 2)
    )
    # per-client-IP requests per minute (0 disables the limit)
    rate_upload_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_UPLOAD_PER_MIN", 20)
    )
    rate_pose_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_POSE_PER_MIN", 12)
    )
    rate_locate_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_LOCATE_PER_MIN", 6)
    )
    # VLM calls (locate + ice-front) per UTC day for the whole server (0 disables the cap)
    vlm_daily_budget: int = field(
        default_factory=lambda: _int("TN_VLM_DAILY_BUDGET", 300)
    )
    # ice-front suggestion: own bucket, shares the locate gate (VLM concurrency)
    rate_ice_front_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_ICE_FRONT_PER_MIN", 6)
    )
    rate_retreat_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_RETREAT_PER_MIN", 4)
    )
    # retreat: seconds of computation allowed per request (queue wait is not counted)
    retreat_timeout_s: float = field(
        default_factory=lambda: _float("TN_RETREAT_TIMEOUT_S", 15)
    )
    # retreat with the pin-sensitivity check (pose `clicked` confirmed by this server's
    # /pose/clicks for the pin, or `auto` with a cached stability result): + 4 nominal retreats
    # at the jittered pins, i.e. up to 4 uncached DEM panoramas
    retreat_guard_timeout_s: float = field(
        default_factory=lambda: _float("TN_RETREAT_GUARD_TIMEOUT_S", 45)
    )
    # pin-stability check (/pose/stability): 4 extra auto poses in its own gate (1 running +
    # `stability_max_queue` waiting, beyond → 429)
    rate_stability_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_STABILITY_PER_MIN", 2)
    )
    stability_max_queue: int = field(
        default_factory=lambda: max(0, _int("TN_STABILITY_MAX_QUEUE", 1))
    )
    # computed (not cached) checks per photo over its lifetime (meta.json counter) → then 429
    stability_max_per_photo: int = field(
        default_factory=lambda: _int("TN_STABILITY_MAX_PER_PHOTO", 3)
    )
    # computed checks per UTC day across all clients (≤ 0 disables) → then 429
    stability_daily_budget: int = field(
        default_factory=lambda: _int("TN_STABILITY_DAILY_BUDGET", 200)
    )
    stability_timeout_s: float = field(
        default_factory=lambda: _float("TN_STABILITY_TIMEOUT_S", 90)
    )
    # threads for the 4 jittered pins of one check (1 = serial, ~30 s on 1 core)
    stability_workers: int = field(
        default_factory=lambda: max(1, _int("TN_STABILITY_WORKERS", 2))
    )
    # render ("today" view): own gate, running renders + waiting renders (beyond → 429)
    max_concurrent_render: int = field(
        default_factory=lambda: _int("TN_RENDER_CONCURRENCY", 1)
    )
    render_max_queue: int = field(
        default_factory=lambda: _int("TN_RENDER_MAX_QUEUE", 2)
    )
    rate_render_per_min: int = field(
        default_factory=lambda: _int("TN_RATE_RENDER_PER_MIN", 3)
    )
    # render: seconds of computation allowed per request (queue wait is not counted)
    render_timeout_s: float = field(
        default_factory=lambda: _float("TN_RENDER_TIMEOUT_S", 30)
    )
    # render: longest side of the output image (px); larger photos are rendered scaled down
    render_max_side: int = field(
        default_factory=lambda: max(
            64, _int("TN_RENDER_MAX_SIDE", 4000)
        )  # ≥ min upload side
    )
    # station panoramas kept in data/cache (least recently used removed beyond)
    pano_cache_max: int = field(default_factory=lambda: _int("TN_PANO_CACHE_MAX", 500))
    # max (bucket, client) keys kept by the rate limiter; least recently used evicted beyond
    rate_max_keys: int = field(default_factory=lambda: _int("TN_RATE_MAX_KEYS", 10_000))
    # take the client IP from X-Forwarded-For, but only when the TCP peer is a trusted proxy
    trust_proxy: bool = field(default_factory=lambda: _bool("TN_TRUST_PROXY", False))
    # trusted proxy IPs or CIDR networks
    trusted_proxies: tuple[str, ...] = field(default_factory=_trusted_proxies)
    # uploads older than this are deleted (0 disables cleanup)
    upload_ttl_hours: float = field(
        default_factory=lambda: _float("TN_UPLOAD_TTL_HOURS", 24)
    )
    cleanup_interval_s: float = field(
        default_factory=lambda: _float("TN_CLEANUP_INTERVAL_S", 3600)
    )
    max_upload_bytes: int = 20 * 1024 * 1024
    max_pixels: int = MAX_IMAGE_PIXELS

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def gallery_dir(self) -> Path:
        return self.data_dir / "gallery"

    @property
    def ice_front_gate_file(self) -> Path:
        """Written by scripts/eval_ice_front.py (`auto_suggest_enabled`)."""
        return self.data_dir / "eval" / "ice_front_gate.json"
