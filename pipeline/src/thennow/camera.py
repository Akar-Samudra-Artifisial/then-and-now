"""Distortion-free pinhole camera model.

World frame: x = east, y = north (UTM grid), z = up.
Camera frame: X = right, Y = up, Z = forward.
yaw = azimuth of the optical axis (° clockwise from grid north), pitch = up positive,
roll = rotation about the optical axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_BASE = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
)  # columns: X→east, Y→up, Z→north


@dataclass
class Pose:
    yaw: float
    pitch: float
    roll: float
    fov: float  # horizontal FoV (°)

    def as_array(self) -> np.ndarray:
        return np.array([self.yaw, self.pitch, self.roll, self.fov])


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Matrix M: world = M @ d_cam."""
    ps, th, ph = np.radians([yaw, pitch, roll])
    rz_yaw = np.array(
        [[np.cos(ps), np.sin(ps), 0.0], [-np.sin(ps), np.cos(ps), 0.0], [0.0, 0.0, 1.0]]
    )
    rx_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(th), np.sin(th)], [0.0, -np.sin(th), np.cos(th)]]
    )
    rz_roll = np.array(
        [[np.cos(ph), -np.sin(ph), 0.0], [np.sin(ph), np.cos(ph), 0.0], [0.0, 0.0, 1.0]]
    )
    return rz_yaw @ _BASE @ rx_pitch @ rz_roll


def focal_px(width: int, fov: float) -> float:
    return (width / 2.0) / np.tan(np.radians(fov) / 2.0)


def pixel_to_dir(
    u: np.ndarray, v: np.ndarray, width: int, height: int, pose: Pose
) -> tuple[np.ndarray, np.ndarray]:
    """Pixel → world (azimuth°, elevation°)."""
    f = focal_px(width, pose.fov)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    d = np.stack(
        [np.asarray(u, float) - cx, cy - np.asarray(v, float), np.full(np.shape(u), f)],
        axis=0,
    )
    w = rotation(pose.yaw, pose.pitch, pose.roll) @ d.reshape(3, -1)
    az = np.degrees(np.arctan2(w[0], w[1])) % 360.0
    el = np.degrees(np.arctan2(w[2], np.hypot(w[0], w[1])))
    return az.reshape(np.shape(u)), el.reshape(np.shape(u))


def dir_to_pixel(
    az: np.ndarray, el: np.ndarray, width: int, height: int, pose: Pose
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(azimuth°, elevation°) → pixel (u, v) and an in-front-of-camera flag."""
    a, e = np.radians(np.asarray(az, float)), np.radians(np.asarray(el, float))
    w = np.stack(
        [np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], axis=0
    ).reshape(3, -1)
    d = rotation(pose.yaw, pose.pitch, pose.roll).T @ w
    f = focal_px(width, pose.fov)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    front = d[2] > 1e-6
    z = np.where(front, d[2], np.nan)
    u = cx + f * d[0] / z
    v = cy - f * d[1] / z
    shp = np.shape(az)
    return u.reshape(shp), v.reshape(shp), front.reshape(shp)


def angle_between(
    az1: np.ndarray, el1: np.ndarray, az2: np.ndarray, el2: np.ndarray
) -> np.ndarray:
    """Angle (°) between two directions."""
    a1, e1, a2, e2 = (np.radians(np.asarray(x, float)) for x in (az1, el1, az2, el2))
    c = np.sin(e1) * np.sin(e2) + np.cos(e1) * np.cos(e2) * np.cos(a1 - a2)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
