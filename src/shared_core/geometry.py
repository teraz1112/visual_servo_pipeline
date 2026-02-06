from __future__ import annotations

import math
from pathlib import Path

import numpy as np


Node = tuple[int, int, int]


def parse_node_stem(stem: str) -> Node:
    parts = stem.split("_")
    if len(parts) != 3:
        raise ValueError(f"Invalid node name: {stem}")
    r, phi_deg, theta_deg = map(int, parts)
    return r, phi_deg, theta_deg


def parse_node_from_path(path: str | Path) -> Node:
    return parse_node_stem(Path(path).stem)


def node_to_stem(node: Node) -> str:
    r, phi, theta = node
    return f"{int(r)}_{int(phi)}_{int(theta)}"


def sph2cart(r: float, phi_rad: float, theta_rad: float) -> np.ndarray:
    return np.array(
        [
            r * math.sin(phi_rad) * math.cos(theta_rad),
            r * math.sin(phi_rad) * math.sin(theta_rad),
            r * math.cos(phi_rad),
        ],
        dtype=np.float32,
    )


def euler_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


def build_transform(node: Node) -> np.ndarray:
    r, phi_deg, theta_deg = node
    phi = math.radians(phi_deg)
    theta = math.radians(theta_deg)
    t = sph2cart(r, phi, theta)
    roll = 0.0
    pitch = (math.pi / 2.0) - phi
    yaw = theta + math.pi
    tform = np.eye(4, dtype=np.float32)
    tform[:3, :3] = euler_to_rot(roll, pitch, yaw)
    tform[:3, 3] = t
    return tform

