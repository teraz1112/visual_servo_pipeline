from __future__ import annotations

import argparse
import heapq
import math
from typing import Iterable


DEG2RAD = math.pi / 180.0
DEFAULT_RADIUS = 15


def great_circle(phi1: int, th1: int, phi2: int, th2: int, radius: int) -> float:
    p1 = phi1 * DEG2RAD
    p2 = phi2 * DEG2RAD
    dth = (th2 - th1) * DEG2RAD
    cos_sigma = (
        math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dth)
    )
    sigma = math.acos(max(-1.0, min(1.0, cos_sigma)))
    return radius * sigma


def neighbors(phi: int, theta: int, phi_min: int, phi_max: int) -> Iterable[tuple[int, int]]:
    for dphi in (-1, 0, 1):
        for dtheta in (-1, 0, 1):
            if dphi == 0 and dtheta == 0:
                continue
            nphi = phi + dphi
            if phi_min <= nphi <= phi_max:
                yield nphi, (theta + dtheta) % 360


def _astar(
    phi_s: int,
    theta_s: int,
    phi_g: int,
    theta_g: int,
    radius: int,
    phi_min: int,
    phi_max: int,
) -> list[tuple[int, int]]:
    start = (phi_s, theta_s)
    goal = (phi_g, theta_g)
    pq: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start)]
    costs = {start: 0.0}
    parent = {start: None}

    while pq:
        _, g, node = heapq.heappop(pq)
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return list(reversed(path))

        phi, theta = node
        for nphi, ntheta in neighbors(phi, theta, phi_min=phi_min, phi_max=phi_max):
            step = great_circle(phi, theta, nphi, ntheta, radius=radius)
            ng = g + step
            nb = (nphi, ntheta)
            if ng < costs.get(nb, float("inf")):
                costs[nb] = ng
                h = great_circle(nphi, ntheta, phi_g, theta_g, radius=radius)
                heapq.heappush(pq, (ng + h, ng, nb))
                parent[nb] = node

    raise RuntimeError("No path found.")


def grid_path(
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    radius: int = DEFAULT_RADIUS,
    phi_min: int = 5,
    phi_max: int = 85,
) -> list[tuple[int, int, int]]:
    rs, phi_s, theta_s = start
    rg, phi_g, theta_g = goal
    if rs != rg or rs != radius:
        raise ValueError(f"Only fixed r={radius} grid is supported.")
    path_phi_theta = _astar(
        phi_s=phi_s,
        theta_s=theta_s % 360,
        phi_g=phi_g,
        theta_g=theta_g % 360,
        radius=radius,
        phi_min=phi_min,
        phi_max=phi_max,
    )
    return [(radius, phi, theta) for phi, theta in path_phi_theta]


def grid_straight_path(
    start: tuple[int, int, int],
    goal: tuple[int, int, int],
    radius: int = DEFAULT_RADIUS,
) -> list[tuple[int, int, int]]:
    rs, phi, theta = start
    rg, phi_g, theta_g = goal
    if rs != rg or rs != radius:
        raise ValueError(f"Only fixed r={radius} grid is supported.")

    theta = theta % 360
    theta_g = theta_g % 360
    path = [(radius, phi, theta)]

    while (phi, theta) != (phi_g, theta_g):
        if phi < phi_g:
            dphi = 1
        elif phi > phi_g:
            dphi = -1
        else:
            dphi = 0

        delta = ((theta_g - theta + 180) % 360) - 180
        if delta > 0:
            dtheta = 1
        elif delta < 0:
            dtheta = -1
        else:
            dtheta = 0

        phi += dphi
        theta = (theta + dtheta) % 360
        path.append((radius, phi, theta))
    return path


def _main() -> None:
    parser = argparse.ArgumentParser(description="Grid path planner")
    parser.add_argument("--start", required=True, help="r_phi_theta")
    parser.add_argument("--goal", required=True, help="r_phi_theta")
    parser.add_argument(
        "--mode", default="straight", choices=["straight", "astar"], help="Path mode"
    )
    args = parser.parse_args()

    start = tuple(map(int, args.start.split("_")))
    goal = tuple(map(int, args.goal.split("_")))
    if args.mode == "straight":
        path = grid_straight_path(start, goal)
    else:
        path = grid_path(start, goal)
    print(f"num_nodes={len(path)}")
    for node in path:
        print(f"{node[0]}_{node[1]}_{node[2]}")


if __name__ == "__main__":
    _main()

