"""Minimal card-style visualizations of experiments E1, E2 and E3.

Each experiment gives one figure with two panels:
    left  - Original problem : depot, destinations, all possible connections
    right - Optimal solution : route found by the brute-force solver (green)

All data and results come from `generate_problem.py`; nothing is hard-coded
here except the drawing layout.

Run:
    python visualize_problem.py                 # E1_visualization.png, ...
    python visualize_problem.py --out figures   # write into a folder
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from generate_problem import DEPOT, DESTINATIONS, DISTANCE, EXPERIMENTS, NODES, WEIGHT

# ---------------------------------------------------------------------------
# Layout and style (identical for all figures)
# ---------------------------------------------------------------------------

POS = {
    0: (0.5, 0.5),  # Depot (centre)
    1: (0.0, 1.0),  # D1 (top-left)
    2: (1.0, 1.0),  # D2 (top-right)
    3: (0.0, 0.0),  # D3 (bottom-left)
    4: (1.0, 0.0),  # D4 (bottom-right)
}
R_DEST = 0.135  # destination circle radius
W_DEPOT, H_DEPOT = 0.19, 0.125  # depot half-width / half-height

C_DEPOT = "#d9403e"
C_DEST = "#2e6db4"
C_UNVISITED = "#c9cdd3"
C_EDGE = "#c4c4c4"
C_ROUTE = "#2f9e44"
C_TITLE = "#1a1a1a"
C_CAPTION = "#555555"
C_CARD = "#dcdcdc"

FS_TITLE, FS_NODE, FS_CAPTION, FS_EDGE = 13, 10.5, 10, 7.5
C_EDGE_TEXT = "#7a7a7a"
# Connections that would pass straight through the depot are drawn curved.
CURVED = {(1, 4): -0.45, (2, 3): -0.45}  # (a, b): curvature


def _draw_nodes(ax, visited: set[int] | None = None) -> None:
    for i, name in enumerate(NODES):
        x, y = POS[i]
        if i == DEPOT:
            ax.add_patch(FancyBboxPatch((x - W_DEPOT, y - H_DEPOT), 2 * W_DEPOT, 2 * H_DEPOT,
                                        boxstyle="round,pad=0,rounding_size=0.04",
                                        fc=C_DEPOT, ec="none", zorder=3))
        else:
            active = visited is None or i in visited
            ax.add_patch(Circle((x, y), R_DEST, fc=C_DEST if active else C_UNVISITED,
                                ec="none", zorder=3))
        ax.text(x, y, name, ha="center", va="center",
                fontsize=FS_NODE - 1 if i == DEPOT else FS_NODE,
                fontweight="bold", color="white", zorder=4)


def _edge_label(ax, x: float, y: float, text: str, color: str, bold: bool = False) -> None:
    ax.text(x, y, text, ha="center", va="center", fontsize=FS_EDGE, color=color,
            fontweight="bold" if bold else "normal", zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))


def _curvature(a: int, b: int) -> float | None:
    """arc3 curvature for drawing a -> b (sign flips when the pair is reversed)."""
    if (a, b) in CURVED:
        return CURVED[(a, b)]
    if (b, a) in CURVED:
        return -CURVED[(b, a)]
    return None


def _label_point(a: int, b: int, t: float = 0.5) -> tuple[float, float]:
    """Point at fraction t along the (possibly curved) connection a-b."""
    (xa, ya), (xb, yb) = POS[a], POS[b]
    rad = _curvature(a, b)
    if rad is None:
        return xa + t * (xb - xa), ya + t * (yb - ya)
    # same quadratic Bezier that matplotlib's "arc3" connection style uses
    cx = (xa + xb) / 2 + rad * (yb - ya)
    cy = (ya + yb) / 2 - rad * (xb - xa)
    return ((1 - t) ** 2 * xa + 2 * (1 - t) * t * cx + t**2 * xb,
            (1 - t) ** 2 * ya + 2 * (1 - t) * t * cy + t**2 * yb)


def _draw_all_connections(ax) -> None:
    n = len(NODES)
    for a in range(n):
        for b in range(a + 1, n):
            (xa, ya), (xb, yb) = POS[a], POS[b]
            rad = CURVED.get((a, b))
            if rad is None:
                ax.plot([xa, xb], [ya, yb], color=C_EDGE, lw=1.6, zorder=1,
                        solid_capstyle="round")
                if DEPOT in (a, b):
                    # spoke: label nearer the destination, away from the centre
                    lx, ly = _label_point(a, b, t=0.3 if b == DEPOT else 0.7)
                else:
                    # outer square edge: label just outside the square
                    mx, my = _label_point(a, b)
                    lx, ly = mx + 0.09 * (mx - 0.5) * 2, my + 0.09 * (my - 0.5) * 2
            else:
                ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-",
                                             connectionstyle=f"arc3,rad={rad}",
                                             color=C_EDGE, lw=1.6, zorder=1))
                lx, ly = _label_point(a, b, t=0.3)
            _edge_label(ax, lx, ly, f"{DISTANCE[a][b]}", C_EDGE_TEXT)


def _draw_route(ax, route: tuple[int, ...]) -> None:
    path = [DEPOT, *route, DEPOT]
    legs = list(zip(path, path[1:]))
    placed: list[tuple[float, float]] = list(POS.values())   # keep labels off nodes
    pending: list[tuple[int, int]] = []

    # pass 1: straight legs, label at the midpoint
    for a, b in legs:
        (xa, ya), (xb, yb) = POS[a], POS[b]
        rad = _curvature(a, b)
        if rad is None:
            ax.plot([xa, xb], [ya, yb], color=C_ROUTE, lw=3.2, zorder=2,
                    solid_capstyle="round")
            pt = _label_point(a, b)
            placed.append(pt)
            _edge_label(ax, pt[0], pt[1], f"{DISTANCE[a][b]} km", C_ROUTE, bold=True)
        else:                                   # leg that would cross the depot
            ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-",
                                         connectionstyle=f"arc3,rad={rad}",
                                         color=C_ROUTE, lw=3.2, zorder=2))
            pending.append((a, b))

    # pass 2: curved legs, label at whichever point is farthest from everything placed
    for a, b in pending:
        best = max(
            (_label_point(a, b, t) for t in (0.3, 0.5, 0.7)),
            key=lambda pt: min(((pt[0] - x) ** 2 + (pt[1] - y) ** 2) ** 0.5 for x, y in placed),
        )
        placed.append(best)
        _edge_label(ax, best[0], best[1], f"{DISTANCE[a][b]} km", C_ROUTE, bold=True)


def _style_panel(ax, title: str, caption: str, caption_color: str) -> None:
    ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", color=C_TITLE, pad=14)
    ax.text(0.5, -0.42, caption, ha="center", va="center", fontsize=FS_CAPTION,
            color=caption_color, transform=ax.transData, linespacing=1.4)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.6, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def _left_caption(problem) -> str:
    if problem.name == "E3":
        weights = ", ".join(f"{NODES[d]}={WEIGHT[d]}" for d in DESTINATIONS)
        return f"All available destinations\nweights: {weights}"
    return "All available destinations"


def plot_experiment(problem, result, out_dir: Path) -> Path:
    route = result["optimal_route"]
    visited = set(route) if problem.name != "E1" else None

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.8, 3.7), facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.95, top=0.86, bottom=0.08, wspace=0.15)

    # rounded card border around the whole figure
    fig.add_artist(FancyBboxPatch((0.01, 0.01), 0.98, 0.98,
                                  boxstyle="round,pad=0,rounding_size=0.02",
                                  transform=fig.transFigure, fc="white", ec=C_CARD,
                                  lw=1.2, zorder=0))

    # left: original problem
    _draw_all_connections(ax_l)
    _draw_nodes(ax_l)
    _style_panel(ax_l, "Original problem", _left_caption(problem), C_CAPTION)

    # right: optimal solution
    _draw_route(ax_r, route)
    _draw_nodes(ax_r, visited=visited)
    _style_panel(ax_r, "Optimal solution",
                 f"Shortest distance: {result['optimal_distance']} km", C_TITLE)

    out = out_dir / f"{problem.name}_visualization.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize experiments E1-E3.")
    parser.add_argument("--out", type=Path, default=Path("."), help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for problem in EXPERIMENTS:
        result = problem.brute_force()
        print(f"Saved: {plot_experiment(problem, result, args.out)}")


if __name__ == "__main__":
    main()
