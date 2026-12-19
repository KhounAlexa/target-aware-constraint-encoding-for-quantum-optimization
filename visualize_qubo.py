"""QUBO structure visualizations for E1, E2 and E3.

One figure per experiment with two panels:
    left  - variable interaction graph: a node per QUBO variable, an edge for
            every non-zero off-diagonal Q_ij (width ~ |Q_ij|, colour = sign).
            Node colour tells original / helper / slack variables apart.
    right - heatmap of the (symmetrised) Q matrix, diagonal = linear terms.

Everything is read from `qubo_encoding.py`; nothing is typed in by hand.

Run:
    python visualize_qubo.py                 # E1_qubo.png, E2_qubo.png, E3_qubo.png
    python visualize_qubo.py --out figures
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from qubo_encoding import ENCODINGS, QUBO

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

C_ORIGINAL, C_HELPER, C_SLACK = "#257de0", "#f47230", "#00b894"   # categorical 1-3
C_NEG, C_MID, C_POS = "#1b64be", "#efefef", "#b8322f"             # diverging pair
C_TEXT, C_TEXT2 = "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("qubo_div", [C_NEG, C_MID, C_POS])
FS_TITLE, FS_PANEL, FS_NODE, FS_TICK, FS_CAPTION = 14, 12, 7.5, 7.5, 9


def _kind(q: QUBO, k: int) -> str:
    if k < q.n_original:
        return "original"
    return "helper" if q.var_names[k] in q.helper_vars else "slack"


KIND_COLOR = {"original": C_ORIGINAL, "helper": C_HELPER, "slack": C_SLACK}
KIND_LABEL = {"original": "Original variable", "helper": "Helper variable",
              "slack": "Slack variable"}


# ---------------------------------------------------------------------------
# Node layouts (one per experiment)
# ---------------------------------------------------------------------------


def _layout(name: str, q: QUBO) -> dict[int, tuple[float, float]]:
    pos: dict[int, tuple[float, float]] = {}
    if name == "E1":                       # 4 x 4 grid: row = destination, col = position
        n = int(math.isqrt(q.n_original))
        for k in range(q.n_original):
            i, p = divmod(k, n)
            pos[k] = (p * 1.0, -(i * 1.0))
        return pos
    # E2 / E3: originals on a square in the centre
    square = [(-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    for k in range(q.n_original):
        pos[k] = square[k]
    helpers = [k for k in range(q.n_vars) if _kind(q, k) == "helper"]
    slacks = [k for k in range(q.n_vars) if _kind(q, k) == "slack"]
    for k in helpers:                      # helper sits beside the pair it replaces
        name_k = q.var_names[k]            # e.g. y_12 -> variables x_1, x_2
        idx = [int(ch) - 1 for ch in name_k.split("_")[1] if ch.isdigit()]
        xs = [pos[i][0] for i in idx]
        ys = [pos[i][1] for i in idx]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        pos[k] = (cx, cy + (1.3 if cy > 0 else -1.3))
    for j, k in enumerate(slacks):         # slack column on the right
        pos[k] = (3.2, 1.2 - 1.2 * j)
    return pos


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def _draw_graph(ax, name: str, q: QUBO) -> None:
    Q, _ = q.matrix()
    pos = _layout(name, q)
    off = [(i, j, Q[i, j]) for i in range(q.n_vars) for j in range(i + 1, q.n_vars)
           if abs(Q[i, j]) > 1e-9]
    qmax = max(abs(v) for _, _, v in off)

    for i, j, v in sorted(off, key=lambda t: abs(t[2])):      # strong edges on top
        (xa, ya), (xb, yb) = pos[i], pos[j]
        w = 0.5 + 3.0 * math.log10(1 + abs(v)) / math.log10(1 + qmax)
        ax.plot([xa, xb], [ya, yb], color=C_POS if v > 0 else C_NEG, lw=w,
                alpha=0.35 + 0.55 * abs(v) / qmax, zorder=1, solid_capstyle="round")

    r = 0.27 if name == "E1" else 0.3
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, fc=KIND_COLOR[_kind(q, k)], ec="white",
                            lw=1.2, zorder=3))
        ax.text(x, y, q.var_names[k].replace("x_", "x").replace("y_", "y").replace("s_", "s"),
                ha="center", va="center", fontsize=FS_NODE, color="white",
                fontweight="bold", zorder=4)

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    pad = 0.75
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Variable interaction graph", fontsize=FS_PANEL, fontweight="bold",
                 color=C_TEXT, loc="left")

    kinds = sorted({_kind(q, k) for k in range(q.n_vars)},
                   key=["original", "helper", "slack"].index)
    handles = [Line2D([], [], color=C_POS, lw=2.5, label="Q$_{ij}$ > 0"),
               Line2D([], [], color=C_NEG, lw=2.5, label="Q$_{ij}$ < 0")]
    if len(kinds) > 1:
        handles = [Line2D([], [], marker="o", color="w", markerfacecolor=KIND_COLOR[k],
                          markersize=9, label=KIND_LABEL[k]) for k in kinds] + handles
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=len(handles), frameon=False, fontsize=FS_CAPTION)


def _draw_heatmap(ax, fig, q: QUBO) -> None:
    Q, _ = q.matrix()
    S = Q + Q.T - np.diag(np.diag(Q))          # symmetrised view, diagonal = linear
    vmax = np.abs(S).max()
    norm = SymLogNorm(linthresh=1.0, vmin=-vmax, vmax=vmax, base=10)
    im = ax.imshow(S, cmap=DIVERGING, norm=norm)

    labels = [v.replace("x_", "x").replace("y_", "y").replace("s_", "s") for v in q.var_names]
    ax.set_xticks(range(q.n_vars), labels, rotation=90, fontsize=FS_TICK, color=C_TEXT)
    ax.set_yticks(range(q.n_vars), labels, fontsize=FS_TICK, color=C_TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # thin white grid between cells
    ax.set_xticks(np.arange(-0.5, q.n_vars, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, q.n_vars, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", length=0)

    if q.n_vars <= 9:                            # annotate when the grid is small
        for i in range(q.n_vars):
            for j in range(q.n_vars):
                v = S[i, j]
                if abs(v) > 1e-9:
                    ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(v) > 0.35 * vmax else C_TEXT)

    # separators between original / helper / slack blocks
    kinds = [_kind(q, k) for k in range(q.n_vars)]
    for k in range(1, q.n_vars):
        if kinds[k] != kinds[k - 1]:
            ax.axhline(k - 0.5, color=C_TEXT, lw=1.0)
            ax.axvline(k - 0.5, color=C_TEXT, lw=1.0)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Q value (symmetric log scale)", fontsize=FS_CAPTION, color=C_TEXT2)
    cb.ax.tick_params(labelsize=FS_TICK)
    cb.outline.set_visible(False)
    ax.set_title("Q matrix heatmap", fontsize=FS_PANEL, fontweight="bold",
                 color=C_TEXT, loc="left")


def plot_qubo(name: str, q: QUBO, out_dir: Path) -> Path:
    problem = __import__("mathematical_encoding").FORMULATIONS[name].problem
    fig, (ax_g, ax_h) = plt.subplots(1, 2, figsize=(13.5, 6.4), facecolor="white",
                                     gridspec_kw={"width_ratios": [1.1, 1.0]})
    _draw_graph(ax_g, name, q)
    _draw_heatmap(ax_h, fig, q)

    parts = [f"{q.n_original} original"]
    if q.helper_vars:
        parts.append(f"{len(q.helper_vars)} helper")
    if q.slack_vars:
        parts.append(f"{len(q.slack_vars)} slack")
    _, offset = q.matrix()
    fig.suptitle(f"{name} QUBO structure: {problem.constraint_type} constraint",
                 fontsize=FS_TITLE, fontweight="bold", color=C_TEXT, y=0.99)
    fig.text(0.5, 0.925,
             f"{q.n_vars} binary variables ({' + '.join(parts)})   ·   "
             f"penalty P = {q.penalty:g}   ·   constant offset = {offset:g}",
             ha="center", fontsize=FS_CAPTION, color=C_TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))

    out = out_dir / f"{name}_qubo.png"
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize QUBO structure of E1-E3.")
    parser.add_argument("--out", type=Path, default=Path("."), help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, q in ENCODINGS.items():
        print(f"Saved: {plot_qubo(name, q, args.out)}")


if __name__ == "__main__":
    main()
