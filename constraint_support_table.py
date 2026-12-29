"""Constraint-support summary table as a figure (findings/comparison/constraint_support_table.png).

Rows and cells are fixed text; nothing is read from simulation results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import C_GRID, C_TEXT, C_TEXT2, FS_LABEL, FS_TICK

OUT = Path(__file__).parent / "findings" / "comparison" / "constraint_support_table.png"

HEADER = ["Experiment", "Penalty QAOA (X Mixer)", "XY-QAOA (XY Mixer)", "Choco-Q", "Rasengan"]
# Rasengan cells follow rasengan/verification/rasengan_constraint_support.json
# (E1 UNSUPPORTED: constraint-preserving, limited reachability; E2 SUPPORTED; E3 PARTIAL: inequality not preserved)
ROWS = [
    ["E1 — One-Hot", "Not preserved", "Partial support", "Limited reachability", "Limited reachability"],
    ["E2 — Cardinality", "Not preserved", "Fully supported", "Fully supported", "Fully supported"],
    ["E3 — Weighted Inequality", "Not preserved", "Partial support", "Partial support", "Partial support"],
]
COL_X = [0.02, 0.25, 0.46, 0.66, 0.84]   # left edge of each column (axes fraction)


def main() -> Path:
    row_h = 0.8
    n = len(ROWS) + 1
    fig, ax = plt.subplots(figsize=(10.8, 0.55 * n + 0.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n * row_h)
    ax.axis("off")

    y = n * row_h - row_h / 2
    for x, text in zip(COL_X, HEADER):
        ax.text(x, y, text, ha="left", va="center", fontsize=FS_LABEL,
                fontweight="bold", color=C_TEXT)
    ax.axhline(y - row_h / 2, color=C_GRID, lw=1.2)

    for row in ROWS:
        y -= row_h
        for i, (x, text) in enumerate(zip(COL_X, row)):
            ax.text(x, y, text, ha="left", va="center", fontsize=FS_TICK + 0.5,
                    fontweight="bold" if i == 0 else "normal",
                    color=C_TEXT if i == 0 else C_TEXT2)
        ax.axhline(y - row_h / 2, color=C_GRID, lw=0.8)

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print(main())
