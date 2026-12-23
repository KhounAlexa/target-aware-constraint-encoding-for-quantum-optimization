"""Shared figure style for the QAOA result figures (direct penalty QAOA, XY-QAOA, Choco-Q).

Colours follow the validated categorical palette (slots 1, 2 and 3); text and grid
tokens are neutral.  Bar figures use `_bar_axes` for the frame and `_label` for
the value labels so every result figure reads as one system.
"""

from __future__ import annotations

C_1, C_2, C_3 = "#257de0", "#f47230", "#00b894"   # categorical slots 1, 2 and 3
C_TEXT, C_TEXT2, C_GRID = "#191919", "#666666", "#e6e6e6"
FS_TITLE, FS_LABEL, FS_TICK, FS_VALUE = 13, 10, 9.5, 9


def _bar_axes(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=FS_LABEL, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, color=C_TEXT2)
    ax.tick_params(axis="both", labelsize=FS_TICK, colors=C_TEXT, length=0)
    ax.yaxis.grid(True, color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(C_GRID)


def _label(ax, x, y, text) -> None:
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(0, 3),
                ha="center", va="bottom", fontsize=FS_VALUE, color=C_TEXT)
