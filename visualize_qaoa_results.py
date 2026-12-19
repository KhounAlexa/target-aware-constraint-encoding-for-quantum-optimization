"""Figures from the saved QAOA results (results/qubo_penalty_qaoa_results.json).

Produced by `penalty_qaoa.py`; nothing here re-runs a simulation, so every
number drawn can be checked against the JSON file.

    qaoa_feasible_rate.png        feasible-shot rate per experiment
    qaoa_circuit_resources.png    qubits / RZZ gates / ideal depth
    qaoa_best_routes.png          best measured route per experiment
    qaoa_distance_comparison.png  classical optimum vs best measured distance

Run:
    python visualize_qaoa_results.py
    python visualize_qaoa_results.py --results results/qubo_penalty_qaoa_results.json --out figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from generate_problem import DEPOT, NODES
from visualize_problem import _draw_nodes, _draw_route, _style_panel

C_1, C_2 = "#257de0", "#f47230"          # categorical slots 1 and 2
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


# ---------------------------------------------------------------------------


def fig_feasible_rate(res: dict, out: Path) -> Path:
    names = list(res)
    shots = res[names[0]]["simulation"]["shots"]
    orig = [100 * res[n]["simulation"]["feasible_levels"]["original"] / shots for n in names]
    strict = [100 * res[n]["simulation"]["feasible_levels"]["strict"] / shots for n in names]
    x = np.arange(len(names))
    w = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
    b1 = ax.bar(x - w / 2, orig, w, color=C_1, label="Original constraint satisfied")
    b2 = ax.bar(x + w / 2, strict, w, color=C_2, label="Strict: all penalties zero")
    for b in list(b1) + list(b2):
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f} %")
    ax.set_xticks(x, [f"{n}\n{res[n]['constraint_type']}" for n in names])
    ax.set_ylim(0, 100)
    _bar_axes(ax, f"Feasible-shot rate (penalty QAOA, p = 1, {shots} shots)", "share of shots (%)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper left")
    fig.tight_layout()
    path = out / "qaoa_feasible_rate.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_circuit_resources(res: dict, out: Path) -> Path:
    names = list(res)
    metrics = [("Qubits", lambda r: r["ising"]["n_qubits"]),
               ("RZZ gates", lambda r: r["circuit"]["gates"].get("rzz", 0)),
               ("Ideal depth", lambda r: r["circuit"]["depth"])]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), facecolor="white")
    for ax, (title, get) in zip(axes, metrics):
        vals = [get(res[n]) for n in names]
        bars = ax.bar(names, vals, 0.55, color=C_1)
        for b in bars:
            _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height())}")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        _bar_axes(ax, title, "")
    fig.suptitle("QAOA circuit resources (p = 1, X mixer)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT)
    fig.tight_layout()
    path = out / "qaoa_circuit_resources.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_best_routes(res: dict, out: Path) -> Path:
    names = list(res)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4), facecolor="white")
    for ax, n in zip(axes, names):
        sim = res[n]["simulation"]
        route = tuple(sim["best_route"])
        visited = set(route) if n != "E1" else None
        _draw_route(ax, route)
        _draw_nodes(ax, visited=visited)
        caption = (f"{' → '.join(sim['best_route_names'])}\n"
                   f"{sim['best_distance']} km  ·  {sim['best_route_shots']} of {sim['shots']} shots")
        _style_panel(ax, f"{n}: best measured route", caption, C_TEXT)
    fig.suptitle("Best route measured by penalty QAOA (p = 1)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout()
    path = out / "qaoa_best_routes.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_distance_comparison(res: dict, out: Path) -> Path:
    names = list(res)
    classical = [res[n]["simulation"]["classical_optimum"] for n in names]
    measured = [res[n]["simulation"]["best_distance"] for n in names]
    x = np.arange(len(names))
    w = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
    b1 = ax.bar(x - w / 2, classical, w, color=C_1, label="Classical optimum (brute force)")
    b2 = ax.bar(x + w / 2, measured, w, color=C_2, label="Best measured (QAOA)")
    for b in list(b1) + list(b2):
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():g} km")
    ax.set_xticks(x, [f"{n}\n{res[n]['constraint_type']}" for n in names])
    ax.set_ylim(0, max(classical + measured) * 1.25)
    _bar_axes(ax, "Classical optimum vs. best measured distance", "distance (km)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper right")
    fig.tight_layout()
    path = out / "qaoa_distance_comparison.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot saved QAOA results.")
    parser.add_argument("--results", type=Path, default=Path("results/qubo_penalty_qaoa_results.json"))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.results.read_text())
    for fn in (fig_feasible_rate, fig_circuit_resources, fig_best_routes, fig_distance_comparison):
        print(f"Saved: {fn(res, args.out)}")


if __name__ == "__main__":
    main()
