"""Ideal pipeline flow per experiment (no re-run, no hardware compilation):

    Problem (image) -> Circuit, qubits, multi-qubit gates -> Depth (ideal, logical)
                    -> Optimal solution (image)

One row per method (XY-QAOA, Direct Penalty QAOA).  All numbers are from the
existing JSON results of the IDEAL simulation (exact-statevector optimisation,
Aer without noise, 5 000 shots, seed 42) and the LOGICAL (untranspiled) circuits.

Reads
    assets/E{n}_visualization.png
    direct_penalty/simulation/direct_penalty_qaoa_results.json
    xy_qaoa/simulation/xy_qaoa_results.json
    direct_penalty/verification/direct_penalty_hamiltonian_verification.json
    xy_qaoa/verification/xy_constraint_support.json

Writes
    findings/E{1,2,3}_flow_ideal.png

Run:
    python findings_flow.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import json

from plot_style import C_1, C_2, C_TEXT, C_TEXT2
from visualize_problem import _draw_nodes, _draw_route
from xy_constraint_support import PROBLEMS

ASSETS = Path("assets")
HAM_JSON = Path("direct_penalty/verification/direct_penalty_hamiltonian_verification.json")
DIRECT_JSON = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
SUPPORT_JSON = Path("xy_qaoa/verification/xy_constraint_support.json")
XY_JSON = Path("xy_qaoa/simulation/xy_qaoa_results.json")

C_XY, C_DP = C_1, C_2                       # same colours as the comparison figures
C_OK, C_WARN = "#008a17", "#d28e05"         # support badge: SUPPORTED / PARTIAL
C_CARD = "#f3f4f6"
METHODS = [("XY-QAOA", C_XY), ("Direct Penalty QAOA", C_DP)]


def load(name: str) -> dict:
    ham = json.loads(HAM_JSON.read_text())[name]
    dp = json.loads(DIRECT_JSON.read_text())[name]
    sup = json.loads(SUPPORT_JSON.read_text())[name]
    xy = json.loads(XY_JSON.read_text())[name]
    problem = PROBLEMS[name]
    return {"name": name, "problem": problem, "n_valid": len(problem.feasible_assignments()),
            "ham": ham, "dp": dp, "sup": sup, "xy": xy, "classical": xy["simulation"]["classical_optimum"]}


def resources(d: dict) -> dict:
    xc, dc = d["xy"]["circuit"], d["dp"]["circuit"]
    return {"XY-QAOA": (xc["n_qubits"], xc["logical_depth"], xc["n_multi_qubit_gates"]),
            "Direct Penalty QAOA": (d["ham"]["n_qubits"], dc["logical_depth"], dc["n_multi_qubit_gates"])}


def sim(d: dict) -> dict:
    return {"XY-QAOA": d["xy"]["simulation"], "Direct Penalty QAOA": d["dp"]["simulation"]}

GATE_LABEL = {"rzz": "RZZ", "cx": "CX", "xx_plus_yy": "XX+YY", "cry": "CRY", "ccry": "CCRY",
              "rz": "RZ", "rx": "RX", "h": "H", "x": "X"}
MULTI_Q = ("rzz", "cx", "xx_plus_yy", "cry", "ccry")


def _box(ax, title: str, colour: str) -> None:
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03", fc=C_CARD,
                                ec=colour, lw=1.6, transform=ax.transAxes, zorder=0, clip_on=False))
    ax.text(0.5, 1.045, title, fontsize=10.5, fontweight="bold", color=colour, ha="center", va="bottom",
            transform=ax.transAxes)


def _arrow(fig, ax_from, ax_to) -> None:
    a, b = ax_from.get_position(), ax_to.get_position()
    y = (a.y0 + a.y1) / 2
    fig.add_artist(FancyArrowPatch((a.x1 + 0.004, y), (b.x0 - 0.004, y), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=18, lw=2.0, color=C_TEXT2))


def _inset(ax, rect):
    ins = ax.inset_axes(rect)
    ins.axis("off")
    return ins


def flow(d: dict, out: Path) -> Path:
    name, problem = d["name"], d["problem"]
    cls = d["sup"]["classification"]
    asset = plt.imread(ASSETS / f"{name}_visualization.png")
    h, w = asset.shape[:2]
    problem_img = asset[:, : w // 2]                     # left half = original problem

    fig = plt.figure(figsize=(16, 7.4), facecolor="white")
    fig.text(0.03, 0.955, f"{name} · {problem.constraint_type}  —  ideal pipeline", fontsize=17,
             fontweight="bold", color=C_TEXT, ha="left", va="center")
    fig.text(0.03, 0.915, "Problem  →  circuit, qubits, multi-qubit gates  →  depth  →  optimal solution.   "
             "IDEAL: exact-statevector (γ, β) optimisation + Aer without noise, 5 000 shots, seed 42.   "
             "All circuits are logical (untranspiled).",
             fontsize=9, color=C_TEXT2, ha="left", va="center")
    fig.text(0.975, 0.955, f"XY-mixer support: {cls}", fontsize=10.5, fontweight="bold", color="white",
             ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=C_OK if cls == "SUPPORTED" else C_WARN, ec="none"))

    gs = fig.add_gridspec(2, 4, left=0.06, right=0.975, top=0.845, bottom=0.04, wspace=0.13, hspace=0.30,
                          width_ratios=[1.0, 1.15, 0.75, 1.0])
    s_all, r_all = sim(d), resources(d)
    for i, (label, colour) in enumerate(METHODS):
        s, (nq, depth, multi) = s_all[label], r_all[label]
        gates = d["xy"]["circuit"]["gates"] if label == "XY-QAOA" else d["dp"]["circuit"]["gates"]
        fig.text(0.015, (gs[i, 0].get_position(fig).y0 + gs[i, 0].get_position(fig).y1) / 2, label,
                 fontsize=12, fontweight="bold", color=colour, ha="center", va="center", rotation=90)

        # 1. problem --------------------------------------------------------
        ax1 = fig.add_subplot(gs[i, 0])
        _box(ax1, "1 · Problem", colour)
        ins = _inset(ax1, [0.04, 0.16, 0.92, 0.80])
        ins.imshow(problem_img)
        ax1.text(0.5, 0.08, f"{problem.rule}  ·  {problem.n_vars} variables  ·  {d['n_valid']} valid",
                 fontsize=8.6, color=C_TEXT2, ha="center", va="center", transform=ax1.transAxes)

        # 2. circuit resources (text only) -----------------------------------
        ax2 = fig.add_subplot(gs[i, 1])
        _box(ax2, "2 · Circuit (p = 1, logical)", colour)
        multi_txt = "  ·  ".join(f"{GATE_LABEL.get(k, k)} {v}" for k, v in gates.items() if k in MULTI_Q)
        single_txt = "  ·  ".join(f"{GATE_LABEL.get(k, k)} {v}" for k, v in gates.items() if k not in MULTI_Q)
        ax2.text(0.5, 0.80, f"{nq} qubits", fontsize=26, fontweight="bold", color=C_TEXT, ha="center",
                 va="center", transform=ax2.transAxes)
        ax2.text(0.5, 0.60, f"{multi} multi-qubit gates", fontsize=15, fontweight="bold", color=C_TEXT,
                 ha="center", va="center", transform=ax2.transAxes)
        ax2.text(0.5, 0.49, multi_txt, fontsize=10.5, color=C_TEXT, ha="center", va="center",
                 transform=ax2.transAxes)
        ax2.text(0.5, 0.33, f"{sum(gates.values()) - multi} single-qubit gates", fontsize=12, color=C_TEXT,
                 ha="center", va="center", transform=ax2.transAxes)
        ax2.text(0.5, 0.23, single_txt, fontsize=10, color=C_TEXT2, ha="center", va="center",
                 transform=ax2.transAxes)
        ax2.text(0.5, 0.08, f"{sum(gates.values())} gates in total  ·  no hardware basis, no coupling map",
                 fontsize=8.5, color=C_TEXT2, ha="center", va="center", transform=ax2.transAxes)

        # 3. depth (ideal, logical circuit) ----------------------------------
        ax3 = fig.add_subplot(gs[i, 2])
        _box(ax3, "3 · Depth (ideal)", colour)
        ax3.text(0.5, 0.58, f"{depth}", fontsize=44, fontweight="bold", color=C_TEXT, ha="center",
                 va="center", transform=ax3.transAxes)
        ax3.text(0.5, 0.30, "logical circuit depth\n(untranspiled)", fontsize=10, color=C_TEXT, ha="center",
                 va="center", transform=ax3.transAxes, linespacing=1.4)

        # 4. optimal solution -------------------------------------------------
        ax4 = fig.add_subplot(gs[i, 3])
        _box(ax4, "4 · Optimal solution (ideal simulation)", colour)
        ins = _inset(ax4, [0.06, 0.30, 0.88, 0.66])
        route = tuple(s["best_route"])
        _draw_route(ins, route)
        _draw_nodes(ins, visited=set(route) if name != "E1" else None)
        ins.set_xlim(-0.25, 1.25)
        ins.set_ylim(-0.25, 1.25)
        ins.set_aspect("equal")
        opt_txt = "= classical optimum" if s["best_distance"] == d["classical"] else f"(classical {d['classical']} km)"
        ax4.text(0.5, 0.21, f"{s['best_distance']} km  {opt_txt}", fontsize=12, fontweight="bold", color=C_TEXT,
                 ha="center", va="center", transform=ax4.transAxes)
        ax4.text(0.5, 0.11, f"{' → '.join(s['best_route_names'])}", fontsize=8.6, color=C_TEXT2,
                 ha="center", va="center", transform=ax4.transAxes)
        ax4.text(0.5, 0.04, f"optimal {s['optimal_shots']} / {s['shots']} shots  ·  feasible "
                 f"{100 * s['feasible_rate']:.1f} %", fontsize=8.6, color=C_TEXT2, ha="center", va="center",
                 transform=ax4.transAxes)

        for a, b in ((ax1, ax2), (ax2, ax3), (ax3, ax4)):
            _arrow(fig, a, b)

    path = out / f"{name}_flow_ideal.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ideal pipeline flow figures (no re-run).")
    parser.add_argument("--out", type=Path, default=Path("findings"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n in ("E1", "E2", "E3"):
        print(flow(load(n), args.out))


if __name__ == "__main__":
    main()
