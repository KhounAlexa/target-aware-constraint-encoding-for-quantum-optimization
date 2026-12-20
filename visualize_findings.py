"""Presentation figures: one image per experiment per method, built ONLY from saved outputs.

    Title -> Problem (image) -> Qubits + logical gates + logical depth -> Compiled depth
          -> Optimal solution (measured, image) -> result summary

The circuit block is text only (the full-resolution circuit diagrams stay in
direct_penalty/circuits/ and xy_qaoa/circuits/; the block names the file).

Outputs (findings/):
    E{n}_direct_penalty_pipeline.png
    E{n}_xy_qaoa_pipeline.png

Every number is read from the simulation JSONs (logical, untranspiled circuits; ideal Aer
simulation, 5 000 shots).  Compiled hardware depth and native CX/CZ counts have NOT been
evaluated and are shown as "— (Not yet evaluated)"; the logical depth is shown separately.
Nothing is re-run.  For the direct penalty results the "distinct valid solutions" and
"mean distance of valid shots" are derived from the STORED shot counts (same rule as
xy_qaoa_simulation.py); for XY-QAOA they are read from the JSON directly.

Reads
    assets/E{n}_visualization.png                        (left half = original problem)
    direct_penalty/simulation/direct_penalty_qaoa_results.json
    xy_qaoa/simulation/xy_qaoa_results.json

Run:
    python visualize_findings.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from plot_style import C_1, C_2, C_GRID, C_TEXT, C_TEXT2
from visualize_problem import _draw_nodes, _draw_route
from xy_constraint_support import PROBLEMS

ASSETS = Path("assets")
DIRECT_JSON = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
XY_JSON = Path("xy_qaoa/simulation/xy_qaoa_results.json")
CIRCUIT_PNG = {"Direct Penalty QAOA": "direct_penalty/circuits/{n}_qaoa_circuit.png",
               "XY-QAOA": "xy_qaoa/circuits/{n}_xy_qaoa_circuit.png"}
SLUG = {"Direct Penalty QAOA": "direct_penalty", "XY-QAOA": "xy_qaoa"}
METHODS = [("Direct Penalty QAOA", C_2), ("XY-QAOA", C_1)]      # same colours as the comparison charts

C_CARD, C_NA = "#f3f4f6", "#9c9c9c"
NOT_EVAL = "— (Not yet evaluated)"
DPI = 200
GATE_LABEL = {"rzz": "RZZ", "cx": "CX", "xx_plus_yy": "XX+YY", "cry": "CRY", "ccry": "CCRY",
              "rz": "RZ", "rx": "RX", "h": "H", "x": "X"}
MULTI_Q = ("rzz", "cx", "xx_plus_yy", "cry", "ccry")
RULE = {"E1": ("One-hot", "visit every destination exactly once, one per position",
               r"$\sum_p x_{i,p} = 1$ for each destination $i$,   $\sum_i x_{i,p} = 1$ for each position $p$"),
        "E2": ("Cardinality", "deliver to exactly 2 of the 4 destinations", "x₁ + x₂ + x₃ + x₄ = 2"),
        "E3": ("Weighted inequality", "deliver at least 4 weight units (D1 = 1, D2 = 2, D3 = 3, D4 = 2)",
               "x₁ + 2·x₂ + 3·x₃ + 2·x₄ ≥ 4")}
SETTING = "p = 1  ·  ideal simulation: exact-statevector (γ, β) optimisation, Aer without noise, 5 000 shots, seed 42"

# block geometry (figure fractions): (y0, height); uniform 0.03 gap between cards
B_PROBLEM, B_CIRCUIT, B_SOLUTION, B_SUMMARY = (0.655, 0.235), (0.445, 0.180), (0.185, 0.230), (0.065, 0.090)
X0, W = 0.04, 0.92
XL, XT = 0.03, 0.36          # left margin inside a card / text column next to an image


# ---------------------------------------------------------------------------
# data (read-only)
# ---------------------------------------------------------------------------


def _valid_stats(problem, counts: dict) -> tuple[int, float | None]:
    """distinct valid solutions and mean distance of valid shots from STORED counts
    (same decoding rule as the simulation scripts: little-endian bitstrings)."""
    feasible, dist_sum, distinct = 0, 0.0, set()
    for bitstr, c in counts.items():
        x = tuple(int(ch) for ch in reversed(bitstr))
        if problem.is_feasible(x):
            feasible += c
            dist_sum += c * problem.evaluate(x)[0]
            distinct.add(x)
    return len(distinct), (dist_sum / feasible if feasible else None)


def load(name: str) -> dict:
    dp = json.loads(DIRECT_JSON.read_text())[name]
    xy = json.loads(XY_JSON.read_text())[name]
    problem = PROBLEMS[name]
    dp_distinct, dp_mean = _valid_stats(problem, dp["simulation"]["counts"])
    xy_check = _valid_stats(problem, xy["simulation"]["counts"])
    assert xy_check[0] == xy["simulation"]["distinct_valid_solutions"]
    assert abs(xy_check[1] - xy["simulation"]["mean_distance_valid_shots"]) < 1e-9
    recs = {
        "Direct Penalty QAOA": {"qubits": dp["hamiltonian"]["n_qubits"], "circuit": dp["circuit"],
                                "sim": dp["simulation"], "distinct_valid": dp_distinct, "mean_valid": dp_mean},
        "XY-QAOA": {"qubits": xy["circuit"]["n_qubits"], "circuit": xy["circuit"], "sim": xy["simulation"],
                    "distinct_valid": xy["simulation"]["distinct_valid_solutions"],
                    "mean_valid": xy["simulation"]["mean_distance_valid_shots"]},
    }
    return {"name": name, "problem": problem, "n_valid": len(problem.feasible_assignments()),
            "classical": xy["simulation"]["classical_optimum"], "methods": recs}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _block(fig, geom, title: str, colour: str):
    y0, h = geom
    ax = fig.add_axes([X0, y0, W, h])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.012", fc=C_CARD,
                                ec=colour, lw=1.6, transform=ax.transAxes, zorder=0, clip_on=False))
    ax.text(XL, 0.94, title.upper(), fontsize=10, fontweight="bold", color=colour, ha="left", va="top",
            transform=ax.transAxes)
    return ax


def _fit_image(ax, rect, img) -> None:
    """Show an image inside `rect` (axes fraction) keeping its aspect ratio, centred."""
    x, y, w, h = rect
    ins = ax.inset_axes([x, y, w, h])
    ins.imshow(img)
    ins.axis("off")


def _stat(ax, x0, x1, y, key, value, colour=C_TEXT, size=12):
    ax.text(x0, y, key, fontsize=size - 1.5, color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)
    ax.text(x1, y, value, fontsize=size, fontweight="bold", color=colour, ha="right", va="center",
            transform=ax.transAxes)


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------


def block_problem(fig, d: dict, colour: str) -> None:
    name, problem = d["name"], d["problem"]
    ctype, rule, formula = RULE[name]
    ax = _block(fig, B_PROBLEM, "1 · Problem", colour)
    asset = plt.imread(ASSETS / f"{name}_visualization.png")
    _fit_image(ax, [XL, 0.04, 0.30, 0.78], asset[:, : asset.shape[1] // 2])
    ax.text(XT, 0.74, f"{name} · {ctype} constraint", fontsize=15, fontweight="bold", color=C_TEXT, ha="left",
            va="center", transform=ax.transAxes)
    ax.text(XT, 0.58, f"Rule: {rule}", fontsize=11.5, color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XT, 0.42, formula, fontsize=12.5, fontweight="bold", color=C_TEXT, ha="left", va="center",
            transform=ax.transAxes)
    ax.text(XT, 0.24, f"{problem.n_vars} binary variables   ·   {d['n_valid']} valid assignments   ·   "
            f"classical optimum (brute force): {d['classical']} km", fontsize=11, color=C_TEXT2, ha="left",
            va="center", transform=ax.transAxes)
    ax.text(XT, 0.11, "single vehicle, depot + 4 destinations, symmetric distances in km", fontsize=10,
            color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)


def block_circuit(fig, d: dict, label: str, colour: str) -> None:
    m = d["methods"][label]
    c, gates = m["circuit"], m["circuit"]["gates"]
    ax = _block(fig, B_CIRCUIT, "2 · Quantum circuit · qubits · gates · depth", colour)
    multi = "  ·  ".join(f"{GATE_LABEL[k]} {v}" for k, v in gates.items() if k in MULTI_Q)
    single = "  ·  ".join(f"{GATE_LABEL[k]} {v}" for k, v in gates.items() if k not in MULTI_Q)
    # left column
    ax.text(XL, 0.64, f"{m['qubits']} qubits", fontsize=22, fontweight="bold", color=C_TEXT, ha="left",
            va="center", transform=ax.transAxes)
    ax.text(XL, 0.42, f"multi-qubit gates ({c['n_multi_qubit_gates']}):   {multi}", fontsize=11.5,
            fontweight="bold", color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XL, 0.27, f"single-qubit gates ({sum(gates.values()) - c['n_multi_qubit_gates']}):   {single}",
            fontsize=11.5, color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XL, 0.11, f"{sum(gates.values())} gates in total   ·   logical gates (untranspiled, p = 1), "
            "not compiled CX/CZ", fontsize=9.5, color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)
    # right column
    x0, x1 = 0.615, 0.97
    ax.plot([0.585, 0.585], [0.08, 0.80], color=C_GRID, lw=1.2, transform=ax.transAxes)
    _stat(ax, x0, x1, 0.64, "Logical depth (untranspiled)", f"{c['logical_depth']}", size=17)
    _stat(ax, x0, x1, 0.42, "Compiled depth", NOT_EVAL, colour=C_NA, size=12.5)
    _stat(ax, x0, x1, 0.27, "Native CX / CZ count", NOT_EVAL, colour=C_NA, size=12.5)
    ax.text(x0, 0.11, "IBM Heron: no hardware basis or coupling map applied yet", fontsize=9.5, color=C_TEXT2,
            ha="left", va="center", transform=ax.transAxes)


def block_solution(fig, d: dict, label: str, colour: str) -> None:
    name = d["name"]
    s = d["methods"][label]["sim"]
    ax = _block(fig, B_SOLUTION, "3 · Optimal solution (measured by this method)", colour)
    ins = ax.inset_axes([XL, 0.04, 0.30, 0.80])
    route = tuple(s["best_route"])
    _draw_route(ins, route)
    _draw_nodes(ins, visited=set(route) if name != "E1" else None)
    ins.set_xlim(-0.25, 1.25)
    ins.set_ylim(-0.25, 1.25)
    ins.set_aspect("equal")
    ins.axis("off")
    ax.text(XT, 0.74, f"Best measured distance: {s['best_distance']} km", fontsize=15, fontweight="bold",
            color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XT, 0.58, " → ".join(s["best_route_names"]), fontsize=12, color=C_TEXT, ha="left", va="center",
            transform=ax.transAxes)
    ax.text(XT, 0.44, f"{s['best_route_shots']} of {s['shots']} shots returned this route", fontsize=11,
            color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)
    match = "equal" if s["best_distance"] == d["classical"] else "NOT equal"
    ax.text(XT, 0.28, f"Classical optimum (brute force): {d['classical']} km   ·   measured best is {match} to it",
            fontsize=11, color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XT, 0.11, "route reconstructed from the best valid bitstring in the stored simulation counts",
            fontsize=9.5, color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)


def block_summary(fig, d: dict, label: str, colour: str) -> None:
    m = d["methods"][label]
    s = m["sim"]
    ax = _block(fig, B_SUMMARY, "4 · Result summary (5 000 shots)", colour)
    tiles = [("Feasible shots", f"{s['feasible_shots']} / {s['shots']}"),
             ("Feasible-shot rate", f"{100 * s['feasible_rate']:.1f} %"),
             ("Optimal shots", f"{s['optimal_shots']} / {s['shots']}"),
             ("Distinct valid solutions", f"{m['distinct_valid']}"),
             ("Mean distance of valid shots", f"{m['mean_valid']:.2f} km")]
    n = len(tiles)
    for i, (k, v) in enumerate(tiles):
        xc = XL + (i + 0.5) * (1 - 2 * XL) / n
        ax.text(xc, 0.50, v, fontsize=15, fontweight="bold", color=C_TEXT, ha="center", va="center",
                transform=ax.transAxes)
        ax.text(xc, 0.17, k, fontsize=9.5, color=C_TEXT2, ha="center", va="center", transform=ax.transAxes)
        if i:
            xs = XL + i * (1 - 2 * XL) / n
            ax.plot([xs, xs], [0.10, 0.66], color=C_GRID, lw=1.0, transform=ax.transAxes)


# ---------------------------------------------------------------------------


def pipeline(d: dict, label: str, colour: str, out: Path) -> Path:
    name = d["name"]
    fig = plt.figure(figsize=(12, 9.6), facecolor="white")
    fig.text(0.04, 0.965, f"{name} — {label}", fontsize=22, fontweight="bold", color=C_TEXT, ha="left",
             va="center")
    fig.text(0.04, 0.932, SETTING, fontsize=9.5, color=C_TEXT2, ha="left", va="center")
    block_problem(fig, d, colour)
    block_circuit(fig, d, label, colour)
    block_solution(fig, d, label, colour)
    block_summary(fig, d, label, colour)
    path = out / f"{name}_{SLUG[label]}_pipeline.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="One presentation figure per experiment per method (no re-run).")
    parser.add_argument("--out", type=Path, default=Path("findings"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n in ("E1", "E2", "E3"):
        d = load(n)
        for label, colour in METHODS:
            print(pipeline(d, label, colour, args.out))


if __name__ == "__main__":
    main()
