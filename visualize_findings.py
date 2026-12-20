"""Presentation figures: one image per experiment per method, built ONLY from saved outputs.

    Title -> [Problem image (original problem | classical optimal solution) -> constraint]
          -> Qubits + logical gates + logical depth + compiled depth -> result summary (measured)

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plot_style import C_1, C_2, C_GRID, C_TEXT, C_TEXT2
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
RULE = {"E1": ("One-hot", "visit every destination exactly once,\none per position (TSP)",
               r"$\Sigma_p\, x_{i,p} = 1$  for each destination $i$" "\n" r"$\Sigma_i\, x_{i,p} = 1$  for each position $p$"),
        "E2": ("Cardinality", "deliver to exactly 2 of the 4 destinations", "x₁ + x₂ + x₃ + x₄ = 2"),
        "E3": ("Weighted inequality", "deliver at least 4 weight units\n(D1 = 1, D2 = 2, D3 = 3, D4 = 2)",
               "x₁ + 2·x₂ + 3·x₃ + 2·x₄ ≥ 4")}
SETTING = "p = 1  ·  ideal simulation: exact-statevector (γ, β) optimisation, Aer without noise, 5 000 shots, seed 42"

# block geometry (figure fractions): (y0, height); uniform 0.03 gap between cards
B_PROBLEM, B_CIRCUIT, B_SUMMARY = (0.500, 0.400), (0.233, 0.200), (0.040, 0.127)
X0, W = 0.04, 0.92
XL, XT = 0.03, 0.52          # left margin inside a card / text column next to the problem image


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


def _arrow(ax, x0, x1, y, colour):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=22,
                                 lw=2.2, color=colour, clip_on=False))


def _down_arrow(fig, top_geom, bottom_geom, label: str, colour: str, x: float = 0.5) -> None:
    y0, y1 = top_geom[0], bottom_geom[0] + bottom_geom[1]
    fig.add_artist(FancyArrowPatch((x, y0 - 0.004), (x, y1 + 0.004), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=22, lw=2.2, color=colour))
    fig.text(x + 0.012, (y0 + y1) / 2, label, fontsize=10, color=colour, fontweight="bold", ha="left",
             va="center")


def _stat(ax, x0, x1, y, key, value, colour=C_TEXT, size=12):
    ax.text(x0, y, key, fontsize=size - 1.5, color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)
    ax.text(x1, y, value, fontsize=size, fontweight="bold", color=colour, ha="right", va="center",
            transform=ax.transAxes)


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------


def block_problem(fig, d: dict, label: str, colour: str) -> None:
    name, problem = d["name"], d["problem"]
    ctype, rule, formula = RULE[name]
    ax = _block(fig, B_PROBLEM, "1 · Problem  →  constraint   (classical optimal solution by brute force)", colour)
    # left: full asset image (original problem | classical optimal solution)
    _fit_image(ax, [0.015, 0.04, 0.44, 0.80], plt.imread(ASSETS / f"{name}_visualization.png"))
    _arrow(ax, 0.465, 0.50, 0.44, colour)
    # right: constraint
    ax.text(XT, 0.80, f"{name} · {ctype} constraint", fontsize=13.5, fontweight="bold", color=C_TEXT, ha="left",
            va="center", transform=ax.transAxes)
    ax.text(XT, 0.64, f"Rule: {rule}", fontsize=10.5, color=C_TEXT, ha="left", va="center", transform=ax.transAxes,
            linespacing=1.3)
    ax.text(XT, 0.42, formula, fontsize=11.5, fontweight="bold", color=C_TEXT, ha="left", va="center",
            transform=ax.transAxes, linespacing=1.6)
    ax.text(XT, 0.20, f"{problem.n_vars} binary variables   ·   {d['n_valid']} valid assignments", fontsize=10,
            color=C_TEXT2, ha="left", va="center", transform=ax.transAxes)
    ax.text(XT, 0.08, f"classical optimum (brute force): {d['classical']} km  (shown on the left)", fontsize=10,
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
    ax.text(XL, 0.42, f"multi-qubit gates ({c['n_multi_qubit_gates']}):   {multi}",
            fontsize=11.5 if len(multi) < 40 else 10.5, fontweight="bold", color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XL, 0.27, f"single-qubit gates ({sum(gates.values()) - c['n_multi_qubit_gates']}):   {single}",
            fontsize=11.5, color=C_TEXT, ha="left", va="center", transform=ax.transAxes)
    ax.text(XL, 0.11, f"{sum(gates.values())} gates in total", fontsize=9.5, color=C_TEXT2, ha="left",
            va="center", transform=ax.transAxes)
    # right column
    x0, x1 = 0.615, 0.97
    ax.plot([0.585, 0.585], [0.08, 0.80], color=C_GRID, lw=1.2, transform=ax.transAxes)
    _stat(ax, x0, x1, 0.64, "Logical depth (untranspiled)", f"{c['logical_depth']}", size=17)
    _stat(ax, x0, x1, 0.42, "Compiled depth", NOT_EVAL, colour=C_NA, size=12.5)
    _stat(ax, x0, x1, 0.27, "Native CX / CZ count", NOT_EVAL, colour=C_NA, size=12.5)
    ax.text(x0, 0.11, "IBM Heron: no hardware basis or coupling map applied yet", fontsize=9.5, color=C_TEXT2,
            ha="left", va="center", transform=ax.transAxes)


def block_summary(fig, d: dict, label: str, colour: str) -> None:
    m = d["methods"][label]
    s = m["sim"]
    ax = _block(fig, B_SUMMARY, "3 · Result summary (5 000 shots)", colour)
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
    fig = plt.figure(figsize=(12, 7.5), facecolor="white")
    fig.text(0.04, 0.960, f"{name} — {label}", fontsize=20, fontweight="bold", color=C_TEXT, ha="left",
             va="center")
    fig.text(0.04, 0.922, SETTING, fontsize=9, color=C_TEXT2, ha="left", va="center")
    block_problem(fig, d, label, colour)
    block_circuit(fig, d, label, colour)
    block_summary(fig, d, label, colour)
    _down_arrow(fig, B_PROBLEM, B_CIRCUIT, f"encode with {label}  →  quantum circuit (p = 1)", colour)
    _down_arrow(fig, B_CIRCUIT, B_SUMMARY, "run the circuit (ideal simulation, 5 000 shots)  →  measure", colour)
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
