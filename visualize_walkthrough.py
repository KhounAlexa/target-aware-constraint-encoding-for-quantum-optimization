"""One-page visual research walkthrough of an experiment (E1 by default).

Original problem -> constraint encoding -> quantum circuit resources -> ideal
simulation -> final optimal solution, for Direct Penalty QAOA and XY-QAOA side by
side.  One 16:9 figure with five numbered sections:

    1  Original problem        depot + D1..D4 map, constraint explained visually
    2  Encoding + circuit      two branches (orange = Direct Penalty, blue = XY-QAOA):
                               Hamiltonian, mixer, simplified gate blocks,
                               verification badge, logical qubits / logical depth
                               (untranspiled) / logical multi-qubit gates
    3  Ideal simulation        feasible-shot and optimal-shot rates (bar chart)
    4  Final solutions         best measured route of each method on the map
    5  Finding                 one-sentence conclusion

Everything is read from the saved files; nothing is re-run:
    direct_penalty/simulation/direct_penalty_qaoa_results.json
    xy_qaoa/simulation/xy_qaoa_results.json
    direct_penalty/verification/direct_penalty_hamiltonian_verification.json
    xy_qaoa/verification/xy_constraint_support.json
Gate counts per circuit block are split from the stored totals: the Direct Penalty
state preparation is H on every qubit and its mixer is RX on every qubit; the
XY-QAOA state preparation is counted from `initial_state_circuit` (xy_qaoa.py,
circuit construction only) and its mixer is one XXPlusYY per mixer pair.  The
remainder is the cost layer.  Depth is the logical (untranspiled) depth; compiled
depth is not shown.  Every number used is printed and checked against the JSONs.

Run:
    python visualize_walkthrough.py                 # E1 -> findings/E1_visual_walkthrough.png
    python visualize_walkthrough.py --exp E2        # same structure for E2 / E3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from generate_problem import DEPOT, DESTINATIONS, NODES, WEIGHT
from plot_style import C_1, C_2, C_GRID, C_TEXT, C_TEXT2
from visualize_comparison import DP, XY, load as load_comparison
from visualize_problem import C_DEST, _draw_all_connections, _draw_nodes, _draw_route
from xy_constraint_support import PROBLEMS
from xy_qaoa import initial_state_circuit

DIRECT_VER = Path("direct_penalty/verification/direct_penalty_hamiltonian_verification.json")
XY_SUPPORT = Path("xy_qaoa/verification/xy_constraint_support.json")
DIRECT_JSON = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
XY_JSON = Path("xy_qaoa/simulation/xy_qaoa_results.json")

COLOUR = {DP: C_2, XY: C_1}                       # orange = Direct Penalty, blue = XY-QAOA
C_PASS, C_PARTIAL, C_FAIL = "#2f9e44", "#d9822b", "#d9403e"
C_CARD, C_FILL, C_TILE = "#d0d0d0", "#fbfbfb", "#f1f1f1"
GATE_LABEL = {"rzz": "RZZ", "cx": "CX", "xx_plus_yy": "XX+YY", "cry": "CRY", "ccry": "CCRY",
              "rz": "RZ", "rx": "RX", "h": "H", "x": "X"}
FIG_W, FIG_H, DPI = 20, 11.25, 200                 # 16:9, 4000 x 2250 px

RULE = {"E1": ("One-Hot", r"$\Sigma_p\,x_{i,p}=1$ (each destination)   $\Sigma_i\,x_{i,p}=1$ (each position)"),
        "E2": ("Cardinality", "x₁ + x₂ + x₃ + x₄ = 2"),
        "E3": ("Weighted Inequality", "x₁ + 2·x₂ + 3·x₃ + 2·x₄ ≥ 4")}
MIXER_TEXT = {"E1": "XY mixer in each one-hot row: 4 rows × 6 = 24 pairs"}
INIT_TEXT = {"E1": r"start from $|W_4\rangle^{\otimes 4}$ — one W state per destination row"}
FINDING = {"E1": "Both methods found an optimal 40 km route, but neither achieved high feasibility. "
                 "The current XY mixer does not fully preserve the One-Hot constraint."}

# layout (figure fractions): (x0, w) and (y0, h)
ROW1, ROW2, BANNER = (0.495, 0.375), (0.115, 0.345), (0.022, 0.068)
S1_X, S2A_X, S2B_X, S4_X = (0.02, 0.295), (0.35, 0.305), (0.675, 0.305), (0.35, 0.63)


# ---------------------------------------------------------------------------
# data (read-only)
# ---------------------------------------------------------------------------


def _split_gates(name: str, method: str, gates: dict, n_pairs: int | None) -> tuple[dict, dict, dict]:
    """(state preparation, cost layer, mixer) gate counts from the stored totals."""
    rest = dict(gates)
    if method == DP:
        prep = {"h": rest.pop("h")}
        mixer = {"rx": rest.pop("rx")}
    else:
        prep = dict(initial_state_circuit(name).count_ops())      # circuit construction only
        for k, v in prep.items():
            rest[k] -= v
            assert rest[k] >= 0, (k, v)
            if rest[k] == 0:
                del rest[k]
        mixer = {"xx_plus_yy": rest.pop("xx_plus_yy")}
        assert mixer["xx_plus_yy"] == n_pairs
    assert sum(prep.values()) + sum(rest.values()) + sum(mixer.values()) == sum(gates.values())
    return prep, rest, mixer


def load(name: str) -> dict:
    d = load_comparison(name)                                  # values already checked vs JSON
    dp = json.loads(DIRECT_JSON.read_text())[name]
    xy = json.loads(XY_JSON.read_text())[name]
    dp_ver = json.loads(DIRECT_VER.read_text())[name]
    xy_sup = json.loads(XY_SUPPORT.read_text())[name]
    problem = PROBLEMS[name]
    brute = problem.brute_force()                              # classical reference (problem definition)
    assert brute["optimal_distance"] == d["classical"]
    ver = dp_ver["verification"]
    dp_pass = (ver["min_energy_equals_optimum"] and ver["all_ground_states_valid"]
               and ver["max_energy_error_direct"] == 0.0 and dp["verification"]["pass"] is True)
    assert dp_pass and ver["assignments_checked"] == dp["verification"]["basis_states"]
    assert xy_sup["classification"] == xy["xy_support_classification"]

    for rec, blk in ((d[DP], dp), (d[XY], xy)):
        sim = blk["simulation"]
        assert rec["best"] == sim["best_distance"]
        rec["best_route"] = tuple(sim["best_route"])
        rec["best_route_names"] = sim["best_route_names"]
        rec["best_shots"] = sim["best_route_shots"]            # all shots at the best distance
        rec["route_shots"] = sim["counts"]["".join(str(v) for v in reversed(sim["best_x"]))]  # this route only
        assert problem.is_feasible(sim["best_x"])
        dist, route = problem.evaluate(sim["best_x"])
        assert dist == sim["best_distance"] and tuple(route) == rec["best_route"]
    d[DP]["blocks"] = _split_gates(name, DP, d[DP]["gates"], None)
    d[XY]["blocks"] = _split_gates(name, XY, d[XY]["gates"], xy["circuit"]["n_mixer_pairs"])

    per = xy_sup["constraint_preservation"]["per_constraint"]
    d.update(problem=problem, brute=brute, n_valid=len(problem.feasible_assignments()),
             penalty_weight=dp["hamiltonian"]["penalty_weight"], n_pauli=dp["hamiltonian"]["n_pauli_terms"],
             basis_states=dp["verification"]["basis_states"], max_energy_error=dp["verification"]["max_energy_error"],
             xy_class=xy_sup["classification"], n_pairs=xy["circuit"]["n_mixer_pairs"],
             preserved=[c["preserved"] for c in per], constraints=[c["constraint"] for c in per],
             valid_invalid=xy_sup["transitions"]["valid_invalid"],
             ground_valid=ver["all_ground_states_valid"] and ver["ground_states_equal_classical_optima"],
             optimum_reachable=xy_sup["reachability"]["optimum_reachable_any_path"])
    return d


def _preservation_text(d: dict) -> str:
    if d["name"] == "E1":
        # first N constraints are rows (destinations), last N are columns (positions)
        n = len(DESTINATIONS)
        rows, cols = d["preserved"][:n], d["preserved"][n:]
        return (f"row one-hot preserved ({sum(rows)} of {n} rows)  ·  "
                f"column one-hot not preserved ({sum(cols)} of {n} columns)")
    return f"{sum(d['preserved'])} of {len(d['preserved'])} constraints preserved by the mixer"


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------


def _card(fig, xg, yg, title: str, colour: str):
    ax = fig.add_axes([xg[0], yg[0], xg[1], yg[1]])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.015", fc=C_FILL,
                                ec=colour, lw=1.8, transform=ax.transAxes, clip_on=False, zorder=0))
    ax.text(0.03, 0.955, title.upper(), fontsize=12, fontweight="bold", color=colour, ha="left", va="top",
            transform=ax.transAxes)
    return ax


def _map_axes(ax, rect):
    ins = ax.inset_axes(rect)
    ins.set_xlim(-0.25, 1.25)
    ins.set_ylim(-0.25, 1.25)
    ins.set_aspect("equal")
    ins.axis("off")
    return ins


def _text(ax, x, y, s, size=10, colour=C_TEXT, bold=False, ha="left", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=colour, fontweight="bold" if bold else "normal", ha=ha, va=va,
            transform=ax.transAxes, **kw)


def _fig_arrow(fig, p0, p1, colour, label=None, label_dx=0.012):
    fig.add_artist(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=24,
                                   lw=2.4, color=colour))
    if label:
        fig.text(p0[0] + label_dx, (p0[1] + p1[1]) / 2, label, fontsize=10, color=colour, fontweight="bold",
                 ha="left", va="center")


def _fig_line(fig, pts, colour):
    fig.add_artist(Line2D([p[0] for p in pts], [p[1] for p in pts], transform=fig.transFigure, color=colour,
                          lw=2.4, solid_capstyle="round"))


def _gates(counts: dict) -> str:
    return " · ".join(f"{v} {GATE_LABEL[k]}" for k, v in counts.items())


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------


def section_problem(fig, d: dict) -> None:
    name, problem = d["name"], d["problem"]
    ctype, formula = RULE[name]
    ax = _card(fig, S1_X, ROW1, f"1 · Original problem", C_TEXT)

    m = _map_axes(ax, [0.035, 0.31, 0.45, 0.60])
    _draw_all_connections(m)
    _draw_nodes(m)
    _text(ax, 0.26, 0.275, "depot + 4 destinations · distances in km", 8.5, C_TEXT2, ha="center")
    _text(ax, 0.26, 0.23, "find the shortest tour through all four", 8.5, C_TEXT2, ha="center")

    opt_x, opt_route, opt_dist = d["brute"]["optimal_x"], d["brute"]["optimal_route"], d["brute"]["optimal_distance"]
    if name == "E1":
        _grid_one_hot(ax, [0.56, 0.33, 0.40, 0.56], opt_x)
        _text(ax, 0.76, 0.275, "row = 1: each destination visited once", 8.5, C_TEXT2, ha="center")
        _text(ax, 0.76, 0.23, "column = 1: one destination per position", 8.5, C_TEXT2, ha="center")
    else:
        _strip_selection(ax, [0.56, 0.42, 0.40, 0.34], opt_x)
        _text(ax, 0.76, 0.275, f"{ctype}:  {formula}", 8.5, C_TEXT2, ha="center")
        if name == "E3":
            w = ", ".join(f"{NODES[k]} = {WEIGHT[k]}" for k in DESTINATIONS)
            _text(ax, 0.76, 0.23, f"weights: {w}", 8.5, C_TEXT2, ha="center")

    n_states = 2 ** problem.n_vars
    _text(ax, 0.5, 0.155, f"{problem.n_vars} binary variables  ·  {d['n_valid']} valid of {n_states:,} assignments",
          10, C_TEXT, ha="center")
    _text(ax, 0.5, 0.095, f"classical optimum (brute force): {opt_dist} km", 10, C_TEXT, bold=True, ha="center")
    _text(ax, 0.5, 0.045, " → ".join(NODES[k] for k in (DEPOT, *opt_route, DEPOT)), 10, C_TEXT, ha="center")


def _grid_one_hot(ax, rect, x) -> None:
    """4 x 4 one-hot grid: rows = destinations, columns = positions, cells = x_{i,p} of the classical optimum."""
    g = ax.inset_axes(rect)
    n = len(DESTINATIONS)
    g.set_xlim(-1.0, n + 0.9)
    g.set_ylim(-1.0, n + 0.9)
    g.set_aspect("equal")
    g.axis("off")
    g.text(n / 2, n + 0.75, r"$x_{i,p}=1$ if destination $i$ is at position $p$", ha="center", va="center",
           fontsize=9.5, color=C_TEXT)
    for p in range(n):
        g.text(p + 0.5, n + 0.2, f"pos {p + 1}", ha="center", va="center", fontsize=8.5, color=C_TEXT2)
    for i in range(n):
        y = n - 1 - i
        g.text(-0.25, y + 0.5, NODES[DESTINATIONS[i]], ha="right", va="center", fontsize=9, color=C_TEXT,
               fontweight="bold")
        for p in range(n):
            v = x[i * n + p]
            g.add_patch(FancyBboxPatch((p + 0.06, y + 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.1",
                                       fc=C_DEST if v else "white", ec=C_DEST if v else C_GRID, lw=1.2))
            g.text(p + 0.5, y + 0.5, "1" if v else "0", ha="center", va="center", fontsize=9.5,
                   color="white" if v else C_TEXT2, fontweight="bold" if v else "normal")
        g.text(n + 0.15, y + 0.5, "= 1", ha="left", va="center", fontsize=8.5, color=C_TEXT2)
    for p in range(n):
        g.text(p + 0.5, -0.35, "= 1", ha="center", va="center", fontsize=8.5, color=C_TEXT2)


def _strip_selection(ax, rect, x) -> None:
    """Four selection variables x_1..x_4 (E2 / E3): filled = selected in the classical optimum."""
    g = ax.inset_axes(rect)
    n = len(DESTINATIONS)
    g.set_xlim(-0.2, n + 0.2)
    g.set_ylim(-0.6, 1.9)
    g.set_aspect("equal")
    g.axis("off")
    g.text(n / 2, 1.6, r"$x_k=1$ if destination $k$ is delivered to", ha="center", va="center", fontsize=9.5,
           color=C_TEXT)
    for k in range(n):
        g.text(k + 0.5, 1.15, NODES[DESTINATIONS[k]], ha="center", va="center", fontsize=9, color=C_TEXT,
               fontweight="bold")
        v = x[k]
        g.add_patch(FancyBboxPatch((k + 0.06, 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.1",
                                   fc=C_DEST if v else "white", ec=C_DEST if v else C_GRID, lw=1.2))
        g.text(k + 0.5, 0.5, "1" if v else "0", ha="center", va="center", fontsize=9.5,
               color="white" if v else C_TEXT2, fontweight="bold" if v else "normal")


def section_branch(fig, d: dict, method: str, xg) -> None:
    r, colour, name = d[method], COLOUR[method], d["name"]
    ax = _card(fig, xg, ROW1, f"2 · {method}", colour)
    n = r["qubits"]
    prep, cost, mixer = r["blocks"]

    if method == DP:
        line1 = f"objective + P · penalty   (P = {d['penalty_weight']:g}, {d['n_pauli']} Pauli terms)"
        line2 = rf"standard X mixer  ·  start from $|+\rangle^{{\otimes {n}}}$"
        blocks = [("state prep", rf"$|+\rangle^{{\otimes {n}}}$", _gates(prep)),
                  ("cost layer  U$_C$(γ)", "objective + penalty", _gates(cost)),
                  ("X mixer  U$_B$(β)", "every qubit", _gates(mixer)),
                  ("measure", f"{n} qubits", "5 000 shots")]
        badge, bcol = "PASS", C_PASS
        vtitle = "Hamiltonian verification"
        vlines = [f"energies exact on all {d['basis_states']:,} basis states  (max error {d['max_energy_error']:g})",
                  "ground states = the valid optimal routes" if d["ground_valid"] else "ground states not all valid"]
    else:
        line1 = "objective only  —  no penalty term"
        line2 = (MIXER_TEXT.get(name, f"XY mixer, {d['n_pairs']} pairs") + "\n"
                 + INIT_TEXT.get(name, "start from the constraint-preserving initial state"))
        blocks = [("state prep", r"$|W_4\rangle^{\otimes 4}$" if name == "E1" else "Dicke state", _gates(prep)),
                  ("cost layer  U$_C$(γ)", "objective only", _gates(cost)),
                  ("XY mixer  U$_B$(β)", f"{d['n_pairs']} pairs", _gates(mixer)),
                  ("measure", f"{n} qubits", "5 000 shots")]
        badge = d["xy_class"]
        bcol = {"SUPPORTED": C_PASS, "PARTIAL": C_PARTIAL}.get(badge, C_FAIL)
        vtitle = "Constraint verification"
        vlines = [_preservation_text(d),
                  f"optimum reachable: {'yes' if d['optimum_reachable'] else 'no'}  ·  "
                  f"{d['valid_invalid']} valid → invalid mixer transitions"]

    _text(ax, 0.03, 0.87, "Cost Hamiltonian:", 10, C_TEXT2)
    _text(ax, 0.30, 0.87, line1, 10, C_TEXT)
    _text(ax, 0.03, 0.79, "Mixer / start:", 10, C_TEXT2)
    _text(ax, 0.30, 0.79, line2, 10, C_TEXT, linespacing=1.45)

    # simplified gate blocks
    s = ax.inset_axes([0.03, 0.47, 0.94, 0.22])
    s.set_xlim(0, 1)
    s.set_ylim(0, 1)
    s.axis("off")
    bw, gap = 0.215, (1 - 4 * 0.215) / 3
    for k, (t1, t2, t3) in enumerate(blocks):
        x0 = k * (bw + gap)
        s.add_patch(FancyBboxPatch((x0, 0.05), bw, 0.9, boxstyle="round,pad=0,rounding_size=0.03", fc=colour,
                                   alpha=0.10, ec="none"))
        s.add_patch(FancyBboxPatch((x0, 0.05), bw, 0.9, boxstyle="round,pad=0,rounding_size=0.03", fc="none",
                                   ec=colour, lw=1.4))
        s.text(x0 + bw / 2, 0.76, t1, ha="center", va="center", fontsize=9.5, fontweight="bold", color=colour)
        s.text(x0 + bw / 2, 0.50, t2, ha="center", va="center", fontsize=9.5, color=C_TEXT)
        s.text(x0 + bw / 2, 0.24, t3, ha="center", va="center", fontsize=8.5, color=C_TEXT2)
        if k < 3:
            s.add_patch(FancyArrowPatch((x0 + bw + 0.004, 0.5), (x0 + bw + gap - 0.004, 0.5), arrowstyle="-|>",
                                        mutation_scale=14, lw=1.6, color=colour))
    _text(ax, 0.5, 0.435, f"p = 1  ·  {sum(r['gates'].values())} logical gates in total  (untranspiled)", 9,
          C_TEXT2, ha="center")

    # verification badge
    _text(ax, 0.03, 0.365, f"{vtitle}:", 10, C_TEXT2)
    ax.add_patch(FancyBboxPatch((0.34, 0.335), 0.13, 0.06, boxstyle="round,pad=0,rounding_size=0.02", fc=bcol,
                                ec="none", transform=ax.transAxes))
    _text(ax, 0.405, 0.365, badge, 10.5, "white", bold=True, ha="center")
    for k, line in enumerate(vlines):
        _text(ax, 0.03, 0.30 - 0.045 * k, line, 9, C_TEXT)

    # resource tiles
    tiles = [(str(r["qubits"]), "logical qubits"), (str(r["depth"]), "logical depth\n(untranspiled)"),
             (str(r["multi"]), "multi-qubit gates\n(logical)")]
    tw, tg, ty, th = 0.29, 0.025, 0.035, 0.18
    for k, (big, small) in enumerate(tiles):
        x0 = 0.03 + k * (tw + tg)
        ax.add_patch(FancyBboxPatch((x0, ty), tw, th, boxstyle="round,pad=0,rounding_size=0.02", fc=C_TILE,
                                    ec="none", transform=ax.transAxes))
        _text(ax, x0 + 0.075, ty + th / 2, big, 20, colour, bold=True, ha="center")
        _text(ax, x0 + 0.15, ty + th / 2, small, 9, C_TEXT2, linespacing=1.3)


def section_simulation(fig, d: dict) -> None:
    ax = _card(fig, S1_X, ROW2, "3 · Ideal simulation", C_TEXT)
    c = ax.inset_axes([0.14, 0.34, 0.83, 0.52])
    cats = ["Feasible shots\n(valid route)", f"Optimal shots\n(= {d['classical']} km)"]
    vals = {m: [d[m]["feasible_rate"], d[m]["optimal_rate"]] for m in (DP, XY)}
    shots = {m: [d[m]["feasible_shots"], d[m]["optimal_shots"]] for m in (DP, XY)}
    x, w = np.arange(2), 0.34
    for k, m in enumerate((DP, XY)):
        bars = c.bar(x + (k - 0.5) * (w + 0.03), vals[m], w, color=COLOUR[m], label=m)
        for b, v, s in zip(bars, vals[m], shots[m]):
            c.annotate(f"{v:.2f} %\n{s} shots", (b.get_x() + b.get_width() / 2, b.get_height()),
                       textcoords="offset points", xytext=(0, 3), ha="center", va="bottom", fontsize=8.5,
                       color=C_TEXT, linespacing=1.25)
    top = max(max(v) for v in vals.values())
    c.set_ylim(0, top * 1.55)
    c.set_xticks(x, cats)
    c.set_ylabel(f"% of {d['shots']:,} shots", fontsize=9.5, color=C_TEXT2)
    c.tick_params(axis="both", labelsize=9, colors=C_TEXT, length=0)
    c.yaxis.grid(True, color=C_GRID, lw=0.8)
    c.set_axisbelow(True)
    for side in ("top", "right", "left"):
        c.spines[side].set_visible(False)
    c.spines["bottom"].set_color(C_GRID)
    c.legend(fontsize=8.5, frameon=False, loc="upper right", handlelength=1.0)
    _text(ax, 0.5, 0.175, f"p = 1  ·  {d['shots']:,} shots per method  ·  ideal simulator (no noise)", 10, C_TEXT,
          ha="center")
    _text(ax, 0.5, 0.105, "feasible = satisfies the original constraints of generate_problem.py", 9, C_TEXT2,
          ha="center")
    _text(ax, 0.5, 0.05, f"optimal = measured route of {d['classical']} km (classical optimum)", 9, C_TEXT2,
          ha="center")


def section_solutions(fig, d: dict) -> None:
    ax = _card(fig, S4_X, ROW2, "4 · Final solutions — best measured route of each method", C_TEXT)
    for k, m in enumerate((DP, XY)):
        r, colour = d[m], COLOUR[m]
        x0 = 0.02 + k * 0.49
        _text(ax, x0 + 0.235, 0.875, m, 11.5, colour, bold=True, ha="center")
        mp = _map_axes(ax, [x0, 0.15, 0.47, 0.70])
        _draw_route(mp, r["best_route"])
        _draw_nodes(mp, visited=None if d["name"] == "E1" else set(r["best_route"]))
        names = " → ".join(r["best_route_names"])
        _text(ax, x0 + 0.235, 0.105, f"{names}  =  {r['best']} km", 10.5, C_TEXT, bold=True, ha="center")
        same = "equals" if r["best"] == d["classical"] else "does not equal"
        _text(ax, x0 + 0.235, 0.05, f"this route: {r['route_shots']} shots  ·  all {r['best']} km states: "
                                      f"{r['best_shots']} of {d['shots']:,} shots  ·  {same} the classical optimum",
              9.5, C_TEXT2, ha="center")


def section_finding(fig, d: dict) -> None:
    ax = _card(fig, (0.02, 0.96), BANNER, "", C_TEXT)
    _text(ax, 0.012, 0.5, "5 · FINDING", 12, C_TEXT, bold=True)
    _text(ax, 0.10, 0.5, FINDING.get(d["name"], "(finding not written yet)"), 12.5, C_TEXT)


def walkthrough(d: dict, out: Path) -> Path:
    name = d["name"]
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    fig.text(0.02, 0.955, f"{name} — {d['constraint']} · Target-Aware Constraint Encoding for Quantum Optimization",
             fontsize=20, fontweight="bold", color=C_TEXT, ha="left", va="center")
    fig.text(0.02, 0.918, f"{DP} vs {XY}   ·   original problem → constraint encoding → quantum circuit "
                          "resources → ideal simulation → final optimal solution", fontsize=11.5, color=C_TEXT2,
             ha="left", va="center")

    section_problem(fig, d)
    section_branch(fig, d, DP, S2A_X)
    section_branch(fig, d, XY, S2B_X)
    section_simulation(fig, d)
    section_solutions(fig, d)
    section_finding(fig, d)

    # arrows: problem -> both encodings ; each encoding -> its measured solution
    top, mid = ROW1[0] + ROW1[1], ROW1[0] + ROW1[1] * 0.5
    xe, xj, ytop = S1_X[0] + S1_X[1], 0.333, top + 0.022
    _fig_line(fig, [(xe, mid), (xj, mid), (xj, ytop), (S2B_X[0] + S2B_X[1] / 2, ytop)], C_TEXT2)
    _fig_arrow(fig, (xj, mid), (S2A_X[0], mid), C_TEXT2)
    _fig_arrow(fig, (S2B_X[0] + S2B_X[1] / 2, ytop), (S2B_X[0] + S2B_X[1] / 2, top), C_TEXT2)
    fig.text(xj + 0.004, mid + 0.012, "encode", fontsize=10, color=C_TEXT2, fontweight="bold", ha="left",
             va="bottom")
    y_bottom = ROW2[0] + ROW2[1]
    for xg, m in ((S2A_X, DP), (S2B_X, XY)):
        xc = xg[0] + xg[1] / 2
        _fig_arrow(fig, (xc, ROW1[0] - 0.003), (xc, y_bottom + 0.003), COLOUR[m],
                   f"simulate · {d['shots']:,} shots")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out


def summary(d: dict) -> None:
    print(f"\n{d['name']} — values used in the walkthrough (all from the saved JSONs; nothing re-run)")
    print(f"  classical optimum: {d['classical']} km   valid assignments: {d['n_valid']}   shots: {d['shots']}")
    print(f"  Direct Penalty verification: PASS   XY constraint support: {d['xy_class']}  ({_preservation_text(d)})")
    for m in (DP, XY):
        r = d[m]
        prep, cost, mixer = r["blocks"]
        print(f"  {m}: qubits {r['qubits']}  logical depth (untranspiled) {r['depth']}  multi-q {r['multi']}  "
              f"gates {sum(r['gates'].values())} = prep {_gates(prep)} | cost {_gates(cost)} | mixer {_gates(mixer)}")
        print(f"      feasible {r['feasible_shots']} ({r['feasible_rate']:.2f} %)  optimal {r['optimal_shots']} "
              f"({r['optimal_rate']:.2f} %)  best {r['best']} km {' → '.join(r['best_route_names'])} "
              f"[route {r['route_shots']} shots, all {r['best']} km states {r['best_shots']} shots]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual research walkthrough of one experiment.")
    parser.add_argument("--exp", default="E1", choices=sorted(PROBLEMS))
    parser.add_argument("--out", type=Path, default=None, help="output PNG (default findings/<exp>_visual_walkthrough.png)")
    args = parser.parse_args()
    d = load(args.exp)
    out = args.out or Path("findings") / f"{args.exp}_visual_walkthrough.png"
    print(f"Saved: {walkthrough(d, out)}")
    summary(d)


if __name__ == "__main__":
    main()
