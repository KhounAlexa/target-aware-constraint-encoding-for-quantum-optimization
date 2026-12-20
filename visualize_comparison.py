"""Per-experiment comparison figures (Direct Penalty QAOA vs XY-QAOA), built ONLY from the
saved ideal-simulation JSONs.  Nothing is re-run.

For each experiment E1/E2/E3 two 2x2 figures are written to findings/comparison/:

    E{n}_circuit_resources.png   active logical qubits · logical depth (untranspiled)
                                 · multi-qubit gates · logical gate breakdown
    E{n}_ideal_results.png       feasible-shot rate · optimal-shot rate
                                 · distinct valid solutions · mean distance of valid shots

All circuit numbers are LOGICAL (untranspiled) counts; compiled depth and native CZ
counts have not been evaluated.  Gate types are read from the JSON as stored (CX, RZZ,
XXPlusYY, CRY, CCRY, ...) and never relabelled as hardware CX/CZ.

For Direct Penalty the "distinct valid solutions" and "mean distance of valid shots"
are derived from the stored bitstring counts (original constraints of
generate_problem.py); for XY-QAOA the stored values are used and verified against the
stored counts.  Every plotted number is checked against the JSON and printed.

Reads
    direct_penalty/simulation/direct_penalty_qaoa_results.json
    xy_qaoa/simulation/xy_qaoa_results.json
    generate_problem.py (constraints / distances via xy_constraint_support.PROBLEMS)

Run:
    python visualize_comparison.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import C_1, C_2, C_TEXT, C_TEXT2, FS_TICK, FS_TITLE, _bar_axes, _label
from xy_constraint_support import PROBLEMS

DIRECT_JSON = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
XY_JSON = Path("xy_qaoa/simulation/xy_qaoa_results.json")

DP, XY = "Direct Penalty QAOA", "XY-QAOA"
SERIES = [(DP, C_2), (XY, C_1)]                      # orange = Direct Penalty, blue = XY-QAOA
GATE_LABEL = {"cx": "CX", "rzz": "RZZ", "xx_plus_yy": "XXPlusYY", "cry": "CRY", "ccry": "CCRY",
              "rz": "RZ", "rx": "RX", "h": "H", "x": "X"}
MULTI_Q = ("cx", "rzz", "xx_plus_yy", "cry", "ccry")   # as stored in circuit["multi_qubit_gates"]
DPI = 300


# ---------------------------------------------------------------------------
# data (read-only)
# ---------------------------------------------------------------------------


def valid_stats(problem, counts: dict) -> tuple[int, float | None, int]:
    """(distinct valid solutions, mean distance of valid shots, feasible shots) from stored counts.
    Same decoding rule as the simulation scripts: Qiskit little-endian bitstrings."""
    feasible, dist_sum, distinct = 0, 0.0, set()
    for bitstr, c in counts.items():
        x = tuple(int(ch) for ch in reversed(bitstr))
        if problem.is_feasible(x):
            feasible += c
            dist_sum += c * problem.evaluate(x)[0]
            distinct.add(x)
    return len(distinct), (dist_sum / feasible if feasible else None), feasible


def load(name: str) -> dict:
    dp = json.loads(DIRECT_JSON.read_text())[name]
    xy = json.loads(XY_JSON.read_text())[name]
    problem = PROBLEMS[name]
    shots = dp["simulation"]["shots"]
    assert shots == xy["simulation"]["shots"] == 5000
    classical = dp["simulation"]["classical_optimum"]
    assert classical == xy["simulation"]["classical_optimum"]

    # Direct Penalty: derive from stored counts (not stored in its JSON)
    dp_distinct, dp_mean, dp_feas = valid_stats(problem, dp["simulation"]["counts"])
    assert dp_feas == dp["simulation"]["feasible_shots"]
    # XY-QAOA: stored values, verified against stored counts
    xy_distinct, xy_mean, xy_feas = valid_stats(problem, xy["simulation"]["counts"])
    assert xy_feas == xy["simulation"]["feasible_shots"]
    assert xy_distinct == xy["simulation"]["distinct_valid_solutions"]
    assert abs(xy_mean - xy["simulation"]["mean_distance_valid_shots"]) < 1e-9

    def rec(block, qubits, sim, distinct, mean, src):
        c = block["circuit"]
        assert c["n_multi_qubit_gates"] == sum(c["multi_qubit_gates"].values())
        assert all(k in MULTI_Q for k in c["multi_qubit_gates"])
        return {"qubits": qubits, "depth": c["logical_depth"], "multi": c["n_multi_qubit_gates"],
                "gates": dict(c["gates"]), "multi_gates": dict(c["multi_qubit_gates"]),
                "feasible_rate": 100 * sim["feasible_rate"], "feasible_shots": sim["feasible_shots"],
                "optimal_rate": 100 * sim["optimal_rate"], "optimal_shots": sim["optimal_shots"],
                "distinct": distinct, "mean_valid": mean, "best": sim["best_distance"], "src": src}

    return {"name": name, "constraint": dp["constraint_type"], "shots": shots, "classical": classical,
            DP: rec(dp, dp["hamiltonian"]["n_qubits"], dp["simulation"], dp_distinct, dp_mean, "derived from counts"),
            XY: rec(xy, xy["circuit"]["n_qubits"], xy["simulation"], xy_distinct, xy_mean, "stored, verified")}


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------


def _pair(ax, title: str, values: list[float], fmt, note: str, ylim_top=None) -> None:
    """Two bars (Direct Penalty, XY-QAOA) with exact value labels and a better-direction note."""
    x = np.arange(2)
    for i, ((label, colour), v) in enumerate(zip(SERIES, values)):
        b = ax.bar(i, v, 0.6, color=colour, label=label)[0]
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), fmt(v))
    ax.set_xticks(x, ["Direct Penalty\nQAOA", "XY-QAOA"])
    top = max(values) if max(values) > 0 else 1
    ax.set_ylim(0, ylim_top if ylim_top else top * 1.25)
    _bar_axes(ax, f"{title}   {note}", "")


def _grouped(ax, names, series, fmt) -> None:
    x = np.arange(len(names))
    k = len(series)
    w = 0.8 / k
    for s, (label, colour, vals) in enumerate(series):
        off = (s - (k - 1) / 2) * w
        for b in ax.bar(x + off, vals, w * 0.92, color=colour, label=label):
            if b.get_height() > 0:
                _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), fmt(b.get_height()))
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(max(v) for _, _, v in series) * 1.25)


def fig_circuit_resources(d: dict, out: Path) -> Path:
    name = d["name"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), facecolor="white")
    fig.suptitle(f"{name} · {d['constraint']}  —  circuit resources (p = 1, logical circuits, untranspiled)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    a, b, c, g = axes.flat
    _pair(a, "Active logical qubits", [d[DP]["qubits"], d[XY]["qubits"]], lambda v: f"{int(v)}", "(lower is better)")
    _pair(b, "Logical circuit depth (untranspiled)", [d[DP]["depth"], d[XY]["depth"]], lambda v: f"{int(v)}",
          "(lower is better)")
    _pair(c, "Multi-qubit gates (logical)", [d[DP]["multi"], d[XY]["multi"]], lambda v: f"{int(v)}",
          "(lower is better)")
    # gate breakdown: every gate type that appears in either circuit, multi-qubit types first
    types = [k for k in GATE_LABEL if k in d[DP]["gates"] or k in d[XY]["gates"]]
    _grouped(g, [GATE_LABEL[k] for k in types],
             [(DP, C_2, [d[DP]["gates"].get(k, 0) for k in types]),
              (XY, C_1, [d[XY]["gates"].get(k, 0) for k in types])], lambda v: f"{int(v)}")
    _bar_axes(g, "Logical gate breakdown   (multi-qubit types first)", "")
    g.tick_params(axis="x", labelsize=FS_TICK - 0.5)
    g.legend(frameon=False, fontsize=FS_TICK, loc="upper right")
    fig.text(0.5, 0.012, "Logical counts of the untranspiled circuits. CX / RZZ here are logical gates, not "
             "hardware-native CX / CZ.  Compiled depth and native CZ count (IBM Heron) have not been evaluated yet.",
             fontsize=8.5, color=C_TEXT2, ha="center", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96), h_pad=2.2, w_pad=2.0)
    path = out / f"{name}_circuit_resources.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def fig_ideal_results(d: dict, out: Path) -> Path:
    name, shots = d["name"], d["shots"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), facecolor="white")
    fig.suptitle(f"{name} · {d['constraint']}  —  ideal simulation results (p = 1, {shots} shots, Aer without noise)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    a, b, c, m = axes.flat
    _pair(a, "Feasible-shot rate (%)", [d[DP]["feasible_rate"], d[XY]["feasible_rate"]], lambda v: f"{v:.2f} %",
          "(higher is better)", ylim_top=118)
    _pair(b, f"Optimal-shot rate (% of all {shots} shots)", [d[DP]["optimal_rate"], d[XY]["optimal_rate"]],
          lambda v: f"{v:.2f} %", "(higher is better)", ylim_top=max(d[DP]["optimal_rate"], d[XY]["optimal_rate"], 1) * 1.25)
    _pair(c, "Distinct valid solutions observed", [d[DP]["distinct"], d[XY]["distinct"]], lambda v: f"{int(v)}",
          "(count, original constraints)")
    _pair(m, "Mean distance of valid shots (km)", [d[DP]["mean_valid"], d[XY]["mean_valid"]], lambda v: f"{v:.2f}",
          "(lower is better)")
    fig.text(0.5, 0.012, f"Classical optimum (brute force): {d['classical']} km   ·   best measured valid distance: "
             f"Direct Penalty {d[DP]['best']} km, XY-QAOA {d[XY]['best']} km   ·   feasibility = original constraints "
             "of generate_problem.py", fontsize=8.5, color=C_TEXT2, ha="center", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96), h_pad=2.2, w_pad=2.0)
    path = out / f"{name}_ideal_results.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def summary_table(data: list[dict]) -> None:
    print("\nValues used in the figures (all from the saved JSONs; nothing re-run)")
    hdr = f"{'exp':<4} {'method':<20} {'qubits':>6} {'depth':>6} {'multi':>6} {'feas%':>7} {'opt%':>7} " \
          f"{'distinct':>8} {'meanValid':>9} {'best':>5} {'classical':>9}  gates"
    print(hdr)
    print("-" * len(hdr))
    for d in data:
        for label in (DP, XY):
            r = d[label]
            gates = ", ".join(f"{GATE_LABEL[k]} {v}" for k, v in r["gates"].items())
            print(f"{d['name']:<4} {label:<20} {r['qubits']:>6} {r['depth']:>6} {r['multi']:>6} "
                  f"{r['feasible_rate']:>7.2f} {r['optimal_rate']:>7.2f} {r['distinct']:>8} {r['mean_valid']:>9.4f} "
                  f"{r['best']:>5} {d['classical']:>9}  {gates}  [{r['src']}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparison figures from saved results (no re-run).")
    parser.add_argument("--out", type=Path, default=Path("findings/comparison"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = []
    for n in ("E1", "E2", "E3"):
        d = load(n)
        data.append(d)
        print(fig_circuit_resources(d, args.out))
        print(fig_ideal_results(d, args.out))
    summary_table(data)


if __name__ == "__main__":
    main()
