"""Per-experiment comparison figures (Direct Penalty QAOA vs XY-QAOA), built ONLY from the
saved ideal-simulation JSONs.  Nothing is re-run.

Figures written to findings/comparison/:

    circuit_resources_all.png    E1 · E2 · E3 in one 2x2 figure: qubits · logical depth
                                 (untranspiled) · multi-qubit gates · total gates (logical)
    E{n}_ideal_results.png       per experiment: feasible-shot rate · optimal-shot rate
                                 · distinct valid solutions · mean distance of valid shots
    ideal_results_all.png        E1 · E2 · E3 in one figure: feasible-shot rate
                                 · mean distance of valid shots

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
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_style import C_1, C_2, C_TEXT, C_TEXT2, FS_LABEL, FS_TICK, FS_TITLE, _bar_axes, _label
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


def fig_circuit_resources_all(data: list[dict], out: Path) -> Path:
    """All experiments in one figure, four resource metrics: each panel groups E1 / E2 / E3 with both methods."""
    names = [f"{d['name']}\n{d['constraint'].replace(' ', chr(10))}" for d in data]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), facecolor="white")
    axes = axes.ravel()
    fig.suptitle("E1 · E2 · E3  —  circuit resources (p = 1, logical circuits, untranspiled)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    panels = [("Qubits", lambda r: r["qubits"]),
              ("Logical depth (untranspiled)", lambda r: r["depth"]),
              ("Multi-qubit gates (logical)", lambda r: r["multi"]),
              ("Total gates (logical)", lambda r: sum(r["gates"].values()))]
    for ax, (title, get) in zip(axes, panels):
        _grouped(ax, names, [(label, colour, [get(d[label]) for d in data]) for label, colour in SERIES],
                 lambda v: f"{int(v)}")
        _bar_axes(ax, title, "")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.95))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.09, wspace=0.25, hspace=0.5)
    path = out / "circuit_resources_all.png"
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


def fig_ideal_results_all(data: list[dict], out: Path) -> Path:
    """All experiments in one figure, two metrics: each panel groups E1 / E2 / E3 with both methods."""
    shots = data[0]["shots"]
    assert all(d["shots"] == shots for d in data)
    names = [f"{d['name']}\n{d['constraint']}" for d in data]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), facecolor="white")
    fig.suptitle(f"E1 · E2 · E3  —  ideal simulation results (p = 1, {shots} shots, Aer without noise)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    panels = [("1. Feasible-Shot Rate (%)   ↑", "percentage of shots that satisfy the constraints", "feasible_rate",
               lambda v: f"{v:.2f} %", f"feasible shots / {shots} shots  (%)"),
              ("2. Expected Solution Quality (km)   ↓", "average travel distance of valid shots", "mean_valid",
               lambda v: f"{v:.2f}", "mean distance of valid shots  (km)")]
    for ax, (title, desc, key, fmt, ylabel) in zip(axes, panels):
        _grouped(ax, names, [(label, colour, [d[label][key] for d in data]) for label, colour in SERIES], fmt)
        _bar_axes(ax, title, ylabel)
        if key == "feasible_rate":
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
        ax.set_title(title, fontsize=FS_LABEL, fontweight="bold", color=C_TEXT, loc="left", pad=34)
        ax.text(0, 1.08, desc, transform=ax.transAxes, fontsize=FS_TICK - 0.5, color=C_TEXT2, ha="left", va="bottom")
    # panel 2: dashed marker at the classical optimum of each experiment
    for i, d in enumerate(data):
        axes[1].hlines(d["classical"], i - 0.42, i + 0.42, colors=C_TEXT, linestyles="--", lw=1.4, zorder=3)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=C_TEXT, ls="--", lw=1.4))
    labels.append("classical optimum (brute force)")
    fig.legend(handles, labels, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.945))
    axes[1].text(0.5, -0.24, "classical optimum (brute force): "
                 + ",  ".join(f"{d['name']} {d['classical']} km" for d in data),
                 transform=axes[1].transAxes, fontsize=8.5, color=C_TEXT2, ha="center", va="top")
    axes[0].text(0.5, -0.24, "feasibility = original constraints of generate_problem.py",
                 transform=axes[0].transAxes, fontsize=8.5, color=C_TEXT2, ha="center", va="top")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.71, bottom=0.2, wspace=0.28)
    path = out / "ideal_results_all.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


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
        print(fig_ideal_results(d, args.out))
    print(fig_circuit_resources_all(data, args.out))
    print(fig_ideal_results_all(data, args.out))
    summary_table(data)


if __name__ == "__main__":
    main()
