"""Comparison figures (Direct Penalty QAOA vs XY-QAOA vs Choco-Q vs Rasengan), built ONLY
from the saved JSONs.  Nothing is re-run.

Direct Penalty QAOA, XY-QAOA and Choco-Q are p = 1 circuits.  Rasengan is the authors'
ORIGINAL repeated-and-pruned circuit (RasenganSolver exploration + pruning: E1 5, E2 4,
E3 21 driver operators) optimised with the authors' own settings -- NOT a p = 1 circuit.
Every figure states this distinction.

Figures written to findings/comparison/:

    circuit_resources_all.png    E1 · E2 · E3 in one 2x2 figure: qubits (Choco-Q and Rasengan
                                 split into data + slack + ancilla) · logical depth
                                 (untranspiled) · multi-qubit gates · total gates (logical)
    E{n}_ideal_results.png       per experiment, the two main metrics: feasible-shot rate
                                 · mean distance of valid shots
    ideal_results_all.png        E1 · E2 · E3 in one figure: feasible-shot rate
                                 · mean distance of valid shots

All circuit numbers are LOGICAL (untranspiled) counts; compiled depth and native CZ
counts have not been evaluated.  Gate types are read from the JSON as stored (CX, RZZ,
XXPlusYY, CRY, CCRY, CP, CCX, ...) and never relabelled as hardware CX/CZ.

Qubits: Direct Penalty and XY-QAOA use every declared qubit.  Choco-Q and Rasengan declare
data + 2 ancilla qubits (authors' mcx mode 'constant'); the ancillas are only touched
in E1 (one of them), so "declared" and "active" differ and both are shown.

For Direct Penalty the "mean distance of valid shots" is derived from the stored
bitstring counts (original constraints of generate_problem.py); for XY-QAOA, Choco-Q and
Rasengan the stored values are used and verified against the stored counts (Choco-Q and
Rasengan strings are in the authors' measurement order: leftmost character = x_0; slack
bits follow the original variables).  Rasengan circuit resources are read from the
circuit-construction verification JSON and cross-checked against the circuit block of
the simulation JSON.  Every plotted number is checked against the JSON and printed.

Reads
    direct_penalty/simulation/direct_penalty_qaoa_results.json
    xy_qaoa/simulation/xy_qaoa_results.json
    choco_q/simulation/choco_q_results.json
    rasengan/simulation/rasengan_results.json
    rasengan/verification/rasengan_circuit_verification.json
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
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_style import C_1, C_2, C_3, C_TEXT, C_TEXT2, FS_LABEL, FS_TICK, FS_TITLE, _bar_axes, _label
from xy_constraint_support import PROBLEMS

DIRECT_JSON = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
XY_JSON = Path("xy_qaoa/simulation/xy_qaoa_results.json")
CQ_JSON = Path("choco_q/simulation/choco_q_results.json")
RS_JSON = Path("rasengan/simulation/rasengan_results.json")
RS_VERIF = Path("rasengan/verification/rasengan_circuit_verification.json")

DP, XY, CQ, RS = "Direct Penalty QAOA", "XY-QAOA", "Choco-Q", "Rasengan"
C_4 = "#8e44ad"                                       # purple = Rasengan (same colour as rasengan_simulation.py)
SERIES = [(DP, C_2), (XY, C_1), (CQ, C_3), (RS, C_4)]  # orange = Direct Penalty, blue = XY-QAOA, aqua = Choco-Q, purple = Rasengan
TICKS = ["Direct Penalty\nQAOA", "XY-QAOA", "Choco-Q", "Rasengan\n(orig. pruned)"]
P_NOTE = "Direct Penalty QAOA, XY-QAOA, Choco-Q: p = 1   ·   Rasengan: authors' original repeated-and-pruned circuit (not p = 1)"
GATE_LABEL = {"cx": "CX", "rzz": "RZZ", "xx_plus_yy": "XXPlusYY", "cry": "CRY", "ccry": "CCRY",
              "cp": "CP", "ccx": "CCX", "rz": "RZ", "rx": "RX", "h": "H", "x": "X"}
MULTI_Q = ("cx", "rzz", "xx_plus_yy", "cry", "ccry", "cp", "ccx")   # as stored in circuit["multi_qubit_gates"]
DPI = 300


# ---------------------------------------------------------------------------
# data (read-only)
# ---------------------------------------------------------------------------


def valid_stats(problem, counts: dict, order: str) -> tuple[int, float | None, int]:
    """(distinct valid solutions, mean distance of valid shots, feasible shots) from stored counts.
    order = "little_endian": Qiskit default, rightmost character = x_0 (Direct Penalty, XY-QAOA);
    order = "authors":       Choco-Q measurement mapping x_i -> c_{n-1-i}, leftmost character = x_0,
                             slack bits (if any) follow the original variables and are ignored."""
    n = problem.n_vars
    feasible, dist_sum, distinct = 0, 0.0, set()
    for bitstr, c in counts.items():
        x = tuple(int(ch) for ch in (bitstr[:n] if order == "authors" else reversed(bitstr)))
        if problem.is_feasible(x):
            feasible += c
            dist_sum += c * problem.evaluate(x)[0]
            distinct.add(x)
    return len(distinct), (dist_sum / feasible if feasible else None), feasible


def load(name: str) -> dict:
    dp = json.loads(DIRECT_JSON.read_text())[name]
    xy = json.loads(XY_JSON.read_text())[name]
    cq = json.loads(CQ_JSON.read_text())[name]
    rs = json.loads(RS_JSON.read_text())[name]
    rv = json.loads(RS_VERIF.read_text())[name]
    problem = PROBLEMS[name]
    shots = dp["simulation"]["shots"]
    assert shots == xy["simulation"]["shots"] == cq["simulation"]["shots"] == rs["simulation"]["shots"] == 5000
    classical = dp["simulation"]["classical_optimum"]
    assert classical == xy["simulation"]["classical_optimum"] == cq["simulation"]["classical_optimum"] == rs["simulation"]["classical_optimum"]
    assert cq["bitstring_order"].startswith("authors' measurement mapping")
    assert rs["bitstring_order"].startswith("authors' measurement mapping")
    # Rasengan: original repeated-and-pruned circuit, authors' optimisation settings (not p = 1)
    assert "original Rasengan" in rs["circuit"]["sequence_type"] and "NOT the one-pass p = 1" in rs["circuit"]["sequence_type"]
    assert rs["simulation"]["optimisation"]["method"].startswith("authors' CobylaOptimizer")
    assert rv["all_checks_passed"] and rs["verification"]["all_checks_passed"]
    # Rasengan circuit resources: verification JSON is the source, cross-checked with the simulation JSON
    rc, rq, rf = rs["circuit"], rv["qubits"], rv["full_circuit"]
    assert (rq["logical_total"], rq["active"], rq["original_variables"], rq["slack_variables"], rq["ancillas"], rq["ancillas_active"]) == \
        (rc["n_qubits_declared"], rc["n_qubits_active"], rc["n_original_variables"], rc["n_slack_qubits"], rc["n_ancillas_declared"], rc["n_ancillas_active"])
    assert rf["logical_depth"] == rc["logical_depth"] and rf["count_ops"] == rc["gates"] and rf["multi_qubit_gates"] == rc["multi_qubit_gates"]
    assert rf["n_multi_qubit_gates"] == rc["n_multi_qubit_gates"] and rf["n_gates_logical"] == sum(rf["count_ops"].values())

    # Direct Penalty: derive from stored counts (not stored in its JSON)
    dp_distinct, dp_mean, dp_feas = valid_stats(problem, dp["simulation"]["counts"], "little_endian")
    assert dp_feas == dp["simulation"]["feasible_shots"]
    # XY-QAOA and Choco-Q: stored values, verified against stored counts
    checked = {}
    for label, block, order in ((XY, xy, "little_endian"), (CQ, cq, "authors"), (RS, rs, "authors")):
        distinct, mean, feas = valid_stats(problem, block["simulation"]["counts"], order)
        s = block["simulation"]
        assert feas == s["feasible_shots"] == shots - s["invalid_shots"], f"{name} {label}: feasible shots"
        assert distinct == s["distinct_valid_solutions"], f"{name} {label}: distinct valid solutions"
        assert abs(mean - s["mean_distance_valid_shots"]) < 1e-9, f"{name} {label}: mean valid distance"
        assert abs(s["feasible_rate"] - feas / shots) < 1e-12 and abs(s["optimal_rate"] - s["optimal_shots"] / shots) < 1e-12
        checked[label] = (distinct, mean)

    def rec(block, qubits, sim, distinct, mean, src, active=None):
        c = block["circuit"]
        if active is not None:
            assert qubits == c["n_original_variables"] + c["n_slack_qubits"] + c["n_ancillas_declared"]
        assert c["n_multi_qubit_gates"] == sum(c["multi_qubit_gates"].values())
        assert all(k in MULTI_Q for k in c["multi_qubit_gates"])
        assert all(k in GATE_LABEL for k in c["gates"]), f"unknown gate in {block['experiment']}: {list(c['gates'])}"
        return {"qubits": qubits, "qubits_active": qubits if active is None else active,
                "depth": c["logical_depth"], "multi": c["n_multi_qubit_gates"],
                "gates": dict(c["gates"]), "multi_gates": dict(c["multi_qubit_gates"]),
                "feasible_rate": 100 * sim["feasible_rate"], "feasible_shots": sim["feasible_shots"],
                "optimal_rate": 100 * sim["optimal_rate"], "optimal_shots": sim["optimal_shots"],
                "distinct": distinct, "mean_valid": mean, "best": sim["best_distance"], "src": src}

    return {"name": name, "constraint": dp["constraint_type"], "shots": shots, "classical": classical,
            DP: rec(dp, dp["hamiltonian"]["n_qubits"], dp["simulation"], dp_distinct, dp_mean, "derived from counts"),
            XY: rec(xy, xy["circuit"]["n_qubits"], xy["simulation"], *checked[XY], "stored, verified"),
            CQ: {**rec(cq, cq["circuit"]["n_qubits_declared"], cq["simulation"], *checked[CQ], "stored, verified",
                       active=cq["circuit"]["n_qubits_active"]),
                 "qubit_parts": {"data": cq["circuit"]["n_original_variables"], "slack": cq["circuit"]["n_slack_qubits"],
                                 "ancilla": cq["circuit"]["n_ancillas_declared"],
                                 "ancilla_used": cq["circuit"]["n_ancillas_active"]}},
            RS: {**rec(rs, rq["logical_total"], rs["simulation"], *checked[RS], "stored, verified", active=rq["active"]),
                 "qubit_parts": {"data": rq["original_variables"], "slack": rq["slack_variables"],
                                 "ancilla": rq["ancillas"], "ancilla_used": rq["ancillas_active"]},
                 "operators": rc["driver_operators"], "basis_vectors": rc["basis_vectors"]}}


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------


def _bars(ax, title: str, values: list[float], fmt, note: str, ylim_top=None) -> None:
    """One bar per method (Direct Penalty, XY-QAOA, Choco-Q) with exact value labels and a better-direction note."""
    x = np.arange(len(SERIES))
    for i, ((label, colour), v) in enumerate(zip(SERIES, values)):
        b = ax.bar(i, v, 0.6, color=colour, label=label)[0]
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), fmt(v))
    ax.set_xticks(x, TICKS)
    top = max(values) if max(values) > 0 else 1
    ax.set_ylim(0, ylim_top if ylim_top else top * 1.25)
    _bar_axes(ax, f"{title}   {note}", "")


def _grouped(ax, names, series, fmt, active=None) -> None:
    """series: [(label, colour, values)].  active: optional parallel list of active values; where an active
    value is below the declared value the bar is drawn hatched above the active height."""
    x = np.arange(len(names))
    k = len(series)
    w = 0.8 / k
    for s, (label, colour, vals) in enumerate(series):
        off = (s - (k - 1) / 2) * w
        act = active[s] if active else vals
        for xi, (v, a) in enumerate(zip(vals, act)):
            if a < v:
                ax.bar(x[xi] + off, a, w * 0.92, color=colour)
                ax.bar(x[xi] + off, v - a, w * 0.92, bottom=a, facecolor="white", edgecolor=colour, hatch="////", lw=0.8)
            else:
                ax.bar(x[xi] + off, v, w * 0.92, color=colour, label=label if xi == 0 else None)
            if v > 0:
                _label(ax, x[xi] + off, v, fmt(v) if a >= v else f"{fmt(v)}\n({fmt(a)} active)")
    ax.set_xticks(x, names)
    ax.set_ylim(0, max(max(v) for _, _, v in series) * 1.25)


C_SLACK = {CQ: "#8fdcc9", RS: "#c9a6dc"}              # lighter tints of the Choco-Q / Rasengan colours for slack qubits


def _qubit_panel(ax, names, data) -> None:
    """Qubits per method.  Direct Penalty / XY-QAOA: one solid bar.  Choco-Q / Rasengan: stacked
    parts data (solid) + slack (light tint) + ancilla (hatched), labelled e.g. '18 / 2 anc'."""
    x = np.arange(len(names))
    k = len(SERIES)
    w = 0.8 / k
    for s, (label, colour) in enumerate(SERIES):
        off = (s - (k - 1) / 2) * w
        for xi, d in enumerate(data):
            r = d[label]
            if "qubit_parts" not in r:
                ax.bar(x[xi] + off, r["qubits"], w * 0.92, color=colour)
                _label(ax, x[xi] + off, r["qubits"], f"{r['qubits']}")
                continue
            q = r["qubit_parts"]
            base = 0
            ax.bar(x[xi] + off, q["data"], w * 0.92, color=colour)
            base += q["data"]
            if q["slack"]:
                ax.bar(x[xi] + off, q["slack"], w * 0.92, bottom=base, color=C_SLACK[label])
                base += q["slack"]
            ax.bar(x[xi] + off, q["ancilla"], w * 0.92, bottom=base, facecolor="white", edgecolor=colour, hatch="////", lw=0.8)
            base += q["ancilla"]
            assert base == r["qubits"]
            parts = (f"{q['slack']} slk\n" if q["slack"] else "") + f"{q['ancilla']} anc"
            ax.annotate(f"{base}\n{parts}", (x[xi] + off, base), textcoords="offset points", xytext=(0, 3),
                        ha="center", va="bottom", fontsize=7.2, color=C_TEXT, linespacing=1.15)
    ax.set_xticks(x, names)
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.set_ylim(0, max(d[label]["qubits"] for d in data for label, _ in SERIES) * 1.5)


def fig_circuit_resources_all(data: list[dict], out: Path) -> Path:
    """All experiments in one figure, four resource metrics: each panel groups E1 / E2 / E3 with the four methods."""
    names = [f"{d['name']}\n{d['constraint'].replace(' ', chr(10))}" for d in data]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), facecolor="white")
    axes = axes.ravel()
    fig.suptitle("E1 · E2 · E3  —  circuit resources (logical circuits, untranspiled)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    fig.text(0.5, 0.945, P_NOTE, ha="center", va="center", fontsize=FS_TICK + 0.5, color=C_TEXT2)
    panels = [("Qubits (Choco-Q, Rasengan: data + slack + ancilla)", None),
              ("Logical depth (untranspiled)", lambda r: r["depth"]),
              ("Multi-qubit gates (logical)", lambda r: r["multi"]),
              ("Total gates (logical)", lambda r: sum(r["gates"].values()))]
    for i, (ax, (title, get)) in enumerate(zip(axes, panels)):
        if get is None:
            _qubit_panel(ax, names, data)
        else:
            _grouped(ax, names, [(label, colour, [get(d[label]) for d in data]) for label, colour in SERIES],
                     lambda v: f"{int(v)}")
        _bar_axes(ax, title, "")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    used = ";  ".join(f"{label} " + ", ".join(f"{d['name']} {d[label]['qubit_parts']['ancilla_used']} of {d[label]['qubit_parts']['ancilla']}"
                                             for d in data) for label in (CQ, RS))
    ops = ", ".join(f"{d['name']} {d[RS]['operators']}" for d in data)
    axes[0].text(0, -0.3, f"ancillas = helper qubits of the authors' multi-controlled gates; touched by a gate: {used}\n"
                          f"Rasengan driver operators after the authors' pruning: {ops}  (one parameter each; no cost layer)",
                 transform=axes[0].transAxes, fontsize=FS_TICK - 1.5, color=C_TEXT2, ha="left", va="top", linespacing=1.5)
    handles = [Patch(color=colour, label=label) for label, colour in SERIES]
    handles.append(Patch(color=C_SLACK[CQ], label="slack qubits (E3 inequality; light tint)"))
    handles.append(Patch(facecolor="white", edgecolor=C_TEXT2, hatch="////", label="ancilla qubits (hatched)"))
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=6,
               bbox_to_anchor=(0.5, 0.925))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.08, wspace=0.22, hspace=0.55)
    path = out / "circuit_resources_all.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def fig_ideal_results(d: dict, out: Path) -> Path:
    name, shots = d["name"], d["shots"]
    fig, (a, m) = plt.subplots(1, 2, figsize=(12.5, 5.2), facecolor="white")
    fig.suptitle(f"{name} · {d['constraint']}  —  ideal simulation results ({shots} shots, Aer without noise)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    fig.text(0.5, 0.915, P_NOTE, ha="center", va="center", fontsize=FS_TICK + 0.5, color=C_TEXT2)
    vals = lambda key: [d[label][key] for label, _ in SERIES]
    _bars(a, "1. Feasible-shot rate (%)", vals("feasible_rate"), lambda v: f"{v:.2f} %", "(higher is better)", ylim_top=118)
    _bars(m, "2. Mean distance of valid shots (km)", vals("mean_valid"), lambda v: f"{v:.2f}", "(lower is better)")
    m.axhline(d["classical"], color=C_TEXT, ls="--", lw=1.4, zorder=3)
    m.legend(handles=[Line2D([], [], color=C_TEXT, ls="--", lw=1.4, label=f"classical optimum {d['classical']} km")],
             frameon=False, fontsize=FS_TICK, loc="upper left")
    best = ",  ".join(f"{label} {d[label]['best']} km" for label, _ in SERIES)
    fig.text(0.5, 0.012, f"Classical optimum (brute force): {d['classical']} km   ·   best measured valid distance: {best}\n"
             f"feasibility = original constraints of generate_problem.py"
             + ("  (Choco-Q, Rasengan: slack bits ignored, original inequality only)" if name == "E3" else ""),
             fontsize=8.5, color=C_TEXT2, ha="center", va="bottom", linespacing=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 0.9), w_pad=3.0)
    path = out / f"{name}_ideal_results.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def fig_ideal_results_all(data: list[dict], out: Path) -> Path:
    """All experiments in one figure, two metrics: each panel groups E1 / E2 / E3 with the four methods."""
    shots = data[0]["shots"]
    assert all(d["shots"] == shots for d in data)
    names = [f"{d['name']}\n{d['constraint']}" for d in data]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), facecolor="white")
    fig.suptitle(f"E1 · E2 · E3  —  ideal simulation results ({shots} shots, Aer without noise)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    fig.text(0.5, 0.925, P_NOTE, ha="center", va="center", fontsize=FS_TICK + 0.5, color=C_TEXT2)
    panels = [("1. Feasible-Shot Rate (%)   ↑", "percentage of shots that satisfy the constraints", "feasible_rate",
               lambda v: f"{round(v, 1):g}", f"feasible shots / {shots} shots  (%)"),
              ("2. Expected Solution Quality (km)   ↓", "average travel distance of valid shots", "mean_valid",
               lambda v: f"{v:.1f}", "mean distance of valid shots  (km)")]
    for ax, (title, desc, key, fmt, ylabel) in zip(axes, panels):
        _grouped(ax, names, [(label, colour, [d[label][key] for d in data]) for label, colour in SERIES], fmt)
        _bar_axes(ax, title, ylabel)
        if key == "feasible_rate":
            ax.set_ylim(0, 112)
            ax.set_yticks(range(0, 101, 20))
        ax.set_title(title, fontsize=FS_LABEL, fontweight="bold", color=C_TEXT, loc="left", pad=34)
        ax.text(0, 1.08, desc, transform=ax.transAxes, fontsize=FS_TICK - 0.5, color=C_TEXT2, ha="left", va="bottom")
    # panel 2: dashed marker at the classical optimum of each experiment
    for i, d in enumerate(data):
        axes[1].hlines(d["classical"], i - 0.42, i + 0.42, colors=C_TEXT, linestyles="--", lw=1.4, zorder=3)
    handles = [Patch(color=colour, label=label) for label, colour in SERIES]
    handles.append(Line2D([], [], color=C_TEXT, ls="--", lw=1.4, label="classical optimum (brute force)"))
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 0.895))
    axes[1].text(0.5, -0.24, "classical optimum (brute force): "
                 + ",  ".join(f"{d['name']} {d['classical']} km" for d in data),
                 transform=axes[1].transAxes, fontsize=8.5, color=C_TEXT2, ha="center", va="top")
    axes[0].text(0.5, -0.24, "feasibility = original constraints of generate_problem.py (Choco-Q, Rasengan E3: slack bits ignored)",
                 transform=axes[0].transAxes, fontsize=8.5, color=C_TEXT2, ha="center", va="top")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.68, bottom=0.2, wspace=0.24)
    path = out / "ideal_results_all.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def summary_table(data: list[dict]) -> None:
    print("\nValues used in the figures (all from the saved JSONs; nothing re-run)")
    hdr = f"{'exp':<4} {'method':<20} {'qubits':>6} {'active':>6} {'depth':>6} {'multi':>6} {'feas%':>7} {'opt%':>7} " \
          f"{'distinct':>8} {'meanValid':>9} {'best':>5} {'classical':>9}  gates"
    print(hdr)
    print("-" * len(hdr))
    for d in data:
        for label, _ in SERIES:
            r = d[label]
            gates = ", ".join(f"{GATE_LABEL[k]} {v}" for k, v in r["gates"].items())
            print(f"{d['name']:<4} {label:<20} {r['qubits']:>6} {r['qubits_active']:>6} {r['depth']:>6} {r['multi']:>6} "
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
