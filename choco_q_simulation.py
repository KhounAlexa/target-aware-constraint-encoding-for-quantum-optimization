"""Choco-Q ideal QAOA simulation (p = 1) for E1, E2 and E3.

Runs the Choco-Q circuits constructed and verified in `choco_q_circuit.py` (authors'
original implementation: X gates on the feasible state, obj_compnt cost layer,
commute_compnt driver layer with 2 ancillas, measure x_i -> c_{n-1-i}) on the ideal
Aer simulator and compares them with the direct penalty QAOA and the XY-QAOA.

Pipeline (same procedure as direct_penalty_qaoa.py / xy_qaoa_simulation.py)
    1. rebuild the verified circuits with `choco_q_circuit.py`; check gate counts /
       depth against choco_q/verification/choco_q_circuit_verification.json
    2. optimise (gamma, beta) on exact statevector expectations of the OBJECTIVE
       Hamiltonian H_O = f (same grid + COBYLA routine as the other methods,
       `optimise_angles` of qaoa_optimizer.py); Choco-Q has no penalty term, the
       constraints are carried by the authors' driver, which is left unchanged
    3. sample 5000 shots on AerSimulator (ideal, seed 42) at the optimised angles
    4. evaluate every shot with the ORIGINAL constraints of generate_problem.py:
       feasible / optimal shots, invalid shots, best valid distance, distinct valid
       solutions, mean distance of valid shots.  For E3 the original inequality
       x1 + 2x2 + 3x3 + 2x4 >= 4 and the expanded slack equality A.x = b (8 qubits)
       are checked separately.
    5. verification: decoding (beta = 0 returns the feasible state), Aer vs exact
       statevector, sampled frequencies vs exact probabilities, ancilla leakage, and
       the sampled states against the driver-reachability analysis of
       choco_q_constraint_support.py (every measured state must be BFS-reachable
       from the initial state; E1: optimum unreachable -> no optimal shots expected)
    6. compare with direct_penalty/simulation/direct_penalty_qaoa_results.json and
       xy_qaoa/simulation/xy_qaoa_results.json (same original-constraint rule)
    7. figures in choco_q/simulation/ (same style as the other methods) and
       choco_q/simulation/choco_q_results.json (angles, verification, all counts)

Depth numbers are LOGICAL (ideal circuit, no transpilation).  Qubit counts are
reported twice: declared (data + 2 ancillas) and active (touched by a gate).

Run:
    python choco_q_simulation.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from choco_q_circuit import OUT_JSON as VERIFICATION_JSON_PATH
from choco_q_circuit import SKIP, assemble, build_layers, model_data, objective_values, touched
from choco_q_constraint_support import analyse, load_chocoq
from generate_problem import DEPOT, NODES
from plot_style import C_1, C_2, C_3, C_TEXT, FS_TICK, FS_TITLE, _bar_axes, _label
from qaoa_optimizer import optimise_angles
from visualize_problem import _draw_nodes, _draw_route, _style_panel
from xy_constraint_support import PROBLEMS

warnings.filterwarnings("ignore")      # qiskit deprecation of mcx(mode='recursion') used by the authors

SHOTS = 5000
SEED = 42
CIRCUIT_JSON = VERIFICATION_JSON_PATH
SUPPORT_JSON = Path("choco_q/verification/choco_q_constraint_support.json")
DIRECT_RESULTS = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
XY_RESULTS = Path("xy_qaoa/simulation/xy_qaoa_results.json")
MULTI_Q = ("cx", "cp", "ccx")          # multi-qubit gates emitted by the authors' components


# ---------------------------------------------------------------------------
# 1. circuits (rebuilt from choco_q_circuit.py, checked against the verification JSON)
# ---------------------------------------------------------------------------


def build(name: str, cq, cc, record: dict):
    md = model_data(name, cq)
    gamma, beta = Parameter("γ"), Parameter("β")
    layers = build_layers(md, cc, gamma, beta)
    qc = assemble(md, layers, barriers=False)
    ops = {k: int(v) for k, v in qc.count_ops().items()}
    gates = {k: v for k, v in ops.items() if k not in SKIP}
    active = touched(qc)
    stats = {
        "p": 1,
        "mixer": "Choco-Q driver (authors' commute_compnt, one term per null-space vector, mcx mode 'constant')",
        "n_driver_terms": len(md["terms"]),
        "initial_state": "".join(map(str, md["feasible"])) + " (authors' get_feasible_solution, X gates)",
        "n_qubits_declared": qc.num_qubits,
        "n_qubits_active": len(active),
        "n_data_qubits": md["n"], "n_original_variables": md["n_orig"], "n_slack_qubits": md["n_slack"],
        "n_ancillas_declared": 2, "n_ancillas_active": len([q for q in active if q >= md["n"]]),
        "logical_depth": qc.depth(),
        "logical_depth_gates_only": qc.depth(lambda inst: inst.operation.name not in SKIP),
        "gates": gates,
        "multi_qubit_gates": {k: v for k, v in gates.items() if k in MULTI_Q},
        "n_multi_qubit_gates": int(sum(v for k, v in gates.items() if k in MULTI_Q)),
        "depth_note": "logical (ideal, untranspiled) depth; compiled hardware depth not computed",
    }
    rc = record["full_circuit"]
    assert stats["logical_depth_gates_only"] == rc["depth_logical"] and stats["gates"] == rc["count_ops"], \
        f"{name}: rebuilt circuit differs from {CIRCUIT_JSON}"
    assert record["all_checks_passed"], f"{name}: circuit verification did not pass"
    return md, qc, gamma, beta, stats


# ---------------------------------------------------------------------------
# 2-4. optimisation, sampling, evaluation
# ---------------------------------------------------------------------------


def classical_table(name: str, md: dict):
    """Per data basis state (bit q of the index = x_q): objective, original feasibility, slack equality."""
    problem, n, n_orig, A = md["problem"], md["n"], md["n_orig"], md["A"]
    dim = 2 ** n
    bitmat = ((np.arange(dim)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    f_all = objective_values(name, n)
    valid = np.array([problem.is_feasible(tuple(row[:n_orig])) for row in bitmat])
    eq = np.all(bitmat @ A[:, :-1].T == A[:, -1], axis=1) if len(A) else np.ones(dim, bool)
    return bitmat, f_all, valid, eq


def decode(bitstr: str, n: int) -> tuple[int, ...]:
    """Authors' mapping x_i -> c_{n-1-i}: the measured string reads x_0 x_1 ... x_{n-1} left to right."""
    assert len(bitstr) == n
    return tuple(int(ch) for ch in bitstr)


def simulate(name: str, md: dict, qc, gamma, beta, bitmat, f_all, valid, eq, reach: np.ndarray) -> dict:
    problem, n, n_orig = md["problem"], md["n"], md["n_orig"]
    dim = 2 ** n
    classical_opt = problem.brute_force()["optimal_distance"]
    optimal_states = valid & np.isclose(f_all, f_all[valid].min())

    # energies over all 2^(n+2) basis states: ancillas are the two highest qubits (index = anc * 2^n + data)
    energies = np.tile(f_all, 4)
    rng = np.random.default_rng(SEED)
    g, b, expect = optimise_angles(qc, gamma, beta, energies, rng)

    # exact statevector at the optimised angles
    bound = qc.assign_parameters({gamma: g, beta: b})
    sv = bound.copy()
    sv.remove_final_measurements()
    probs_full = np.abs(Statevector(sv).data) ** 2
    anc_leak = float(probs_full[dim:].sum())
    probs = probs_full[:dim] + probs_full[dim:2 * dim] + probs_full[2 * dim:3 * dim] + probs_full[3 * dim:]
    support = np.flatnonzero(probs > 1e-12)
    exact = {
        "expectation_objective": float(probs @ f_all),
        "probability_ancillas_not_00": anc_leak,
        "probability_valid": float(probs[valid].sum()),
        "probability_optimal": float(probs[optimal_states].sum()),
        "probability_invalid": float(probs[~valid].sum()),
        "probability_slack_equality": float(probs[eq].sum()),
        "expected_objective_on_invalid": (float(probs[~valid] @ f_all[~valid] / probs[~valid].sum())
                                          if probs[~valid].sum() > 1e-12 else None),
        "support_size": int(len(support)),
        "support_within_bfs_reachable_set": bool(np.all(reach[support])),
        "support_valid_assignments": int(len({tuple(bitmat[i, :n_orig]) for i in support if valid[i]})),
    }

    sim = AerSimulator(seed_simulator=SEED)
    # Aer runs the authors' gates (x, h, rz, cx, cp, ccx) natively; its statevector must equal the exact one
    sv_aer = sv.copy()
    sv_aer.save_statevector()
    probs_aer = np.abs(np.asarray(AerSimulator(method="statevector").run(sv_aer).result().get_statevector())) ** 2
    exact["max_probability_error_aer_vs_statevector"] = float(np.abs(probs_aer - probs_full).max())
    counts = sim.run(bound, shots=SHOTS).result().get_counts()

    # decoding check: beta = 0 must return the authors' feasible state deterministically
    c0 = sim.run(qc.assign_parameters({gamma: g, beta: 0.0}), shots=200).result().get_counts()
    decoding_ok = list(c0) == ["".join(map(str, md["feasible"]))] and decode(next(iter(c0)), n) == tuple(md["feasible"])

    feasible = optimal = slack_eq = both = 0
    best_dist, best_x, best_route, best_shots = None, None, None, 0
    f_sum = valid_dist_sum = 0.0
    valid_solutions: dict[str, dict] = {}
    invalid_states: dict[str, dict] = {}
    sampled_idx = set()
    for bitstr, c in counts.items():
        x = decode(bitstr, n)
        idx = sum(v << k for k, v in enumerate(x))
        sampled_idx.add(idx)
        f_sum += c * f_all[idx]
        xo = x[:n_orig]
        if eq[idx]:
            slack_eq += c
        if problem.is_feasible(xo):
            feasible += c
            both += c if eq[idx] else 0
            d, route = problem.evaluate(xo)
            valid_dist_sum += c * d
            key = "".join(map(str, xo))
            if key in valid_solutions:
                valid_solutions[key]["shots"] += c
                valid_solutions[key]["full_states"][bitstr] = c
            else:
                valid_solutions[key] = {"x": list(xo), "distance": d, "shots": c, "full_states": {bitstr: c},
                                        "route": [NODES[i] for i in (DEPOT, *route, DEPOT)]}
            if d == classical_opt:
                optimal += c
            if best_dist is None or d < best_dist:
                best_dist, best_x, best_route, best_shots = d, xo, route, c
            elif d == best_dist:
                best_shots += c
        else:
            invalid_states[bitstr] = {"x_original": list(xo), "slack": list(x[n_orig:]), "shots": c,
                                      "slack_equality_holds": bool(eq[idx]),
                                      "weighted_sum": int(sum(w * v for w, v in zip((1, 2, 3, 2), xo))) if name == "E3" else None}
    invalid = SHOTS - feasible
    ranked = sorted(valid_solutions.values(), key=lambda s: (s["distance"], -s["shots"]))
    sampled = np.array(sorted(sampled_idx))
    # sampled frequencies vs exact probabilities (all 2^n data states)
    freq = np.zeros(dim)
    for bitstr, c in counts.items():
        freq[sum(v << k for k, v in enumerate(decode(bitstr, n)))] = c / SHOTS
    r = {
        "gamma": g, "beta": b, "expectation": expect,
        "optimisation_target": "objective Hamiltonian H_O = f only (no penalty; constraints carried by the authors' driver)",
        "optimiser": "coarse (γ, β) grid + COBYLA on exact statevector <H_O> (optimise_angles of qaoa_optimizer.py)",
        "exact_statevector_at_optimum": exact,
        "shots": SHOTS, "seed": SEED, "simulator": "qiskit_aer AerSimulator, ideal (no noise)",
        "decoding_check_beta0_returns_feasible_state": bool(decoding_ok),
        "max_abs_frequency_error_vs_exact": float(np.abs(freq - probs).max()),
        "distinct_bitstrings": len(counts),
        "feasibility_rule": "original constraints of generate_problem.py (slack bits ignored)",
        "feasible_shots": feasible, "feasible_rate": feasible / SHOTS,
        "invalid_shots": invalid, "invalid_rate": invalid / SHOTS,
        "optimal_shots": optimal, "optimal_rate": optimal / SHOTS,
        "mean_objective_all_shots": f_sum / SHOTS,
        "mean_distance_valid_shots": (valid_dist_sum / feasible) if feasible else None,
        "distinct_valid_solutions": len(valid_solutions),
        "valid_solutions": ranked,
        "invalid_states": invalid_states,
        "best_distance": best_dist, "best_x": list(best_x) if best_x else None,
        "best_route": list(best_route) if best_route else [],
        "best_route_names": [NODES[i] for i in (DEPOT, *best_route, DEPOT)] if best_route else [],
        "best_route_shots": best_shots,
        "classical_optimum": classical_opt,
        "reachability_check": {
            "source": str(SUPPORT_JSON),
            "sampled_states": int(len(sampled)),
            "all_sampled_states_bfs_reachable": bool(np.all(reach[sampled])),
            "bfs_reachable_states": int(reach.sum()),
            "bfs_reachable_valid_assignments": int(len({tuple(bitmat[i, :n_orig]) for i in np.flatnonzero(reach & valid)})),
            "sampled_valid_assignments": len(valid_solutions),
        },
        "counts": counts,
    }
    if md["n_slack"]:
        r["slack_equality"] = {
            "constraint": "A.x = b on the 8 data qubits (4 original + 4 unary slack), as expanded by the authors' model",
            "shots_slack_equality": slack_eq, "rate_slack_equality": slack_eq / SHOTS,
            "shots_original_inequality": feasible, "rate_original_inequality": feasible / SHOTS,
            "shots_both": both, "shots_inequality_only": feasible - both, "shots_equality_only": slack_eq - both,
            "shots_neither": SHOTS - feasible - slack_eq + both,
            "note": "the original inequality is judged on x1..x4 only; the expanded equality additionally fixes the slack bits",
        }
    return r


# ---------------------------------------------------------------------------
# 5. baselines (same original-constraint feasibility rule)
# ---------------------------------------------------------------------------


def _row(qubits, depth, gates, multi, s) -> dict:
    return {"qubits": qubits, "logical_depth": depth, "n_gates": int(sum(gates.values())),
            "n_multi_qubit_gates": int(multi), "shots": s["shots"],
            "feasible_shots": s["feasible_shots"], "feasible_rate": s["feasible_rate"],
            "optimal_shots": s["optimal_shots"], "best_distance": s["best_distance"],
            "classical_optimum": s["classical_optimum"]}


def direct_row(rec: dict) -> dict:
    c = rec["circuit"]
    gates = {k: v for k, v in c["gates"].items() if k not in SKIP}
    return _row(rec["hamiltonian"]["n_qubits"], c["logical_depth"], gates, c["n_multi_qubit_gates"], rec["simulation"])


def xy_row(rec: dict) -> dict:
    c = rec["circuit"]
    return _row(c["n_qubits"], c["logical_depth"], c["gates"], c["n_multi_qubit_gates"], rec["simulation"])


# ---------------------------------------------------------------------------
# 6. figures (same style as the other result figures)
# ---------------------------------------------------------------------------

SERIES = [("Choco-Q", C_3), ("XY-QAOA", C_1), ("Direct penalty QAOA", C_2)]
KEYS = ("choco_q", "xy_qaoa", "direct_penalty_qaoa")


def _grouped(ax, names, series, fmt, ylim_top=None):
    x = np.arange(len(names))
    k = len(series)
    w = 0.8 / k
    bars = []
    for s, (label, colour, vals) in enumerate(series):
        off = (s - (k - 1) / 2) * w
        bars += list(ax.bar(x + off, vals, w * 0.92, color=colour, label=label))
    for b in bars:
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), fmt(b.get_height()))
    ax.set_xticks(x, names)
    top = max(max(v) for _, _, v in series)
    ax.set_ylim(0, ylim_top if ylim_top else top * 1.22)


def fig_feasible_rate(res, out: Path) -> Path:
    names = list(res)
    series = [(label, colour, [100 * res[n]["comparison"][key]["feasible_rate"] for n in names])
              for (label, colour), key in zip(SERIES, KEYS)]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), facecolor="white")
    _grouped(ax, names, series, lambda v: f"{v:.1f} %", ylim_top=135)
    ax.set_xticks(np.arange(len(names)), [f"{n}\n{res[n]['constraint_type']}" for n in names])
    ax.set_yticks(range(0, 101, 20))
    _bar_axes(ax, f"Feasible-shot rate (p = 1, {SHOTS} shots, original constraints)", "share of shots (%)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper center", ncol=3)
    fig.tight_layout()
    path = out / "qaoa_feasible_rate.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_circuit_resources(res, out: Path) -> Path:
    names = list(res)
    metrics = [("Qubits (declared)", "qubits"), ("Multi-qubit gates", "n_multi_qubit_gates"),
               ("Logical depth", "logical_depth")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), facecolor="white")
    for ax, (title, field) in zip(axes, metrics):
        series = [(label, colour, [res[n]["comparison"][key][field] for n in names])
                  for (label, colour), key in zip(SERIES, KEYS)]
        _grouped(ax, names, series, lambda v: f"{int(v)}")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        _bar_axes(ax, title, "")
    axes[0].legend(frameon=False, fontsize=FS_TICK - 1, loc="upper right")
    active = ", ".join(f"{n} {res[n]['circuit']['n_qubits_active']}" for n in names)
    axes[0].text(0.5, -0.2, f"Choco-Q active qubits: {active}\n(declared = data + 2 ancillas)",
                 transform=axes[0].transAxes, fontsize=FS_TICK - 1.5, color="#666666", ha="center", va="top")
    fig.suptitle("QAOA circuit resources (p = 1, logical circuits, no transpilation)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = out / "qaoa_circuit_resources.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_best_routes(res, out: Path) -> Path:
    names = list(res)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4), facecolor="white")
    for ax, n in zip(axes, names):
        sim = res[n]["simulation"]
        route = tuple(sim["best_route"])
        visited = set(route) if n != "E1" else None
        _draw_route(ax, route)
        _draw_nodes(ax, visited=visited)
        caption = (f"{' → '.join(sim['best_route_names'])}\n"
                   f"{sim['best_distance']} km  ·  {sim['best_route_shots']} of {sim['shots']} shots"
                   + (f"  ·  classical optimum {sim['classical_optimum']} km"
                      if sim["best_distance"] != sim["classical_optimum"] else ""))
        _style_panel(ax, f"{n}: best measured route", caption, C_TEXT)
    fig.suptitle("Best route measured by Choco-Q (p = 1)", fontsize=FS_TITLE, fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout()
    path = out / "qaoa_best_routes.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_distance_comparison(res, out: Path) -> Path:
    names = list(res)
    series = [("Classical optimum (brute force)", "#9c9c9c",
               [res[n]["simulation"]["classical_optimum"] for n in names])]
    series += [(f"Best measured ({label})", colour, [res[n]["comparison"][key]["best_distance"] for n in names])
               for (label, colour), key in zip(SERIES, KEYS)]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), facecolor="white")
    _grouped(ax, names, series, lambda v: f"{v:g}")
    ax.set_xticks(np.arange(len(names)), [f"{n}\n{res[n]['constraint_type']}" for n in names])
    _bar_axes(ax, "Classical optimum vs. best measured valid distance (km)", "distance (km)")
    ax.legend(frameon=False, fontsize=FS_TICK - 1, loc="upper right", ncol=2)
    ax.set_ylim(0, max(max(v) for _, _, v in series) * 1.35)
    fig.tight_layout()
    path = out / "qaoa_distance_comparison.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Choco-Q ideal simulation (p = 1) for E1-E3.")
    parser.add_argument("--figures", type=Path, default=Path("choco_q/simulation"))
    parser.add_argument("--results", type=Path, default=Path("choco_q/simulation/choco_q_results.json"))
    parser.add_argument("--only", nargs="*", default=None, help="subset of experiments (default: all)")
    parser.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved results JSON")
    args = parser.parse_args()
    if args.figures_only:
        results = json.loads(args.results.read_text())
        for fn in (fig_feasible_rate, fig_circuit_resources, fig_best_routes, fig_distance_comparison):
            print(f"    {fn(results, args.figures)}")
        return
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)

    records = json.loads(CIRCUIT_JSON.read_text())
    support = json.loads(SUPPORT_JSON.read_text())
    assert DIRECT_RESULTS.exists() and XY_RESULTS.exists(), "baseline results not found"
    direct = json.loads(DIRECT_RESULTS.read_text())
    xy = json.loads(XY_RESULTS.read_text())
    cq = load_chocoq()
    cc = importlib.import_module("chocoq.solvers.qiskit.circuit.circuit_components")

    results: dict[str, dict] = json.loads(args.results.read_text()) if (args.only and args.results.exists()) else {}
    for name in args.only or ("E1", "E2", "E3"):
        problem = PROBLEMS[name]
        rec, sup = records[name], support[name]
        print(f"{'=' * 72}\n{name} — {problem.constraint_type}  [Choco-Q driver support: {sup['classification']} / "
              f"{sup['figure_classification_label']}]\n{'=' * 72}")
        md, qc, gamma, beta, st = build(name, cq, cc, rec)
        print(f"Circuit (from choco_q_circuit.py, matches {CIRCUIT_JSON.name}): {st['n_qubits_declared']} qubits declared "
              f"({st['n_data_qubits']} data + 2 ancillas), {st['n_qubits_active']} active, p = 1, "
              f"{st['n_driver_terms']} driver terms, initial state {md['feasible']}")
        print(f"    logical depth {st['logical_depth']} ({st['logical_depth_gates_only']} gates only), gates: "
              + ", ".join(f"{k}={v}" for k, v in st["gates"].items()) + f"  -> multi-qubit {st['n_multi_qubit_gates']}")

        bitmat, f_all, valid, eq = classical_table(name, md)
        reach = analyse(name, cq)["_reach"]
        assert int(reach.sum()) == sup["reachability"]["states_reachable"], "reachability differs from stored JSON"
        r = simulate(name, md, qc, gamma, beta, bitmat, f_all, valid, eq, reach)
        ex = r["exact_statevector_at_optimum"]
        ones = [problem.var_names[k] for k, v in enumerate(r["best_x"]) if v] if r["best_x"] else []
        print(f"Optimisation (exact statevector <H_O>, objective only): γ = {r['gamma']:.5f}, β = {r['beta']:.5f}, "
              f"<f> = {r['expectation']:.3f}")
        print(f"    exact at optimum: P(valid) = {ex['probability_valid']:.4f}, P(optimal) = {ex['probability_optimal']:.4f}, "
              f"P(anc != 00) = {ex['probability_ancillas_not_00']:.1e}, support {ex['support_size']} states "
              f"(within BFS-reachable set: {ex['support_within_bfs_reachable_set']}), "
              f"Aer vs statevector error = {ex['max_probability_error_aer_vs_statevector']:.1e}")
        print(f"Ideal simulation  ({SHOTS} shots, Aer, seed {SEED});  decoding check (β = 0 -> feasible state): "
              f"{r['decoding_check_beta0_returns_feasible_state']};  max |freq - prob| = {r['max_abs_frequency_error_vs_exact']:.4f}")
        print(f"    distinct bitstrings        : {r['distinct_bitstrings']}")
        print(f"    feasible shots (original)  : {r['feasible_shots']} / {SHOTS}  ({100 * r['feasible_rate']:.2f} %)")
        print(f"    invalid shots              : {r['invalid_shots']} / {SHOTS}  ({100 * r['invalid_rate']:.2f} %)")
        print(f"    optimal shots              : {r['optimal_shots']} / {SHOTS}  ({100 * r['optimal_rate']:.2f} %)")
        print(f"    distinct valid solutions   : {r['distinct_valid_solutions']}")
        mv = r["mean_distance_valid_shots"]
        print(f"    mean distance, valid shots : {mv:.2f} km" if mv is not None else "    mean distance, valid shots : n/a")
        print(f"    mean objective, all shots  : {r['mean_objective_all_shots']:.2f}")
        print(f"    best valid distance        : {r['best_distance']} km  (classical optimum {r['classical_optimum']} km)"
              f"  -> {', '.join(ones)} = 1,  route {' -> '.join(r['best_route_names'])}")
        rc = r["reachability_check"]
        print(f"    reachability               : all sampled states BFS-reachable: {rc['all_sampled_states_bfs_reachable']}; "
              f"sampled valid assignments {rc['sampled_valid_assignments']} of {rc['bfs_reachable_valid_assignments']} reachable")
        if "slack_equality" in r:
            se = r["slack_equality"]
            print(f"    E3 original inequality     : {se['shots_original_inequality']} shots;  expanded slack equality A.x = b: "
                  f"{se['shots_slack_equality']} shots;  both {se['shots_both']}, inequality only {se['shots_inequality_only']}, "
                  f"equality only {se['shots_equality_only']}, neither {se['shots_neither']}")
        print()

        results[name] = {
            "experiment": name,
            "constraint_type": problem.constraint_type,
            "chocoq_support_classification": sup["classification"],
            "chocoq_support_label": sup["figure_classification_label"],
            "encoding": "Choco-Q (authors' implementation): equality constraints A.x = b, inequality via unary slack bits, "
                        "constraint-preserving driver from null-space vectors; objective-only cost layer; no penalty, no QUBO",
            "circuit": st,
            "verification": {"source": str(CIRCUIT_JSON), "all_checks_passed": rec["all_checks_passed"],
                             "cost_layer_max_phase_error": rec["cost_layer"]["max_phase_error_vs_exp(-i gamma f(x))"],
                             "driver_all_terms_ok": rec["driver_layer"]["all_terms_ok"],
                             "issues": rec["issues"]},
            "simulation": r,
            "comparison": {
                "feasibility_rule": "original constraints of generate_problem.py for all methods",
                "choco_q": {**_row(st["n_qubits_declared"], st["logical_depth"], st["gates"], st["n_multi_qubit_gates"], r),
                            "qubits_active": st["n_qubits_active"]},
                "xy_qaoa": {"source": str(XY_RESULTS), **xy_row(xy[name])},
                "direct_penalty_qaoa": {"source": str(DIRECT_RESULTS), **direct_row(direct[name])},
            },
            "bitstring_order": "authors' measurement mapping x_i -> c_{n-1-i}: the LEFTMOST character is x_0 = "
                               + problem.var_names[0] + " (data qubits only; slack bits follow the original variables)",
        }

    results = {k: results[k] for k in ("E1", "E2", "E3") if k in results}
    print("Figures")
    for fn in (fig_feasible_rate, fig_circuit_resources, fig_best_routes, fig_distance_comparison):
        print(f"    {fn(results, args.figures)}")
    args.results.write_text(json.dumps(results, indent=2,
                                       default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
    print(f"Saved results     : {args.results}\n")

    hdr = (f"{'Exp':<4} {'Qubits':>6} {'Active':>6} {'Depth':>6} {'Gates':>6} {'Multi-q':>7} {'Feasible':>9} {'Rate %':>7} "
           f"{'Invalid':>8} {'Optimal':>8} {'Best km':>8} {'Opt km':>7} {'#valid sol':>10} {'Mean km':>8}")
    print("Choco-Q (p = 1, 5000 shots, seed 42, original-constraint feasibility)")
    print(hdr)
    print("-" * len(hdr))
    for name, rr in results.items():
        st, s = rr["circuit"], rr["simulation"]
        print(f"{name:<4} {st['n_qubits_declared']:>6} {st['n_qubits_active']:>6} {st['logical_depth']:>6} "
              f"{sum(st['gates'].values()):>6} {st['n_multi_qubit_gates']:>7} {s['feasible_shots']:>9} "
              f"{100 * s['feasible_rate']:>7.2f} {s['invalid_shots']:>8} {s['optimal_shots']:>8} {s['best_distance']:>8} "
              f"{s['classical_optimum']:>7} {s['distinct_valid_solutions']:>10} {s['mean_distance_valid_shots']:>8.2f}")
    print("(depth = logical, untranspiled; qubits = declared incl. 2 ancillas, active = touched by a gate)\n")

    print("Comparison (feasible shots / 5000 with original constraints; optimal shots; best valid km)")
    hdr = f"{'Exp':<4} {'Method':<22} {'Qubits':>6} {'Depth':>6} {'Multi-q':>7} {'Feasible':>9} {'Rate %':>7} {'Optimal':>8} {'Best km':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, rr in results.items():
        for key, label in zip(KEYS, [s[0] for s in SERIES]):
            c = rr["comparison"][key]
            print(f"{name:<4} {label:<22} {c['qubits']:>6} {c['logical_depth']:>6} {c['n_multi_qubit_gates']:>7} "
                  f"{c['feasible_shots']:>9} {100 * c['feasible_rate']:>7.2f} {c['optimal_shots']:>8} {c['best_distance']:>8}")


if __name__ == "__main__":
    main()
