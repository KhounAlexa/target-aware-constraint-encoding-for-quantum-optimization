#!/usr/bin/env python3
"""Rasengan ideal simulation for E1, E2 and E3 — ORIGINAL repeated-and-pruned circuits.

Runs the circuits constructed and verified in `rasengan_circuit.py` (authors' RasenganCircuit
on the pruned operator list: E1 V9 V1 V2 V3 V4, E2 V2 V3 V1 V2, E3 V1..V7 x 3; X gates on the
feasible state, one driver_component with its own parameter per operator, no cost layer,
measure x_i -> c_{n-1-i}) on the ideal Aer simulator.  These are NOT the one-pass p = 1
circuits of our adaptation.

Pipeline (same protocol as choco_q_simulation.py)
    1. rebuild the verified circuits; check depth / gate counts / operator sequence against
       rasengan/verification/rasengan_circuit_verification.json
    2. optimise the K independent operator parameters on the EXACT statevector expectation
       of the ORIGINAL distance objective f (generate_problem.py objective; no penalty).
       Deterministic multistart COBYLA (fixed starts + seeded random starts, seed 42); the
       exact state is the ordered product of the transition operators, which rasengan_circuit.py
       verified to equal the circuit state vector (re-checked here at the optimum).
       The authors' own optimiser (COBYLA, 50 iterations, unseeded random start, sampled
       expectation of objective + 32767 * sum (A.x - b)^2) is documented in the JSON and the
       value of their penalised objective at our optimum is recorded as a diagnostic.
    3. sample 5000 shots on AerSimulator (ideal, seed 42) at the optimised parameters
    4. evaluate every shot with the ORIGINAL constraints of generate_problem.py; for E3 the
       original inequality and the expanded slack equality A.x = b are checked separately
    5. verification: parameter binding (every parameter moves only its own operator), Aer
       vs exact probabilities within sampling uncertainty, sampled states inside the verified
       reachable set of the kept sequence, E1 optimum unreachable, E3 invalid / slack states
    6. two main performance metrics only: feasible-shot rate and mean distance of valid shots

Outputs: rasengan/simulation/rasengan_results.json
         rasengan/simulation/E{n}_rasengan_ideal.png
         rasengan/simulation/rasengan_ideal_results_all.png

Run:
    python rasengan_simulation.py
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from choco_q_circuit import objective_values
from generate_problem import DEPOT, NODES
from plot_style import C_1, C_2, C_3, C_TEXT, C_TEXT2, FS_TICK, FS_TITLE, _bar_axes, _label
from rasengan_circuit import OUT_JSON as CIRCUIT_JSON
from rasengan_circuit import SKIP, build_circuit, load_authors, metrics, model_data, split_blocks, touched
from rasengan_constraint_support import OUT_JSON as SUPPORT_JSON
from rasengan_constraint_support import analyse, apply_term_exact, load_rasengan, term_edges
from xy_constraint_support import PROBLEMS

warnings.filterwarnings("ignore")

SHOTS = 5000
SEED = 42
OUT_DIR = Path("rasengan/simulation")
RESULTS = OUT_DIR / "rasengan_results.json"
N_RANDOM_STARTS = 24
COBYLA_MAXITER = 3000
COBYLA_TOL = 1e-9
METHOD_LABEL = "Rasengan (original pruned sequence)"
C_R = "#8e44ad"     # Rasengan colour (distinct from the three existing series)


# ---------------------------------------------------------------------------
# 1. circuits (rebuilt, checked against the construction-verification JSON)
# ---------------------------------------------------------------------------
def build(name: str, rs, au, record: dict):
    md = model_data(name, rs)
    qc, rc = build_circuit(md, au)
    md["_qc"] = qc
    sp = split_blocks(md, qc, au)
    st = metrics(qc)
    active = touched(qc)
    assert (st["logical_depth"] == record["full_circuit"]["logical_depth"]
            and st["count_ops"] == record["full_circuit"]["count_ops"]
            and md["pruned_terms"] == record["driver_sequence"]["operator_vector_numbers"]), \
        f"{name}: rebuilt circuit differs from {CIRCUIT_JSON}"
    assert record["all_checks_passed"], f"{name}: circuit verification did not pass"
    # parameter -> operator block (qiskit orders parameters by name, not by position)
    name_to_block = {}
    for k, b in enumerate(sp["blocks"]):
        for inst in b:
            for prm in inst.operation.params:
                if hasattr(prm, "parameters"):
                    for p in prm.parameters:
                        name_to_block[p.name] = k
    params = list(qc.parameters)
    assert len(params) == len(sp["blocks"]) and len(set(name_to_block.values())) == len(sp["blocks"])
    stats = {
        "sequence_type": "original Rasengan: m rounds of the m basis vectors pruned by the authors' rule "
                         "(NOT the one-pass p = 1 adaptation)",
        "basis_vectors": md["m"], "driver_operators": len(sp["blocks"]), "operator_vector_numbers": md["pruned_terms"],
        "initial_state": "".join(map(str, md["feasible"])) + " (authors' get_feasible_solution, X gates)",
        "n_qubits_declared": qc.num_qubits, "n_qubits_active": len(active),
        "n_data_qubits": md["n"], "n_original_variables": md["n_orig"], "n_slack_qubits": md["n_slack"],
        "n_ancillas_declared": 2, "n_ancillas_active": len([q for q in active if q >= md["n"]]),
        "logical_depth": st["logical_depth"], "logical_depth_gates_only": st["logical_depth_gates_only"],
        "gates": st["count_ops"], "multi_qubit_gates": st["multi_qubit_gates"], "n_multi_qubit_gates": st["n_multi_qubit_gates"],
        "cost_layer": "none (Rasengan evaluates the objective classically from the samples)",
        "depth_note": "logical (ideal, untranspiled) depth; compiled hardware depth not computed",
    }
    return md, qc, sp, params, name_to_block, stats


def classical_table(name: str, md: dict):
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


# ---------------------------------------------------------------------------
# 2. exact state and optimisation
# ---------------------------------------------------------------------------
class ExactState:
    """Ordered product of the kept transition operators on the data register (verified equal
    to the circuit state vector in rasengan_circuit.py)."""

    def __init__(self, md: dict, bitmat):
        term_list = [(v, np.nonzero(v)[0].tolist(), [0 if e == -1 else 1 for e in v if e != 0]) for v in md["pruned"]]
        self.edges = term_edges(term_list, bitmat)
        self.dim = len(bitmat)
        self.init_b = sum(b << i for i, b in enumerate(md["feasible"]))
        self.n_eval = 0

    def amplitudes(self, thetas) -> np.ndarray:
        amp = np.zeros(self.dim, complex)
        amp[self.init_b] = 1.0
        for pairs, t in zip(self.edges, thetas):
            amp = apply_term_exact(amp, pairs, float(t))
        self.n_eval += 1
        return amp

    def probs(self, thetas) -> np.ndarray:
        return np.abs(self.amplitudes(thetas)) ** 2


def optimise(ex: ExactState, f_all: np.ndarray, K: int) -> dict:
    """Deterministic multistart COBYLA on the exact expectation <f>; period 2*pi per parameter."""
    rng = np.random.default_rng(SEED)
    starts = [("all_pi_over_4", np.full(K, np.pi / 4)), ("all_pi_over_2", np.full(K, np.pi / 2)),
              ("all_0.5", np.full(K, 0.5)), ("all_1.0", np.full(K, 1.0))]
    starts += [(f"random_{i + 1}", rng.uniform(0.0, 2 * np.pi, K)) for i in range(N_RANDOM_STARTS)]
    cost = lambda t: float(ex.probs(t) @ f_all)
    runs, best = [], None
    for label, x0 in starts:
        before = ex.n_eval
        res = minimize(cost, x0, method="COBYLA", tol=COBYLA_TOL, options={"maxiter": COBYLA_MAXITER, "rhobeg": 0.5})
        run = {"start": label, "x0": [float(v) for v in x0], "x": [float(v) for v in res.x], "fun": float(res.fun),
               "f_at_start": cost(x0), "nfev": int(ex.n_eval - before - 1), "success": bool(res.success),
               "message": str(res.message)}
        runs.append(run)
        if best is None or run["fun"] < best["fun"] - 1e-12:
            best = run
    return {"method": "multistart COBYLA (scipy) on the exact statevector expectation of the original distance objective f",
            "objective": "sum_x |<x|psi(theta)>|^2 f(x), f = total travel distance of generate_problem.py; no penalty term",
            "n_parameters": K, "starts": len(starts), "fixed_starts": 4, "random_starts": N_RANDOM_STARTS,
            "random_start_distribution": "uniform(0, 2 pi) per parameter, numpy default_rng(42)",
            "cobyla": {"maxiter": COBYLA_MAXITER, "tol": COBYLA_TOL, "rhobeg": 0.5},
            "seed": SEED, "total_function_evaluations": int(ex.n_eval),
            "best_start": best["start"], "initial_parameters": best["x0"], "optimized_parameters": best["x"],
            "initial_objective": best["f_at_start"], "final_objective_expectation": best["fun"],
            "best_run_evaluations": best["nfev"], "runs": runs}


AUTHORS_OPTIMIZER = {
    "source": "rasengan/solvers/optimizers/non_gradient.py (CobylaOptimizer), abstract_optimizer.py, "
              "solvers/qiskit/circuit/build_circuit.py (get_circuit_cost_func), model/lin_constr_bin_opt.py (obj_func)",
    "optimizer": "scipy COBYLA, maxiter 50 (default), tol None",
    "initial_parameters": "2 pi * uniform(0, 1) per parameter via np.random (no seed set)",
    "objective_evaluation": "sampled: circuit run with the provider (default 1024 shots), cost = sum_samples p(x) * obj_func(x)",
    "obj_func": "objective + obj_dir * penalty_lambda * sum_constraints (expr - rhs)^2 with penalty_lambda = 0x7FFF = 32767, "
                "evaluated on the measured bitstring (original + slack bits); i.e. the authors penalise A.x != b classically",
    "deviation_here": "exact statevector expectation of the original distance objective only (no penalty), deterministic "
                      "multistart COBYLA with seed 42, more iterations; the authors' penalised objective is reported at "
                      "our optimum as a diagnostic, not used for optimisation",
}


def authors_objective_table(md: dict, bitmat) -> np.ndarray:
    obj = md["model"].obj_func
    return np.array([float(obj([int(b) for b in row])) for row in bitmat])


# ---------------------------------------------------------------------------
# 3-5. verification, sampling, evaluation
# ---------------------------------------------------------------------------
def bind(qc, params, name_to_block, thetas):
    return qc.assign_parameters({p: float(thetas[name_to_block[p.name]]) for p in params})


def circuit_probs(bound) -> np.ndarray:
    sv = bound.copy()
    sv.remove_final_measurements()
    return np.abs(Statevector(sv).data) ** 2


def check_binding(md, qc, params, name_to_block, ex: ExactState, sp) -> dict:
    """theta_k = pi/2 alone must move only operator k (and all zeros must return the feasible state)."""
    n, dim = md["n"], ex.dim
    masks = [sum(1 << q for q in np.nonzero(v)[0]) for v in md["pruned"]]
    patterns = [[0 if e == -1 else 1 for e in v if e != 0] for v in md["pruned"]]
    qubits = [np.nonzero(v)[0].tolist() for v in md["pruned"]]
    init_bits = md["feasible"]
    per = []
    for k in range(len(sp["blocks"])):
        th = np.zeros(len(sp["blocks"]))
        th[k] = np.pi / 2
        p_circ = circuit_probs(bind(qc, params, name_to_block, th))
        p_data = p_circ[:dim]
        b = [init_bits[q] for q in qubits[k]]
        applies = b == patterns[k] or b == [1 - x for x in patterns[k]]
        expected = {ex.init_b ^ masks[k]} if applies else {ex.init_b}
        support = {int(i) for i in np.flatnonzero(p_data > 1e-9)}
        per.append({"operator": k + 1, "vector_number": md["pruned_terms"][k], "applies_to_initial_state": bool(applies),
                    "support_equals_expected": support == expected, "ancilla_population": float(p_circ[dim:].sum())})
    p0 = circuit_probs(bind(qc, params, name_to_block, np.zeros(len(sp["blocks"]))))
    zero_ok = bool(np.isclose(p0[ex.init_b], 1.0))
    return {"all_zero_returns_feasible_state": zero_ok, "per_operator": per,
            "ok": zero_ok and all(p["support_equals_expected"] and p["ancilla_population"] < 1e-12 for p in per)}


def simulate(name, md, qc, sp, params, name_to_block, bitmat, f_all, valid, eq, seq_support, bfs_reach) -> dict:
    problem, n, n_orig = md["problem"], md["n"], md["n_orig"]
    dim = 2 ** n
    classical_opt = problem.brute_force()["optimal_distance"]
    optimal_states = valid & np.isclose(f_all, f_all[valid].min())
    ex = ExactState(md, bitmat)
    opt = optimise(ex, f_all, len(sp["blocks"]))
    thetas = np.array(opt["optimized_parameters"])

    # exact state at the optimum: product formula vs circuit state vector
    probs_exact = ex.probs(thetas)
    bound = bind(qc, params, name_to_block, thetas)
    probs_full = circuit_probs(bound)
    anc_leak = float(probs_full[dim:].sum())
    probs = probs_full[:dim]
    support = np.flatnonzero(probs > 1e-12)
    in_seq = np.zeros(dim, bool)
    in_seq[list(seq_support)] = True
    authors_obj = authors_objective_table(md, bitmat)
    exact = {
        "max_probability_error_product_vs_circuit": float(np.abs(probs_exact - probs).max()),
        "expectation_objective": float(probs @ f_all),
        "expectation_authors_penalised_objective": float(probs @ authors_obj),
        "probability_ancillas_not_00": anc_leak,
        "probability_valid": float(probs[valid].sum()), "probability_optimal": float(probs[optimal_states].sum()),
        "probability_invalid": float(probs[~valid].sum()), "probability_slack_equality": float(probs[eq].sum()),
        "support_size": int(len(support)),
        "support_within_kept_sequence_reachable_set": bool(np.all(in_seq[support])),
        "support_within_bfs_reachable_set": bool(np.all(bfs_reach[support])),
        "support_valid_assignments": int(len({tuple(bitmat[i, :n_orig]) for i in support if valid[i]})),
        "optimum_in_kept_sequence_reachable_set": bool(np.any(in_seq & optimal_states)),
    }
    sim = AerSimulator(seed_simulator=SEED)
    sv_aer = bound.copy()
    sv_aer.remove_final_measurements()
    sv_aer.save_statevector()
    probs_aer = np.abs(np.asarray(AerSimulator(method="statevector").run(sv_aer).result().get_statevector())) ** 2
    exact["max_probability_error_aer_vs_statevector"] = float(np.abs(probs_aer - probs_full).max())
    counts = sim.run(bound, shots=SHOTS).result().get_counts()
    binding = check_binding(md, qc, params, name_to_block, ex, sp)

    feasible = optimal = slack_eq = both = 0
    best_dist, best_x, best_route, best_shots = None, None, None, 0
    f_sum = valid_dist_sum = 0.0
    valid_solutions: dict[str, dict] = {}
    invalid_states: dict[str, dict] = {}
    valid_wrong_slack: dict[str, dict] = {}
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
            if md["n_slack"] and not eq[idx]:
                valid_wrong_slack[bitstr] = {"x_original": list(xo), "slack": list(x[n_orig:]), "shots": c, "distance": d}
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
    freq = np.zeros(dim)
    for bitstr, c in counts.items():
        freq[sum(v << k for k, v in enumerate(decode(bitstr, n)))] = c / SHOTS
    sigma = np.sqrt(probs * (1 - probs) / SHOTS)
    within = np.all(np.abs(freq - probs) <= 4 * sigma + 1.0 / SHOTS)
    r = {
        "method": METHOD_LABEL,
        "optimisation": opt,
        "authors_optimizer": AUTHORS_OPTIMIZER,
        "exact_statevector_at_optimum": exact,
        "parameter_binding_check": binding,
        "shots": SHOTS, "seed": SEED, "simulator": "qiskit_aer AerSimulator, ideal (no noise), seed_simulator 42",
        "max_abs_frequency_error_vs_exact": float(np.abs(freq - probs).max()),
        "all_frequencies_within_4_sigma_of_exact": bool(within),
        "distinct_bitstrings": len(counts),
        "feasibility_rule": "original constraints of generate_problem.py (slack bits ignored)",
        "feasible_shots": feasible, "feasible_rate": feasible / SHOTS,
        "invalid_shots": invalid, "invalid_rate": invalid / SHOTS,
        "optimal_shots": optimal, "optimal_rate": optimal / SHOTS,
        "mean_objective_all_shots": f_sum / SHOTS,
        "mean_distance_valid_shots": (valid_dist_sum / feasible) if feasible else None,
        "mean_distance_valid_shots_note": None if feasible else "undefined: no feasible shots",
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
            "all_sampled_states_in_kept_sequence_reachable_set": bool(np.all(in_seq[sampled])),
            "all_sampled_states_bfs_reachable": bool(np.all(bfs_reach[sampled])),
            "kept_sequence_reachable_states": int(in_seq.sum()),
            "kept_sequence_reachable_valid_assignments": int(len({tuple(bitmat[i, :n_orig]) for i in np.flatnonzero(in_seq & valid)})),
            "sampled_valid_assignments": len(valid_solutions),
            "optimum_reachable_by_kept_sequence": exact["optimum_in_kept_sequence_reachable_set"],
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
            "valid_states_with_incorrect_slack": valid_wrong_slack,
            "note": "the original inequality is judged on x1..x4 only; the expanded equality additionally fixes the slack bits",
        }
    return r


# ---------------------------------------------------------------------------
# 6. figures (two main metrics only)
# ---------------------------------------------------------------------------
def fig_experiment(name: str, rec: dict, out: Path) -> Path:
    s = rec["simulation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor="white")
    fig.suptitle(f"{name} · {rec['constraint_type']}  —  Rasengan (original pruned sequence), ideal simulation, {SHOTS} shots",
                 fontsize=FS_TITLE, fontweight="bold", color=C_TEXT, y=0.99)
    # metric 1
    vals = [100 * s["feasible_rate"], 100 * s["invalid_rate"]]
    bars = a.bar(["feasible shots", "invalid shots"], vals, 0.55, color=[C_R, "#c9c9c9"])
    for bar, v in zip(bars, vals):
        _label(a, bar.get_x() + bar.get_width() / 2, v, f"{v:.2f} %")
    a.set_ylim(0, 118)
    a.set_yticks(range(0, 101, 20))
    _bar_axes(a, "1. Feasible-shot rate (%)   ↑", f"share of {SHOTS} shots (%)")
    # metric 2: distance of the valid shots (per distinct valid solution) with the mean
    sols = s["valid_solutions"]
    if sols:
        xs = np.arange(len(sols))
        shots = [v["shots"] for v in sols]
        bars = b.bar(xs, shots, 0.6, color=C_R)
        for bar, v in zip(bars, shots):
            _label(b, bar.get_x() + bar.get_width() / 2, v, f"{v}")
        b.set_xticks(xs, [f"{v['distance']:g} km" for v in sols], fontsize=FS_TICK - (1 if len(sols) > 6 else 0))
        b.set_ylim(0, max(shots) * 1.25)
        _bar_axes(b, f"2. Mean distance of valid shots: {s['mean_distance_valid_shots']:.2f} km   ↓", "shots per valid solution")
        b.set_xlabel("distance of the measured valid solutions (km)", fontsize=FS_TICK, color=C_TEXT2)
    else:
        b.text(0.5, 0.5, "no feasible shots\nmean valid distance undefined", ha="center", va="center", fontsize=12, color=C_TEXT2,
               transform=b.transAxes)
        _bar_axes(b, "2. Mean distance of valid shots: undefined   ↓", "")
        b.set_xticks([])
        b.set_yticks([])
    cap = (f"{rec['circuit']['basis_vectors']} basis vectors → {rec['circuit']['driver_operators']} driver operators "
           f"({' '.join('V%d' % v for v in rec['circuit']['operator_vector_numbers'])})  ·  classical optimum {s['classical_optimum']} km"
           + (f"  ·  best measured valid {s['best_distance']} km" if s["best_distance"] is not None else "")
           + "\nfeasibility = original constraints of generate_problem.py"
           + ("  (E3: slack bits ignored; expanded equality reported separately in the JSON)" if name == "E3" else ""))
    fig.text(0.5, 0.01, cap, ha="center", va="bottom", fontsize=8.5, color=C_TEXT2, linespacing=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95), w_pad=3)
    path = out / f"{name}_rasengan_ideal.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_all(results: dict, out: Path) -> Path:
    names = list(results)
    labels = [f"{n}\n{results[n]['constraint_type']}" for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor="white")
    fig.suptitle(f"E1 · E2 · E3  —  {METHOD_LABEL}: ideal simulation results ({SHOTS} shots, Aer without noise)",
                 fontsize=FS_TITLE, fontweight="bold", color=C_TEXT, y=0.985)
    x = np.arange(len(names))
    # metric 1
    fr = [100 * results[n]["simulation"]["feasible_rate"] for n in names]
    bars = axes[0].bar(x, fr, 0.55, color=C_R)
    for bar, v in zip(bars, fr):
        _label(axes[0], bar.get_x() + bar.get_width() / 2, v, f"{v:.2f} %")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 118)
    axes[0].set_yticks(range(0, 101, 20))
    _bar_axes(axes[0], "1. Feasible-shot rate (%)   ↑", f"feasible shots / {SHOTS} shots (%)")
    # metric 2
    mv = [results[n]["simulation"]["mean_distance_valid_shots"] for n in names]
    opt = [results[n]["simulation"]["classical_optimum"] for n in names]
    bars = axes[1].bar(x, [v if v is not None else 0 for v in mv], 0.55, color=C_R)
    for i, (bar, v) in enumerate(zip(bars, mv)):
        _label(axes[1], bar.get_x() + bar.get_width() / 2, v if v is not None else 0, f"{v:.2f}" if v is not None else "undefined")
        axes[1].hlines(opt[i], i - 0.36, i + 0.36, colors=C_TEXT, linestyles="--", lw=1.4, zorder=3)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, max([v for v in mv if v is not None] + opt) * 1.3)
    _bar_axes(axes[1], "2. Mean distance of valid shots (km)   ↓", "mean distance of valid shots (km)")
    handles = [Patch(color=C_R, label=METHOD_LABEL), Line2D([], [], color=C_TEXT, ls="--", lw=1.4, label="classical optimum (brute force)")]
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.93))
    ops = ",  ".join(f"{n} {results[n]['circuit']['driver_operators']} operators" for n in names)
    fig.text(0.5, 0.01, f"original repeated-and-pruned Rasengan circuits ({ops}); not the one-pass p = 1 adaptation  ·  "
                        "feasibility = original constraints of generate_problem.py",
             ha="center", va="bottom", fontsize=8.5, color=C_TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9), w_pad=3)
    path = out / "rasengan_ideal_results_all.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Rasengan ideal simulation (original pruned circuits) for E1-E3.")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        results = json.loads(RESULTS.read_text())
        for n in ("E1", "E2", "E3"):
            print(fig_experiment(n, results[n], OUT_DIR))
        print(fig_all({k: results[k] for k in ("E1", "E2", "E3")}, OUT_DIR))
        return
    records = json.loads(CIRCUIT_JSON.read_text())
    support = json.loads(SUPPORT_JSON.read_text())
    rs = load_rasengan()
    au = load_authors(rs)
    results = json.loads(RESULTS.read_text()) if (args.only and RESULTS.exists()) else {}
    for name in args.only or ("E1", "E2", "E3"):
        problem, rec, sup = PROBLEMS[name], records[name], support[name]
        print(f"{'=' * 72}\n{name} — {problem.constraint_type}  [{METHOD_LABEL}; constraint support: {sup['classification']}]\n{'=' * 72}")
        md, qc, sp, params, name_to_block, st = build(name, rs, au, rec)
        print(f"Circuit (matches {CIRCUIT_JSON.name}): {st['basis_vectors']} basis vectors -> {st['driver_operators']} operators "
              f"{' '.join('V%d' % v for v in st['operator_vector_numbers'])}; {st['n_qubits_declared']} qubits declared, "
              f"{st['n_qubits_active']} active; depth {st['logical_depth']}; gates {st['gates']}")
        bitmat, f_all, valid, eq = classical_table(name, md)
        an = analyse(name, rs)
        seq_support = an["_seq_support"]
        assert len(seq_support) == sup["authors_sequence"]["support_after_kept_sequence"]["states"]
        # BFS-reachable set from the initial state (any number of applications)
        adj, init_b = an["_adj"], sum(b << i for i, b in enumerate(md["feasible"]))
        seen, stack = {init_b}, [init_b]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w); stack.append(w)
        bfs_reach = np.zeros(len(bitmat), bool)
        bfs_reach[list(seen)] = True
        assert int(bfs_reach.sum()) == sup["reachability"]["states_reachable"]

        r = simulate(name, md, qc, sp, params, name_to_block, bitmat, f_all, valid, eq, seq_support, bfs_reach)
        o, ex, bc = r["optimisation"], r["exact_statevector_at_optimum"], r["parameter_binding_check"]
        print(f"Optimisation: {o['n_parameters']} parameters, {o['starts']} starts, {o['total_function_evaluations']} exact evaluations; "
              f"best start {o['best_start']}: <f> {o['initial_objective']:.3f} -> {o['final_objective_expectation']:.4f}")
        print(f"    theta* = {np.round(o['optimized_parameters'], 4).tolist()}")
        print(f"    exact at optimum: P(valid) {ex['probability_valid']:.4f}, P(optimal) {ex['probability_optimal']:.4f}, "
              f"P(invalid) {ex['probability_invalid']:.4f}, support {ex['support_size']} (within kept-sequence set: "
              f"{ex['support_within_kept_sequence_reachable_set']}), product-vs-circuit err {ex['max_probability_error_product_vs_circuit']:.1e}, "
              f"Aer-vs-statevector err {ex['max_probability_error_aer_vs_statevector']:.1e}, authors' penalised objective "
              f"{ex['expectation_authors_penalised_objective']:.1f}")
        print(f"    parameter binding: all-zero -> feasible state {bc['all_zero_returns_feasible_state']}; each parameter moves only "
              f"its operator: {bc['ok']}")
        print(f"Ideal simulation ({SHOTS} shots, Aer seed {SEED}): max |freq - prob| {r['max_abs_frequency_error_vs_exact']:.4f}, "
              f"within 4 sigma: {r['all_frequencies_within_4_sigma_of_exact']}, distinct bitstrings {r['distinct_bitstrings']}")
        print(f"    feasible shots : {r['feasible_shots']} / {SHOTS}  ({100 * r['feasible_rate']:.2f} %)")
        print(f"    invalid shots  : {r['invalid_shots']} / {SHOTS}  ({100 * r['invalid_rate']:.2f} %)")
        mv = r["mean_distance_valid_shots"]
        print(f"    mean valid km  : {mv:.2f}" if mv is not None else "    mean valid km  : undefined (no feasible shots)")
        print(f"    optimal shots  : {r['optimal_shots']}  (classical optimum {r['classical_optimum']} km, reachable by the kept "
              f"sequence: {r['reachability_check']['optimum_reachable_by_kept_sequence']});  best valid {r['best_distance']} km; "
              f"distinct valid {r['distinct_valid_solutions']}")
        rc = r["reachability_check"]
        print(f"    reachability   : sampled states in kept-sequence set {rc['all_sampled_states_in_kept_sequence_reachable_set']}, "
              f"BFS-reachable {rc['all_sampled_states_bfs_reachable']}")
        if "slack_equality" in r:
            se = r["slack_equality"]
            print(f"    E3 inequality {se['shots_original_inequality']} shots; slack equality {se['shots_slack_equality']}; both "
                  f"{se['shots_both']}; inequality only (incorrect slack) {se['shots_inequality_only']}; equality only "
                  f"{se['shots_equality_only']}; neither {se['shots_neither']}")
        print()
        results[name] = {
            "experiment": name, "constraint_type": problem.constraint_type, "method": METHOD_LABEL,
            "rasengan_support_classification": sup["classification"],
            "rasengan_support_label": sup["figure_classification_label"],
            "encoding": "Rasengan (authors' implementation): equality constraints A.x = b, inequality via unary slack bits, "
                        "transition Hamiltonians from null-space vectors applied in m rounds and pruned; no cost layer; "
                        "objective evaluated classically",
            "circuit": st,
            "verification": {"source": str(CIRCUIT_JSON), "all_checks_passed": rec["all_checks_passed"], "issues": rec["issues"]},
            "simulation": r,
            "bitstring_order": "authors' measurement mapping x_i -> c_{n-1-i}: the LEFTMOST character is x_0 = "
                               + problem.var_names[0] + " (data qubits only; slack bits follow the original variables)",
        }
    results = {k: results[k] for k in ("E1", "E2", "E3") if k in results}
    results["_note"] = ("original repeated-and-pruned Rasengan circuits (RasenganSolver pruning), NOT the one-pass p = 1 "
                        "adaptation; main metrics: feasible-shot rate and mean distance of valid shots")
    print("Figures")
    for n in results:
        if n.startswith("E"):
            print(f"    {fig_experiment(n, results[n], OUT_DIR)}")
    if all(n in results for n in ("E1", "E2", "E3")):
        print(f"    {fig_all({k: results[k] for k in ('E1', 'E2', 'E3')}, OUT_DIR)}")
    RESULTS.write_text(json.dumps(results, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
    print(f"Saved results     : {RESULTS}\n")
    print(f"{METHOD_LABEL} — {SHOTS} shots, seed {SEED}, original-constraint feasibility")
    hdr = f"{'Exp':<4} {'Ops':>4} {'Feasible':>9} {'Rate %':>7} {'Mean valid km':>14} {'Best km':>8} {'Opt km':>7} {'Optimal shots':>13}"
    print(hdr)
    print("-" * len(hdr))
    for n in ("E1", "E2", "E3"):
        if n in results:
            s, c = results[n]["simulation"], results[n]["circuit"]
            mv = s["mean_distance_valid_shots"]
            print(f"{n:<4} {c['driver_operators']:>4} {s['feasible_shots']:>9} {100 * s['feasible_rate']:>7.2f} "
                  f"{(f'{mv:.2f}' if mv is not None else 'undefined'):>14} {str(s['best_distance']):>8} {s['classical_optimum']:>7} "
                  f"{s['optimal_shots']:>13}")


if __name__ == "__main__":
    main()
