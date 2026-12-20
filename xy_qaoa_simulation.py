"""XY-QAOA ideal simulation (p = 1) for E1, E2 and E3.

Runs the circuits constructed and verified in `xy_qaoa.py` (objective-only cost
layer, Dicke / W initial states, product-formula XY mixer; no penalty, no QUBO)
on the ideal Aer simulator and compares them with the two penalty baselines.

Pipeline
    1. rebuild the verified circuits with `xy_qaoa.py` (initial state, cost
       Hamiltonian of `mathematical_encoding.py`, XY mixer pairs of
       results/xy_constraint_support.json); check gate counts / depth against
       results/xy_qaoa_circuit_verification.json
    2. optimise (gamma, beta) on exact statevector expectations of the OBJECTIVE
       Hamiltonian H_C = f  (same grid + COBYLA routine as the penalty QAOA runs,
       `optimise_angles` of qubo_penalty_qaoa.py); no penalty is added to the
       optimisation target
    3. sample 5000 shots on AerSimulator (ideal, seed 42) at the optimised angles
    4. evaluate every shot with the ORIGINAL constraints of generate_problem.py:
       feasible / optimal shots, best valid distance, distinct valid solutions,
       mean distance of valid shots; invalid shots reported explicitly (E1 and E3
       have only PARTIAL support, so invalid shots are expected there)
    5. compare with the direct penalty QAOA (results/direct_penalty_qaoa_results.json)
       and the QUBO penalty QAOA (qubo/results/qubo_penalty_qaoa_results.json),
       all with the same original-constraint feasibility rule
    6. figures in xy_qaoa/  (same style as the penalty QAOA figures) and
       results/xy_qaoa_results.json  (angles, verification, all bitstring counts)

Depth numbers are LOGICAL (ideal circuit, no transpilation).  Compiled IBM Heron
depth is a later step.

Run:
    python xy_qaoa_simulation.py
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
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from generate_problem import DEPOT, NODES
from mathematical_encoding import FORMULATIONS
from qubo_penalty_qaoa import optimise_angles
from visualize_problem import _draw_nodes, _draw_route, _style_panel
from visualize_qaoa_results import C_1, C_2, C_TEXT, FS_TICK, FS_TITLE, _bar_axes, _label
from xy_constraint_support import PROBLEMS, bits, initial_support
from xy_qaoa import CONFIG, cost_hamiltonian, mixer_pairs, sector_of, xy_qaoa_circuit

SHOTS = 5000
SEED = 42
C_3 = "#00b894"                                   # categorical slot 3 (validated palette)
VERIFICATION_JSON = Path("results/xy_qaoa_circuit_verification.json")
DIRECT_RESULTS = Path("results/direct_penalty_qaoa_results.json")
QUBO_RESULTS = [Path("qubo/results/qubo_penalty_qaoa_results.json"),
                Path("results/qubo_penalty_qaoa_results.json")]
MULTI_Q = ("cx", "rzz", "xx_plus_yy", "cry", "ccry")


# ---------------------------------------------------------------------------
# 1. circuits (rebuilt from xy_qaoa.py, checked against the verification JSON)
# ---------------------------------------------------------------------------


def build(name: str, record: dict):
    H = cost_hamiltonian(name)
    pairs = mixer_pairs(name)
    qc, gamma, beta = xy_qaoa_circuit(name, H, pairs)
    ops = {k: int(v) for k, v in qc.count_ops().items()}
    gates = {k: v for k, v in ops.items() if k not in ("barrier", "measure")}
    stats = {
        "p": 1,
        "mixer": "XY (product formula, one XXPlusYY(2β) per pair)",
        "n_mixer_pairs": len(pairs),
        "initial_state": CONFIG[name]["init"],
        "logical_depth": qc.depth(),
        "logical_depth_gates_only": qc.depth(lambda inst: inst.operation.name not in ("barrier", "measure")),
        "gates": gates,
        "multi_qubit_gates": {k: v for k, v in gates.items() if k in MULTI_Q},
        "n_multi_qubit_gates": int(sum(v for k, v in gates.items() if k in MULTI_Q)),
        "depth_note": "logical (ideal, untranspiled) depth; compiled hardware depth not computed",
    }
    rc = record["circuit"]
    assert stats["logical_depth"] == rc["logical_depth"] and stats["gates"] == rc["gates"], \
        f"{name}: rebuilt circuit differs from {VERIFICATION_JSON}"
    assert [list(p) for p in pairs] == record["mixer"]["pairs"]
    return H, pairs, qc, gamma, beta, stats


# ---------------------------------------------------------------------------
# 2-4. optimisation, sampling, evaluation
# ---------------------------------------------------------------------------


def classical_table(name: str, n: int):
    problem = PROBLEMS[name]
    f = FORMULATIONS[name].objective
    dim = 2 ** n
    f_all = np.array([f.evaluate(bits(b, n)) for b in range(dim)])
    valid = np.array([problem.is_feasible(bits(b, n)) for b in range(dim)])
    _, support = initial_support(name, n)
    sector0 = sector_of(name, next(iter(support)), n)
    in_sector = np.array([sector_of(name, b, n) == sector0 for b in range(dim)])
    return f_all, valid, in_sector


def simulate(name: str, qc, gamma, beta, f_all, valid, in_sector) -> dict:
    problem = PROBLEMS[name]
    n = problem.n_vars
    classical_opt = problem.brute_force()["optimal_distance"]
    optimal_states = valid & np.isclose(f_all, f_all[valid].min())

    rng = np.random.default_rng(SEED)
    g, b, expect = optimise_angles(qc, gamma, beta, f_all, rng)

    # exact statevector at the optimised angles (reference for the sampled numbers)
    bound = qc.assign_parameters({gamma: g, beta: b})
    sv = bound.copy()
    sv.remove_final_measurements()
    probs = np.abs(Statevector(sv).data) ** 2
    exact = {
        "expectation_objective": float(probs @ f_all),
        "probability_outside_sector": float(probs[~in_sector].sum()),
        "probability_valid": float(probs[valid].sum()),
        "probability_optimal": float(probs[optimal_states].sum()),
        "probability_invalid": float(probs[~valid].sum()),
        "expected_objective_on_invalid": (float(probs[~valid] @ f_all[~valid] / probs[~valid].sum())
                                          if probs[~valid].sum() > 1e-12 else None),
    }

    # Aer has no native XXPlusYY / CRY / CCRY: decompose the bound circuit into Aer's
    # gate set for sampling only (no coupling map, no hardware).  The decomposed
    # circuit must reproduce the logical statevector exactly.
    sim = AerSimulator(seed_simulator=SEED)
    aer_circ = transpile(bound, sim, optimization_level=0, seed_transpiler=0)
    sv_aer = aer_circ.copy()
    sv_aer.remove_final_measurements()
    probs_aer = np.abs(Statevector(sv_aer).data) ** 2
    exact["max_probability_error_aer_decomposition"] = float(np.abs(probs_aer - probs).max())
    counts = sim.run(aer_circ, shots=SHOTS).result().get_counts()

    feasible = optimal = invalid_in_sector = invalid_outside = 0
    best_dist, best_x, best_route, best_shots = None, None, None, 0
    f_sum = valid_dist_sum = 0.0
    valid_solutions: dict[str, dict] = {}
    for bitstr, c in counts.items():
        x = tuple(int(ch) for ch in reversed(bitstr))      # little-endian -> variable order
        idx = sum(v << k for k, v in enumerate(x))
        f_sum += c * f_all[idx]
        if problem.is_feasible(x):
            feasible += c
            d, route = problem.evaluate(x)
            valid_dist_sum += c * d
            key = "".join(map(str, x))
            valid_solutions[key] = {"x": list(x), "distance": d, "shots": c,
                                    "route": [NODES[i] for i in (DEPOT, *route, DEPOT)]}
            if d == classical_opt:
                optimal += c
            if best_dist is None or d < best_dist:
                best_dist, best_x, best_route, best_shots = d, x, route, c
            elif d == best_dist:
                best_shots += c
        elif in_sector[idx]:
            invalid_in_sector += c
        else:
            invalid_outside += c
    invalid = SHOTS - feasible
    ranked = sorted(valid_solutions.values(), key=lambda s: (s["distance"], -s["shots"]))
    return {
        "gamma": g, "beta": b, "expectation": expect,
        "optimisation_target": "objective Hamiltonian H_C = f only (no penalty)",
        "optimiser": "coarse (γ, β) grid + COBYLA on exact statevector <H_C> (optimise_angles of qubo_penalty_qaoa.py)",
        "exact_statevector_at_optimum": exact,
        "shots": SHOTS, "seed": SEED, "simulator": "qiskit_aer AerSimulator, ideal (no noise)",
        "distinct_bitstrings": len(counts),
        "feasibility_rule": "original constraints of generate_problem.py",
        "feasible_shots": feasible, "feasible_rate": feasible / SHOTS,
        "invalid_shots": invalid, "invalid_rate": invalid / SHOTS,
        "invalid_shots_inside_mixer_sector": invalid_in_sector,
        "invalid_shots_outside_mixer_sector": invalid_outside,
        "optimal_shots": optimal, "optimal_rate": optimal / SHOTS,
        "mean_objective_all_shots": f_sum / SHOTS,
        "mean_distance_valid_shots": (valid_dist_sum / feasible) if feasible else None,
        "distinct_valid_solutions": len(valid_solutions),
        "valid_solutions": ranked,
        "best_distance": best_dist, "best_x": list(best_x) if best_x else None,
        "best_route": list(best_route) if best_route else [],
        "best_route_names": [NODES[i] for i in (DEPOT, *best_route, DEPOT)] if best_route else [],
        "best_route_shots": best_shots,
        "classical_optimum": classical_opt,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# 5. baselines (same original-constraint feasibility rule)
# ---------------------------------------------------------------------------


def _load(paths) -> dict | None:
    for p in paths:
        if p.exists():
            return json.loads(p.read_text())
    return None


def baseline_row(rec: dict, kind: str) -> dict:
    s = rec["simulation"]
    c = rec["circuit"]
    if kind == "qubo":
        feasible = s["feasible_levels"]["original"]
        qubits = rec["ising"]["n_qubits"]
        depth = c["depth"]
        multi = c["gates"].get("rzz", 0) + c["gates"].get("cx", 0)
    else:
        feasible = s["feasible_shots"]
        qubits = rec["hamiltonian"]["n_qubits"]
        depth = c["logical_depth"]
        multi = c["n_multi_qubit_gates"]
    gates = {k: v for k, v in c["gates"].items() if k not in ("barrier", "measure")}
    return {"qubits": qubits, "logical_depth": depth, "n_gates": int(sum(gates.values())),
            "n_multi_qubit_gates": int(multi), "shots": s["shots"],
            "feasible_shots": feasible, "feasible_rate": feasible / s["shots"],
            "optimal_shots": s["optimal_shots"], "best_distance": s["best_distance"],
            "classical_optimum": s["classical_optimum"]}


# ---------------------------------------------------------------------------
# 6. figures (same style as the penalty QAOA figures)
# ---------------------------------------------------------------------------

SERIES = [("XY-QAOA", C_3), ("Direct penalty QAOA", C_1), ("QUBO penalty QAOA", C_2)]


def _grouped(ax, names, series, fmt, ylim_top=None):
    """series: list of (label, colour, values)."""
    x = np.arange(len(names))
    k = len(series)
    w = 0.8 / k
    bars = []
    for s, (label, colour, vals) in enumerate(series):
        off = (s - (k - 1) / 2) * w
        bb = ax.bar(x + off, vals, w * 0.92, color=colour, label=label)
        bars += list(bb)
    for b in bars:
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), fmt(b.get_height()))
    ax.set_xticks(x, names)
    top = max(max(v) for _, _, v in series)
    ax.set_ylim(0, ylim_top if ylim_top else top * 1.22)


def fig_feasible_rate(res, out: Path) -> Path:
    names = list(res)
    series = [(label, colour, [100 * res[n]["comparison"][key]["feasible_rate"] for n in names])
              for (label, colour), key in zip(SERIES, ("xy_qaoa", "direct_penalty_qaoa", "qubo_penalty_qaoa"))]
    fig, ax = plt.subplots(figsize=(8.0, 4.6), facecolor="white")
    _grouped(ax, names, series, lambda v: f"{v:.1f} %", ylim_top=122)
    ax.set_xticks(np.arange(len(names)), [f"{n}\n{res[n]['constraint_type']}" for n in names])
    _bar_axes(ax, f"Feasible-shot rate (p = 1, {SHOTS} shots, original constraints)", "share of shots (%)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper left", ncol=3)
    fig.tight_layout()
    path = out / "qaoa_feasible_rate.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_circuit_resources(res, out: Path) -> Path:
    names = list(res)
    keys = ("xy_qaoa", "direct_penalty_qaoa", "qubo_penalty_qaoa")
    metrics = [("Qubits", "qubits"), ("Multi-qubit gates", "n_multi_qubit_gates"), ("Logical depth", "logical_depth")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), facecolor="white")
    for ax, (title, field) in zip(axes, metrics):
        series = [(label, colour, [res[n]["comparison"][key][field] for n in names])
                  for (label, colour), key in zip(SERIES, keys)]
        _grouped(ax, names, series, lambda v: f"{int(v)}")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        _bar_axes(ax, title, "")
    axes[0].legend(frameon=False, fontsize=FS_TICK, loc="upper right")
    fig.suptitle("QAOA circuit resources (p = 1, logical circuits, no transpilation)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT)
    fig.tight_layout()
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
                   f"{sim['best_distance']} km  ·  {sim['best_route_shots']} of {sim['shots']} shots")
        _style_panel(ax, f"{n}: best measured route", caption, C_TEXT)
    fig.suptitle("Best route measured by XY-QAOA (p = 1)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout()
    path = out / "qaoa_best_routes.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_distance_comparison(res, out: Path) -> Path:
    names = list(res)
    keys = ("xy_qaoa", "direct_penalty_qaoa", "qubo_penalty_qaoa")
    series = [("Classical optimum (brute force)", "#9c9c9c",
               [res[n]["simulation"]["classical_optimum"] for n in names])]
    series += [(f"Best measured ({label})", colour, [res[n]["comparison"][key]["best_distance"] for n in names])
               for (label, colour), key in zip(SERIES, keys)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor="white")
    _grouped(ax, names, series, lambda v: f"{v:g} km")
    ax.set_xticks(np.arange(len(names)), [f"{n}\n{res[n]['constraint_type']}" for n in names])
    _bar_axes(ax, "Classical optimum vs. best measured valid distance", "distance (km)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper right", ncol=2)
    fig.tight_layout()
    path = out / "qaoa_distance_comparison.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="XY-QAOA ideal simulation (p = 1) for E1-E3.")
    parser.add_argument("--figures", type=Path, default=Path("xy_qaoa"))
    parser.add_argument("--results", type=Path, default=Path("results/xy_qaoa_results.json"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)

    records = json.loads(VERIFICATION_JSON.read_text())
    direct = _load([DIRECT_RESULTS])
    qubo = _load(QUBO_RESULTS)
    assert direct is not None and qubo is not None, "penalty baseline results not found"

    results: dict[str, dict] = {}
    for name in ("E1", "E2", "E3"):
        problem = PROBLEMS[name]
        rec = records[name]
        print(f"{'=' * 72}\n{name} — {problem.constraint_type}  [XY support: {rec['xy_support_classification']}]\n{'=' * 72}")
        H, pairs, qc, gamma, beta, st = build(name, rec)
        print(f"Circuit (from xy_qaoa.py, matches {VERIFICATION_JSON.name}): {qc.num_qubits} qubits, p = 1, "
              f"{CONFIG[name]['init_label']}, {len(pairs)} XY pairs, {H.n_pauli_terms} objective Pauli terms, "
              f"penalty terms 0")
        print(f"    logical depth {st['logical_depth']} ({st['logical_depth_gates_only']} gates only), gates: "
              + ", ".join(f"{k}={v}" for k, v in st["gates"].items())
              + f"  -> multi-qubit {st['n_multi_qubit_gates']}")
        print(f"    verification checks of {VERIFICATION_JSON.name}: "
              f"{'all PASS' if rec['checks']['all_pass'] else 'FAIL'}")

        f_all, valid, in_sector = classical_table(name, qc.num_qubits)
        r = simulate(name, qc, gamma, beta, f_all, valid, in_sector)
        ex = r["exact_statevector_at_optimum"]
        ones = [problem.var_names[k] for k, v in enumerate(r["best_x"]) if v] if r["best_x"] else []
        print(f"Optimisation (exact statevector <H_C>, objective only): γ = {r['gamma']:.5f}, β = {r['beta']:.5f}, "
              f"<f> = {r['expectation']:.3f}")
        print(f"    exact at optimum: P(valid) = {ex['probability_valid']:.4f}, P(optimal) = "
              f"{ex['probability_optimal']:.4f}, P(outside sector) = {ex['probability_outside_sector']:.1e}, "
              f"Aer-decomposition error = {ex['max_probability_error_aer_decomposition']:.1e}")
        print(f"Ideal simulation  ({SHOTS} shots, Aer, seed {SEED})")
        print(f"    distinct bitstrings        : {r['distinct_bitstrings']}")
        print(f"    feasible shots (original)  : {r['feasible_shots']} / {SHOTS}  ({100 * r['feasible_rate']:.2f} %)")
        print(f"    invalid shots              : {r['invalid_shots']} / {SHOTS}  ({100 * r['invalid_rate']:.2f} %)"
              f"   [inside mixer sector {r['invalid_shots_inside_mixer_sector']}, "
              f"outside {r['invalid_shots_outside_mixer_sector']}]")
        print(f"    optimal shots              : {r['optimal_shots']} / {SHOTS}  ({100 * r['optimal_rate']:.2f} %)")
        print(f"    distinct valid solutions   : {r['distinct_valid_solutions']}")
        mean_valid = r["mean_distance_valid_shots"]
        print(f"    mean distance, valid shots : {mean_valid:.2f} km" if mean_valid is not None else
              "    mean distance, valid shots : n/a")
        print(f"    mean objective, all shots  : {r['mean_objective_all_shots']:.2f}")
        print(f"    best valid distance        : {r['best_distance']} km  (classical optimum {r['classical_optimum']} km)"
              f"  -> {', '.join(ones)} = 1,  route {' -> '.join(r['best_route_names'])}")
        print()

        results[name] = {
            "experiment": name,
            "constraint_type": problem.constraint_type,
            "xy_support_classification": rec["xy_support_classification"],
            "encoding": rec["encoding"],
            "circuit": {"n_qubits": qc.num_qubits, **st},
            "verification": {"source": str(VERIFICATION_JSON), "checks": rec["checks"],
                             "initial_state_fidelity": rec["initial_state"]["fidelity_with_exact_target"],
                             "cost_layer_max_energy_error": rec["cost_layer"]["max_energy_error_all_states"],
                             "cost_layer_max_phase_error": rec["cost_layer"]["max_phase_error_U_C"],
                             "mixer_max_cross_sector_amplitude": rec["mixer"]["max_cross_sector_amplitude_all_betas"],
                             "mixer_exact_for_full_graph": rec["mixer"]["exact_for_full_mixer_graph"],
                             "full_circuit_max_probability_outside_sector":
                                 rec["full_circuit"]["max_probability_outside_sector"]},
            "simulation": r,
            "comparison": {
                "feasibility_rule": "original constraints of generate_problem.py for all methods",
                "xy_qaoa": {"qubits": qc.num_qubits, "logical_depth": st["logical_depth"],
                            "n_gates": int(sum(st["gates"].values())),
                            "n_multi_qubit_gates": st["n_multi_qubit_gates"], "shots": SHOTS,
                            "feasible_shots": r["feasible_shots"], "feasible_rate": r["feasible_rate"],
                            "optimal_shots": r["optimal_shots"], "best_distance": r["best_distance"],
                            "classical_optimum": r["classical_optimum"]},
                "direct_penalty_qaoa": {"source": str(DIRECT_RESULTS), **baseline_row(direct[name], "direct")},
                "qubo_penalty_qaoa": {"source": str(QUBO_RESULTS[0]), **baseline_row(qubo[name], "qubo")},
            },
            "bitstring_order": "Qiskit little-endian: rightmost character is qubit 0 = " + problem.var_names[0],
        }

    print("Figures")
    for fn in (fig_feasible_rate, fig_circuit_resources, fig_best_routes, fig_distance_comparison):
        print(f"    {fn(results, args.figures)}")
    args.results.write_text(json.dumps(results, indent=2,
                                       default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
    print(f"Saved results     : {args.results}\n")

    hdr = (f"{'Exp':<4} {'Qubits':>6} {'Depth':>6} {'Gates':>6} {'Multi-q':>7} {'Feasible':>9} {'Rate %':>7} "
           f"{'Invalid':>8} {'Optimal':>8} {'Best km':>8} {'Opt km':>7} {'#valid sol':>10} {'Mean km':>8}")
    print("XY-QAOA (p = 1, 5000 shots, seed 42, original-constraint feasibility)")
    print(hdr)
    print("-" * len(hdr))
    for name, rr in results.items():
        st, s = rr["circuit"], rr["simulation"]
        print(f"{name:<4} {st['n_qubits']:>6} {st['logical_depth']:>6} {sum(st['gates'].values()):>6} "
              f"{st['n_multi_qubit_gates']:>7} {s['feasible_shots']:>9} {100 * s['feasible_rate']:>7.2f} "
              f"{s['invalid_shots']:>8} {s['optimal_shots']:>8} {s['best_distance']:>8} {s['classical_optimum']:>7} "
              f"{s['distinct_valid_solutions']:>10} {s['mean_distance_valid_shots']:>8.2f}")
    print("(depth = logical, untranspiled)\n")

    print("Comparison (feasible shots / 5000 with original constraints; optimal shots; best valid km)")
    hdr = f"{'Exp':<4} {'Method':<22} {'Qubits':>6} {'Depth':>6} {'Multi-q':>7} {'Feasible':>9} {'Rate %':>7} {'Optimal':>8} {'Best km':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, rr in results.items():
        for key, label in (("xy_qaoa", "XY-QAOA"), ("direct_penalty_qaoa", "Direct penalty QAOA"),
                           ("qubo_penalty_qaoa", "QUBO penalty QAOA")):
            c = rr["comparison"][key]
            print(f"{name:<4} {label:<22} {c['qubits']:>6} {c['logical_depth']:>6} {c['n_multi_qubit_gates']:>7} "
                  f"{c['feasible_shots']:>9} {100 * c['feasible_rate']:>7.2f} {c['optimal_shots']:>8} {c['best_distance']:>8}")


if __name__ == "__main__":
    main()
