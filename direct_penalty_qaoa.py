"""Direct penalty QAOA (p = 1) for E1, E2 and E3 — no QUBO, no helper / slack qubits.

Pipeline
    1. rebuild the verified direct cost Hamiltonians of `direct_penalty_hamiltonian.py`
       (objective of `mathematical_encoding.py` + P * penalty) and check that the
       Pauli terms equal those recorded in
       results/direct_penalty_hamiltonian_verification.json
    2. QAOA circuit, p = 1:  H^n -> U_C(gamma) -> U_M(beta) -> measure
           U_C = exp(-i gamma H)    Z      -> RZ(2 gamma c)
                                    ZZ     -> RZZ(2 gamma c)
                                    Z^k>=3 -> CNOT ladder + RZ(2 gamma c) + ladder^-1
           U_M = exp(-i beta sum_i X_i)   RX(2 beta)
    3. verification
           a. <z|H|z> == f(x) + P pen(x)  for every basis state
           b. phases of U_C |+>^n == exp(-i gamma E(z))  up to a global phase
    4. ideal simulation (Aer, 5000 shots, seed 42) at classically optimised
       (gamma, beta): feasibility judged with the ORIGINAL constraints only
    5. figures in direct_penalty/  (same style as the QUBO baseline figures)
    6. results/direct_penalty_qaoa_results.json

Depth numbers reported here are LOGICAL (ideal circuit, no transpilation).
Compiled hardware depth is a later step.

Run:
    python direct_penalty_qaoa.py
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
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from direct_penalty_hamiltonian import (CostHamiltonian, PROBLEMS, bits, penalty_polynomial,
                                        polynomial_to_hamiltonian)
from generate_problem import DEPOT, NODES
from mathematical_encoding import FORMULATIONS, BinaryPolynomial
from qubo_penalty_qaoa import optimise_angles
from visualize_problem import _draw_nodes, _draw_route, _style_panel
from visualize_qaoa_results import C_1, C_2, C_TEXT, FS_TICK, FS_TITLE, _bar_axes, _label

SHOTS = 5000
SEED = 42
VERIFICATION_JSON = Path("results/direct_penalty_hamiltonian_verification.json")
QUBO_RESULTS = [Path("qubo/results/qubo_penalty_qaoa_results.json"),
                Path("results/qubo_penalty_qaoa_results.json")]


# ---------------------------------------------------------------------------
# 1. verified direct Hamiltonians
# ---------------------------------------------------------------------------


def load_hamiltonian(name: str, record: dict) -> tuple[CostHamiltonian, np.ndarray]:
    """Rebuild f + P*pen with the functions of direct_penalty_hamiltonian.py, using the
    penalty weight recorded in the verification JSON, and check the Pauli terms match."""
    problem = PROBLEMS[name]
    f = FORMULATIONS[name].objective
    pen, _ = penalty_polynomial(problem)
    P = float(record["penalty"]["weight_P"])
    combined = BinaryPolynomial(problem.var_names)
    for k, v in f.terms.items():
        combined.add(k, v)
    for k, v in pen.terms.items():
        combined.add(k, P * v)
    H = polynomial_to_hamiltonian(name, combined)

    recorded = {tuple(t["qubits"]): t["coefficient"] for t in record["hamiltonian"]["pauli_terms"]}
    assert set(recorded) == set(H.z_terms), f"{name}: Pauli term set differs from verification JSON"
    assert max(abs(recorded[T] - H.z_terms[T]) for T in recorded) < 1e-9, \
        f"{name}: Pauli coefficients differ from verification JSON"

    n = problem.n_vars
    target = np.array([f.evaluate(bits(b, n)) + P * pen.evaluate(bits(b, n)) for b in range(2 ** n)])
    return H, target


# ---------------------------------------------------------------------------
# 2. QAOA circuit (p = 1, X mixer, higher-order Z via CNOT ladders)
# ---------------------------------------------------------------------------


def _apply_z_term(qc: QuantumCircuit, qubits: tuple[int, ...], angle) -> None:
    """exp(-i angle/2 * Z_{q0} Z_{q1} ... ) ;  angle = 2 * gamma * coefficient."""
    k = len(qubits)
    if k == 1:
        qc.rz(angle, qubits[0])
    elif k == 2:
        qc.rzz(angle, qubits[0], qubits[1])
    else:                                   # parity onto the last qubit, rotate, uncompute
        for a, b in zip(qubits[:-1], qubits[1:]):
            qc.cx(a, b)
        qc.rz(angle, qubits[-1])
        for a, b in reversed(list(zip(qubits[:-1], qubits[1:]))):
            qc.cx(a, b)


def qaoa_circuit(H: CostHamiltonian) -> tuple[QuantumCircuit, Parameter, Parameter]:
    gamma, beta = Parameter("γ"), Parameter("β")
    n = H.n_qubits
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    qc.barrier(label="U_C(γ)")
    for T, coef in sorted(H.z_terms.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if len(T) == 0:                     # identity: global phase only
            continue
        _apply_z_term(qc, T, 2 * gamma * coef)
    qc.barrier(label="U_M(β)")
    qc.rx(2 * beta, range(n))
    qc.measure(range(n), range(n))
    return qc, gamma, beta


def cost_layer_only(qc: QuantumCircuit, gamma, beta, gamma_value: float) -> QuantumCircuit:
    bound = qc.assign_parameters({gamma: gamma_value, beta: 0.0})
    bound.remove_final_measurements()
    return bound


def circuit_stats(qc: QuantumCircuit) -> dict:
    ops = {k: int(v) for k, v in qc.count_ops().items()}
    gates = {k: v for k, v in ops.items() if k not in ("barrier", "measure")}
    multi = {k: v for k, v in gates.items() if k in ("rzz", "cx")}
    return {
        "p": 1,
        "mixer": "X",
        "logical_depth": qc.depth(),
        "logical_depth_gates_only": qc.depth(lambda inst: inst.operation.name not in ("barrier", "measure")),
        "gates": gates,
        "multi_qubit_gates": multi,
        "n_multi_qubit_gates": int(sum(multi.values())),
        "depth_note": "logical (ideal, untranspiled) depth; compiled hardware depth not computed",
    }


# ---------------------------------------------------------------------------
# 3. verification
# ---------------------------------------------------------------------------


def verify(H: CostHamiltonian, target: np.ndarray, qc, gamma, beta) -> dict:
    n = H.n_qubits
    N = 2 ** n
    diag = H.diagonal_direct()
    max_err_energy = float(np.abs(diag - target).max())

    e_range = target.max() - target.min()
    g = np.pi / (2 * e_range)
    psi = Statevector(cost_layer_only(qc, gamma, beta, g)).data
    rel = np.angle(psi * np.conj(psi[0]))
    expected = -g * (target - target[0])
    diff = np.angle(np.exp(1j * (rel - expected)))
    max_err_phase = float(np.abs(diff).max())
    amp_err = float(np.abs(np.abs(psi) - 1 / np.sqrt(N)).max())
    return {
        "n_qubits": n,
        "n_pauli_terms": H.n_pauli_terms,
        "basis_states": N,
        "max_energy_error": max_err_energy,
        "max_phase_error": max_err_phase,
        "max_amplitude_error": amp_err,
        "hamiltonian_min": float(diag.min()),
        "pass": bool(max_err_energy < 1e-9 and max_err_phase < 1e-8 and amp_err < 1e-9),
    }


# ---------------------------------------------------------------------------
# 4. ideal simulation
# ---------------------------------------------------------------------------


def simulate(name: str, qc, gamma, beta, energies: np.ndarray) -> dict:
    problem = PROBLEMS[name]
    classical_opt = problem.brute_force()["optimal_distance"]
    rng = np.random.default_rng(SEED)
    g, b, expect = optimise_angles(qc, gamma, beta, energies, rng)

    sim = AerSimulator(seed_simulator=SEED)
    bound = qc.assign_parameters({gamma: g, beta: b})
    counts = sim.run(bound, shots=SHOTS).result().get_counts()

    n = problem.n_vars
    feasible = optimal = 0
    best_dist, best_x, best_route, best_shots = None, None, None, 0
    energy_sum = 0.0
    for bitstr, c in counts.items():
        x = tuple(int(ch) for ch in reversed(bitstr))      # little-endian -> variable order
        energy_sum += c * energies[sum(v << k for k, v in enumerate(x))]
        if problem.is_feasible(x):
            feasible += c
            d, route = problem.evaluate(x)
            if d == classical_opt:
                optimal += c
            if best_dist is None or d < best_dist:
                best_dist, best_x, best_route, best_shots = d, x, route, c
            elif d == best_dist:
                best_shots += c
    return {
        "gamma": g, "beta": b, "expectation": expect,
        "shots": SHOTS, "distinct_bitstrings": len(counts),
        "feasible_shots": feasible, "feasible_rate": feasible / SHOTS,
        "feasible_levels": {"original": feasible, "strict": feasible},   # no helper/slack: identical
        "feasibility_rule": "original constraints of generate_problem.py",
        "optimal_shots": optimal, "optimal_rate": optimal / SHOTS,
        "mean_energy": energy_sum / SHOTS,
        "best_distance": best_dist, "best_x": list(best_x) if best_x else None,
        "best_route": list(best_route) if best_route else [],
        "best_route_names": [NODES[i] for i in (DEPOT, *best_route, DEPOT)] if best_route else [],
        "best_route_shots": best_shots,
        "classical_optimum": classical_opt,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# 5. figures (same style as visualize_qaoa_results.py)
# ---------------------------------------------------------------------------


def save_circuit_diagram(name: str, qc: QuantumCircuit, out_dir: Path) -> Path:
    n_ops = sum(v for k, v in qc.count_ops().items() if k not in ("barrier", "measure"))
    fold = -1 if (qc.num_qubits == 4 and n_ops <= 24) else (28 if qc.num_qubits == 4 else 50)
    fig = qc.draw("mpl", fold=fold, style="clifford")
    fig.suptitle(f"{name}: direct penalty QAOA circuit (p = 1, X mixer, {qc.num_qubits} qubits)",
                 fontsize=13, fontweight="bold")
    out = out_dir / f"{name}_qaoa_circuit.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _load_qubo_baseline() -> dict | None:
    for p in QUBO_RESULTS:
        if p.exists():
            return json.loads(p.read_text())
    return None


def fig_feasible_rate(res: dict, qubo: dict | None, out: Path) -> Path:
    names = list(res)
    shots = res[names[0]]["simulation"]["shots"]
    direct = [100 * res[n]["simulation"]["feasible_rate"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
    if qubo:
        w = 0.34
        base = [100 * qubo[n]["simulation"]["feasible_levels"]["original"] / qubo[n]["simulation"]["shots"]
                for n in names]
        b1 = ax.bar(x - w / 2, direct, w, color=C_1, label="Direct penalty QAOA")
        b2 = ax.bar(x + w / 2, base, w, color=C_2, label="QUBO penalty QAOA (original constraint)")
        bars = list(b1) + list(b2)
    else:
        bars = list(ax.bar(x, direct, 0.5, color=C_1, label="Direct penalty QAOA"))
    for b in bars:
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f} %")
    ax.set_xticks(x, [f"{n}\n{res[n]['constraint_type']}" for n in names])
    ax.set_ylim(0, 100)
    _bar_axes(ax, f"Feasible-shot rate (p = 1, {shots} shots, original constraints)", "share of shots (%)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper left")
    fig.tight_layout()
    path = out / "qaoa_feasible_rate.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_circuit_resources(res: dict, qubo: dict | None, out: Path) -> Path:
    names = list(res)
    metrics = [
        ("Qubits", lambda r: r["hamiltonian"]["n_qubits"], lambda r: r["ising"]["n_qubits"]),
        ("Multi-qubit gates (RZZ + CX)", lambda r: r["circuit"]["n_multi_qubit_gates"],
         lambda r: r["circuit"]["gates"].get("rzz", 0) + r["circuit"]["gates"].get("cx", 0)),
        ("Logical depth", lambda r: r["circuit"]["logical_depth"], lambda r: r["circuit"]["depth"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), facecolor="white")
    x = np.arange(len(names))
    for ax, (title, get_d, get_q) in zip(axes, metrics):
        d_vals = [get_d(res[n]) for n in names]
        if qubo:
            w = 0.36
            q_vals = [get_q(qubo[n]) for n in names]
            bars = list(ax.bar(x - w / 2, d_vals, w, color=C_1, label="Direct penalty"))
            bars += list(ax.bar(x + w / 2, q_vals, w, color=C_2, label="QUBO penalty"))
            top = max(d_vals + q_vals)
        else:
            bars = list(ax.bar(x, d_vals, 0.55, color=C_1, label="Direct penalty"))
            top = max(d_vals)
        for b in bars:
            _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height())}")
        ax.set_xticks(x, names)
        ax.set_ylim(0, top * 1.2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        _bar_axes(ax, title, "")
    axes[0].legend(frameon=False, fontsize=FS_TICK, loc="upper right")
    fig.suptitle("QAOA circuit resources (p = 1, X mixer, logical circuits)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT)
    fig.tight_layout()
    path = out / "qaoa_circuit_resources.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_best_routes(res: dict, out: Path) -> Path:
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
    fig.suptitle("Best route measured by direct penalty QAOA (p = 1)", fontsize=FS_TITLE,
                 fontweight="bold", color=C_TEXT, y=0.99)
    fig.tight_layout()
    path = out / "qaoa_best_routes.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_distance_comparison(res: dict, out: Path) -> Path:
    names = list(res)
    classical = [res[n]["simulation"]["classical_optimum"] for n in names]
    measured = [res[n]["simulation"]["best_distance"] for n in names]
    x = np.arange(len(names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
    b1 = ax.bar(x - w / 2, classical, w, color=C_1, label="Classical optimum (brute force)")
    b2 = ax.bar(x + w / 2, measured, w, color=C_2, label="Best measured (direct penalty QAOA)")
    for b in list(b1) + list(b2):
        _label(ax, b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():g} km")
    ax.set_xticks(x, [f"{n}\n{res[n]['constraint_type']}" for n in names])
    ax.set_ylim(0, max(classical + measured) * 1.25)
    _bar_axes(ax, "Classical optimum vs. best measured distance", "distance (km)")
    ax.legend(frameon=False, fontsize=FS_TICK, loc="upper right")
    fig.tight_layout()
    path = out / "qaoa_distance_comparison.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct penalty QAOA (p = 1) for E1-E3.")
    parser.add_argument("--figures", type=Path, default=Path("direct_penalty"))
    parser.add_argument("--results", type=Path, default=Path("results/direct_penalty_qaoa_results.json"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    records = json.loads(VERIFICATION_JSON.read_text())

    results: dict[str, dict] = {}
    for name in PROBLEMS:
        problem = PROBLEMS[name]
        rec = records[name]
        print(f"{'=' * 70}\n{name} — {problem.constraint_type}\n{'=' * 70}")

        H, target = load_hamiltonian(name, rec)
        print(f"Direct Hamiltonian: {H.n_qubits} qubits, {H.n_pauli_terms} Pauli terms, "
              f"highest Z order {H.max_z_order}, P = {rec['penalty']['weight_P']:g}  "
              f"(matches verification JSON)")

        qc, gamma, beta = qaoa_circuit(H)
        st = circuit_stats(qc)
        print(f"QAOA circuit      : p = 1, logical depth {st['logical_depth']} "
              f"({st['logical_depth_gates_only']} gates-only), gates: "
              + ", ".join(f"{k}={v}" for k, v in st["gates"].items())
              + f"  -> multi-qubit {st['n_multi_qubit_gates']}")

        v = verify(H, target, qc, gamma, beta)
        print("Verification")
        print(f"    basis states checked          : {v['basis_states']}")
        print(f"    max |<z|H|z> - (f + P pen)|   : {v['max_energy_error']:g}")
        print(f"    max phase error of U_C        : {v['max_phase_error']:.2e} rad")
        print(f"    max amplitude error of U_C    : {v['max_amplitude_error']:.2e}")
        print(f"    min eigenvalue of H           : {v['hamiltonian_min']:g}")
        print(f"    RESULT                        : {'PASS' if v['pass'] else 'FAIL'}")

        out = save_circuit_diagram(name, qc, args.figures)
        print(f"Circuit diagram   : {out}")

        r = simulate(name, qc, gamma, beta, target)
        ones = [problem.var_names[k] for k, val in enumerate(r["best_x"]) if val] if r["best_x"] else []
        print(f"Ideal simulation  ({r['shots']} shots, Aer, seed {SEED})")
        print(f"    optimised angles           : γ = {r['gamma']:.5f}, β = {r['beta']:.5f}")
        print(f"    <H> at optimum             : {r['expectation']:.2f}")
        print(f"    mean sampled energy        : {r['mean_energy']:.2f}")
        print(f"    distinct bitstrings        : {r['distinct_bitstrings']}")
        print(f"    feasible shots (original)  : {r['feasible_shots']} / {r['shots']}  "
              f"({100 * r['feasible_rate']:.2f} %)")
        print(f"    optimal shots              : {r['optimal_shots']} / {r['shots']}  "
              f"({100 * r['optimal_rate']:.2f} %)")
        print(f"    best sampled distance      : {r['best_distance']} km  "
              f"(classical optimum {r['classical_optimum']} km)  "
              f"-> {', '.join(ones)} = 1,  route {' -> '.join(r['best_route_names'])}")
        print()

        results[name] = {
            "experiment": name,
            "constraint_type": problem.constraint_type,
            "encoding": "direct penalty (objective + P * penalty, x_i = (I - Z_i)/2); no QUBO, no helper/slack",
            "hamiltonian": {"n_qubits": H.n_qubits, "penalty_weight": rec["penalty"]["weight_P"],
                            "penalty_formulas": rec["penalty"]["formulas"],
                            "n_pauli_terms": H.n_pauli_terms, "max_z_order": H.max_z_order,
                            "terms_by_order": rec["hamiltonian"]["terms_by_order"],
                            "source": str(VERIFICATION_JSON)},
            "circuit": st,
            "verification": v,
            "simulation": r,
            "bitstring_order": "Qiskit little-endian: rightmost character is qubit 0 = "
                               + problem.var_names[0],
        }

    qubo = _load_qubo_baseline()
    print("Figures")
    print(f"    {fig_feasible_rate(results, qubo, args.figures)}")
    print(f"    {fig_circuit_resources(results, qubo, args.figures)}")
    print(f"    {fig_best_routes(results, args.figures)}")
    print(f"    {fig_distance_comparison(results, args.figures)}")
    if qubo is None:
        print("    (QUBO baseline results not found; comparison figures show direct penalty only)")

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2,
                                       default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
    print(f"Saved results     : {args.results}\n")

    hdr = (f"{'Exp':<4} {'Qubits':>6} {'Depth':>6} {'Gates':>6} {'Multi-q':>7} {'Feasible':>9} "
           f"{'Rate %':>7} {'Optimal':>8} {'Best km':>8} {'Classical km':>12}")
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        st, s = r["circuit"], r["simulation"]
        print(f"{name:<4} {r['hamiltonian']['n_qubits']:>6} {st['logical_depth']:>6} "
              f"{sum(st['gates'].values()):>6} {st['n_multi_qubit_gates']:>7} "
              f"{s['feasible_shots']:>9} {100 * s['feasible_rate']:>7.2f} {s['optimal_shots']:>8} "
              f"{s['best_distance']:>8} {s['classical_optimum']:>12}")
    print("(depth = logical, untranspiled)")


if __name__ == "__main__":
    main()
