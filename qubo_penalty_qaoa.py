"""Penalty-based QAOA (p = 1) for the QUBO encodings of E1, E2 and E3.

Pipeline
    1. import the verified QUBO matrices from `qubo_encoding.py`
    2. QUBO -> Ising Hamiltonian  (x_i = (1 - z_i)/2)
           H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j + const
    3. QAOA circuit with p = 1:  H^n -> U_C(gamma) -> U_M(beta) -> measure
           U_C = exp(-i gamma H)   (RZ / RZZ gates),   U_M = exp(-i beta sum X)
    4. verification
           a. diagonal of H  == QUBO energy for every basis state
           b. phases produced by U_C == exp(-i gamma E(x)) for every basis state
    5. circuit diagram  ->  E*_qaoa_circuit.png
    6. ideal simulation (Aer, 5000 shots) at classically optimised (gamma, beta):
           feasible-shot rate, best sampled distance, probability of optimum

Run:
    python penalty_qaoa.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from generate_problem import DEPOT, NODES
from mathematical_encoding import FORMULATIONS
from qubo_encoding import ENCODINGS, QUBO

SHOTS = 5000
SEED = 42


# ---------------------------------------------------------------------------
# 2. QUBO -> Ising
# ---------------------------------------------------------------------------


@dataclass
class Ising:
    n: int
    h: np.ndarray                    # linear  coefficients  (Z_i)
    J: np.ndarray                    # coupling coefficients (Z_i Z_j), upper-triangular
    const: float
    op: SparsePauliOp                # the Hamiltonian as a Pauli operator


def qubo_to_ising(q: QUBO) -> Ising:
    """x_i = (1 - z_i)/2 applied to  E = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j + offset."""
    Q, offset = q.matrix()
    n = q.n_vars
    h = np.zeros(n)
    J = np.zeros((n, n))
    const = offset
    for i in range(n):
        h[i] -= Q[i, i] / 2
        const += Q[i, i] / 2
        for j in range(i + 1, n):
            if Q[i, j] != 0:
                J[i, j] = Q[i, j] / 4
                h[i] -= Q[i, j] / 4
                h[j] -= Q[i, j] / 4
                const += Q[i, j] / 4
    terms = [("I", [0], const)]
    terms += [("Z", [i], h[i]) for i in range(n) if h[i] != 0]
    terms += [("ZZ", [i, j], J[i, j]) for i in range(n) for j in range(i + 1, n) if J[i, j] != 0]
    op = SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify()
    return Ising(n=n, h=h, J=J, const=const, op=op)


def basis_bits(b: int, n: int) -> tuple[int, ...]:
    """Qiskit little-endian: qubit k of basis index b is bit k."""
    return tuple((b >> k) & 1 for k in range(n))


# ---------------------------------------------------------------------------
# 3. QAOA circuit (p = 1, standard X mixer)
# ---------------------------------------------------------------------------


def qaoa_circuit(ising: Ising) -> tuple[QuantumCircuit, Parameter, Parameter]:
    gamma, beta = Parameter("γ"), Parameter("β")
    qc = QuantumCircuit(ising.n, ising.n)
    qc.h(range(ising.n))
    qc.barrier(label="U_C(γ)")
    for i in range(ising.n):                                  # exp(-i γ h_i Z_i)
        if ising.h[i] != 0:
            qc.rz(2 * gamma * ising.h[i], i)
    for i in range(ising.n):                                  # exp(-i γ J_ij Z_i Z_j)
        for j in range(i + 1, ising.n):
            if ising.J[i, j] != 0:
                qc.rzz(2 * gamma * ising.J[i, j], i, j)
    qc.barrier(label="U_M(β)")
    qc.rx(2 * beta, range(ising.n))                           # exp(-i β X_i)
    qc.measure(range(ising.n), range(ising.n))
    return qc, gamma, beta


def cost_layer_only(ising: Ising, gamma_value: float) -> QuantumCircuit:
    """H^n followed by U_C(gamma) only (no mixer, no measurement) for phase checks."""
    qc, gamma, beta = qaoa_circuit(ising)
    qc = qc.assign_parameters({gamma: gamma_value, beta: 0.0})
    qc.remove_final_measurements()
    return qc


# ---------------------------------------------------------------------------
# 4. Verification
# ---------------------------------------------------------------------------


def verify_hamiltonian(q: QUBO, ising: Ising) -> dict:
    """(a) <x|H|x> == E_QUBO(x) for all x.   (b) U_C phases == exp(-i γ E(x))."""
    N = 2 ** ising.n
    diag = ising.op.to_matrix(sparse=True).diagonal().real
    e_qubo = np.array([q.energy(basis_bits(b, ising.n)) for b in range(N)])
    max_err_energy = float(np.abs(diag - e_qubo).max())

    # (b) phases: amplitudes of U_C |+>^n are exp(-i γ E_b)/sqrt(N) up to a global phase
    e_range = e_qubo.max() - e_qubo.min()
    gamma = np.pi / (2 * e_range)                     # keeps every phase inside (-π, π)
    psi = Statevector(cost_layer_only(ising, gamma)).data
    rel = np.angle(psi * np.conj(psi[0]))             # phase relative to basis state 0
    expected = -gamma * (e_qubo - e_qubo[0])
    diff = np.angle(np.exp(1j * (rel - expected)))    # wrap to (-π, π]
    max_err_phase = float(np.abs(diff).max())
    return {
        "n_qubits": ising.n,
        "n_pauli_terms": len(ising.op),
        "basis_states": N,
        "max_energy_error": max_err_energy,
        "max_phase_error": max_err_phase,
        "hamiltonian_min": float(diag.min()),
        "energies": e_qubo,
    }


# ---------------------------------------------------------------------------
# 5. Circuit diagram
# ---------------------------------------------------------------------------


def save_circuit_diagram(name: str, qc: QuantumCircuit, out_dir: Path) -> Path:
    fold = {4: -1, 9: 50}.get(qc.num_qubits, 60)   # -1 = single row
    fig = qc.draw("mpl", fold=fold, style="clifford")
    fig.suptitle(f"{name}: penalty QAOA circuit (p = 1, X mixer, {qc.num_qubits} qubits)",
                 fontsize=13, fontweight="bold")
    out = out_dir / f"{name}_qaoa_circuit.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 6. Ideal simulation
# ---------------------------------------------------------------------------


def _expectation(qc, gamma, beta, g, b, energies) -> float:
    bound = qc.assign_parameters({gamma: g, beta: b})
    bound.remove_final_measurements()
    probs = np.abs(Statevector(bound).data) ** 2
    return float(probs @ energies)


def optimise_angles(qc, gamma, beta, energies, rng) -> tuple[float, float, float]:
    """Coarse grid over (γ, β), then COBYLA refinement; minimises <H>."""
    scale = 1.0 / max(1.0, float(np.abs(energies - energies.min()).max()))
    best = (None, None, np.inf)
    for g in np.linspace(0, 2 * np.pi, 24, endpoint=False) * scale * 4:
        for b in np.linspace(0, np.pi, 12, endpoint=False):
            v = _expectation(qc, gamma, beta, g, b, energies)
            if v < best[2]:
                best = (g, b, v)
    res = minimize(lambda t: _expectation(qc, gamma, beta, t[0], t[1], energies),
                   x0=[best[0], best[1]], method="COBYLA",
                   options={"maxiter": 200, "rhobeg": 0.1 * max(best[1], 0.1)})
    return float(res.x[0]), float(res.x[1]), float(res.fun)


def _helper_pairs(q: QUBO) -> list[tuple[int, int, int]]:
    """(i, j, y) for every helper variable y = x_i x_j (names like 'y_12')."""
    pairs = []
    for h in q.helper_vars:
        y = q.var_names.index(h)
        i, j = (int(ch) - 1 for ch in h.split("_")[1])
        pairs.append((i, j, y))
    return pairs


def classify_shot(name: str, q: QUBO, z: tuple[int, ...]) -> dict:
    """Feasibility of one measured bitstring at three levels.

    original : the problem's own constraint on x (what the route needs)
    helper   : every helper equals the product it stands for, y_ij == x_i x_j
    slack    : the slack bits make the penalised equality hold exactly
    strict   : all of the above  <=>  total penalty energy is zero
    """
    problem, f = FORMULATIONS[name].problem, FORMULATIONS[name].objective
    x = z[: q.n_original]
    original_ok = problem.is_feasible(x)
    helper_pen = sum(x[i] * x[j] - 2 * x[i] * z[y] - 2 * x[j] * z[y] + 3 * z[y]
                     for i, j, y in _helper_pairs(q))
    total_pen = q.energy(z) - f.evaluate(x)
    slack_pen = total_pen - q.helper_penalty * helper_pen
    helper_ok = helper_pen == 0
    slack_ok = abs(slack_pen) < 1e-9
    return {                                   # cumulative levels
        "original": bool(original_ok),
        "original_helper": bool(original_ok and helper_ok),
        "original_helper_slack": bool(original_ok and helper_ok and slack_ok),
        "strict": abs(total_pen) < 1e-9,       # == all penalties zero
    }


def simulate(name: str, q: QUBO, qc, gamma, beta, energies) -> dict:
    problem = FORMULATIONS[name].problem
    classical_opt = problem.brute_force()["optimal_distance"]
    rng = np.random.default_rng(SEED)
    g, b, expect = optimise_angles(qc, gamma, beta, energies, rng)

    sim = AerSimulator(seed_simulator=SEED)
    bound = qc.assign_parameters({gamma: g, beta: b})
    counts = sim.run(bound, shots=SHOTS).result().get_counts()

    level_shots = {"original": 0, "original_helper": 0, "original_helper_slack": 0, "strict": 0}
    optimal = 0
    best_dist, best_x, best_route, best_shots = None, None, None, 0
    energy_sum = 0.0
    for bitstr, c in counts.items():
        z = tuple(int(ch) for ch in reversed(bitstr))        # little-endian -> qubit order
        x = z[: q.n_original]
        energy_sum += c * q.energy(z)
        lv = classify_shot(name, q, z)
        for k, ok in lv.items():
            level_shots[k] += c if ok else 0
        if lv["original"]:
            d, route = problem.evaluate(x)
            if d == classical_opt:
                optimal += c
            if best_dist is None or d < best_dist:
                best_dist, best_x, best_route, best_shots = d, x, route, c
            elif d == best_dist:
                best_shots += c
    feasible = level_shots["original"]
    return {
        "gamma": g, "beta": b, "expectation": expect,
        "shots": SHOTS, "distinct_bitstrings": len(counts),
        "feasible_shots": feasible, "feasible_rate": feasible / SHOTS,
        "feasible_levels": level_shots,
        "strict_feasible_shots": level_shots["strict"],
        "strict_feasible_rate": level_shots["strict"] / SHOTS,
        "optimal_shots": optimal, "optimal_rate": optimal / SHOTS,
        "mean_energy": energy_sum / SHOTS,
        "best_distance": best_dist, "best_x": best_x,
        "best_route": list(best_route) if best_route else [],
        "best_route_names": [NODES[i] for i in (DEPOT, *best_route, DEPOT)] if best_route else [],
        "best_route_shots": best_shots,
        "classical_optimum": classical_opt,
        "counts": counts,
    }


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Penalty QAOA (p=1) for E1-E3.")
    parser.add_argument("--out", type=Path, default=Path("."), help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for name, q in ENCODINGS.items():
        problem = FORMULATIONS[name].problem
        print(f"{'=' * 70}\n{name} — {problem.constraint_type}\n{'=' * 70}")

        ising = qubo_to_ising(q)
        print(f"Ising Hamiltonian : {ising.n} qubits, {len(ising.op)} Pauli terms "
              f"({np.count_nonzero(ising.h)} Z, {np.count_nonzero(ising.J)} ZZ), "
              f"const = {ising.const:g}")

        qc, gamma, beta = qaoa_circuit(ising)
        ops = qc.count_ops()
        print(f"QAOA circuit      : p = 1, depth {qc.depth()}, gates: "
              + ", ".join(f"{k}={v}" for k, v in ops.items() if k not in ("barrier", "measure")))

        v = verify_hamiltonian(q, ising)
        ok = v["max_energy_error"] == 0 and v["max_phase_error"] < 1e-8
        print("Verification")
        print(f"    basis states checked       : {v['basis_states']}")
        print(f"    max |<x|H|x> - E_QUBO(x)|  : {v['max_energy_error']:g}")
        print(f"    max phase error of U_C     : {v['max_phase_error']:.2e} rad")
        print(f"    min eigenvalue of H        : {v['hamiltonian_min']:g}")
        print(f"    RESULT                     : {'PASS' if ok else 'FAIL'}")

        out = save_circuit_diagram(name, qc, args.out)
        print(f"Circuit diagram   : {out}")

        r = simulate(name, q, qc, gamma, beta, v["energies"])
        ones = [problem.var_names[k] for k, val in enumerate(r["best_x"]) if val] if r["best_x"] else []
        print(f"Ideal simulation  ({r['shots']} shots, Aer, seed {SEED})")
        print(f"    optimised angles           : γ = {r['gamma']:.5f}, β = {r['beta']:.5f}")
        print(f"    <H> at optimum             : {r['expectation']:.2f}")
        print(f"    mean sampled energy        : {r['mean_energy']:.2f}")
        print(f"    distinct bitstrings        : {r['distinct_bitstrings']}")
        print(f"    feasible shots (original)  : {r['feasible_shots']} / {r['shots']}  "
              f"({100 * r['feasible_rate']:.2f} %)")
        if q.helper_vars or q.slack_vars:
            lv = r["feasible_levels"]
            print(f"      + helper consistent      : {lv['original_helper']} / {r['shots']}  "
                  f"({100 * lv['original_helper'] / r['shots']:.2f} %)")
            print(f"      + slack consistent       : {lv['original_helper_slack']} / {r['shots']}  "
                  f"({100 * lv['original_helper_slack'] / r['shots']:.2f} %)")
            print(f"      strict (penalty = 0)     : {lv['strict']} / {r['shots']}  "
                  f"({100 * lv['strict'] / r['shots']:.2f} %)")
        print(f"    optimal shots              : {r['optimal_shots']} / {r['shots']}  "
              f"({100 * r['optimal_rate']:.2f} %)")
        print(f"    best sampled distance      : {r['best_distance']} km  "
              f"(classical optimum {r['classical_optimum']} km)  "
              f"-> {', '.join(ones)} = 1,  route {' -> '.join(r['best_route_names'])}")
        print()

        results[name] = {
            "experiment": name,
            "constraint_type": problem.constraint_type,
            "qubo": {"n_vars": q.n_vars, "n_original": q.n_original,
                     "helper_vars": q.helper_vars, "slack_vars": q.slack_vars,
                     "penalty": q.penalty, "helper_penalty": q.helper_penalty,
                     "var_names": q.var_names},
            "ising": {"n_qubits": ising.n, "n_pauli_terms": len(ising.op),
                      "n_z": int(np.count_nonzero(ising.h)),
                      "n_zz": int(np.count_nonzero(ising.J)), "const": ising.const},
            "circuit": {"p": 1, "mixer": "X", "depth": qc.depth(),
                        "gates": {k: int(v) for k, v in ops.items()}},
            "verification": {k: (float(val) if isinstance(val, (np.floating, float)) else int(val))
                             for k, val in v.items() if k != "energies"},
            "simulation": {k: val for k, val in r.items()},
            "bitstring_order": "Qiskit little-endian: rightmost character is qubit 0 = "
                               + q.var_names[0],
        }

    out = args.out / "results" / "qubo_penalty_qaoa_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
    print(f"Saved results     : {out}")


if __name__ == "__main__":
    main()
