"""Direct penalty QAOA cost Hamiltonians for E1, E2 and E3 — no QUBO step.

The objective polynomials of `mathematical_encoding.py` are used as they are
(E3 is degree 4) and a penalty polynomial is added for each constraint of
`generate_problem.py`.  The combined pseudo-Boolean polynomial is mapped to
Pauli-Z operators with  x_i = (I - Z_i)/2.  No helper or slack variables, so the
qubit count equals the number of original decision variables (16 / 4 / 4).

Penalty polynomials (zero on every valid assignment, >= 1 on every invalid one)
    equality   sum_k a_k x_k == r      pen(x) = (sum_k a_k x_k - r)^2
    inequality sum_k a_k x_k >= r      pen(x) = max(0, r - sum_k a_k x_k)^2
               (exact multilinear form via Mobius inversion over all assignments;
                no slack variables, so this term is of higher order)

Penalty weight
    P = (max_x f(x) - min_x f(x)) + 1   over all 2^n assignments,
    the same rule as the QUBO baseline.  Because pen(x) >= 1 on every invalid
    assignment this guarantees  f(x) + P pen(x) > min_valid f  for every invalid x,
    so every global minimum is a valid optimal solution.  The smallest weight that
    would still work (P_min) is reported as well.

Verification (every assignment, 65 536 / 16 / 16)
    H is diagonal; <z|H|z> is compared with  f(x) + P pen(x)  for every basis
    state.  The minimum energy must equal the classical optimum and every
    minimum-energy state must satisfy the original constraints.

Outputs
    direct_penalty/verification/direct_penalty_hamiltonian_verification.json

Run:
    python direct_penalty_hamiltonian.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from itertools import combinations, product
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from qiskit.quantum_info import SparsePauliOp

from generate_problem import E1, E2, E3, Constraint, Problem, format_route
from mathematical_encoding import FORMULATIONS, BinaryPolynomial

PROBLEMS = {"E1": E1, "E2": E2, "E3": E3}


# ---------------------------------------------------------------------------
# basis-state helpers (Qiskit little-endian: bit k of index b = qubit k = x_k)
# ---------------------------------------------------------------------------


def bits(b: int, n: int) -> tuple[int, ...]:
    return tuple((b >> k) & 1 for k in range(n))


def index(x) -> int:
    return sum(int(v) << k for k, v in enumerate(x))


def state_label(name: str, b: int, n: int) -> str:
    x = bits(b, n)
    if name == "E1":                       # rows = destinations, 4 position bits each
        N = 4
        return "|".join("".join(str(x[i * N + p]) for p in range(N)) for i in range(N))
    return "".join(map(str, x))


# ---------------------------------------------------------------------------
# 2. penalty polynomials
# ---------------------------------------------------------------------------


def _poly_add_product(poly: BinaryPolynomial, a: BinaryPolynomial, b: BinaryPolynomial, scale=1.0) -> None:
    """poly += scale * a * b   (x_i^2 = x_i, so monomials just merge indices)."""
    for ka, ca in a.terms.items():
        for kb, cb in b.terms.items():
            poly.add(tuple(sorted(set(ka) | set(kb))), scale * ca * cb)


def _linear(c: Constraint, names: list[str]) -> BinaryPolynomial:
    """sum_k a_k x_k - rhs  as a polynomial (constant term keyed by ())."""
    lin = BinaryPolynomial(names)
    for k, a in enumerate(c.coeffs):
        if a:
            lin.add([k], float(a))
    lin.add([], -float(c.rhs))
    return lin


def equality_penalty(c: Constraint, names: list[str]) -> BinaryPolynomial:
    """(sum_k a_k x_k - rhs)^2"""
    lin = _linear(c, names)
    pen = BinaryPolynomial(names)
    _poly_add_product(pen, lin, lin)
    return pen


def inequality_penalty(c: Constraint, names: list[str]) -> BinaryPolynomial:
    """max(0, rhs - sum_k a_k x_k)^2  as an exact multilinear polynomial (Mobius inversion)."""
    n = len(names)
    assert c.sense == ">="

    def g(S: tuple[int, ...]) -> float:
        lhs = sum(c.coeffs[k] for k in S)
        return float(max(0, c.rhs - lhs) ** 2)

    pen = BinaryPolynomial(names)
    for r in range(n + 1):
        for S in combinations(range(n), r):
            coef = 0.0
            for rr in range(len(S) + 1):
                for T in combinations(S, rr):
                    coef += (-1) ** (len(S) - len(T)) * g(T)
            if abs(coef) > 1e-12:
                pen.add(S, coef)
    return pen


def penalty_polynomial(problem: Problem) -> tuple[BinaryPolynomial, list[str]]:
    names = problem.var_names
    total = BinaryPolynomial(names)
    descriptions = []
    for c in problem.constraints:
        lhs = " + ".join((f"{a}" if a != 1 else "") + names[k] for k, a in enumerate(c.coeffs) if a)
        if c.sense == "==":
            part = equality_penalty(c, names)
            descriptions.append(f"({lhs} - {c.rhs})^2")
        elif c.sense == ">=":
            part = inequality_penalty(c, names)
            descriptions.append(f"max(0, {c.rhs} - ({lhs}))^2")
        else:
            raise NotImplementedError(c.sense)
        for k, v in part.terms.items():
            total.add(k, v)
    return total, descriptions


# ---------------------------------------------------------------------------
# 3. polynomial  ->  Pauli-Z Hamiltonian via  x_i = (I - Z_i)/2
# ---------------------------------------------------------------------------


@dataclass
class CostHamiltonian:
    name: str
    n_qubits: int
    z_terms: dict[tuple[int, ...], float]           # Z_T coefficient, T sorted tuple (() = identity)
    op: SparsePauliOp = field(init=False)

    def __post_init__(self) -> None:
        sparse = [("Z" * len(T), list(T), coef) for T, coef in self.z_terms.items()]
        self.op = SparsePauliOp.from_sparse_list(sparse, num_qubits=self.n_qubits).simplify()

    @property
    def n_pauli_terms(self) -> int:
        return len(self.op)

    @property
    def max_z_order(self) -> int:
        return max(len(T) for T in self.z_terms if abs(self.z_terms[T]) > 1e-12)

    def diagonal_direct(self) -> np.ndarray:
        """<z|H|z> for every basis state, computed from the Z coefficients only."""
        dim = 2 ** self.n_qubits
        b = np.arange(dim)
        diag = np.zeros(dim)
        for T, coef in self.z_terms.items():
            sign = np.ones(dim)
            for q in T:
                sign *= 1.0 - 2.0 * ((b >> q) & 1)      # Z eigenvalue: +1 for 0, -1 for 1
            diag += coef * sign
        return diag

    def diagonal_qiskit(self) -> np.ndarray:
        """<z|H|z> from the Qiskit operator matrix (independent of diagonal_direct)."""
        return np.real(sp.csr_matrix(self.op.to_matrix(sparse=True)).diagonal())


def polynomial_to_hamiltonian(name: str, poly: BinaryPolynomial) -> CostHamiltonian:
    """prod_{i in S} x_i = 2^-|S| sum_{T subset S} (-1)^|T| Z_T"""
    z_terms: dict[tuple[int, ...], float] = {}
    for S, coef in poly.terms.items():
        scale = coef / (2 ** len(S))
        for r in range(len(S) + 1):
            for T in combinations(S, r):
                z_terms[T] = z_terms.get(T, 0.0) + scale * (-1) ** len(T)
    z_terms = {T: v for T, v in z_terms.items() if abs(v) > 1e-12}
    return CostHamiltonian(name=name, n_qubits=len(poly.var_names), z_terms=z_terms)


# ---------------------------------------------------------------------------
# 4. build + verify
# ---------------------------------------------------------------------------


def build_and_verify(name: str) -> dict:
    problem = PROBLEMS[name]
    f = FORMULATIONS[name].objective
    n = problem.n_vars
    dim = 2 ** n
    names = problem.var_names

    pen, pen_desc = penalty_polynomial(problem)

    # classical reference values over ALL assignments
    all_x = [bits(b, n) for b in range(dim)]
    f_all = np.array([f.evaluate(x) for x in all_x])
    pen_all = np.array([pen.evaluate(x) for x in all_x])
    valid = np.array([problem.is_feasible(x) for x in all_x])
    assert np.all(pen_all[valid] == 0), "penalty must vanish on valid assignments"
    assert np.all(pen_all[~valid] >= 1), "penalty must be >= 1 on invalid assignments"
    f_opt = f_all[valid].min()

    # penalty weight
    P = float(f_all.max() - f_all.min()) + 1.0
    gap = (f_opt - f_all[~valid]) / pen_all[~valid]
    P_min = float(max(0.0, gap.max()))                  # strictly greater than this suffices

    # combined polynomial  C(x) = f(x) + P pen(x)
    combined = BinaryPolynomial(names)
    for k, v in f.terms.items():
        combined.add(k, v)
    for k, v in pen.terms.items():
        combined.add(k, P * v)
    target = f_all + P * pen_all

    H = polynomial_to_hamiltonian(name, combined)
    diag_direct = H.diagonal_direct()
    diag_qiskit = H.diagonal_qiskit()
    err_direct = float(np.abs(diag_direct - target).max())
    err_qiskit = float(np.abs(diag_qiskit - target).max())
    err_between = float(np.abs(diag_direct - diag_qiskit).max())

    e_min = float(diag_qiskit.min())
    ground = np.flatnonzero(np.isclose(diag_qiskit, e_min))
    ground_valid = bool(valid[ground].all())
    classical_opt_states = np.flatnonzero(valid & np.isclose(f_all, f_opt))
    ground_matches_classical = set(ground.tolist()) == set(classical_opt_states.tolist())
    # lowest invalid energy, to show the margin the penalty creates
    e_min_invalid = float(diag_qiskit[~valid].min())

    def route_of(b: int) -> str:
        _, route = problem.evaluate(bits(b, n))
        return format_route(route)

    return {
        "experiment": name,
        "constraint_type": problem.constraint_type,
        "n_qubits": n,
        "variables": names,
        "objective": {"n_terms": len(f.terms), "degree": f.degree,
                      "source": "mathematical_encoding.FORMULATIONS (unchanged)"},
        "penalty": {
            "formulas": pen_desc,
            "n_terms": len(pen.terms),
            "degree": pen.degree,
            "weight_P": P,
            "weight_rule": "P = (max_x f - min_x f) + 1 over all assignments",
            "objective_min_all": float(f_all.min()),
            "objective_max_all": float(f_all.max()),
            "minimal_sufficient_weight": P_min,
            "minimal_sufficient_rule": "any P > max_{invalid x} (f_opt - f(x)) / pen(x)",
            "min_penalty_on_invalid": float(pen_all[~valid].min()),
        },
        "hamiltonian": {
            "mapping": "x_i = (I - Z_i)/2",
            "n_pauli_terms": H.n_pauli_terms,
            "max_z_order": H.max_z_order,
            "identity_coefficient": H.z_terms.get((), 0.0),
            "terms_by_order": {str(k): sum(1 for T in H.z_terms if len(T) == k)
                               for k in range(H.max_z_order + 1)},
            "pauli_terms": [{"qubits": list(T), "coefficient": v}
                            for T, v in sorted(H.z_terms.items(), key=lambda kv: (len(kv[0]), kv[0]))],
        },
        "verification": {
            "assignments_checked": dim,
            "max_energy_error_direct": err_direct,
            "max_energy_error_qiskit_matrix": err_qiskit,
            "max_difference_direct_vs_qiskit": err_between,
            "min_energy": e_min,
            "classical_optimum": float(f_opt),
            "min_energy_equals_optimum": bool(np.isclose(e_min, f_opt)),
            "n_ground_states": int(len(ground)),
            "ground_states": [state_label(name, int(b), n) for b in ground],
            "ground_state_routes": sorted({route_of(int(b)) for b in ground}),
            "all_ground_states_valid": ground_valid,
            "ground_states_equal_classical_optima": ground_matches_classical,
            "lowest_invalid_energy": e_min_invalid,
            "n_valid": int(valid.sum()),
            "n_invalid": int((~valid).sum()),
        },
    }


def _pass(r: dict) -> bool:
    v = r["verification"]
    return (v["max_energy_error_direct"] < 1e-9 and v["max_energy_error_qiskit_matrix"] < 1e-9
            and v["min_energy_equals_optimum"] and v["all_ground_states_valid"]
            and v["ground_states_equal_classical_optima"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct penalty cost Hamiltonians (no QUBO).")
    parser.add_argument("--out", type=Path, default=Path("direct_penalty/verification/direct_penalty_hamiltonian_verification.json"))
    args = parser.parse_args()

    results = {}
    for name in PROBLEMS:
        r = build_and_verify(name)
        results[name] = r
        p, h, v = r["penalty"], r["hamiltonian"], r["verification"]
        print(f"{'=' * 72}\n{name} — {r['constraint_type']}   ({r['n_qubits']} qubits)\n{'=' * 72}")
        print(f"Objective     : {r['objective']['n_terms']} terms, degree {r['objective']['degree']}")
        print(f"Penalty       : {p['n_terms']} terms, degree {p['degree']}")
        for d in p["formulas"]:
            print(f"                + P * {d}")
        print(f"Penalty weight: P = {p['weight_P']:g}   (objective range {p['objective_min_all']:g}..{p['objective_max_all']:g}; "
              f"minimal sufficient P > {p['minimal_sufficient_weight']:g})")
        print(f"Hamiltonian   : {h['n_pauli_terms']} Pauli terms, highest Z order {h['max_z_order']}, "
              f"terms by order {h['terms_by_order']}")
        print(f"Verification  : {v['assignments_checked']} assignments")
        print(f"    max |<z|H|z> - (f + P pen)|  direct = {v['max_energy_error_direct']:.3g}, "
              f"qiskit matrix = {v['max_energy_error_qiskit_matrix']:.3g}")
        print(f"    min energy = {v['min_energy']:g}  (classical optimum {v['classical_optimum']:g})")
        print(f"    ground states = {v['n_ground_states']}  all valid = {v['all_ground_states_valid']}  "
              f"equal classical optima = {v['ground_states_equal_classical_optima']}")
        for s_ in v["ground_states"]:
            print(f"        {s_}")
        print(f"    routes: {'; '.join(v['ground_state_routes'])}")
        print(f"    lowest invalid energy = {v['lowest_invalid_energy']:g}")
        print()

    print(f"{'Experiment':<10} {'Qubits':>6} {'Penalty P':>9} {'Pauli terms':>11} {'Max Z order':>11} "
          f"{'Max energy err':>14} {'Ground state':>12}")
    print("-" * 80)
    for name, r in results.items():
        v = r["verification"]
        print(f"{name:<10} {r['n_qubits']:>6} {r['penalty']['weight_P']:>9g} {r['hamiltonian']['n_pauli_terms']:>11} "
              f"{r['hamiltonian']['max_z_order']:>11} "
              f"{max(v['max_energy_error_direct'], v['max_energy_error_qiskit_matrix']):>14.3g} "
              f"{'PASS' if _pass(r) else 'FAIL':>12}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
