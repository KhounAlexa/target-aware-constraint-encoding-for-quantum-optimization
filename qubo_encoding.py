"""QUBO encoding of E1, E2 and E3.

Starts from the algebraic objectives in `mathematical_encoding.py` and the
constraints in `generate_problem.py`, and produces for each experiment an
unconstrained quadratic energy

    E(z) = z^T Q z + offset,      z in {0,1}^m

whose minimum-energy states are exactly the optimal feasible solutions.

    E1  objective + P * sum_c (sum_k a_ck x_k - 1)^2         (8 one-hot rows)
    E2  objective + P * (x_1 + x_2 + x_3 + x_4 - 2)^2
    E3  objective is degree 4  ->  quadratised with helper variables
            y_ij = x_i x_j, enforced by the Rosenberg penalty
            M * (x_i x_j - 2 x_i y_ij - 2 x_j y_ij + 3 y_ij)
        inequality  x_1 + 2x_2 + 3x_3 + 2x_4 >= 4  ->  equality with slack
            x_1 + 2x_2 + 3x_3 + 2x_4 - 4 - (s_0 + 2 s_1 + s_2) = 0
        penalised with P * ( ... )^2

Verification enumerates every bitstring of the QUBO, checks that the ground
states map to feasible solutions with the original optimal distance, and that
for every feasible x the lowest energy over the auxiliary variables equals f(x).

Run:
    python qubo_encoding.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Sequence

import numpy as np

from generate_problem import Constraint
from mathematical_encoding import FORMULATIONS, BinaryPolynomial

# ---------------------------------------------------------------------------
# QUBO container
# ---------------------------------------------------------------------------


@dataclass
class QUBO:
    """Quadratic pseudo-Boolean energy. Keys: () const, (i,) linear, (i,j) quad."""

    var_names: list[str]
    poly: BinaryPolynomial
    n_original: int               # first n_original variables are the problem's x
    helper_vars: list[str] = field(default_factory=list)
    slack_vars: list[str] = field(default_factory=list)
    penalty: float = 0.0
    helper_penalty: float = 0.0

    @property
    def n_vars(self) -> int:
        return len(self.var_names)

    def energy(self, z: Sequence[int]) -> float:
        return self.poly.evaluate(z)

    def matrix(self) -> tuple[np.ndarray, float]:
        """Upper-triangular Q and constant offset:  E = z^T Q z + offset."""
        n = self.n_vars
        Q = np.zeros((n, n))
        offset = 0.0
        for key, c in self.poly.terms.items():
            if len(key) == 0:
                offset += c
            elif len(key) == 1:
                Q[key[0], key[0]] += c
            else:
                Q[key[0], key[1]] += c
        return Q, offset


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _add_squared_penalty(poly: BinaryPolynomial, coeffs: dict[int, float],
                         rhs: float, P: float) -> None:
    """poly += P * (sum_k a_k x_k - rhs)^2   (uses x_k^2 = x_k)."""
    poly.add([], P * rhs * rhs)
    for k, a in coeffs.items():
        poly.add([k], P * (a * a - 2 * rhs * a))
    for (k, a), (l, b) in combinations(coeffs.items(), 2):
        poly.add([k, l], P * 2 * a * b)


def _slack_bits(max_slack: int) -> list[int]:
    """Binary-expansion coefficients that represent every integer 0..max_slack."""
    coeffs, remaining, bit = [], max_slack, 1
    while remaining > 0:
        c = min(bit, remaining)
        coeffs.append(c)
        remaining -= c
        bit *= 2
    return coeffs


def _quadratise(poly: BinaryPolynomial, M: float) -> tuple[BinaryPolynomial, list[str]]:
    """Reduce degree > 2 terms with helper variables y = x_i x_j (Rosenberg)."""
    names = list(poly.var_names)
    terms = dict(poly.terms)
    helpers: list[str] = []
    penalties: list[tuple[int, int, int]] = []       # (i, j, y)

    while max((len(k) for k in terms), default=0) > 2:
        # pick the pair that appears in the most high-order terms
        count: dict[tuple[int, int], int] = {}
        for key in terms:
            if len(key) > 2:
                for pair in combinations(key, 2):
                    count[pair] = count.get(pair, 0) + 1
        (i, j) = max(count, key=count.get)
        y = len(names)
        names.append(f"y_{names[i]}{names[j]}".replace("x_", ""))
        helpers.append(names[-1])
        penalties.append((i, j, y))
        new_terms: dict[tuple[int, ...], float] = {}
        for key, c in terms.items():
            if len(key) > 2 and i in key and j in key:
                key = tuple(sorted((set(key) - {i, j}) | {y}))
            new_terms[key] = new_terms.get(key, 0.0) + c
        terms = new_terms

    out = BinaryPolynomial(names, terms)
    for i, j, y in penalties:                     # M*(x_i x_j - 2 x_i y - 2 x_j y + 3 y)
        out.add([i, j], M)
        out.add([i, y], -2 * M)
        out.add([j, y], -2 * M)
        out.add([y], 3 * M)
    return out, helpers


def _objective_range(poly: BinaryPolynomial) -> float:
    vals = [poly.evaluate(z) for z in product((0, 1), repeat=len(poly.var_names))]
    return max(vals) - min(vals)


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------


def encode(name: str) -> QUBO:
    form = FORMULATIONS[name]
    problem, f = form.problem, form.objective
    n_x = len(f.var_names)

    # penalty larger than any possible objective change -> a single unit of
    # constraint violation always costs more than it can gain
    P = _objective_range(f) + 1

    poly = BinaryPolynomial(list(f.var_names), dict(f.terms))
    helpers: list[str] = []
    M = 0.0
    if f.degree > 2:
        M = P
        poly, helpers = _quadratise(poly, M)

    slack: list[str] = []
    for c in problem.constraints:
        coeffs = {k: float(a) for k, a in enumerate(c.coeffs) if a}
        if c.sense == "==":
            _add_squared_penalty(poly, coeffs, c.rhs, P)
        else:
            # a.x >= b  ->  a.x - b - s = 0,  0 <= s <= max(a.x) - b
            # a.x <= b  ->  a.x - b + s = 0,  0 <= s <= b - min(a.x)
            if c.sense == ">=":
                max_s = int(sum(abs(a) for a in coeffs.values()) - c.rhs)
                sign = -1.0
            else:
                max_s = int(c.rhs)
                sign = +1.0
            for b in _slack_bits(max_s):
                idx = len(poly.var_names)
                poly.var_names.append(f"s_{len(slack)}")
                slack.append(poly.var_names[-1])
                coeffs[idx] = sign * b
            _add_squared_penalty(poly, coeffs, c.rhs, P)

    return QUBO(var_names=poly.var_names, poly=poly, n_original=n_x,
                helper_vars=helpers, slack_vars=slack, penalty=P, helper_penalty=M)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify(name: str, q: QUBO) -> dict:
    form = FORMULATIONS[name]
    problem, f = form.problem, form.objective
    n_x, n_aux = q.n_original, q.n_vars - q.n_original

    classical_opt = problem.brute_force()["optimal_distance"]

    # lowest energy over the auxiliary variables for every x
    best_aux_energy: dict[tuple[int, ...], float] = {}
    for x in product((0, 1), repeat=n_x):
        best_aux_energy[x] = min(q.energy(x + aux)
                                 for aux in product((0, 1), repeat=n_aux))

    e_min = min(best_aux_energy.values())
    ground = [x for x, e in best_aux_energy.items() if abs(e - e_min) < 1e-9]
    ground_feasible = all(problem.is_feasible(x) for x in ground)
    ground_distance = [problem.evaluate(x)[0] for x in ground]

    # every feasible x must have energy == f(x); every infeasible x must sit
    # strictly above the classical optimum
    feasible_ok = all(abs(best_aux_energy[x] - f.evaluate(x)) < 1e-9
                      for x in map(tuple, problem.feasible_assignments()))
    infeasible_ok = all(best_aux_energy[x] > classical_opt + 1e-9
                        for x in best_aux_energy if not problem.is_feasible(x))

    return {
        "n_total": q.n_vars,
        "n_original": n_x,
        "n_helper": len(q.helper_vars),
        "n_slack": len(q.slack_vars),
        "penalty": q.penalty,
        "helper_penalty": q.helper_penalty,
        "n_terms": len(q.poly.terms),
        "ground_energy": e_min,
        "ground_states": ground,
        "ground_feasible": ground_feasible,
        "ground_distance": ground_distance,
        "classical_optimum": classical_opt,
        "energy_matches_optimum": abs(e_min - classical_opt) < 1e-9,
        "feasible_energies_ok": feasible_ok,
        "infeasible_above_opt": infeasible_ok,
    }


ENCODINGS = {name: encode(name) for name in FORMULATIONS}


def main() -> None:
    for name, q in ENCODINGS.items():
        p = FORMULATIONS[name].problem
        r = verify(name, q)
        print(f"{'=' * 70}\n{name} — {p.constraint_type}\n{'=' * 70}")
        print(f"QUBO variables : {r['n_total']}  "
              f"= {r['n_original']} original + {r['n_helper']} helper + {r['n_slack']} slack")
        if q.helper_vars:
            print(f"  helper vars  : {', '.join(q.helper_vars)}  (penalty M = {r['helper_penalty']:g})")
        if q.slack_vars:
            print(f"  slack vars   : {', '.join(q.slack_vars)}")
        print(f"Penalty P      : {r['penalty']:g}")
        print(f"QUBO energy E(z) =  ({r['n_terms']} terms)")
        print("    " + str(q.poly))
        print("Verification")
        print(f"    classical optimum          : {r['classical_optimum']} km")
        print(f"    QUBO ground energy         : {r['ground_energy']:g}")
        print(f"    energy == optimum          : {r['energy_matches_optimum']}")
        for x, d in zip(r["ground_states"], r["ground_distance"]):
            ones = [p.var_names[k] for k, v in enumerate(x) if v]
            print(f"    ground state               : {', '.join(ones)} = 1  "
                  f"-> feasible={p.is_feasible(x)}, distance={d} km")
        print(f"    all ground states feasible : {r['ground_feasible']}")
        print(f"    feasible x: E == f(x)      : {r['feasible_energies_ok']}")
        print(f"    infeasible x: E > optimum  : {r['infeasible_above_opt']}")
        ok = (r["energy_matches_optimum"] and r["ground_feasible"]
              and r["feasible_energies_ok"] and r["infeasible_above_opt"])
        print(f"    RESULT                     : {'PASS' if ok else 'FAIL'}")
        print()


if __name__ == "__main__":
    main()
