"""Explicit mathematical formulation of E1, E2 and E3.

`generate_problem.py` evaluates the objective procedurally (it rebuilds the
route and sums the distances).  A quantum algorithm needs the objective as an
algebraic expression in the binary decision variables instead.  This file
builds that expression for each experiment and verifies it against the
brute-force results.

    E1  (one-hot, x_{i,p} = 1 if destination i is at position p)
        f(x) = sum_i d(0,i) x_{i,1}  +  sum_i d(i,0) x_{i,4}
             + sum_{p=1}^{3} sum_{i != j} d(i,j) x_{i,p} x_{j,p+1}
        s.t. sum_p x_{i,p} = 1 (each i),   sum_i x_{i,p} = 1 (each p)

    E2  (cardinality, x_i = 1 if destination i is visited)
        f(x) = sum_{i<j} [ d(0,i) + d(i,j) + d(j,0) ] x_i x_j
        s.t. x_1 + x_2 + x_3 + x_4 = 2
        (exact because exactly one pair term is active)

    E3  (weighted inequality, x_i = 1 if destination i is visited)
        f(x) = sum_{S != {}} c_S prod_{i in S} x_i
        with c_S chosen (Mobius inversion) so that f equals the shortest
        depot tour of every visited subset.  Exact for all 2^4 subsets, but
        contains cubic and quartic terms because the tour of 3 or 4
        destinations depends on the visiting order.
        s.t. x_1 + 2 x_2 + 3 x_3 + 2 x_4 >= 4

Run:
    python mathematical_encoding.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Sequence

from generate_problem import (
    DEPOT,
    DESTINATIONS,
    DISTANCE,
    E1,
    E2,
    E3,
    Constraint,
    shortest_tour,
)

N = len(DESTINATIONS)


# ---------------------------------------------------------------------------
# Polynomial over binary variables  (pseudo-Boolean function)
# ---------------------------------------------------------------------------


@dataclass
class BinaryPolynomial:
    """sum_T  coef[T] * prod_{k in T} x_k,   T a sorted tuple of var indices."""

    var_names: list[str]
    terms: dict[tuple[int, ...], float] = field(default_factory=dict)

    def add(self, indices: Sequence[int], coef: float) -> None:
        key = tuple(sorted(set(indices)))
        self.terms[key] = self.terms.get(key, 0.0) + coef
        if abs(self.terms[key]) < 1e-12:
            del self.terms[key]

    def evaluate(self, x: Sequence[int]) -> float:
        total = 0.0
        for key, coef in self.terms.items():
            if all(x[k] for k in key):
                total += coef
        return total

    @property
    def degree(self) -> int:
        return max((len(k) for k in self.terms), default=0)

    def __str__(self) -> str:
        parts = []
        for key in sorted(self.terms, key=lambda k: (len(k), k)):
            coef = self.terms[key]
            mono = "·".join(self.var_names[k] for k in key) or "1"
            c = f"{coef:g}"
            parts.append(f"{c}·{mono}" if key else c)
        return " + ".join(parts) if parts else "0"


def _fmt_constraint(c: Constraint, names: list[str]) -> str:
    terms = [(f"{a}" if a != 1 else "") + names[k] for k, a in enumerate(c.coeffs) if a]
    return " + ".join(terms) + f" {c.sense} {c.rhs}"


# ---------------------------------------------------------------------------
# E1 — quadratic objective in the position variables
# ---------------------------------------------------------------------------


def _idx(i: int, p: int) -> int:  # x_{i,p} with i, p in 0..N-1
    return i * N + p


def objective_E1() -> BinaryPolynomial:
    f = BinaryPolynomial(E1.var_names)
    for i, d_i in enumerate(DESTINATIONS):
        f.add([_idx(i, 0)], DISTANCE[DEPOT][d_i])        # depot -> first stop
        f.add([_idx(i, N - 1)], DISTANCE[d_i][DEPOT])    # last stop -> depot
    for p in range(N - 1):                               # consecutive stops
        for i, d_i in enumerate(DESTINATIONS):
            for j, d_j in enumerate(DESTINATIONS):
                if i != j:
                    f.add([_idx(i, p), _idx(j, p + 1)], DISTANCE[d_i][d_j])
    return f


# ---------------------------------------------------------------------------
# E2 — quadratic objective in the selection variables
# ---------------------------------------------------------------------------


def objective_E2() -> BinaryPolynomial:
    f = BinaryPolynomial(E2.var_names)
    for (i, d_i), (j, d_j) in combinations(enumerate(DESTINATIONS), 2):
        tour = DISTANCE[DEPOT][d_i] + DISTANCE[d_i][d_j] + DISTANCE[d_j][DEPOT]
        f.add([i, j], tour)
    return f


# ---------------------------------------------------------------------------
# E3 — exact multilinear objective in the selection variables
# ---------------------------------------------------------------------------


def objective_E3() -> BinaryPolynomial:
    """Mobius inversion of  g(S) = shortest tour over subset S."""
    f = BinaryPolynomial(E3.var_names)
    g = {}
    for r in range(N + 1):
        for S in combinations(range(N), r):
            g[S] = shortest_tour([DESTINATIONS[i] for i in S])[0]
    for S, gS in g.items():
        if not S:
            continue
        # c_S = sum_{T subset S} (-1)^{|S|-|T|} g(T)
        c = 0.0
        for r in range(len(S) + 1):
            for T in combinations(S, r):
                c += (-1) ** (len(S) - len(T)) * g[T]
        f.add(S, c)
    return f


# ---------------------------------------------------------------------------
# Verification against generate_problem.py
# ---------------------------------------------------------------------------


@dataclass
class Formulation:
    problem: object
    objective: BinaryPolynomial

    def verify(self) -> dict:
        """Check f(x) == procedural objective on every feasible x."""
        feasible = self.problem.feasible_assignments()
        mismatches = 0
        best_val, best_x = None, None
        for x in feasible:
            alg = self.objective.evaluate(x)
            proc, _ = self.problem.evaluate(x)
            if abs(alg - proc) > 1e-9:
                mismatches += 1
            if best_val is None or alg < best_val:
                best_val, best_x = alg, x
        return {
            "n_vars": len(self.objective.var_names),
            "n_terms": len(self.objective.terms),
            "degree": self.objective.degree,
            "n_feasible": len(feasible),
            "mismatches": mismatches,
            "optimal_value": best_val,
            "optimal_x": best_x,
        }


FORMULATIONS = {
    "E1": Formulation(E1, objective_E1()),
    "E2": Formulation(E2, objective_E2()),
    "E3": Formulation(E3, objective_E3()),
}


def main() -> None:
    for name, form in FORMULATIONS.items():
        p = form.problem
        print(f"{'=' * 70}\n{name} — {p.constraint_type}\n{'=' * 70}")
        print(f"Decision variables ({p.n_vars}): {', '.join(p.var_names)}")
        print("Objective  minimize f(x) =")
        print("    " + str(form.objective))
        print("Subject to")
        for c in p.constraints:
            print("    " + _fmt_constraint(c, p.var_names))
        print(f"    {', '.join(p.var_names)} in {{0, 1}}")

        r = form.verify()
        ones = [p.var_names[k] for k, v in enumerate(r["optimal_x"]) if v]
        print("Verification")
        print(f"    polynomial degree       : {r['degree']}  ({r['n_terms']} terms)")
        print(f"    feasible assignments    : {r['n_feasible']}")
        print(f"    mismatches vs. code     : {r['mismatches']}")
        print(f"    optimal value           : {r['optimal_value']:g} km")
        print(f"    optimal assignment      : {', '.join(ones)} = 1")
        print()


if __name__ == "__main__":
    main()
