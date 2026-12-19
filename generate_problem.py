"""Shared transportation problem and the three constraint experiments.

Shared instance
    1 vehicle, 1 depot (start and end), 4 destinations D1..D4,
    symmetric distance matrix in km.

Experiments
    E1  One-hot constraint        visit all 4 destinations exactly once (TSP)
    E2  Cardinality constraint    deliver to exactly 2 destinations
    E3  Weighted inequality       deliver at least 4 weight units

Each experiment is described by
    - its binary decision variables,
    - its linear constraints   sum_j a_j x_j  (==, <=, >=)  b,
    - an objective that maps a feasible assignment to a route length in km.

Run the file to brute-force every experiment and print the comparison table:
    python generate_problem.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from typing import Callable, Sequence

# ---------------------------------------------------------------------------
# 1. Shared transportation problem
# ---------------------------------------------------------------------------

NODES = ["Depot", "D1", "D2", "D3", "D4"]
DEPOT = 0
DESTINATIONS = [1, 2, 3, 4]

DISTANCE = [
    #  Depot  D1  D2  D3  D4
    [0, 8, 18, 5, 12],  # Depot
    [8, 0, 10, 9, 4],  # D1
    [18, 10, 0, 17, 6],  # D2
    [5, 9, 17, 0, 11],  # D3
    [12, 4, 6, 11, 0],  # D4
]

# Goods weight at each destination (used by E3), indexed by node id.
WEIGHT = {1: 1, 2: 2, 3: 3, 4: 2}


def route_length(route: Sequence[int]) -> int:
    """Length in km of Depot -> route[0] -> ... -> route[-1] -> Depot."""
    if not route:
        return 0
    path = [DEPOT, *route, DEPOT]
    return sum(DISTANCE[a][b] for a, b in zip(path, path[1:]))


def shortest_tour(nodes: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    """Shortest depot-to-depot tour visiting every node in `nodes` once."""
    best_len, best_route = None, ()
    for perm in permutations(nodes):
        length = route_length(perm)
        if best_len is None or length < best_len:
            best_len, best_route = length, perm
    return best_len or 0, best_route


def format_route(route: Sequence[int]) -> str:
    return " -> ".join(NODES[i] for i in [DEPOT, *route, DEPOT])


# ---------------------------------------------------------------------------
# Generic constrained binary problem
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Constraint:
    """Linear constraint  sum_j coeffs[j] * x[j]  <sense>  rhs."""

    coeffs: tuple[int, ...]
    sense: str  # "==", "<=", ">="
    rhs: int

    def satisfied(self, x: Sequence[int]) -> bool:
        lhs = sum(a * xi for a, xi in zip(self.coeffs, x))
        if self.sense == "==":
            return lhs == self.rhs
        if self.sense == "<=":
            return lhs <= self.rhs
        if self.sense == ">=":
            return lhs >= self.rhs
        raise ValueError(f"unknown sense {self.sense!r}")


@dataclass
class Problem:
    name: str
    constraint_type: str
    rule: str
    var_names: list[str]
    constraints: list[Constraint]
    # Maps a feasible assignment to (distance_km, route as node ids).
    evaluate: Callable[[Sequence[int]], tuple[int, tuple[int, ...]]]

    @property
    def n_vars(self) -> int:
        return len(self.var_names)

    def is_feasible(self, x: Sequence[int]) -> bool:
        return all(c.satisfied(x) for c in self.constraints)

    def feasible_assignments(self) -> list[tuple[int, ...]]:
        return [x for x in product((0, 1), repeat=self.n_vars) if self.is_feasible(x)]

    # Using brute-force search to find the optimal solution for small problems in classical.
    def brute_force(self) -> dict:
        feasible = self.feasible_assignments()
        best_x, best_dist, best_route = None, None, ()
        for x in feasible:
            dist, route = self.evaluate(x)
            if best_dist is None or dist < best_dist:
                best_x, best_dist, best_route = x, dist, route
        return {
            "n_vars": self.n_vars,
            "n_feasible": len(feasible),
            "optimal_distance": best_dist,
            "optimal_route": best_route,
            "optimal_x": best_x,
        }


# ---------------------------------------------------------------------------
# E1 — One-hot constraint (full TSP over 4 destinations)
#     x[i,p] = 1  if destination i is visited at position p
#     sum_p x[i,p] = 1  for each destination i
#     sum_i x[i,p] = 1  for each position p
# ---------------------------------------------------------------------------

N = len(DESTINATIONS)


def _e1_index(i: int, p: int) -> int:
    """Flat index of x[i,p] with i, p in 0..N-1."""
    return i * N + p


def _e1_constraints() -> list[Constraint]:
    cons = []
    for i in range(N):  # each destination exactly once
        coeffs = [0] * (N * N)
        for p in range(N):
            coeffs[_e1_index(i, p)] = 1
        cons.append(Constraint(tuple(coeffs), "==", 1))
    for p in range(N):  # each position exactly once
        coeffs = [0] * (N * N)
        for i in range(N):
            coeffs[_e1_index(i, p)] = 1
        cons.append(Constraint(tuple(coeffs), "==", 1))
    return cons


def _e1_evaluate(x: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    route = [None] * N
    for i in range(N):
        for p in range(N):
            if x[_e1_index(i, p)]:
                route[p] = DESTINATIONS[i]
    route = tuple(route)
    return route_length(route), route


E1 = Problem(
    name="E1",
    constraint_type="One-Hot",
    rule="Visit all 4, each only once",
    var_names=[f"x_{DESTINATIONS[i]},{p + 1}" for i in range(N) for p in range(N)],
    constraints=_e1_constraints(),
    evaluate=_e1_evaluate,
)


# ---------------------------------------------------------------------------
# E2 — Cardinality constraint
#     x_i = 1 if destination i is visited;  x1 + x2 + x3 + x4 = 2
# ---------------------------------------------------------------------------


def _selection_evaluate(x: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    selected = [d for d, xi in zip(DESTINATIONS, x) if xi]
    return shortest_tour(selected)


E2 = Problem(
    name="E2",
    constraint_type="Cardinality",
    rule="Deliver to exactly 2",
    var_names=[f"x_{d}" for d in DESTINATIONS],
    constraints=[Constraint((1, 1, 1, 1), "==", 2)],
    evaluate=_selection_evaluate,
)


# ---------------------------------------------------------------------------
# E3 — Weighted inequality constraint
#     x_i = 1 if destination i is visited;  1*x1 + 2*x2 + 3*x3 + 2*x4 >= 4
# ---------------------------------------------------------------------------

E3 = Problem(
    name="E3",
    constraint_type="Weighted Inequality",
    rule="Deliver at least 4 weight units",
    var_names=[f"x_{d}" for d in DESTINATIONS],
    constraints=[Constraint(tuple(WEIGHT[d] for d in DESTINATIONS), ">=", 4)],
    evaluate=_selection_evaluate,
)

EXPERIMENTS = [E1, E2, E3]


# ---------------------------------------------------------------------------
# 3. Final comparison
# ---------------------------------------------------------------------------


def main() -> None:
    
    results = {p.name: p.brute_force() for p in EXPERIMENTS}

    for p in EXPERIMENTS:
        r = results[p.name]
        print(f"{p.name} - {p.constraint_type}")
        print(f"  rule             : {p.rule}")
        print(f"  binary variables : {r['n_vars']}")
        print(f"  valid solutions  : {r['n_feasible']}")
        print(f"  optimal route    : {format_route(r['optimal_route'])}")
        print(f"  optimal distance : {r['optimal_distance']} km")
        print()

    header = ["Property", *[p.name for p in EXPERIMENTS]]
    rows = [
        ["Constraint type", *[p.constraint_type for p in EXPERIMENTS]],
        ["Available destinations", *[str(len(DESTINATIONS))] * len(EXPERIMENTS)],
        ["Main rule", *[p.rule for p in EXPERIMENTS]],
        ["Binary decision variables", *[str(results[p.name]["n_vars"]) for p in EXPERIMENTS]],
        ["Valid solutions", *[str(results[p.name]["n_feasible"]) for p in EXPERIMENTS]],
        ["Optimal distance", *[f"{results[p.name]['optimal_distance']} km" for p in EXPERIMENTS]],
    ]
    widths = [max(len(r[c]) for r in [header, *rows]) for c in range(len(header))]
    line = lambda r: " | ".join(v.ljust(w) for v, w in zip(r, widths))
    print(line(header))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(line(r))


if __name__ == "__main__":
    main()
