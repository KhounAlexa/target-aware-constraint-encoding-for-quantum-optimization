"""Constraint support of the Choco-Q commuting driver on E1 / E2 / E3.

Uses the official implementation (https://github.com/JanusQ/Choco-Q, checked out under
CHOCOQ_ROOT) exactly as the authors do:

    model        chocoq.model.LinearConstrainedBinaryOptimization
                   addConstr   -> inequality constraints get unary binary slack variables
                   lin_constr_mtx, get_feasible_solution (initial state), driver_bitstr
    driver basis chocoq.utils.linear_system.find_basic_solution  (null space of A)
    driver term  chocoq.solvers.qiskit.circuit.hdi_decompose.driver_component
                   one term per basis vector v:  H_v = |s><s_bar| + |s_bar><s|  on the
                   qubits where v != 0  (s_i = 1 for v_i = +1, s_i = 0 for v_i = -1; the
                   authors' conversion  `0 if v_i == -1 else 1`  is applied verbatim)

Nothing is assumed about the driver: every term's circuit unitary is compared with the
authors' own reference exp(-i*theta*H_v), and the transition graph of the full driver
H_d = sum_v H_v is enumerated over all basis states.  Feasibility is always checked with
the ORIGINAL constraints of generate_problem.py (and, for E3, also with the authors'
slack equality).  Nothing of the project is modified and no quantum simulation is run.

Output
    choco_q/verification/choco_q_constraint_support.json
    findings/verification/E{n}_chocoq_driver_route.png

Run:
    python choco_q_constraint_support.py            # all three experiments
    python choco_q_constraint_support.py E2         # one experiment
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
import warnings
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

from generate_problem import DEPOT, DISTANCE, NODES, WEIGHT
from mathematical_encoding import FORMULATIONS
from mixer_example_figures import CLASS_TEXT, CONSTRAINT_TEXT

CLASS_LABEL = {**CLASS_TEXT, "UNSUPPORTED": "Unsupported"}
# figure label (the stored classification in the JSON follows the project rule and is unchanged)
DISPLAY_CLASS = {"E1": "Constraint-preserving,\nlimited reachability",
                 "E2": "Constraint-preserving,\nfull reachability",
                 "E3": "Partial support,\ninequality not preserved"}
TITLE_TYPE = {"E3": "Inequality"}   # figure title wording (constraint_type in the JSON is unchanged)
from verification_route_figures import (C_FADE, C_VI_LIGHT, _badge, _figure, _highlight,
                                        _move_arrow, _panel, _ring, _route_from_state,
                                        _summary)
from visualize_problem import C_ROUTE, POS, _draw_nodes, _draw_route, _edge_label
from xy_constraint_support import C_OPT, C_TEXT, C_VI, C_VV, N, PROBLEMS

CHOCOQ_ROOT = Path(os.environ.get("CHOCOQ_ROOT", "/home/ubuntu/quantum/external/Choco-Q"))
OUT_JSON = Path("choco_q/verification/choco_q_constraint_support.json")
FIG_DIR = Path("findings/verification")


# ---------------------------------------------------------------------------------------
# 1. load the authors' code (model + driver) without their solver / provider stack
# ---------------------------------------------------------------------------------------
def load_chocoq():
    """Import chocoq.model and the driver builder from the checked-out repository.

    chocoq/__init__.py imports every solver and provider (gurobipy, mqt.ddsim, IBM runtime);
    none of that is needed to construct the driver, so the package is registered with its
    path only, gurobipy is replaced by an empty stub (it is only used for the authors'
    classical optimiser, which we do not call) and the provider module by a bare class.
    """
    if "chocoq" in sys.modules:
        return sys.modules["chocoq"]._loaded
    pkg_dir = CHOCOQ_ROOT / "chocoq"
    assert pkg_dir.is_dir(), f"Choco-Q checkout not found at {CHOCOQ_ROOT}"

    gp = types.ModuleType("gurobipy")
    gp.Model, gp.LinExpr = object, object
    gp.GRB = types.SimpleNamespace(BINARY="B", MINIMIZE=1, MAXIMIZE=-1, OPTIMAL=2)
    sys.modules.setdefault("gurobipy", gp)

    for name in ("chocoq", "chocoq.solvers", "chocoq.solvers.qiskit", "chocoq.solvers.qiskit.circuit"):
        mod = types.ModuleType(name)
        mod.__path__ = [str(CHOCOQ_ROOT / name.replace(".", "/"))]
        sys.modules[name] = mod
    prov = types.ModuleType("chocoq.solvers.qiskit.provider")
    prov.Provider = type("Provider", (), {})
    sys.modules["chocoq.solvers.qiskit.provider"] = prov

    lcbo = importlib.import_module("chocoq.model.lin_constr_bin_opt")
    ls = importlib.import_module("chocoq.utils.linear_system")
    hdi = importlib.import_module("chocoq.solvers.qiskit.circuit.hdi_decompose")
    loaded = types.SimpleNamespace(Lcbo=lcbo.LinearConstrainedBinaryOptimization, ls=ls, hdi=hdi)
    sys.modules["chocoq"]._loaded = loaded
    return loaded


# ---------------------------------------------------------------------------------------
# 2. build the Choco-Q model of one experiment from the project's own definitions
# ---------------------------------------------------------------------------------------
def build_model(name: str, cq):
    problem, form = PROBLEMS[name], FORMULATIONS[name]
    m = cq.Lcbo()
    x = m.addVars(problem.n_vars, name="x")
    obj = None
    for idx, coeff in form.objective.terms.items():        # same objective as the project
        term = coeff
        for i in idx:
            term = term * x[i]
        obj = term if obj is None else obj + term
    m.setObjective(obj, "min")
    for c in problem.constraints:                          # original constraints, unchanged
        expr = None
        for j, a in enumerate(c.coeffs):
            if a:
                expr = a * x[j] if expr is None else expr + a * x[j]
        if c.sense == "==":
            m.addConstr(expr == c.rhs)
        elif c.sense == ">=":
            m.addConstr(expr >= c.rhs)                     # authors' addConstr adds slacks
        else:
            m.addConstr(expr <= c.rhs)
    return m, problem


def driver_terms(m, cq):
    """(vector, qubits, pattern) per driver term, converted exactly like commute_compnt."""
    terms = []
    for v in np.asarray(m.driver_bitstr, dtype=float):
        qubits = np.nonzero(v)[0].tolist()
        pattern = [0 if e == -1 else 1 for e in v if e != 0]
        terms.append((v, qubits, pattern))
    return terms


# ---------------------------------------------------------------------------------------
# 3. verify one driver term's circuit against the authors' reference unitary
# ---------------------------------------------------------------------------------------
def verify_term_circuit(cq, qubits, pattern, theta=0.7) -> dict:
    """Build driver_component on k data qubits (+2 ancillas, mcx_mode='constant' as in
    ChocoSolver) and compare with exp(-i*theta*(|s><s_bar| + h.c.))."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    k = len(qubits)
    qc = QuantumCircuit(k + 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # mcx(mode=...) deprecation only
        cq.hdi.driver_component(qc, list(range(k)), [k, k + 1], pattern, theta, "constant")
        U = Operator(qc).data
    dim = 2 ** k
    # ancillas start and must end in |0>: keep the block anc=00 -> anc=00
    U00 = U[:dim, :dim]
    anc_leak = float(np.max(np.abs(U[dim:, :dim])))
    s = sum(b << i for i, b in enumerate(pattern))         # qubit i <-> bit i (little endian)
    sbar = s ^ (dim - 1)
    H = np.zeros((dim, dim))
    H[s, sbar] = H[sbar, s] = 1.0
    ref = expm(-1j * theta * H)
    # compare up to a global phase
    nz = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    phase = U00[nz] / ref[nz]
    err = float(np.max(np.abs(U00 - phase * ref)))
    return {"n_qubits": k, "pattern": "".join(map(str, pattern)), "ancilla_leak": anc_leak,
            "max_abs_error_vs_exp(-i theta H)": err, "circuit_ok": err < 1e-8 and anc_leak < 1e-8,
            "depth_logical": qc.depth(), "n_gates_logical": sum(qc.count_ops().values())}


# ---------------------------------------------------------------------------------------
# 4. transition graph of the full driver over all 2^n basis states
# ---------------------------------------------------------------------------------------
def bits_of(b: int, n: int) -> tuple[int, ...]:
    return tuple((b >> i) & 1 for i in range(n))           # variable i <-> bit i


def analyse(name: str, cq) -> dict:
    m, problem = build_model(name, cq)
    n_orig, n = problem.n_vars, len(m.variables)
    A = np.asarray(m.lin_constr_mtx, dtype=float)
    terms = driver_terms(m, cq)
    init = [int(v) for v in m.get_feasible_solution()]     # authors' initial basis state
    init_b = sum(b << i for i, b in enumerate(init))
    dim = 1 << n
    states = np.arange(dim)
    bitmat = ((states[:, None] >> np.arange(n)) & 1).astype(np.int8)   # dim x n

    valid_orig = np.array([problem.is_feasible(tuple(row[:n_orig])) for row in bitmat])
    valid_eq = np.all(bitmat @ A[:, :-1].T == A[:, -1], axis=1) if len(A) else np.ones(dim, bool)

    # edges b -> b' for every term (pattern s <-> complement on the term's qubits)
    edges = []
    adj = [[] for _ in range(dim)]
    for v, qubits, pattern in terms:
        s = np.array(pattern, dtype=np.int8)
        match = np.all(bitmat[:, qubits] == s, axis=1)
        flip = sum(1 << q for q in qubits)
        for b in states[match]:
            b2 = int(b) ^ flip
            edges.append((int(b), b2))
            adj[int(b)].append(b2)
            adj[b2].append(int(b))
    counts = {"valid_valid": 0, "valid_invalid": 0, "invalid_invalid": 0}
    eq_counts = {"eq_eq": 0, "eq_noneq": 0, "noneq_noneq": 0}
    for a, b in edges:
        va, vb = valid_orig[a], valid_orig[b]
        counts["valid_valid" if va and vb else "valid_invalid" if va or vb else "invalid_invalid"] += 1
        ea, eb = valid_eq[a], valid_eq[b]
        eq_counts["eq_eq" if ea and eb else "eq_noneq" if ea or eb else "noneq_noneq"] += 1
    counts["total"] = len(edges)

    # reachability from the authors' single initial state
    seen = {init_b}
    queue = deque([init_b])
    while queue:
        u = queue.popleft()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                queue.append(w)
    reach = np.zeros(dim, bool)
    reach[list(seen)] = True
    valid_idx = np.flatnonzero(valid_orig)
    reach_valid = np.flatnonzero(valid_orig & reach)
    # distinct ORIGINAL assignments (slack bits dropped) among valid / reachable states
    orig_valid = {tuple(bitmat[b, :n_orig]) for b in valid_idx}
    orig_reach_valid = {tuple(bitmat[b, :n_orig]) for b in reach_valid}
    orig_reach_invalid = {tuple(bitmat[b, :n_orig]) for b in np.flatnonzero(~valid_orig & reach)}
    bf = problem.brute_force()
    opt_val = bf["optimum"] if "optimum" in bf else min(problem.evaluate(x)[0] for x in orig_valid)
    opt_x = sorted(x for x in orig_valid if problem.evaluate(x)[0] == opt_val)
    opt_reach = [x for x in opt_x if x in orig_reach_valid]

    preserved = counts["valid_invalid"] == 0
    all_reach = len(orig_reach_valid) == len(orig_valid)
    # connected components of the VALID states under the driver graph (disconnected feasible solutions)
    comp_of, comps = {}, []
    for s0 in np.flatnonzero(valid_orig):
        if int(s0) in comp_of:
            continue
        stack, members = [int(s0)], set()
        while stack:
            u = stack.pop()
            if u in members or not valid_orig[u]:
                continue
            members.add(u)
            stack.extend(adj[u])
        for u in members:
            comp_of[u] = len(comps)
        origs = {tuple(bitmat[b, :n_orig]) for b in members}
        comps.append({
            "valid_assignments": len(origs),
            "contains_initial_state": int(init_b) in members,
            "contains_optimum": any(x in origs for x in opt_x),
            "best_value": float(min(problem.evaluate(list(x))[0] for x in origs)),
        })
    comps = {"n_components": len(comps), "components": comps}
    if not opt_reach:
        cls = "UNSUPPORTED"
    elif preserved and all_reach:
        cls = "SUPPORTED"
    else:
        cls = "PARTIAL"
    entries = sorted({float(e) for v, _, _ in terms for e in v if e != 0})
    circuits = [verify_term_circuit(cq, q, p) for _, q, p in terms]
    return {
        "experiment": name, "constraint_type": problem.constraint_type,
        "n_original_variables": n_orig, "n_slack_variables": n - n_orig, "n_qubits": n,
        "constraints_chocoq": [str(c) for c in m.constraints],
        "lin_constr_mtx": A.tolist(),
        "driver": {
            "method": "null-space basis of A (chocoq.utils.linear_system.find_basic_solution)",
            "n_terms": len(terms), "vectors": [v.tolist() for v, _, _ in terms],
            "terms": [{"qubits": q, "pattern": "".join(map(str, p)),
                       "A_dot_v_is_zero": bool(np.allclose(A[:, :-1] @ v, 0))}
                      for v, q, p in terms],
            "entries": entries, "entries_in_{-1,0,1}": all(e in (-1.0, 1.0) for e in entries),
            "circuit_check": circuits,
        },
        "initial_state": {"method": "first feasible basis state (get_feasible_solution)",
                          "bits": init, "assignment": tuple(init[:n_orig]),
                          "valid_original": bool(valid_orig[init_b])},
        "valid_states_original": int(valid_orig.sum()), "distinct_valid_assignments": len(orig_valid),
        "transitions_original_constraints": counts,
        "transitions_slack_equality": eq_counts,
        "reachability": {
            "states_reachable": int(reach.sum()),
            "valid_assignments_reachable": len(orig_reach_valid),
            "invalid_assignments_reachable": len(orig_reach_invalid),
            "optimal_value": float(opt_val), "optimal_assignments": [list(x) for x in opt_x],
            "optimum_reachable": bool(opt_reach),
        },
        "feasible_components": comps,
        "classification": cls,
        "_bitmat": bitmat, "_valid": valid_orig, "_reach": reach, "_terms": terms,
        "_adj": adj, "_n_orig": n_orig,
    }


# ---------------------------------------------------------------------------------------
# 5. before / after example from the optimum (first applicable driver term)
# ---------------------------------------------------------------------------------------
def best_reachable(r: dict, problem, b0: int) -> dict:
    """Best valid state reachable from b0 under the driver graph and a shortest path of terms to it."""
    n_orig, bitmat, adj, valid = r["_n_orig"], r["_bitmat"], r["_adj"], r["_valid"]
    masks = [sum(1 << q for q in qubits) for _, qubits, _ in r["_terms"]]
    parent, depth = {b0: None}, {b0: 0}
    queue = deque([b0])
    while queue:
        u = queue.popleft()
        for w in adj[u]:
            if w not in parent:
                parent[w] = u
                depth[w] = depth[u] + 1
                queue.append(w)
    cands = [b for b in parent if valid[b]]
    best = min(cands, key=lambda b: (problem.evaluate(tuple(int(x) for x in bitmat[b, :n_orig]))[0], depth[b], b))
    path = []
    b = best
    while parent[b] is not None:
        a = parent[b]
        path.append({"term_index": masks.index(a ^ b), "vector_number": masks.index(a ^ b) + 1,
                     "from": [int(x) for x in bitmat[a, :n_orig]], "to": [int(x) for x in bitmat[b, :n_orig]]})
        b = a
    path.reverse()
    x = tuple(int(v) for v in bitmat[best, :n_orig])
    return {"assignment": list(x), "bits": [int(v) for v in bitmat[best]],
            "value": float(problem.evaluate(x)[0]), "n_moves": len(path), "path": path}


# which state the before/after example starts from: the authors' initial feasible state
# (get_feasible_solution) or the classical optimum
EXAMPLE_START = {"E1": "initial", "E2": "initial", "E3": "initial"}


def example_move(r: dict, problem, start: str = "optimum") -> dict:
    n_orig, bitmat = r["_n_orig"], r["_bitmat"]
    if start == "initial":
        # the authors' actual initial state (all bits, slack included) as produced by the model
        init = tuple(int(x) for x in r["initial_state"]["bits"])
        b0 = next(b for b in range(len(bitmat)) if tuple(int(x) for x in bitmat[b]) == init)
    else:
        opt_x = tuple(r["reachability"]["optimal_assignments"][0])
        # the optimum with slack bits chosen so that the authors' equality holds (if any)
        cands = [b for b in range(len(bitmat)) if tuple(bitmat[b, :n_orig]) == opt_x]
        A = np.asarray(r["lin_constr_mtx"])
        eq = [b for b in cands if np.all(bitmat[b] @ A[:, :-1].T == A[:, -1])] if len(A) else cands
        b0 = eq[0] if eq else cands[0]
    applicable = []
    for k, (v, qubits, pattern) in enumerate(r["_terms"]):
        if all(bitmat[b0, q] == p for q, p in zip(qubits, pattern)) or \
           all(bitmat[b0, q] == 1 - p for q, p in zip(qubits, pattern)):
            applicable.append((k, v, qubits))
    if start == "initial":
        # from the initial state: the applicable term whose result is valid with the lowest objective
        def key(t):
            x = tuple(int(b) for b in bitmat[b0 ^ sum(1 << q for q in t[2]), :n_orig])
            return (0, problem.evaluate(x)[0]) if problem.is_feasible(x) else (1, 0)
        applicable.sort(key=key)
    for k, v, qubits in applicable[:1]:
        if True:
            b1 = b0 ^ sum(1 << q for q in qubits)
            before, after = tuple(int(x) for x in bitmat[b0]), tuple(int(x) for x in bitmat[b1])
            bv, av = problem.is_feasible(before[:n_orig]), problem.is_feasible(after[:n_orig])
            best = best_reachable(r, problem, b0) if start == "initial" else None
            return {"start": start, "best_reachable": best,
                    "term_index": k, "vector_number": k + 1, "vector": v.tolist(),
                    "qubits": qubits, "before": before, "after": after,
                    "before_assignment": before[:n_orig], "after_assignment": after[:n_orig],
                    "before_valid": bool(bv), "after_valid": bool(av),
                    "before_value": float(problem.evaluate(before[:n_orig])[0]) if bv else None,
                    "after_value": float(problem.evaluate(after[:n_orig])[0]) if av else None}
    return {}


# ---------------------------------------------------------------------------------------
# 6. figure (same layout as findings/verification/E{n}_*_mixer_route.png)
# ---------------------------------------------------------------------------------------
def _selection_caption(name, x):
    problem = PROBLEMS[name]
    valid = problem.is_feasible(x)
    sel = [NODES[i + 1] for i, v in enumerate(x) if v]
    if name == "E2":
        body = f"selected: {', '.join(sel) or 'none'}  ·  {sum(x)} selected"
    else:
        coeffs = problem.constraints[0].coeffs
        terms = [str(c) for c, v in zip(coeffs, x) if v]
        total = sum(c * v for c, v in zip(coeffs, x))
        expr = f"{' + '.join(terms)} = {total}" if len(terms) > 1 else f"{total}"
        body = f"weight: {expr}  {'≥' if total >= 4 else '<'} 4"
    return body + ("  ·  valid" if valid else "  ·  invalid"), valid


def _term_label(r, ex) -> str:
    """Human-readable driver term, e.g. 'D1 → D2' (swap of a selected and an unselected)."""
    n_orig = r["_n_orig"]
    v = np.array(ex["vector"])
    plus = [i for i in range(len(v)) if v[i] > 0]
    minus = [i for i in range(len(v)) if v[i] < 0]
    def nm(i):
        if i < n_orig:
            return NODES[i + 1] if r["experiment"] != "E1" else f"{NODES[i // N + 1]}@p{i % N + 1}"
        return f"s{i - n_orig + 1}"
    return f"{', '.join(nm(i) for i in minus)} ↔ {', '.join(nm(i) for i in plus)}"


def draw(name: str, r: dict, ex: dict) -> Path:
    problem = PROBLEMS[name]
    # E1 from the authors' initial state: three equal route panels (optimum | initial -> after), no summary box
    three = name == "E1" and ex.get("start") == "initial"
    four = name != "E1" and ex.get("start") == "initial"
    with_summary = not (ex.get("start") == "initial" and name in ("E1", "E3"))
    leak_panel = four and not with_summary and r["reachability"]["invalid_assignments_reachable"] > 0
    if three or (four and not with_summary):
        ncol = 4 if leak_panel else 3
        fig = plt.figure(figsize=(14.5 if leak_panel else 11.0, 4.6), facecolor="white")
        gs = fig.add_gridspec(1, ncol, width_ratios=[1] * ncol, wspace=0.08,
                              left=0.02, right=0.99, top=0.86, bottom=0.03)
        axes = [fig.add_subplot(gs[0, k]) for k in range(ncol)]
    elif four:
        fig = plt.figure(figsize=(15.0, 4.6), facecolor="white")
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.3], wspace=0.12,
                              left=0.02, right=0.99, top=0.86, bottom=0.03)
        axes = [fig.add_subplot(gs[0, k]) for k in range(4)]
    else:
        fig, axes = _figure()
    pax = axes[1:] if (three or four) else axes   # panels holding the before -> after pair
    if leak_panel:
        pax = [axes[1], axes[3]]                   # initial | invalid | best
    before, after = ex["before_assignment"], ex["after_assignment"]
    ok_a = ex["after_valid"]
    d_before, route_b = problem.evaluate(before)

    if name == "E1":
        if three:
            rc = r["reachability"]
            opt = tuple(rc["optimal_assignments"][0])
            d_opt, _ = problem.evaluate(opt)
            route_o = _route_from_state("|".join("".join(map(str, opt[i * N:(i + 1) * N])) for i in range(N)))
            ax = axes[0]
            _draw_nodes(ax)
            _draw_route(ax, route_o)
            for p_, d in enumerate(route_o):
                _badge(ax, d, f"p{p_ + 1}", "#666666")
            names_o = " → ".join(NODES[i] for i in (DEPOT, *route_o, DEPOT))
            _panel(ax, f"Optimal Delivery Route ({d_opt:g} km)",
                   f"{names_o}\nevery destination once · every position once")
        route_b = _route_from_state("|".join("".join(map(str, before[i * N:(i + 1) * N])) for i in range(N)))
        pos_b = {d: p + 1 for p, d in enumerate(route_b)}
        ax = pax[0]
        _draw_nodes(ax)
        _draw_route(ax, route_b)
        for d, p in pos_b.items():
            _badge(ax, d, f"p{p}", "#666666")
        names = " → ".join(NODES[i] for i in (DEPOT, *route_b, DEPOT))
        if ex.get("start") == "initial":
            _panel(ax, f"Initial Feasible Route ({d_before:g} km)",
                   f"{names}\ninitial state from get_feasible_solution()")
        else:
            _panel(ax, f"Optimal Delivery Route ({d_before:g} km)",
                   f"{names}\nevery destination once · every position once")
        ax = pax[1]
        _draw_nodes(ax)
        changed = [i // N + 1 for i in ex["qubits"]]
        changed = sorted(set(changed))
        if three:
            br = ex["best_reachable"]
            best_x = tuple(br["assignment"])
            d_best, _ = problem.evaluate(best_x)
            route_best = _route_from_state("|".join("".join(map(str, best_x[i * N:(i + 1) * N])) for i in range(N)))
            pos_best = {d: p + 1 for p, d in enumerate(route_best)}
            moved = sorted(d for d in pos_b if pos_b[d] != pos_best[d])
            _draw_route(ax, route_best)
            for d, p in pos_best.items():
                _badge(ax, d, f"p{p}", C_VV if d in moved else "#666666")
            names_best = " → ".join(NODES[i] for i in (DEPOT, *route_best, DEPOT))
            steps = ", ".join(f"vector {m['vector_number']}" for m in br["path"])
            _panel(ax, f"Best Route Found by Choco-Q ({d_best:g} km)",
                   f"{names_best}  ·  {d_best:g} km  ·  valid\n"
                   f"best of the {r['reachability']['valid_assignments_reachable']} reachable routes "
                   f"({br['n_moves']} moves: {steps})\nglobal optimum {r['reachability']['optimal_value']:g} km not reachable")
            move = f"{br['n_moves']} moves"
        elif ok_a:
            d_after, route_a = problem.evaluate(after)
            route_a = _route_from_state("|".join("".join(map(str, after[i * N:(i + 1) * N])) for i in range(N)))
            d_after = problem.evaluate(after)[0]
            _draw_route(ax, route_a)
            pos_a = {d: p + 1 for p, d in enumerate(route_a)}
            for d, p in pos_a.items():
                _badge(ax, d, f"p{p}", C_VV if d in changed else "#666666")
            for d in changed:
                _ring(ax, d, C_VV)
            title = f"after one driver move (vector {ex['vector_number']}): {' ↔ '.join(NODES[d] for d in changed)} swap positions"
            names_a = " → ".join(NODES[i] for i in (DEPOT, *route_a, DEPOT))
            cap = f"{names_a}  ·  {d_after:g} km  ·  valid\nthe move exchanges two positions: every row and column stays one-hot"
        else:
            _draw_route(ax, route_b)
            for d in changed:
                _ring(ax, d, C_VI)
            title = "after one driver move: invalid"
            cap = "constraint violated"
        if not three:
            _panel(ax, title, cap)
            move = f"Driver term\n{_term_label(r, ex)}"
    else:
        cap_b, _ = _selection_caption(name, before)
        cap_a, _ = _selection_caption(name, after)
        if four:
            opt = tuple(r["reachability"]["optimal_assignments"][0])
            d_opt, route_o = problem.evaluate(opt)
            cap_o, _ = _selection_caption(name, opt)
            ax = axes[0]
            _draw_nodes(ax, set(route_o))
            _draw_route(ax, route_o)
            if name == "E3":
                for d in range(1, N + 1):
                    _badge(ax, d, f"w = {WEIGHT[d]}", "#666666")
            names_o = " → ".join(NODES[i] for i in (DEPOT, *route_o, DEPOT))
            _panel(ax, f"Optimal Delivery Route ({d_opt:g} km)", f"{names_o}\n{cap_o}\nclassical optimum")
        ax = pax[0]
        _draw_nodes(ax, set(route_b))
        _draw_route(ax, route_b)
        if name == "E3":
            for d in range(1, N + 1):
                _badge(ax, d, f"w = {WEIGHT[d]}", "#666666")
        names = " → ".join(NODES[i] for i in (DEPOT, *route_b, DEPOT))
        if ex.get("start") == "initial":
            _panel(ax, f"Initial Feasible Route ({d_before:g} km)",
                   f"{names}\n{cap_b}\ninitial state from get_feasible_solution()")
        else:
            _panel(ax, f"Optimal Delivery Route ({d_before:g} km)", f"{names}\n{cap_b}")
        ax = pax[1]
        if four:
            # best route reachable from the initial state (same panel as E1)
            br = ex["best_reachable"]
            best_x = tuple(br["assignment"])
            d_best, route_best = problem.evaluate(best_x)
            cap_best, _ = _selection_caption(name, best_x)
            _draw_nodes(ax, set(route_best))
            _draw_route(ax, route_best)
            if name == "E3":
                for d in range(1, N + 1):
                    _badge(ax, d, f"w = {WEIGHT[d]}", "#666666")
            steps = ", ".join(f"vector {m['vector_number']}" for m in br["path"])
            is_opt = d_best == r["reachability"]["optimal_value"]
            names_best = " → ".join(NODES[i] for i in (DEPOT, *route_best, DEPOT))
            n_mv = f"{br['n_moves']} move{'s' if br['n_moves'] != 1 else ''}"
            _panel(ax, f"Best Route Found by Choco-Q ({d_best:g} km)",
                   f"{names_best}\n{cap_best}\n"
                   + (f"reached in {n_mv} · same as the optimal route"
                      if is_opt else
                      f"reached in {n_mv} · optimal route "
                      f"({r['reachability']['optimal_value']:g} km) not reachable")
                   + (f"\nbut the driver also reaches all {r['reachability']['invalid_assignments_reachable']} invalid selections"
                      if r["reachability"]["invalid_assignments_reachable"] else ""))
            if r["reachability"]["invalid_assignments_reachable"]:
                ax.texts[-1].set_y(-0.47)   # four-line caption: keep clear of the weight badges
            if leak_panel:
                # third panel: the lowest-weight invalid selection reachable from the initial state,
                # then the shortest chain from it to the best route (both real driver walks)
                bitmat, n_orig, adj = r["_bitmat"], r["_n_orig"], r["_adj"]
                masks = [sum(1 << q for q in qs) for _, qs, _ in r["_terms"]]
                coeffs = problem.constraints[0].coeffs
                def bfs(src):
                    par, dep, qu = {src: None}, {src: 0}, deque([src])
                    while qu:
                        u = qu.popleft()
                        for w in adj[u]:
                            if w not in par:
                                par[w], dep[w] = u, dep[u] + 1
                                qu.append(w)
                    return par, dep
                init_bits = [int(t) for t in ex["before"]]
                b_init = next(i for i in range(len(bitmat)) if [int(t) for t in bitmat[i]] == init_bits)
                par0, dep0 = bfs(b_init)
                invalid = [b for b in par0 if not problem.is_feasible(tuple(int(t) for t in bitmat[b, :n_orig]))]
                b_leak = min(invalid, key=lambda b: (sum(c * t for c, t in zip(coeffs, bitmat[b, :n_orig])), dep0[b], b))
                x_leak = tuple(int(t) for t in bitmat[b_leak, :n_orig])
                w_leak = sum(c * t for c, t in zip(coeffs, x_leak))
                par1, dep1 = bfs(b_leak)
                b_best = next(i for i in range(len(bitmat)) if [int(t) for t in bitmat[i]] == br["bits"])
                # the best state closest to the invalid one (same selection, any slack bits)
                b_best = min((b for b in par1 if tuple(int(t) for t in bitmat[b, :n_orig]) == best_x),
                             key=lambda b: (dep1[b], b))
                def vec_path(par, b):
                    out = []
                    while par[b] is not None:
                        out.append(masks.index(par[b] ^ b) + 1); b = par[b]
                    return out[::-1]
                p_leak, p_best = vec_path(par0, b_leak), vec_path(par1, b_best)
                ax = axes[2]
                _draw_nodes(ax, {i + 1 for i, t in enumerate(x_leak) if t})
                for d in range(1, N + 1):
                    _badge(ax, d, f"w = {WEIGHT[d]}", "#666666")
                sel = ", ".join(NODES[i + 1] for i, t in enumerate(x_leak) if t) or "nothing selected"
                _panel(ax, "Invalid Selection Reached",
                       f"{sel}  ·  weight {w_leak:g} < 4  ·  invalid\n"
                       f"reached from the initial route in {len(p_leak)} moves\n"
                       f"the inequality is not preserved")
                _move_arrow(fig, axes[1:3], f"{len(p_leak)} moves")
                added_b = [i + 1 for i in range(N) if best_x[i] and not x_leak[i]]
                n_b = len(p_best)
                _move_arrow(fig, axes[2:4], f"{n_b} move{'s' if n_b != 1 else ''}")
                # caption of the best panel: counted from the invalid state
                axes[3].texts[-1].set_text(
                    f"{names_best}\n{cap_best}\n"
                    f"reached in {n_b} move{'s' if n_b != 1 else ''}"
                    + (f" · vector {p_best[0]} adds {' and '.join(NODES[d] for d in added_b)} together" if n_b == 1 else "")
                    + "\nsame as the optimal route")
            move = f"{br['n_moves']} move{'s' if br['n_moves'] != 1 else ''}"
        visited_a = {i + 1 for i, v in enumerate(after) if v}
        removed = [i + 1 for i in range(N) if before[i] and not after[i]]
        added = [i + 1 for i in range(N) if after[i] and not before[i]]
        if four:
            pass
        elif ok_a:
            _draw_nodes(ax, visited_a)
            d_after, route_a = problem.evaluate(after)
            _draw_route(ax, route_a)
            for d in added:
                _highlight(ax, d, f"{', '.join(NODES[x] for x in removed)} replaced by {NODES[d]}\n"
                           f"— still valid\n({sum(after)} selected)", C_VV,
                           dx=1.1 if POS[d][0] < 0.5 else -1.1, dy=0.5 - POS[d][1])
            is_opt = d_after == r["reachability"]["optimal_value"]
            if ex.get("start") == "initial":
                tail = (f"one driver operation (vector {ex['vector_number']})\nverified transition, not a measured result"
                        + (f"\nnew route {d_after:g} km = classical optimum" if is_opt else f"\nnew route {d_after:g} km"))
                title = (f"after vector {ex['vector_number']}: {', '.join(NODES[x] for x in removed)} → "
                         f"{', '.join(NODES[d] for d in added)}" + (" (optimal)" if is_opt else ""))
            else:
                tail = f"one selected ↔ one unselected destination  ·  new route {d_after:g} km"
                title = f"after one driver move: {' ,'.join(NODES[x] for x in removed)} → {', '.join(NODES[d] for d in added)}"
        else:
            _draw_nodes(ax, visited_a)
            kept = [i + 1 for i in range(N) if before[i] and after[i]]
            for keep in kept:
                (xa, ya), (xb, yb) = POS[DEPOT], POS[keep]
                ax.plot([xa, xb], [ya, yb], color=C_ROUTE, lw=3.2, zorder=2.2, solid_capstyle="round")
                _edge_label(ax, (xa + xb) / 2, (ya + yb) / 2, f"{DISTANCE[DEPOT][keep]} km", C_ROUTE, bold=True)
            for d in removed:
                _ring(ax, d, C_VI)
            for d in added:
                _ring(ax, d, C_VI)
                (xa, ya), (xb, yb) = POS[DEPOT], POS[d]
                ax.plot([xa, xb], [ya, yb], color=C_VI_LIGHT, lw=2.4, ls=(0, (5, 3)), zorder=2.5)
            what = (f"{', '.join(NODES[x] for x in removed)} removed" if removed else "") + \
                   (" · " if removed and added else "") + \
                   (f"{', '.join(NODES[x] for x in added)} added" if added else "")
            tgt = removed[0] if removed else added[0]
            weight_after = sum(c * v for c, v in zip(problem.constraints[0].coeffs, after))
            _highlight(ax, tgt, f"{what}\n— Invalid (weight {weight_after} < 4)", C_VI, dx=0.5 if POS[tgt][0] < 0.5 else -0.5, dy=0.0)
            tail = (f"vector {ex['vector_number']} flips both bits together and breaks the weighted sum\n"
                    "verified transition, not a QAOA simulation result")
            title = f"after vector {ex['vector_number']}: " + what
        if four:
            pass
        elif name == "E3":
            for d in range(1, N + 1):
                _badge(ax, d, f"w = {WEIGHT[d]}", C_VI if (not ok_a and d in removed + added) else "#666666")
            slack_b = "".join(map(str, ex["before"][N:]))
            slack_a = "".join(map(str, ex["after"][N:]))
            cap_a += f"  ·  slack bits {slack_b} → {slack_a}\n{tail}"
            _panel(ax, title, cap_a)
            move = f"Driver term\n{_term_label(r, ex)}"
        else:
            cap_a += f"\n{tail}"
            _panel(ax, title, cap_a)
            move = f"Driver term\n{_term_label(r, ex)}"
    if not leak_panel:
        _move_arrow(fig, pax, move)

    rc, t = r["reachability"], r["transitions_original_constraints"]
    preserved = t["valid_invalid"] == 0
    n_terms, n_sl = r["driver"]["n_terms"], r["n_slack_variables"]
    comps = r.get("feasible_components", {})
    sizes = [c["valid_assignments"] for c in comps.get("components", [])]
    comp_text = (f"{len(sizes)} groups of {sizes[0]}" if sizes and len(set(sizes)) == 1
                 else " + ".join(map(str, sizes)))
    init_comp = [c for c in comps.get("components", []) if c["contains_initial_state"]]
    best_reach = init_comp[0]["best_value"] if init_comp else None
    cls_label = DISPLAY_CLASS.get(name, CLASS_LABEL[r["classification"]].replace("-", "-\n"))
    rows = [
        ("Experiment", f"{name} ({r['constraint_type']})", C_TEXT),
        ("Driver", f"Choco-Q, {n_terms} terms" + (f", {n_sl} slack qubits" if n_sl else ""), C_TEXT),
        ("Constraint", CONSTRAINT_TEXT.get(name, "every row = 1 · every column = 1").replace(" ≥", "\n≥"), C_TEXT),
        ("Constraint preserved", "Preserved" if preserved else "Not preserved", C_VV if preserved else C_VI),
        ("Valid solutions reachable", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}", C_TEXT),
        ("Optimal solution reachable", "Yes" if rc["optimum_reachable"] else "No", C_TEXT),
        ("Driver classification", cls_label, C_VV if r["classification"] == "SUPPORTED" else C_OPT),
    ]
    if name == "E2":
        rows = [
            ("Null-space vectors", f"{n_terms}", C_TEXT),
            ("Constraint preservation", "Preserved" if preserved else "Not preserved", C_VV if preserved else C_VI),
            ("Feasible solutions reachable", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}", C_TEXT),
            ("Connected groups", f"{comps.get('n_components', '?')}", C_TEXT),
            ("Optimal distance", f"{rc['optimal_value']:g} km", C_TEXT),
            ("Optimum reachable", "Yes" if rc["optimum_reachable"] else "No", C_TEXT),
            ("Classification", CLASS_LABEL[r["classification"]], C_VV if r["classification"] == "SUPPORTED" else C_OPT),
        ]
    if name == "E3":
        eq = r["transitions_slack_equality"]
        n_bad = sum(1 for e in r["driver"]["entries"] if e not in (-1, 0, 1))
        rows = [
            ("Null-space vectors", f"{n_terms} (entries −2 / −3 in 3)", C_TEXT),
            ("Slack qubits (authors' unary)", f"{n_sl}", C_TEXT),
            ("Equality A·x = b preserved", "No" if eq["eq_noneq"] else "Yes", C_VI if eq["eq_noneq"] else C_VV),
            ("Inequality preserved", "Not preserved" if not preserved else "Preserved", C_VI if not preserved else C_VV),
            ("Feasible selections reachable", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}", C_TEXT),
            ("Invalid selections reachable", f"{rc['invalid_assignments_reachable']} / {2 ** r['n_original_variables'] - r['distinct_valid_assignments']}", C_VI),
            ("Optimum 22 km reachable", "Yes" if rc["optimum_reachable"] else "No", C_TEXT),
            ("Classification", cls_label, C_VV if r["classification"] == "SUPPORTED" else C_OPT),
        ]
    if name == "E1":
        rows = [
            ("Experiment", f"{name} ({r['constraint_type']})", C_TEXT),
            ("Null-space basis vectors", f"{n_terms}", C_TEXT),
            ("Constraint preservation", "Preserved" if preserved else "Not preserved", C_VV if preserved else C_VI),
            ("Valid routes", f"{r['distinct_valid_assignments']}", C_TEXT),
            ("Reachable from initial state", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}", C_TEXT),
            ("Connected components", comp_text, C_TEXT),
            ("Best reachable distance", f"{best_reach:g} km", C_TEXT),
            ("Classical optimum", f"{rc['optimal_value']:g} km", C_TEXT),
            ("Global optimum reachable", "Yes" if rc["optimum_reachable"] else "No", C_TEXT),
            ("Driver classification", cls_label, C_VV if r["classification"] == "SUPPORTED" else C_OPT),
        ]
    reason = REASON[name] if name in REASON and name != "E2" else ""
    if with_summary:
        _summary(axes[-1], rows, reason)
    if name in DISPLAY_CLASS:
        fig.suptitle(f"Choco-Q: {name} {TITLE_TYPE.get(name, r['constraint_type'])} Verification : "
                     f"{cls_label.replace(chr(10), ' ')}",
                     fontsize=13, fontweight="bold", color=C_TEXT, y=0.98)
    else:
        fig.suptitle(f"Choco-Q (commuting driver) constraint support: {r['constraint_type']} constraint   "
                     f"[{cls_label.replace(chr(10), ' ')}]", fontsize=13, fontweight="bold", color=C_TEXT, y=0.98)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}_chocoq_driver_route.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


REASON = {
    "E2": "Reason: every driver term is a null-space vector of the\nconstraint (A·v = 0, entries ±1). It swaps one selected\nand one unselected destination, so the count stays 2.",
    "E1": "Reason: each term only swaps D1 with the destination at\np1, so the 24 valid routes split into 6 groups of 4.\n\"Unreachable\" means unreachable from the authors' actual\ninitial state using the current driver.",
    "E3": "Reason: the inequality gets 4 unary slack qubits; the\nnull-space basis has entries −2 / −3, which the authors'\ncode maps to +1, so the implemented terms break A·x = b\nand the driver leaks into invalid selections.",
}


def _summary(ax, rows, reason) -> None:
    """Summary box; row spacing adapts to the number of rows (7 for E2/E3, 10 for E1)."""
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0.02), 1, 0.96, transform=ax.transAxes, facecolor="#f7f8fa",
                               edgecolor="#d0d4da", linewidth=1.0))
    ax.text(0.06, 0.93, "Summary", transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=C_TEXT, va="top")
    many = len(rows) > 7
    y0, dy, fs, xv = (0.85, 0.058, 9.0, 0.56) if many else (0.82, 0.088, 9.5, 0.57)
    if not many and not reason:
        dy = (0.82 - 0.14) / max(len(rows) - 1, 1)   # no reason text: spread the rows over the box
    for k, (label, value, colour) in enumerate(rows):
        y = y0 - k * dy - (0.02 if (many and "\n" in value) else 0.0)
        ax.text(0.06, y, label, transform=ax.transAxes, fontsize=fs, color="#666666", va="center")
        ax.text(xv, y, value, transform=ax.transAxes, color=colour, va="center", fontsize=fs,
                linespacing=1.2, fontweight="bold" if label in ("Driver classification", "Classification") else "normal")
    ax.text(0.06, 0.13 if many else 0.12, reason, transform=ax.transAxes, fontsize=8.6 if many else 9,
            color=C_TEXT, va="center", style="italic", linespacing=1.3)


def main(argv) -> None:
    cq = load_chocoq()
    names = argv[1:] or ["E2", "E1", "E3"]
    store = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    for name in names:
        r = analyse(name, cq)
        ex = example_move(r, PROBLEMS[name], EXAMPLE_START.get(name, "optimum"))
        fig = draw(name, r, ex) if ex else None
        public = {k: v for k, v in r.items() if not k.startswith("_")}
        public["example"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in ex.items()}
        public["figure"] = str(fig)
        if name in DISPLAY_CLASS:
            public["figure_classification_label"] = DISPLAY_CLASS[name].replace("\n", " ")
        store[name] = public
        t, rc, d = r["transitions_original_constraints"], r["reachability"], r["driver"]
        print(f"\n=== {name} ({r['constraint_type']}) — Choco-Q driver ===")
        print(f"constraints given to Choco-Q: {r['constraints_chocoq']}")
        print(f"qubits: {r['n_qubits']} ({r['n_original_variables']} original + {r['n_slack_variables']} slack)")
        print(f"driver terms: {d['n_terms']}  entries: {d['entries']}  all in {{-1,0,1}}: {d['entries_in_{-1,0,1}']}")
        for v, c in zip(d["vectors"], d["circuit_check"]):
            print(f"   v = {np.array(v, int) if all(float(e).is_integer() for e in v) else v}  "
                  f"pattern {c['pattern']}  circuit matches exp(-iθH): {c['circuit_ok']}  "
                  f"(err {c['max_abs_error_vs_exp(-i theta H)']:.1e}, depth {c['depth_logical']})")
        print(f"initial state (authors' first feasible): {r['initial_state']['assignment']}  valid: {r['initial_state']['valid_original']}")
        print(f"transitions (original constraints): {t}")
        print(f"transitions (slack equality A·x = b): {r['transitions_slack_equality']}")
        print(f"reachable valid assignments: {rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}"
              f"   invalid assignments reachable: {rc['invalid_assignments_reachable']}")
        print(f"optimum {rc['optimal_value']:g} km reachable: {rc['optimum_reachable']}   classification: {r['classification']}")
        if ex:
            print(f"example: {ex['before_assignment']} -> {ex['after_assignment']} via term {ex['term_index']} "
                  f"{ex['vector']}  after valid: {ex['after_valid']}")
        print(f"figure: {fig}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(store, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main(sys.argv)
