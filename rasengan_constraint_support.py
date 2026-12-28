"""Constraint support of the Rasengan transition-Hamiltonian driver on E1 / E2 / E3.

Uses the official implementation (https://github.com/JanusQ/rasengan, MICRO '25, checked out
under RASENGAN_ROOT) exactly as the authors do, and the same verification approach as
choco_q_constraint_support.py:

    model        rasengan.model.LinearConstrainedBinaryOptimization   (identical to Choco-Q's:
                   addConstr -> inequality constraints get unary binary slack variables,
                   lin_constr_mtx, get_feasible_solution (initial state), driver_bitstr)
    basis        rasengan.utils.linear_system.find_basic_solution    (null space of A)
    simplify     rasengan.utils.linear_system.greedy_simplification_of_transition_Hamiltonian
                   (Algorithm 1 of the paper, RasenganSolver opt_mode[0] = 1, the default)
    term         rasengan.solvers.qiskit.circuit.hdi_decompose.driver_component
                   transition Hamiltonian H_tau(u) = |s><s_bar| + |s_bar><s| on the qubits
                   where u != 0 (s_i = 1 for u_i = +1, 0 for u_i = -1; the authors'
                   conversion `0 if u_i == -1 else 1` is applied verbatim)
    sequence     RasenganCircuit: X gates (feasible state) -> the m terms applied one after
                   the other, repeated m times (m^2 operators, one parameter each, NO cost
                   layer) -> measure.  RasenganSolver prunes the head / tail of that sequence
                   with its explorer (opt_mode[1] = 1, the default): every operator is applied
                   with t = pi/4 and the set of measured basis states after each operator is
                   recorded; leading operators that still give a single basis state and
                   trailing operators that add no new basis state are dropped.

Nothing is assumed about the driver: every term's circuit unitary is compared with the
authors' own reference exp(-i*t*H), the transition graph of H_d = sum_u H_tau(u) is
enumerated over all basis states, and the authors' pruning rule is evaluated exactly
(amplitude propagation at their fixed t = pi/4, no sampling).  Feasibility is always
checked with the ORIGINAL constraints of generate_problem.py (and, for E3, also with the
authors' slack equality).  Nothing of the project is modified, no circuit is optimised and
no QAOA / shot simulation is run.

Reachability is reported at three levels
    unrestricted   BFS over the transition graph (any number of applications of any term)
    authors' run   the pruned m^2 sequence of RasenganSolver (default options)
    p = 1          one pass over the m terms, each applied once in the authors' order

Output
    rasengan/verification/rasengan_constraint_support.json
    findings/verification/E{n}_rasengan_driver_route.png

Run:
    python rasengan_constraint_support.py            # all three experiments
    python rasengan_constraint_support.py E2         # one experiment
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

from generate_problem import DEPOT, DISTANCE, NODES, WEIGHT
from mixer_example_figures import CONSTRAINT_TEXT
from choco_q_constraint_support import (CLASS_LABEL, EXAMPLE_START, _selection_caption,
                                        _term_label, best_reachable, bits_of, build_model,
                                        _summary, example_move, verify_term_circuit)
from verification_route_figures import (C_FADE, C_VI_LIGHT, _badge, _figure, _highlight,
                                        _move_arrow, _panel, _ring, _route_from_state)
from visualize_problem import C_ROUTE, POS, _draw_nodes, _draw_route, _edge_label
from xy_constraint_support import C_OPT, C_TEXT, C_VI, C_VV, N, PROBLEMS

RASENGAN_ROOT = Path(os.environ.get("RASENGAN_ROOT", "/home/ubuntu/quantum/external/Rasengan"))
OUT_JSON = Path("rasengan/verification/rasengan_constraint_support.json")
FIG_DIR = Path("findings/verification")
T_EXPLORE = np.pi / 4        # QtoExplorerCircuit.inference: Hd_params = np.full(num_layers, np.pi / 4)
EXPLORER_SHOTS = 1024 * 100  # QtoExplorer: shots * 100 with the default 1024 shots (DDSIM sampling)

# figure label (the stored classification in the JSON follows the project rule and is unchanged)
DISPLAY_CLASS = {"E1": "Constraint-preserving,\nlimited reachability",
                 "E2": "Constraint-preserving,\nfull reachability",
                 "E3": "Partial support —\ninequality not preserved"}
TITLE_TYPE = {"E3": "Inequality"}   # figure title wording (constraint_type in the JSON is unchanged)


# ---------------------------------------------------------------------------------------
# 1. load the authors' code (model + basis + simplification + term circuit) without the
#    solver / provider stack (gurobipy, mqt.ddsim, IBM runtime are not needed here)
# ---------------------------------------------------------------------------------------
def load_rasengan():
    if "rasengan" in sys.modules and hasattr(sys.modules["rasengan"], "_loaded"):
        return sys.modules["rasengan"]._loaded
    pkg_dir = RASENGAN_ROOT / "rasengan"
    assert pkg_dir.is_dir(), f"Rasengan checkout not found at {RASENGAN_ROOT}"

    gp = types.ModuleType("gurobipy")
    gp.Model, gp.LinExpr = object, object
    gp.GRB = types.SimpleNamespace(BINARY="B", MINIMIZE=1, MAXIMIZE=-1, OPTIMAL=2)
    sys.modules.setdefault("gurobipy", gp)

    for name in ("rasengan", "rasengan.solvers", "rasengan.solvers.qiskit",
                 "rasengan.solvers.qiskit.circuit"):
        mod = types.ModuleType(name)
        mod.__path__ = [str(RASENGAN_ROOT / name.replace(".", "/"))]
        sys.modules[name] = mod
    prov = types.ModuleType("rasengan.solvers.qiskit.provider")
    prov.Provider = type("Provider", (), {})
    sys.modules["rasengan.solvers.qiskit.provider"] = prov

    lcbo = importlib.import_module("rasengan.model.lin_constr_bin_opt")
    ls = importlib.import_module("rasengan.utils.linear_system")
    hdi = importlib.import_module("rasengan.solvers.qiskit.circuit.hdi_decompose")
    loaded = types.SimpleNamespace(Lcbo=lcbo.LinearConstrainedBinaryOptimization, ls=ls, hdi=hdi)
    sys.modules["rasengan"]._loaded = loaded
    return loaded


# ---------------------------------------------------------------------------------------
# 2. the authors' driver: null-space basis -> greedy simplification -> transition terms
# ---------------------------------------------------------------------------------------
def driver_terms(m, rs):
    """(vector, qubits, pattern) per transition term, built exactly like RasenganSolver +
    new_compnt: basis = model.driver_bitstr, simplified by
    greedy_simplification_of_transition_Hamiltonian, pattern `0 if u_i == -1 else 1`."""
    U = np.asarray(m.driver_bitstr, dtype=float)
    U_simplified = rs.ls.greedy_simplification_of_transition_Hamiltonian(U)
    terms = []
    for v in np.asarray(U_simplified, dtype=float):
        qubits = np.nonzero(v)[0].tolist()
        pattern = [0 if e == -1 else 1 for e in v if e != 0]
        terms.append((v, qubits, pattern))
    return terms, U, np.asarray(U_simplified, dtype=float)


def term_edges(terms, bitmat):
    """For every term the list of (b, b') basis-state pairs it exchanges."""
    states = np.arange(len(bitmat))
    out = []
    for v, qubits, pattern in terms:
        s = np.array(pattern, dtype=np.int8)
        match = np.all(bitmat[:, qubits] == s, axis=1)
        flip = sum(1 << q for q in qubits)
        out.append([(int(b), int(b) ^ flip) for b in states[match]])
    return out


# ---------------------------------------------------------------------------------------
# 3. the authors' ordered sequence of transition operators (m rounds of m terms) and their
#    pruning rule, evaluated exactly
# ---------------------------------------------------------------------------------------
def apply_term_exact(amp: np.ndarray, pairs, t: float) -> np.ndarray:
    """exp(-i t H_tau) on a state vector: on every exchanged pair (b, b') the 2x2 block
    [[cos t, -i sin t], [-i sin t, cos t]]; every other basis state is left unchanged."""
    out = amp.copy()
    if pairs:
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        out[a] = np.cos(t) * amp[a] - 1j * np.sin(t) * amp[b]
        out[b] = np.cos(t) * amp[b] - 1j * np.sin(t) * amp[a]
    return out


def apply_term_support(support: set, pairs) -> set:
    """Set-level image: the support after a term if no amplitude cancels."""
    nxt = set(support)
    for a, b in pairs:
        if a in support:
            nxt.add(b)
        if b in support:
            nxt.add(a)
    return nxt


def authors_sequence(terms, edges, init_b: int, n: int) -> dict:
    """Replicates RasenganSolver(opt_mode=[1, 1]) + QtoExplorerCircuit.inference:
    the m terms are applied in order for m rounds (early stop when a round adds no new
    basis state); after every operator the set of basis states with non-zero probability is
    recorded; then the head/tail pruning of RasenganSolver gives the kept range.
    Exact amplitudes at the authors' t = pi/4 replace their 102 400-shot DDSIM sampling."""
    m = len(terms)
    dim = 1 << n
    amp = np.zeros(dim, complex)
    amp[init_b] = 1.0
    sup_set = {init_b}
    set_basis_lists, probs_min, order = [], [], []
    already = set()
    cancellation = False
    for layer in range(m):                                  # num_layers = m (RasenganSolver)
        layer_sets = []
        for k in range(m):                                  # search_evolution_space_by_hdi_bitstr
            amp = apply_term_exact(amp, edges[k], T_EXPLORE)
            sup_set = apply_term_support(sup_set, edges[k])
            probs = np.abs(amp) ** 2
            measured = {int(b) for b in np.flatnonzero(probs > 1e-12)}
            if measured != sup_set:
                cancellation = True
            set_basis_lists.append(measured)
            layer_sets.append(measured)
            probs_min.append(float(probs[list(measured)].min()))
            order.append(k)
        this_time = set.union(*layer_sets)
        if this_time - already:                             # authors' early stop
            already.update(this_time)
        else:
            break
    # head / tail pruning exactly as in RasenganSolver.__init__
    min_id, max_id = 0, -1
    already = set()
    already.update(set_basis_lists[0])
    for i in range(1, len(set_basis_lists)):
        if len(set_basis_lists[i - 1]) == 1 and min_id == i - 1:
            min_id = i
        if set_basis_lists[i] - already:
            already.update(set_basis_lists[i])
            max_id = i
    max_id += 1
    kept = list(range(min_id, max_id))
    final_support = set_basis_lists[max_id - 1] if max_id > 0 else {init_b}
    # the same kept operators with generic (free) parameters: set-level support, no cancellation
    generic = {init_b}
    for i in kept:
        generic = apply_term_support(generic, edges[order[i]])
    return {
        "n_terms": m, "rounds_run": (len(set_basis_lists) + m - 1) // m,
        "operators_explored": len(set_basis_lists),
        "operator_terms": [k + 1 for k in order],          # vector number of each operator
        "support_size_after_each_operator": [len(s) for s in set_basis_lists],
        "min_probability_in_support": probs_min,
        "amplitude_cancellation_seen": cancellation,
        "kept_range": [min_id, max_id], "operators_kept": len(kept),
        "kept_operator_terms": [order[i] + 1 for i in kept],
        "_final_support": final_support,
        "_generic_support": generic,
        "_support_lists": set_basis_lists,
    }


def one_pass(terms, edges, init_b: int, n: int) -> dict:
    """p = 1: every transition term applied once, in the authors' order, from the initial
    state (set-level support, and exact support at t = pi/4 for comparison)."""
    dim = 1 << n
    amp = np.zeros(dim, complex)
    amp[init_b] = 1.0
    sup = {init_b}
    sizes = []
    for k in range(len(terms)):
        amp = apply_term_exact(amp, edges[k], T_EXPLORE)
        sup = apply_term_support(sup, edges[k])
        sizes.append(len(sup))
    exact = {int(b) for b in np.flatnonzero(np.abs(amp) ** 2 > 1e-12)}
    return {"support_size_after_each_term": sizes, "_support": sup,
            "exact_support_equals_set_support": exact == sup}


def describe_support(support: set, r: dict, problem) -> dict:
    bitmat, n_orig, valid = r["_bitmat"], r["_n_orig"], r["_valid"]
    origs_valid = {tuple(int(t) for t in bitmat[b, :n_orig]) for b in support if valid[b]}
    origs_invalid = {tuple(int(t) for t in bitmat[b, :n_orig]) for b in support if not valid[b]}
    opt_x = [tuple(x) for x in r["reachability"]["optimal_assignments"]]
    best = min((problem.evaluate(x)[0] for x in origs_valid), default=None)
    return {"states": len(support), "valid_assignments": len(origs_valid),
            "invalid_assignments": len(origs_invalid),
            "optimum_reachable": any(x in origs_valid for x in opt_x),
            "best_value": float(best) if best is not None else None}


# ---------------------------------------------------------------------------------------
# 4. transition graph of the full driver over all 2^n basis states (as for Choco-Q)
# ---------------------------------------------------------------------------------------
def analyse(name: str, rs) -> dict:
    m, problem = build_model(name, rs)
    n_orig, n = problem.n_vars, len(m.variables)
    A = np.asarray(m.lin_constr_mtx, dtype=float)
    terms, U, U_simplified = driver_terms(m, rs)
    init = [int(v) for v in m.get_feasible_solution()]     # authors' initial basis state
    init_b = sum(b << i for i, b in enumerate(init))
    dim = 1 << n
    states = np.arange(dim)
    bitmat = ((states[:, None] >> np.arange(n)) & 1).astype(np.int8)   # dim x n

    valid_orig = np.array([problem.is_feasible(tuple(row[:n_orig])) for row in bitmat])
    valid_eq = np.all(bitmat @ A[:, :-1].T == A[:, -1], axis=1) if len(A) else np.ones(dim, bool)

    edges_per_term = term_edges(terms, bitmat)
    edges = [e for lst in edges_per_term for e in lst]
    adj = [[] for _ in range(dim)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    counts = {"valid_valid": 0, "valid_invalid": 0, "invalid_invalid": 0}
    eq_counts = {"eq_eq": 0, "eq_noneq": 0, "noneq_noneq": 0}
    for a, b in edges:
        va, vb = valid_orig[a], valid_orig[b]
        counts["valid_valid" if va and vb else "valid_invalid" if va or vb else "invalid_invalid"] += 1
        ea, eb = valid_eq[a], valid_eq[b]
        eq_counts["eq_eq" if ea and eb else "eq_noneq" if ea or eb else "noneq_noneq"] += 1
    counts["total"] = len(edges)
    per_term = []
    for (v, q, p), lst in zip(terms, edges_per_term):
        vv = sum(1 for a, b in lst if valid_orig[a] and valid_orig[b])
        vi = sum(1 for a, b in lst if valid_orig[a] != valid_orig[b])
        per_term.append({"qubits": q, "pattern": "".join(map(str, p)),
                         "A_dot_v_is_zero": bool(np.allclose(A[:, :-1] @ v, 0)),
                         "valid_valid": vv, "valid_invalid": vi,
                         "preserves_original_constraint": vi == 0})

    # unrestricted reachability (BFS) from the authors' single initial state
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
    orig_valid = {tuple(bitmat[b, :n_orig]) for b in valid_idx}
    orig_reach_valid = {tuple(bitmat[b, :n_orig]) for b in reach_valid}
    orig_reach_invalid = {tuple(bitmat[b, :n_orig]) for b in np.flatnonzero(~valid_orig & reach)}
    bf = problem.brute_force()
    opt_val = bf["optimum"] if "optimum" in bf else min(problem.evaluate(x)[0] for x in orig_valid)
    opt_x = sorted(x for x in orig_valid if problem.evaluate(x)[0] == opt_val)
    opt_reach = [x for x in opt_x if x in orig_reach_valid]

    preserved = counts["valid_invalid"] == 0
    all_reach = len(orig_reach_valid) == len(orig_valid)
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
    circuits = [verify_term_circuit(rs, q, p) for _, q, p in terms]
    r = {
        "experiment": name, "constraint_type": problem.constraint_type,
        "n_original_variables": n_orig, "n_slack_variables": n - n_orig, "n_qubits": n,
        "constraints_rasengan": [str(c) for c in m.constraints],
        "lin_constr_mtx": A.tolist(),
        "driver": {
            "method": "null-space basis of A (find_basic_solution) -> greedy simplification "
                      "(Algorithm 1, opt_mode[0]=1) -> transition Hamiltonian per vector",
            "n_terms": len(terms),
            "basis_vectors_original": U.tolist(),
            "vectors": [v.tolist() for v, _, _ in terms],
            "simplification_changed_basis": not np.array_equal(U, U_simplified),
            "nonzeros_per_vector": [int(np.count_nonzero(v)) for v, _, _ in terms],
            "terms": per_term,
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
            "level": "unrestricted (BFS over the transition graph, any number of term applications)",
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
    # the authors' actual operator sequence (m rounds, pruned) and the p = 1 single pass
    seq = authors_sequence(terms, edges_per_term, init_b, n)
    seq_pub = {k: v for k, v in seq.items() if not k.startswith("_")}
    seq_pub["support_after_kept_sequence_at_t_pi4"] = describe_support(seq["_final_support"], r, problem)
    seq_pub["support_after_kept_sequence"] = describe_support(seq["_generic_support"], r, problem)
    seq_pub["support_after_kept_sequence"]["note"] = "kept operators with free parameters (no amplitude cancellation)"
    seq_pub["explorer_note"] = (f"authors sample each operator with {EXPLORER_SHOTS} DDSIM shots; "
                                f"here the exact state at t = pi/4 is used, so no basis state is missed")
    p1 = one_pass(terms, edges_per_term, init_b, n)
    p1_pub = {k: v for k, v in p1.items() if not k.startswith("_")}
    p1_pub["support_after_one_pass"] = describe_support(p1["_support"], r, problem)
    p1_pub["note"] = ("p = 1 here means one pass over the m transition terms (each applied once "
                      "in the authors' order); RasenganSolver itself ignores num_layers and "
                      "always uses m rounds")
    r["authors_sequence"] = seq_pub
    r["p1_single_pass"] = p1_pub
    r["_p1_support"] = p1["_support"]
    r["_seq_support"] = seq["_generic_support"]
    return r



def _kept_sequence_text(kept: list, m: int) -> str:
    """V-sequence of the driver operations kept after pruning; full rounds are compressed."""
    rounds = len(kept) // m
    if rounds >= 2 and kept == list(range(1, m + 1)) * rounds:
        return f"V1 → … → V{m}, repeated {rounds} rounds"
    return " → ".join(f"V{v}" for v in kept)


def _is_subsequence(path: list, seq: list) -> bool:
    i = 0
    for v in path:
        while i < len(seq) and seq[i] != v:
            i += 1
        if i == len(seq):
            return False
        i += 1
    return True


def _pruning_subtitle(fig, r: dict, ex: dict, slack_ok: bool | None = None) -> None:
    """Two grey lines under the title: the authors' original repeated-and-pruned driver
    sequence only (null-space basis vectors vs. driver operations kept after pruning,
    constraint preservation, reachability, distances, conclusion). No p = 1 or
    unrestricted-exploration numbers, no simulation results."""
    sq, rc, t = r["authors_sequence"], r["reachability"], r["transitions_original_constraints"]
    kept = sq["support_after_kept_sequence"]
    m, name = sq["n_terms"], r["experiment"]
    preserved = t["valid_invalid"] == 0
    word = "valid routes" if name == "E1" else "valid selections"
    d_init, d_best, d_opt = ex["before_value"], kept["best_value"], rc["optimal_value"]
    line1 = (f"Original Rasengan pruning verification (not a circuit simulation):   {m} null-space basis vectors"
             + ("  (entries −3, −2, 1 outside {−1, 0, 1})" if not r["driver"]["entries_in_{-1,0,1}"] else "")
             + f"  →  {sq['operators_explored']} driver operations explored in {sq['rounds_run']} rounds"
             f"  →  {sq['operators_kept']} driver operations kept after pruning:  "
             f"{_kept_sequence_text(sq['kept_operator_terms'], m)}.")
    if name == "E1":
        line2 = (f"Constraint preserved: {'yes' if preserved else 'no'}.   Reachable {word} "
                 f"{kept['valid_assignments']} / {r['distinct_valid_assignments']}.   "
                 f"Initial route {d_init:g} km  ·  best reachable route {d_best:g} km  ·  classical optimum {d_opt:g} km"
                 f"{' (unreachable)' if not kept['optimum_reachable'] else ''}.   "
                 f"Conclusion: limited reachability — optimum unreachable.")
    elif name == "E2":
        pi4 = sq["support_after_kept_sequence_at_t_pi4"]
        line2 = (f"Constraint preserved: {'yes' if preserved else 'no'}.   Potentially reachable {word} "
                 f"{kept['valid_assignments']} / {r['distinct_valid_assignments']} with freely adjustable operation "
                 f"parameters.   Initial {d_init:g} km  ·  best reachable {d_best:g} km  ·  classical optimum {d_opt:g} km.   "
                 f"Conclusion: supported.")
        line3 = (f"At the fixed verification angle π/4 only {pi4['valid_assignments']} / {r['distinct_valid_assignments']} "
                 f"selections have nonzero amplitude because of cancellation; {kept['valid_assignments']} / "
                 f"{r['distinct_valid_assignments']} refers to reachability with adjustable operation parameters, "
                 f"not a measured simulation result.")
    else:
        n_inv = 2 ** r["n_original_variables"] - r["distinct_valid_assignments"]
        line2 = (f"Constraint preserved: {'yes' if preserved else 'no'}.   Reachable original {word} "
                 f"{kept['valid_assignments']} / {r['distinct_valid_assignments']}  ·  reachable invalid selections "
                 f"{kept['invalid_assignments']} / {n_inv}.   Initial {d_init:g} km  ·  best reachable original selection "
                 f"{d_best:g} km"
                 + (", but with incorrect slack bits (expanded equality A·x = b not satisfied)" if slack_ok is False else "")
                 + ".   Conclusion: partial support.")
    fig.text(0.5, 0.915, line1, ha="center", va="center", fontsize=8.2, color="#666666")
    fig.text(0.5, 0.885, line2, ha="center", va="center", fontsize=8.2, color="#666666")
    if name == "E2":
        fig.text(0.5, 0.855, line3, ha="center", va="center", fontsize=8.2, color="#666666")


def draw(name: str, r: dict, ex: dict) -> Path:
    problem = PROBLEMS[name]
    # E1 from the authors' initial state: three equal route panels (optimum | initial -> after), no summary box
    three = name == "E1" and ex.get("start") == "initial"
    four = name != "E1" and ex.get("start") == "initial"
    leak_example = four and name == "E3" and r["reachability"]["invalid_assignments_reachable"] > 0
    with_summary = not three and not leak_example
    if three or leak_example:
        # equal route panels, no summary box: E1 = optimum | initial -> best ; E3 = optimum | initial -> invalid -> best
        ncol = 4 if leak_example else 3
        fig = plt.figure(figsize=(14.5 if leak_example else 11.0, 4.6), facecolor="white")
        gs = fig.add_gridspec(1, ncol, width_ratios=[1] * ncol, wspace=0.08,
                              left=0.02, right=0.99, top=0.78, bottom=0.03)   # room for the two subtitle lines
        axes = [fig.add_subplot(gs[0, k]) for k in range(ncol)]
    elif four:
        fig = plt.figure(figsize=(15.0, 4.6), facecolor="white")
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.3], wspace=0.12,
                              left=0.02, right=0.99, top=0.75, bottom=0.03)   # room for the three subtitle lines
        axes = [fig.add_subplot(gs[0, k]) for k in range(4)]
    else:
        fig, axes = _figure()
    pax = axes[1:] if (three or four) else axes   # panels holding the before -> after pair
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
            _panel(ax, f"Best Reachable Route ({d_best:g} km)",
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
        if leak_example:
            # example invalid selection reached by the driver from the initial state
            # (lowest weight first, then fewest moves)
            bitmat, n_orig, adj = r["_bitmat"], r["_n_orig"], r["_adj"]
            coeffs = problem.constraints[0].coeffs
            init_bits = [int(t) for t in ex["before"]]
            b_init = next(i for i in range(len(bitmat)) if [int(t) for t in bitmat[i]] == init_bits)
            par, dep, qu = {b_init: None}, {b_init: 0}, deque([b_init])
            while qu:
                u = qu.popleft()
                for w in adj[u]:
                    if w not in par:
                        par[w], dep[w] = u, dep[u] + 1
                        qu.append(w)
            invalid = [b for b in par if not problem.is_feasible(tuple(int(t) for t in bitmat[b, :n_orig]))]
            b_leak = min(invalid, key=lambda b: (sum(c * t for c, t in zip(coeffs, bitmat[b, :n_orig])), dep[b], b))
            masks = [sum(1 << q for q in qs) for _, qs, _ in r["_terms"]]
            x_leak = tuple(int(t) for t in bitmat[b_leak, :n_orig])
            w_leak = sum(c * t for c, t in zip(coeffs, x_leak))
            n_lk = dep[b_leak]
            _draw_nodes(ax, {i + 1 for i, t in enumerate(x_leak) if t})
            for d in range(1, N + 1):
                _badge(ax, d, f"w = {WEIGHT[d]}", "#666666")
            sel = ", ".join(NODES[i + 1] for i, t in enumerate(x_leak) if t) or "nothing selected"
            _panel(ax, "Reachable Invalid Selection",
                   f"{sel}  ·  weight {w_leak:g} < 4  ·  invalid\n"
                   f"reached from the initial route in {n_lk} move{'s' if n_lk != 1 else ''}")
            move = f"{n_lk} move{'s' if n_lk != 1 else ''}"
            # fourth panel: the best route, reached from the invalid selection by the shortest chain of moves
            br = ex["best_reachable"]
            best_x = tuple(br["assignment"])
            par1, dep1, qu = {b_leak: None}, {b_leak: 0}, deque([b_leak])
            while qu:
                u = qu.popleft()
                for w in adj[u]:
                    if w not in par1:
                        par1[w], dep1[w] = u, dep1[u] + 1
                        qu.append(w)
            b_best = min((b for b in par1 if tuple(int(t) for t in bitmat[b, :n_orig]) == best_x),
                         key=lambda b: (dep1[b], b))
            p_best, b_ = [], b_best
            while par1[b_] is not None:
                p_best.append(masks.index(par1[b_] ^ b_) + 1); b_ = par1[b_]
            p_best.reverse()
            n_b = len(p_best)
            d_best, route_best = problem.evaluate(best_x)
            cap_best, _ = _selection_caption(name, best_x)
            ax4 = axes[3]
            _draw_nodes(ax4, set(route_best))
            _draw_route(ax4, route_best)
            for d in range(1, N + 1):
                _badge(ax4, d, f"w = {WEIGHT[d]}", "#666666")
            names_best = " → ".join(NODES[i] for i in (DEPOT, *route_best, DEPOT))
            added_b = [i + 1 for i in range(N) if best_x[i] and not x_leak[i]]
            is_opt = d_best == r["reachability"]["optimal_value"]
            A = np.asarray(r["lin_constr_mtx"])
            eq_ok = bool(np.all(bitmat[b_best] @ A[:, :-1].T == A[:, -1]))
            _panel(ax4, f"Best Reachable Route ({d_best:g} km)",
                   f"{names_best}\n{cap_best}\n"
                   f"reached in {n_b} move{'s' if n_b != 1 else ''}"
                   + (f" · vector {p_best[0]} adds {' and '.join(NODES[d] for d in added_b)} together" if n_b == 1 else "")
                   + ("\nsame as the optimal route" if is_opt else
                      f"\noptimal route ({r['reachability']['optimal_value']:g} km) not reachable")
                   + ("\noriginal selection reached, but with incorrect slack bits\n"
                      "(expanded equality A·x = b not satisfied)" if not eq_ok else
                      "\nexpanded equality A·x = b satisfied"))
            ax4.texts[-1].set_y(-0.53)   # six-line caption: keep clear of the weight badges
            # any reachable state with the best original selection AND correct slack bits?
            A_ = A[:, :-1]
            slack_ok = any(tuple(int(t) for t in bitmat[b, :n_orig]) == best_x
                           and bool(np.all(bitmat[b] @ A_.T == A[:, -1])) for b in r["_seq_support"])
            r["_figure_slack_ok"] = slack_ok
            # the drawn move chains must be realisable inside the authors' kept operator sequence
            p_leak, b_ = [], b_leak
            while par[b_] is not None:
                p_leak.append(masks.index(par[b_] ^ b_) + 1); b_ = par[b_]
            p_leak.reverse()
            r["_figure_paths"] = {"initial_to_invalid": p_leak, "invalid_to_best": p_best}
            _move_arrow(fig, axes[2:4], f"{n_b} move{'s' if n_b != 1 else ''}")
        elif four:
            # best route reachable from the initial state (same panel as E1)
            br = ex["best_reachable"]
            best_x = tuple(br["assignment"])
            d_best, route_best = problem.evaluate(best_x)
            cap_best, _ = _selection_caption(name, best_x)
            _draw_nodes(ax, set(route_best))
            _draw_route(ax, route_best)
            names_best = " → ".join(NODES[i] for i in (DEPOT, *route_best, DEPOT))
            is_opt = d_best == r["reachability"]["optimal_value"]
            n_mv = f"{br['n_moves']} move{'s' if br['n_moves'] != 1 else ''}"
            _panel(ax, f"Best Reachable Route ({d_best:g} km)",
                   f"{names_best}\n{cap_best}\n"
                   + (f"reached from the initial route in {n_mv}\nsame as the optimal route"
                      if is_opt else
                      f"reached from the initial route in {n_mv}\noptimal route "
                      f"({r['reachability']['optimal_value']:g} km) not reachable"))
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
        ("Driver", f"Rasengan, {n_terms} terms" + (f", {n_sl} slack qubits" if n_sl else ""), C_TEXT),
        ("Constraint", CONSTRAINT_TEXT.get(name, "every row = 1 · every column = 1").replace(" ≥", "\n≥"), C_TEXT),
        ("Constraint preserved", "Preserved" if preserved else "Not preserved", C_VV if preserved else C_VI),
        ("Valid solutions reachable", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}", C_TEXT),
        ("Optimal solution reachable", "Yes" if rc["optimum_reachable"] else "No", C_TEXT),
        ("Driver classification", cls_label, C_VV if r["classification"] == "SUPPORTED" else C_OPT),
    ]
    if name == "E2":
        sq = r["authors_sequence"]
        kept = sq["support_after_kept_sequence"]
        pi4 = sq["support_after_kept_sequence_at_t_pi4"]
        rows = [
            ("Null-space basis vectors", f"{n_terms}", C_TEXT),
            ("Driver operations after pruning", f"{sq['operators_kept']}  ({_kept_sequence_text(sq['kept_operator_terms'], n_terms)})", C_TEXT),
            ("Constraint preservation", "Preserved" if preserved else "Not preserved", C_VV if preserved else C_VI),
            ("Valid selections reachable", f"{kept['valid_assignments']} / {r['distinct_valid_assignments']}  (free parameters)", C_TEXT),
            ("Nonzero amplitude at π/4", f"{pi4['valid_assignments']} / {r['distinct_valid_assignments']}  (cancellation)", C_TEXT),
            ("Initial distance", f"{ex['before_value']:g} km", C_TEXT),
            ("Best reachable distance", f"{kept['best_value']:g} km", C_TEXT),
            ("Classical optimum", f"{rc['optimal_value']:g} km", C_TEXT),
            ("Classification", CLASS_LABEL[r["classification"]], C_VV if r["classification"] == "SUPPORTED" else C_OPT),
        ]
    if name == "E3":
        n_inv = 2 ** r["n_original_variables"] - r["distinct_valid_assignments"]
        rows = [
            ("Transition terms", f"{n_terms}", C_TEXT),
            ("Slack qubits", f"{n_sl}", C_TEXT),
            ("Valid selections reachable", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}"
                                           f"\n(incl. optimum {rc['optimal_value']:g} km)", C_VV),
            ("Invalid selections reachable", f"{rc['invalid_assignments_reachable']} / {n_inv}", C_VI),
            ("Inequality preserved", "No" if not preserved else "Yes", C_VI if not preserved else C_VV),
            ("Conclusion", cls_label.replace("inequality not preserved", "inequality\nnot preserved"), C_OPT),
        ]
    if name == "E1":
        rows = [
            ("Experiment", f"{name} ({r['constraint_type']})", C_TEXT),
            ("Transition terms", f"{n_terms}", C_TEXT),
            ("Constraint preservation", "Preserved" if preserved else "Not preserved", C_VV if preserved else C_VI),
            ("Valid routes", f"{r['distinct_valid_assignments']}", C_TEXT),
            ("Reachable from initial state", f"{rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}", C_TEXT),
            ("Connected components", comp_text, C_TEXT),
            ("Best reachable distance", f"{best_reach:g} km", C_TEXT),
            ("Classical optimum", f"{rc['optimal_value']:g} km", C_TEXT),
            ("Global optimum reachable", "Yes" if rc["optimum_reachable"] else "No", C_TEXT),
            ("Driver classification", cls_label, C_VV if r["classification"] == "SUPPORTED" else C_OPT),
        ]
    reason = REASON[name] if name in REASON and name not in ("E2", "E3") else ""
    if with_summary:
        _summary(axes[-1], rows, reason, xv_override=0.555 if name == "E3" else None)
    if name in DISPLAY_CLASS:
        fig.suptitle(f"Rasengan: {name} {TITLE_TYPE.get(name, r['constraint_type'])} Verification : "
                     f"{cls_label.replace(chr(10), ' ')}",
                     fontsize=13, fontweight="bold", color=C_TEXT, y=0.98)
    else:
        fig.suptitle(f"Rasengan (transition-Hamiltonian driver) constraint support: {r['constraint_type']} constraint   "
                     f"[{cls_label.replace(chr(10), ' ')}]", fontsize=13, fontweight="bold", color=C_TEXT, y=0.98)
    _pruning_subtitle(fig, r, ex, r.get("_figure_slack_ok"))
    kept_seq = r["authors_sequence"]["kept_operator_terms"]
    paths = dict(r.get("_figure_paths", {}))
    if "best_reachable" in ex and name != "E3":
        paths["initial_to_best"] = [mv["vector_number"] for mv in ex["best_reachable"]["path"]]
    for label, path in paths.items():
        if not _is_subsequence(path, kept_seq):
            raise RuntimeError(f"{name}: drawn path {label} {path} is not realisable in the kept sequence {kept_seq}")
    r["_figure_paths"] = paths
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}_rasengan_driver_route.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out



REASON = {}   # no italic reason text in the Rasengan figures (same as the final Choco-Q figures)


def main(argv) -> None:
    rs = load_rasengan()
    names = argv[1:] or ["E2", "E1", "E3"]
    store = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    for name in names:
        r = analyse(name, rs)
        ex = example_move(r, PROBLEMS[name], EXAMPLE_START.get(name, "optimum"))
        fig = draw(name, r, ex) if ex else None
        public = {k: v for k, v in r.items() if not k.startswith("_")}
        public["example"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in ex.items()}
        public["figure"] = str(fig)
        if name in DISPLAY_CLASS:
            public["figure_classification_label"] = DISPLAY_CLASS[name].replace("\n", " ")
        store[name] = public
        t, rc, d = r["transitions_original_constraints"], r["reachability"], r["driver"]
        sq, p1 = r["authors_sequence"], r["p1_single_pass"]
        print(f"\n=== {name} ({r['constraint_type']}) — Rasengan transition-Hamiltonian driver ===")
        print(f"constraints given to Rasengan: {r['constraints_rasengan']}")
        print(f"qubits: {r['n_qubits']} ({r['n_original_variables']} original + {r['n_slack_variables']} slack)")
        print(f"transition terms: {d['n_terms']}  greedy simplification changed the basis: "
              f"{d['simplification_changed_basis']}  entries: {d['entries']}  all in {{-1,0,1}}: {d['entries_in_{-1,0,1}']}")
        for v, c, tm in zip(d["vectors"], d["circuit_check"], d["terms"]):
            print(f"   u = {np.array(v, int) if all(float(e).is_integer() for e in v) else v}  "
                  f"pattern {c['pattern']}  circuit matches exp(-itH): {c['circuit_ok']}  "
                  f"(err {c['max_abs_error_vs_exp(-i theta H)']:.1e}, depth {c['depth_logical']})  "
                  f"valid->valid {tm['valid_valid']}  valid->invalid {tm['valid_invalid']}")
        print(f"initial state (authors' first feasible): {r['initial_state']['assignment']}  valid: {r['initial_state']['valid_original']}")
        print(f"transitions (original constraints): {t}")
        print(f"transitions (slack equality A·x = b): {r['transitions_slack_equality']}")
        print(f"[unrestricted] reachable valid assignments: {rc['valid_assignments_reachable']} / {r['distinct_valid_assignments']}"
              f"   invalid assignments reachable: {rc['invalid_assignments_reachable']}   optimum {rc['optimal_value']:g} km reachable: {rc['optimum_reachable']}")
        print(f"[authors' run] {sq['n_terms']} terms x {sq['rounds_run']} rounds explored ({sq['operators_explored']} operators), "
              f"kept range {sq['kept_range']} -> {sq['operators_kept']} operators; support sizes {sq['support_size_after_each_operator']}")
        print(f"               after kept sequence (free parameters): {sq['support_after_kept_sequence']}")
        print(f"               after kept sequence at t = pi/4: {sq['support_after_kept_sequence_at_t_pi4']}   amplitude cancellation seen: {sq['amplitude_cancellation_seen']}")
        print(f"[p = 1 pass]   support sizes {p1['support_size_after_each_term']}  -> {p1['support_after_one_pass']}   exact == set: {p1['exact_support_equals_set_support']}")
        print(f"classification (unrestricted rule): {r['classification']}")
        if ex:
            print(f"example: {ex['before_assignment']} -> {ex['after_assignment']} via term {ex['term_index']} "
                  f"{ex['vector']}  after valid: {ex['after_valid']}")
        print(f"figure: {fig}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(store, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main(sys.argv)
