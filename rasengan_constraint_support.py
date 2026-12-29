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
    rasengan/verification/rasengan_constraint_support.json   all three levels, pruning
                                                             sequence, pi/4 cancellation
    findings/verification/E{n}_rasengan_driver_route.png     presentation figure: route
                                                             diagrams and the authors' pruned
                                                             run only (basis vectors ->
                                                             operations after pruning,
                                                             reachable counts)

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



def _is_subsequence(path: list, seq: list) -> bool:
    i = 0
    for v in path:
        while i < len(seq) and seq[i] != v:
            i += 1
        if i == len(seq):
            return False
        i += 1
    return True


def _subtitle(r: dict) -> str:
    """One short line under the title, from the stored verification record: null-space basis
    vectors vs. driver operations kept after the authors' pruning, and what they reach."""
    sq, name = r["authors_sequence"], r["experiment"]
    kept = sq["support_after_kept_sequence"]
    head = f"{sq['n_terms']} basis vectors → {sq['operators_kept']} operations after pruning"
    if name == "E1":
        return f"{head} | {kept['valid_assignments']}/{r['distinct_valid_assignments']} valid routes"
    if name == "E2":
        return (f"{head} | {kept['valid_assignments']}/{r['distinct_valid_assignments']} "
                f"potentially reachable (free parameters)")
    n_inv = 2 ** r["n_original_variables"] - r["distinct_valid_assignments"]
    return (f"{head} | {kept['valid_assignments']}/{r['distinct_valid_assignments']} valid + "
            f"{kept['invalid_assignments']}/{n_inv} invalid selections")


FS_TITLE, FS_CAP, FS_ARROW = 13, 10.5, 10.5


def _panel2(ax, title: str, caption: str, colour: str = None, note: str = "", note_colour: str = None) -> None:
    """Title above, one caption line below the badges, optional second line (e.g. a warning)
    in its own colour."""
    ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", color=C_TEXT, pad=12)
    ax.text(0.5, -0.50, caption, ha="center", va="center", fontsize=FS_CAP, color=colour or "#555555")
    if note:
        ax.text(0.5, -0.64, note, ha="center", va="center", fontsize=FS_CAP, color=note_colour or "#555555")
    ax.set_xlim(-0.32, 1.32)
    ax.set_ylim(-0.74, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")


def _badge2(ax, node: int, text: str, color: str) -> None:
    x, y = POS[node]
    dy = 0.245 if y > 0.5 else -0.245
    ax.text(x, y + dy, text, ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="white", zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))


def _arrow2(fig, ax_a, ax_b, text: str, glyph: str = "→") -> None:
    """Arrow + label centred in the gap between two neighbouring panels, level with the depot."""
    xm = (ax_a.get_position().x1 + ax_b.get_position().x0) / 2
    ym = fig.transFigure.inverted().transform(ax_a.transData.transform(POS[DEPOT]))[1]
    fig.text(xm, ym, glyph, ha="center", va="center", fontsize=30, color=C_TEXT)
    fig.text(xm, ym + 0.085, text, ha="center", va="bottom", fontsize=FS_ARROW, color="#555555")


def _shortest_paths(r: dict, start_bits: list) -> tuple[int, dict, dict]:
    bitmat, adj = r["_bitmat"], r["_adj"]
    b0 = next(i for i in range(len(bitmat)) if [int(t) for t in bitmat[i]] == start_bits)
    par, dep, qu = {b0: None}, {b0: 0}, deque([b0])
    while qu:
        u = qu.popleft()
        for w in adj[u]:
            if w not in par:
                par[w], dep[w] = u, dep[u] + 1
                qu.append(w)
    return b0, par, dep


def _seq_reach(r: dict, b_start: int, pos_start: int, seq: list) -> dict:
    """States reachable from b_start using the operators seq[pos_start:] in order (each at most
    once, in sequence order).  Returns {state: (position of the last operator used, move path)}
    with the earliest position for every state (greedy earliest matching)."""
    adj = r["_adj"]
    masks = [sum(1 << q for q in qs) for _, qs, _ in r["_terms"]]
    reached = {b_start: (pos_start - 1, [])}
    for pos in range(pos_start, len(seq)):
        v = seq[pos]
        for b, (p_b, path) in list(reached.items()):
            if p_b < pos:
                w = b ^ masks[v - 1]
                if w in adj[b] and w not in reached:
                    reached[w] = (pos, path + [v])
    return reached


def _vector_path(r: dict, par: dict, b: int) -> list:
    masks = [sum(1 << q for q in qs) for _, qs, _ in r["_terms"]]
    path, b_ = [], b
    while par[b_] is not None:
        path.append(masks.index(par[b_] ^ b_) + 1); b_ = par[b_]
    path.reverse()
    return path


def _e1_route_panel(ax, assignment, title, caption, moved=()):
    route = _route_from_state("|".join("".join(map(str, assignment[i * N:(i + 1) * N])) for i in range(N)))
    _draw_nodes(ax)
    _draw_route(ax, route)
    for p_, d in enumerate(route):
        _badge2(ax, d, f"p{p_ + 1}", C_VV if d in moved else "#666666")
    names = " → ".join(NODES[i] for i in (DEPOT, *route, DEPOT))
    _panel2(ax, title, names, note=caption)
    return route


def _sel_panel(ax, name, x, title, caption, colour=None, weights=False, note_colour=None):
    problem = PROBLEMS[name]
    d, route = problem.evaluate(x)
    _draw_nodes(ax, set(route))
    if route:
        _draw_route(ax, route)
    if weights:
        for k in range(1, N + 1):
            _badge2(ax, k, f"w = {WEIGHT[k]}", "#666666")
    sel = [NODES[i + 1] for i, v in enumerate(x) if v]
    if route:
        line1 = " → ".join(NODES[i] for i in (DEPOT, *route, DEPOT))
    else:
        line1 = "nothing selected"
    if name == "E3":
        coeffs = problem.constraints[0].coeffs
        total = sum(c * v for c, v in zip(coeffs, x))
        terms = [str(c) for c, v in zip(coeffs, x) if v]
        expr = f"{' + '.join(terms)} = {total}" if len(terms) > 1 else f"{total}"
        line1 += f"  ·  weight {expr} {'≥' if total >= 4 else '<'} 4"
    else:
        line1 += f"  ·  selected {', '.join(sel)}"
    _panel2(ax, title, line1, colour, note=caption, note_colour=note_colour)
    return d


def draw(name: str, r: dict, ex: dict) -> Path:
    """Presentation figure: route diagrams only, one-line subtitle, short captions.
    E1 / E2: optimum | initial -> best reachable.  E3: optimum | initial -> invalid -> best.
    All numbers come from the verification record; the drawn move chains are checked to be
    realisable inside the authors' kept operator sequence."""
    problem, rc = PROBLEMS[name], r["reachability"]
    kept_seq = r["authors_sequence"]["kept_operator_terms"]
    sq_kept = r["authors_sequence"]["support_after_kept_sequence"]
    ncol = 4 if name == "E3" else 3
    fig = plt.figure(figsize=(4.4 * ncol + 0.6, 5.2), facecolor="white")
    gs = fig.add_gridspec(1, ncol, wspace=0.10, left=0.02, right=0.98, top=0.79, bottom=0.03)
    axes = [fig.add_subplot(gs[0, k]) for k in range(ncol)]
    opt = tuple(rc["optimal_assignments"][0])
    init = tuple(ex["before_assignment"])
    br = ex["best_reachable"]
    best = tuple(br["assignment"])
    d_opt, d_init, d_best = (problem.evaluate(v)[0] for v in (opt, init, best))
    paths = {"initial_to_best": [mv["vector_number"] for mv in br["path"]]}
    n_best = br["n_moves"]
    assert d_best == sq_kept["best_value"] and d_opt == rc["optimal_value"]

    if name == "E1":
        _e1_route_panel(axes[0], opt, f"Optimal Delivery Route ({d_opt:g} km)", "classical optimum")
        route_i = _e1_route_panel(axes[1], init, f"Initial Feasible Route ({d_init:g} km)", "")
        pos_i = {d: p for p, d in enumerate(route_i)}
        route_b = _route_from_state("|".join("".join(map(str, best[i * N:(i + 1) * N])) for i in range(N)))
        moved = [d for p, d in enumerate(route_b) if pos_i[d] != p]
        _e1_route_panel(axes[2], best, f"Best Reachable Route ({d_best:g} km)",
                        f"optimum {d_opt:g} km not reachable" if not sq_kept["optimum_reachable"] else "same as the optimum",
                        moved)
        _arrow2(fig, axes[1], axes[2], f"{n_best} moves")
    elif name == "E2":
        _sel_panel(axes[0], name, opt, f"Optimal Delivery Route ({d_opt:g} km)", "classical optimum")
        _sel_panel(axes[1], name, init, f"Initial Feasible Route ({d_init:g} km)", "")
        _sel_panel(axes[2], name, best, f"Best Reachable Route ({d_best:g} km)",
                   "same as the optimal route" if d_best == d_opt else f"optimum {d_opt:g} km not reachable")
        _arrow2(fig, axes[1], axes[2], f"{n_best} move{'s' if n_best != 1 else ''}")
    else:
        # chain initial -> invalid -> best realisable inside the kept operator sequence;
        # invalid selection chosen by lowest weight, then fewest total moves
        bitmat, n_orig = r["_bitmat"], r["_n_orig"]
        coeffs = problem.constraints[0].coeffs
        A = np.asarray(r["lin_constr_mtx"])
        b0 = next(i for i in range(len(bitmat)) if [int(t) for t in bitmat[i]] == [int(t) for t in ex["before"]])
        reach1 = _seq_reach(r, b0, 0, kept_seq)
        chains = []
        for b_inv, (pos1, path1) in reach1.items():
            x_inv = tuple(int(t) for t in bitmat[b_inv, :n_orig])
            if problem.is_feasible(x_inv):
                continue
            reach2 = _seq_reach(r, b_inv, pos1 + 1, kept_seq)
            for b_best, (_, path2) in reach2.items():
                if tuple(int(t) for t in bitmat[b_best, :n_orig]) == best:
                    weight = sum(c * t for c, t in zip(coeffs, x_inv))
                    chains.append((weight, len(path1) + len(path2), b_inv, b_best, path1, path2))
        assert chains, f"{name}: no initial -> invalid -> best chain inside the kept sequence"
        _, _, b_leak, b_best, paths["initial_to_invalid"], paths["invalid_to_best"] = min(chains)
        paths["initial_to_invalid_to_best"] = paths["initial_to_invalid"] + paths["invalid_to_best"]
        x_leak = tuple(int(t) for t in bitmat[b_leak, :n_orig])
        n_leak, n_best = len(paths["initial_to_invalid"]), len(paths["invalid_to_best"])
        # is any reachable copy of the best selection carrying correct slack bits?
        slack_ok = any(tuple(int(t) for t in bitmat[b, :n_orig]) == best
                       and bool(np.all(bitmat[b] @ A[:, :-1].T == A[:, -1])) for b in r["_seq_support"])
        r["_figure_slack_ok"] = slack_ok
        warn = ""   # slack status is recorded in the JSON, not shown in the figure
        _sel_panel(axes[0], name, opt, f"Optimal Delivery Route ({d_opt:g} km)", "classical optimum", weights=True)
        _sel_panel(axes[1], name, init, f"Initial Feasible Route ({d_init:g} km)", "", weights=True)
        _sel_panel(axes[2], name, x_leak, "Reachable Invalid Selection", "", C_VI, weights=True)
        _sel_panel(axes[3], name, best, f"Best Reachable Route ({d_best:g} km)", warn, weights=True, note_colour=C_VI)
        _arrow2(fig, axes[1], axes[2], f"{n_leak} move{'s' if n_leak != 1 else ''}")
        _arrow2(fig, axes[2], axes[3], f"{n_best} move{'s' if n_best != 1 else ''}")
    for label, path in paths.items():
        if not _is_subsequence(path, kept_seq):
            raise RuntimeError(f"{name}: drawn path {label} {path} is not realisable in the kept sequence {kept_seq}")
    r["_figure_paths"] = paths
    cls_label = DISPLAY_CLASS[name].replace(chr(10), " ")
    fig.suptitle(f"Rasengan: {name} {TITLE_TYPE.get(name, r['constraint_type'])} Verification : {cls_label}",
                 fontsize=15, fontweight="bold", color=C_TEXT, y=0.985)
    fig.text(0.5, 0.905, _subtitle(r), ha="center", va="center", fontsize=11.5, color="#555555")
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
