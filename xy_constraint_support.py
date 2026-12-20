"""XY-QAOA constraint-support verification for E1, E2 and E3.

Independent of the penalty-QAOA baseline (`penalty_qaoa.py`): it works on the
ORIGINAL binary variables of `generate_problem.py` / `mathematical_encoding.py`
(no helper / slack variables) and runs no QAOA simulation.

For each experiment
    1. build the standard XY mixer   H_M = sum_{(i,j) in G} (X_i X_j + Y_i Y_j)/2
       E1  complete XY graph inside every one-hot row  x_{i,1..4}  (per destination)
       E2  complete XY graph over the 4 selection qubits
       E3  complete XY graph over the 4 selection qubits
    2. constraint preservation:   [H_M, P_valid] == 0  (P_valid projector on the
       feasible set) and, per linear constraint, [H_M, C_k] with C_k = sum a_k x_k
    3. every mixer transition |z> -> |z'> (non-zero <z'|H_M|z>) is classified
       valid->valid, valid->invalid, invalid->invalid
    4. reachability (BFS over transitions) from the chosen initial state's support
       E1  product of per-row W states  (every row one-hot)
       E2  Dicke state |D(4,2)>          (Hamming weight 2)
       E3  Dicke state |D(4,2)>          (lowest weight sector containing feasible states)
    5. whether the classical optimum is reachable (any path / valid-only path)
    6. classification
       SUPPORTED    no valid->invalid transition and every valid state reachable
       PARTIAL      optimum reachable, but the mixer leaks to invalid states and/or
                    some valid states are unreachable
       UNSUPPORTED  optimum not reachable from the initial state

Outputs
    xy_qaoa/verification/xy_constraint_support.json
    E1_xy_mixer_graph.png  (conceptual row-swap diagram + summary box; the full
                            256-state graph is too dense to present)
    E2_xy_mixer_graph.png, E3_xy_mixer_graph.png  (full transition graphs)

Run:
    python xy_constraint_support.py
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.lines import Line2D
from qiskit.quantum_info import SparsePauliOp

from generate_problem import DESTINATIONS, E1, E2, E3, Problem
from mathematical_encoding import FORMULATIONS

N = len(DESTINATIONS)
PROBLEMS = {"E1": E1, "E2": E2, "E3": E3}


# ---------------------------------------------------------------------------
# basis-state helpers (Qiskit little-endian: bit k of index b = qubit/variable k)
# ---------------------------------------------------------------------------


def bits(b: int, n: int) -> tuple[int, ...]:
    return tuple((b >> k) & 1 for k in range(n))


def index(x) -> int:
    return sum(int(v) << k for k, v in enumerate(x))


def state_label(name: str, b: int, n: int) -> str:
    x = bits(b, n)
    if name == "E1":
        return "".join("".join(str(x[i * N + p]) for p in range(N)) + ("|" if i < N - 1 else "")
                       for i in range(N))
    return "".join(map(str, x))


# ---------------------------------------------------------------------------
# 1. XY mixers
# ---------------------------------------------------------------------------


@dataclass
class XYMixer:
    name: str
    description: str
    pairs: list[tuple[int, int]]
    n: int
    op: SparsePauliOp = field(init=False)

    def __post_init__(self) -> None:
        terms = []
        for i, j in self.pairs:
            terms.append(("XX", [i, j], 0.5))
            terms.append(("YY", [i, j], 0.5))
        self.op = SparsePauliOp.from_sparse_list(terms, num_qubits=self.n).simplify()

    def matrix(self) -> sp.csr_matrix:
        return sp.csr_matrix(self.op.to_matrix(sparse=True))


def build_mixer(name: str, problem: Problem) -> XYMixer:
    n = problem.n_vars
    if name == "E1":
        pairs = [(i * N + p, i * N + q) for i in range(N) for p, q in combinations(range(N), 2)]
        desc = ("complete XY graph inside each one-hot row x_{i,1..4} "
                "(per destination i); 4 rows x 6 pairs")
    else:
        pairs = list(combinations(range(n), 2))
        desc = "complete XY graph over the 4 selection qubits x_1..x_4 (6 pairs)"
    return XYMixer(name=name, description=desc, pairs=pairs, n=n)


# ---------------------------------------------------------------------------
# initial states (support only – no amplitudes are needed for this check)
# ---------------------------------------------------------------------------


def initial_support(name: str, n: int) -> tuple[str, set[int]]:
    if name == "E1":
        support = set()
        for positions in np.ndindex(*(N,) * N):            # one position per row
            x = [0] * n
            for i, p in enumerate(positions):
                x[i * N + p] = 1
            support.add(index(x))
        return "product of per-row W states  |W_4>^(x4)  (each destination one-hot)", support
    support = {index(x) for x in (bits(b, n) for b in range(2 ** n)) if sum(x) == 2}
    return "Dicke state |D(4,2)>  (uniform over Hamming weight 2)", support


# ---------------------------------------------------------------------------
# 2-6. verification
# ---------------------------------------------------------------------------


def verify(name: str) -> dict:
    problem = PROBLEMS[name]
    f = FORMULATIONS[name].objective
    n = problem.n_vars
    dim = 2 ** n
    mixer = build_mixer(name, problem)
    H = mixer.matrix()

    # feasible set and optimal set (from generate_problem / mathematical_encoding)
    valid = np.zeros(dim, dtype=bool)
    for x in problem.feasible_assignments():
        valid[index(x)] = True
    valid_idx = np.flatnonzero(valid)
    obj = {int(b): f.evaluate(bits(b, n)) for b in valid_idx}
    opt_val = min(obj.values())
    optimal = sorted(b for b, v in obj.items() if v == opt_val)

    # 2. constraint preservation — commutators
    P = sp.diags(valid.astype(float))
    comm_P = (H @ P - P @ H)
    comm_P_norm = float(abs(comm_P).max()) if comm_P.nnz else 0.0
    per_constraint = []
    for c in problem.constraints:
        diag = np.array([sum(a * v for a, v in zip(c.coeffs, bits(b, n))) for b in range(dim)], float)
        C = sp.diags(diag)
        comm = H @ C - C @ H
        norm = float(abs(comm).max()) if comm.nnz else 0.0
        per_constraint.append({
            "constraint": " + ".join((f"{a}" if a != 1 else "") + v
                                     for a, v in zip(c.coeffs, problem.var_names) if a)
                          + f" {c.sense} {c.rhs}",
            "commutator_max_abs": norm,
            "preserved": norm < 1e-12,
        })

    # 3. transitions
    coo = sp.triu(H, k=1).tocoo()
    edges = [(int(r), int(c)) for r, c, v in zip(coo.row, coo.col, coo.data) if abs(v) > 1e-12]
    counts = {"valid_valid": 0, "valid_invalid": 0, "invalid_invalid": 0}
    leaks = []
    for r, c in edges:
        vr, vc = valid[r], valid[c]
        if vr and vc:
            counts["valid_valid"] += 1
        elif vr or vc:
            counts["valid_invalid"] += 1
            leaks.append((r, c) if vr else (c, r))
        else:
            counts["invalid_invalid"] += 1

    # 4. reachability from the initial support
    init_desc, support = initial_support(name, n)
    adj = [[] for _ in range(dim)]
    for r, c in edges:
        adj[r].append(c)
        adj[c].append(r)

    def bfs(start: set[int], allowed=None) -> set[int]:
        seen = set(b for b in start if allowed is None or allowed[b])
        q = deque(seen)
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in seen and (allowed is None or allowed[w]):
                    seen.add(w)
                    q.append(w)
        return seen

    reach_any = bfs(support)
    reach_valid_only = bfs(support, allowed=valid)
    reach_any_valid = {b for b in reach_any if valid[b]}

    # 5. optimum
    opt_reach_any = [b for b in optimal if b in reach_any]
    opt_reach_valid = [b for b in optimal if b in reach_valid_only]

    # 6. classification
    preserved = counts["valid_invalid"] == 0
    all_valid_reachable = len(reach_any_valid) == len(valid_idx)
    if not opt_reach_any:
        cls = "UNSUPPORTED"
        why = "the classical optimum cannot be reached from the initial state with this mixer"
    elif preserved and all_valid_reachable:
        cls = "SUPPORTED"
        why = ("the mixer commutes with the feasibility projector (no valid->invalid "
               "transition) and every valid solution, including the optimum, is reachable")
    else:
        reasons = []
        if not preserved:
            reasons.append(f"{counts['valid_invalid']} valid->invalid transitions "
                           f"(constraint not fully preserved)")
        if not all_valid_reachable:
            reasons.append(f"only {len(reach_any_valid)} of {len(valid_idx)} valid states reachable")
        if counts["valid_valid"] == 0:
            reasons.append("no valid->valid transition exists, so valid states are visited only "
                           "because they lie in the initial support or via invalid states")
        elif not opt_reach_valid:
            reasons.append("optimum reachable only through invalid states")
        cls = "PARTIAL"
        why = "optimum reachable, but " + "; ".join(reasons)

    lab = lambda b: state_label(name, b, n)
    return {
        "experiment": name,
        "constraint_type": problem.constraint_type,
        "n_qubits": n,
        "n_states": dim,
        "mixer": {"description": mixer.description, "pairs": mixer.pairs,
                  "n_pauli_terms": len(mixer.op)},
        "valid_states": len(valid_idx),
        "optimal_value": opt_val,
        "optimal_states": [lab(b) for b in optimal],
        "constraint_preservation": {
            "feasibility_projector_commutator": comm_P_norm,
            "all_constraints_preserved": preserved,
            "per_constraint": per_constraint,
        },
        "transitions": {**counts, "total": len(edges),
                        "valid_to_invalid_examples": [(lab(a), lab(b)) for a, b in leaks[:12]]},
        "initial_state": {"description": init_desc, "support_size": len(support),
                          "support_valid": int(sum(valid[b] for b in support)),
                          "support_invalid": int(sum(not valid[b] for b in support))},
        "reachability": {
            "states_reachable_any_path": len(reach_any),
            "valid_reachable_any_path": len(reach_any_valid),
            "valid_reachable_valid_only_path": len(reach_valid_only),
            "valid_unreachable": [lab(b) for b in valid_idx if b not in reach_any][:24],
            "optimum_reachable_any_path": bool(opt_reach_any),
            "optimum_reachable_valid_only_path": bool(opt_reach_valid),
            "optimal_states_reachable": [lab(b) for b in opt_reach_any],
        },
        "classification": cls,
        "explanation": why,
        # drawing data (not written to JSON)
        "_graph": {"edges": edges, "valid": valid, "optimal": set(optimal), "support": support},
    }


# ---------------------------------------------------------------------------
# mixer transition graph
# ---------------------------------------------------------------------------

C_VALID, C_INVALID, C_OPT = "#257de0", "#c9cdd3", "#f47230"
C_VV, C_VI, C_II = "#2f9e44", "#b8322f", "#d9d9d9"
C_TEXT, C_TEXT2 = "#191919", "#666666"


def _layer_of(name: str, b: int, n: int) -> int:
    x = bits(b, n)
    if name == "E1":                        # number of distinct positions used (4 = valid)
        return len({p for i in range(N) for p in range(N) if x[i * N + p]})
    return sum(x)                           # Hamming weight


def draw_e1_summary(r: dict, out_dir: Path) -> Path:
    """E1: conceptual diagram of one row-XY swap + summary box (the full 256-state
    graph is too dense to present)."""
    name, n = r["experiment"], r["n_qubits"]
    opt = r["optimal_states"][0]                       # e.g. "0001|0010|1000|0100"
    before = [row.index("1") for row in opt.split("|")]  # position of each destination
    swap_row, target = N - 1, before[N - 2]             # move D4 onto D3's position
    after = before.copy()
    after[swap_row] = target
    src = before[swap_row]

    fig = plt.figure(figsize=(14, 5.4), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=0.3)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]

    def grid(ax, assign, title, bad_col=None, swapped_row=None):
        ax.set_aspect("equal")
        ax.set_xlim(-0.9, N + 0.1)
        ax.set_ylim(-0.6, N + 0.6)
        ax.axis("off")
        ax.text(N / 2, N + 0.35, title, ha="center", va="bottom", fontsize=10.5,
                fontweight="bold", color=C_TEXT)
        for pcol in range(N):
            ax.text(pcol + 0.5, N + 0.05, f"p{pcol + 1}", ha="center", va="bottom",
                    fontsize=9, color=C_TEXT2)
        for i in range(N):
            y = N - 1 - i
            ax.text(-0.15, y + 0.5, f"D{i + 1}", ha="right", va="center", fontsize=9,
                    color=C_TEXT2, fontweight="bold" if i == swapped_row else "normal")
            for pcol in range(N):
                one = assign[i] == pcol
                face = C_VALID if one else "white"
                if one and bad_col is not None and pcol == bad_col:
                    face = C_VI
                ax.add_patch(plt.Rectangle((pcol, y), 1, 1, facecolor=face,
                                           edgecolor="#bbbbbb", linewidth=0.8))
                ax.text(pcol + 0.5, y + 0.5, "1" if one else "0", ha="center", va="center",
                        fontsize=10, color="white" if one else "#b0b0b0",
                        fontweight="bold" if one else "normal")
        if swapped_row is not None:
            y = N - 1 - swapped_row
            ax.add_patch(plt.Rectangle((0, y), N, 1, fill=False, edgecolor=C_VV,
                                       linewidth=2.2, zorder=5))
        if bad_col is not None:
            ax.add_patch(plt.Rectangle((bad_col, 0), 1, N, fill=False, edgecolor=C_VI,
                                       linewidth=2.2, linestyle="--", zorder=5))

    grid(axes[0], before, f"Optimal Valid Selection ({r['optimal_value']:g} km)")
    axes[0].text(N / 2, -0.35, "every row = 1, every column = 1",
                 ha="center", va="top", fontsize=8.5, color=C_TEXT2)
    grid(axes[1], after, f"after one XY swap in row D{swap_row + 1}",
         bad_col=target, swapped_row=swap_row)
    axes[1].text(N / 2, -0.35,
                 f"row D{swap_row + 1} still one-hot (green)\ncolumn p{target + 1} now has two 1s (red)",
                 ha="center", va="top", fontsize=8.5, color=C_TEXT2)
    # arrow between grids, labelled with the mixer term
    fig.text(0.345, 0.52, "→", ha="center", va="center", fontsize=26, color=C_TEXT)
    fig.text(0.345, 0.60, f"Move D{swap_row + 1}\nP{src + 1} → P{target + 1}\n(01 → 10)",
             ha="center", va="bottom", fontsize=8, color=C_TEXT2)

    # summary box ----------------------------------------------------------
    ax = axes[2]
    ax.axis("off")
    t, rc, cp = r["transitions"], r["reachability"], r["constraint_preservation"]
    rows_ok = all(c["preserved"] for c in cp["per_constraint"][:N])
    cols_ok = all(c["preserved"] for c in cp["per_constraint"][N:])
    rows_comm = max(c["commutator_max_abs"] for c in cp["per_constraint"][:N])
    cols_comm = max(c["commutator_max_abs"] for c in cp["per_constraint"][N:])
    lines = [
        ("Mixer", "XY mixer"),
        ("Row One-Hot", "Preserved" if rows_ok else "Not preserved"),
        ("Column One-Hot", "Preserved" if cols_ok else "Not preserved"),
        ("Optimal solution reachable", "Yes" if rc["optimum_reachable_any_path"] else "No"),
        ("Mixer classification", "Partial support" if r["classification"] == "PARTIAL"
         else r["classification"].capitalize()),
    ]
    ax.add_patch(plt.Rectangle((0, 0.12), 1, 0.78, transform=ax.transAxes, facecolor="#f7f8fa",
                               edgecolor="#d0d4da", linewidth=1.0))
    ax.text(0.05, 0.86, "Summary", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=C_TEXT, va="top")
    y0, dy = 0.74, 0.08
    for k, (label, value) in enumerate(lines):
        y = y0 - k * dy
        ax.text(0.05, y, label, transform=ax.transAxes, fontsize=9, color=C_TEXT2, va="center")
        color = C_TEXT
        if label in ("Row One-Hot", "Column One-Hot"):
            color = C_VI if value == "Not preserved" else C_VV
        if label == "Mixer classification":
            color = C_OPT
        ax.text(0.55, y, value, transform=ax.transAxes, fontsize=9, color=color, va="center",
                fontweight="bold" if label == "Mixer classification" else "normal")
    ax.text(0.05, 0.28, "Reason: The XY mixer moves a 1 between positions\n"
            "within a row, preserving the row constraint but\n"
            "potentially violating the column constraint.",
            transform=ax.transAxes, fontsize=8.5, color=C_TEXT, va="center", style="italic")

    fig.suptitle(f"{name} XY mixer constraint support: {r['constraint_type']} constraint   "
                 f"[{r['classification']}]", fontsize=13, fontweight="bold", color=C_TEXT, y=0.88)
    out = out_dir / f"{name}_xy_mixer_graph.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def draw_graph(r: dict, out_dir: Path, mixer_label: str = "XY-mixer",
               filename: str | None = None) -> Path:
    name, n = r["experiment"], r["n_qubits"]
    if name == "E1" and mixer_label == "XY-mixer":
        return draw_e1_summary(r, out_dir)
    g = r["_graph"]
    valid, optimal, support, edges = g["valid"], g["optimal"], g["support"], g["edges"]
    nodes = list(range(2 ** n))
    layers: dict[int, list[int]] = {}
    for b in nodes:
        layers.setdefault(_layer_of(name, b, n), []).append(b)
    # each layer on its own ring so that within-layer chords stay visible
    pos = {}
    big = True
    rx, ry = 0.42, 0.33
    for L, members in layers.items():
        members.sort(key=lambda b: (not valid[b], b))
        m = len(members)
        for k, b in enumerate(members):
            if m == 1:
                pos[b] = (0.0, float(L))
            else:
                ang = np.pi / 2 + 2 * np.pi * k / m
                pos[b] = (rx * np.cos(ang), L + ry * np.sin(ang))

    fig, ax = plt.subplots(figsize=(11, 8.5), facecolor="white")
    node_set = set(nodes)
    for a, b in edges:
        if a not in node_set or b not in node_set:
            continue
        va, vb = valid[a], valid[b]
        color, lw, alpha, z = ((C_VV, 2.2, 0.9, 3) if va and vb else
                               (C_VI, 1.4, 0.8, 2) if va or vb else (C_II, 0.8, 0.5, 1))
        if not big:
            lw, alpha = (lw * 0.6, alpha * 0.5)
        (xa, ya), (xb, yb) = pos[a], pos[b]
        ax.plot([xa, xb], [ya, yb], color=color, lw=lw, alpha=alpha, zorder=z)

    for b in nodes:
        x, y = pos[b]
        size = 520 if big else 28
        ax.scatter(x, y, s=size, c=C_VALID if valid[b] else "white",
                   edgecolors=C_VALID if valid[b] else "#9a9a9a", linewidths=1.2, zorder=5)
        if b in optimal:
            ax.scatter(x, y, s=size * 2.1, facecolors="none", edgecolors=C_OPT, linewidths=2.2, zorder=4)
        if big:
            ax.text(x, y, state_label(name, b, n), ha="center", va="center", fontsize=8,
                    color="white" if valid[b] else C_TEXT, fontweight="bold", zorder=6)
            if b in support:
                ax.scatter(x, y, s=size * 1.55, facecolors="none", edgecolors=C_TEXT,
                           linewidths=0.9, linestyles="--", zorder=4)

    ylab = "Number of Selected Destinations"
    if r["constraint_type"] == "Cardinality":
        valid_lab, invalid_lab = "Valid: Exactly 2 Selected", "Invalid: Not Exactly 2 Selected"
    else:
        valid_lab, invalid_lab = ("Valid: x1 + 2x2 + 3x3 + 2x4 ≥ 4",
                                  "Invalid: x1 + 2x2 + 3x3 + 2x4 < 4")
    ax.set_yticks(sorted(layers), [str(L) for L in sorted(layers)])
    ax.set_ylabel(ylab, fontsize=10, color=C_TEXT2)
    ax.set_xticks([])
    for s_ in ("top", "right", "bottom"):
        ax.spines[s_].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.tick_params(axis="y", length=0, labelsize=9, colors=C_TEXT)
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(min(layers) - 0.5, max(layers) + 0.5)

    t = r["transitions"]
    rc = r["reachability"]
    fig.suptitle(f"{name} {mixer_label} transition graph: {r['constraint_type']} constraint   "
                 f"[{r['classification']}]", fontsize=13, fontweight="bold", color=C_TEXT)
    sub = (f"{r['mixer']['description']}   ·   initial state: {r['initial_state']['description']}\n"
           f"transitions: {t['valid_valid']} valid→valid, {t['valid_invalid']} valid→invalid, "
           f"{t['invalid_invalid']} invalid→invalid   ·   valid reachable: "
           f"{rc['valid_reachable_any_path']} / {r['valid_states']}   ·   optimum reachable: "
           f"{'yes' if rc['optimum_reachable_any_path'] else 'no'}")
    ax.set_title(sub, fontsize=8.5, color=C_TEXT2, pad=10)

    handles = [
        Line2D([], [], marker="o", color="w", markerfacecolor=C_VALID, markersize=10, label=valid_lab),
        Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor="#9a9a9a",
               markersize=10, label=invalid_lab),
        Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_OPT,
               markeredgewidth=2, markersize=12,
               label=f"Optimal Selection ({r['optimal_value']:g} km)"),
        Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_TEXT,
               markeredgewidth=0.9, linestyle="--", markersize=11, label="Included in Initial State"),
        Line2D([], [], color=C_VV, lw=2.2, label="Valid → Valid Move"),
        Line2D([], [], color=C_VI, lw=1.6, label="Valid → Invalid Move"),
        Line2D([], [], color=C_II, lw=1.2, label="Invalid → Invalid Move"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=4,
              frameon=False, fontsize=8.5)
    fig.tight_layout()
    out = out_dir / (filename or f"{name}_xy_mixer_graph.png")
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="XY-QAOA constraint support verification.")
    parser.add_argument("--out", type=Path, default=Path("xy_qaoa/verification"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in PROBLEMS:
        r = verify(name)
        print(f"{'=' * 72}\n{name} — {r['constraint_type']}\n{'=' * 72}")
        print(f"Mixer             : {r['mixer']['description']}  ({r['mixer']['n_pauli_terms']} Pauli terms)")
        print(f"States            : {r['n_states']} total, {r['valid_states']} valid, "
              f"optimum {r['optimal_value']:g} km at {', '.join(r['optimal_states'])}")
        print("Constraint preservation")
        for c in r["constraint_preservation"]["per_constraint"]:
            print(f"    {c['constraint']:<40s} [H_M, C] = {c['commutator_max_abs']:g}  "
                  f"-> {'preserved' if c['preserved'] else 'NOT preserved'}")
        print(f"    feasibility projector  [H_M, P_valid] = "
              f"{r['constraint_preservation']['feasibility_projector_commutator']:g}")
        t = r["transitions"]
        print(f"Transitions       : {t['total']} total = {t['valid_valid']} valid->valid, "
              f"{t['valid_invalid']} valid->invalid, {t['invalid_invalid']} invalid->invalid")
        for a, b in t["valid_to_invalid_examples"][:6]:
            print(f"    leak example  {a}  ->  {b}")
        s_ = r["initial_state"]
        print(f"Initial state     : {s_['description']}")
        print(f"    support = {s_['support_size']} states ({s_['support_valid']} valid, "
              f"{s_['support_invalid']} invalid)")
        rc = r["reachability"]
        print(f"Reachability      : {rc['states_reachable_any_path']} states reachable; valid reachable "
              f"{rc['valid_reachable_any_path']} / {r['valid_states']} (any path), "
              f"{rc['valid_reachable_valid_only_path']} / {r['valid_states']} (valid-only path)")
        if rc["valid_unreachable"]:
            print(f"    unreachable valid states: {', '.join(rc['valid_unreachable'])}")
        print(f"    optimum reachable: any path = {rc['optimum_reachable_any_path']}, "
              f"valid-only path = {rc['optimum_reachable_valid_only_path']}")
        print(f"CLASSIFICATION    : {r['classification']}")
        print(f"    {r['explanation']}")
        print(f"Graph             : {draw_graph(r, args.out)}")
        print()
        results[name] = {k: v for k, v in r.items() if not k.startswith("_")}

    out = args.out / "xy_constraint_support.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved results     : {out}")


if __name__ == "__main__":
    main()
