"""Transition graph of the standard X mixer used by the penalty-QAOA baseline.

Companion to `xy_constraint_support.py`: same layout, same legend, but for the
mixer of `penalty_qaoa.py`,  H_M = sum_i X_i,  acting on the ORIGINAL selection
qubits of E1, E2 and E3 (no helper / slack qubits, so that it is comparable with the
XY graphs).  Nothing from the penalty-QAOA results is changed; this only draws the mixer.

Output
    E1_x_mixer_graph.png  (conceptual single-bit-flip diagram + summary box; the
                           65 536-state graph is too dense to present)
    E2_x_mixer_graph.png, E3_x_mixer_graph.png  (full transition graphs)

Run:
    python x_mixer_transition_graph.py
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from qiskit.quantum_info import SparsePauliOp

from mathematical_encoding import FORMULATIONS
from xy_constraint_support import (C_OPT, C_TEXT, C_TEXT2, C_VALID, C_VI, N, PROBLEMS, bits,
                                   draw_graph, index, state_label)


def analyse(name: str) -> dict:
    problem = PROBLEMS[name]
    f = FORMULATIONS[name].objective
    n = problem.n_vars
    dim = 2 ** n

    op = SparsePauliOp.from_sparse_list([("X", [i], 1.0) for i in range(n)], num_qubits=n)
    H = sp.csr_matrix(op.to_matrix(sparse=True))

    valid = np.zeros(dim, dtype=bool)
    for x in problem.feasible_assignments():
        valid[index(x)] = True
    obj = {int(b): f.evaluate(bits(b, n)) for b in np.flatnonzero(valid)}
    opt_val = min(obj.values())
    optimal = sorted(b for b, v in obj.items() if v == opt_val)

    P = sp.diags(valid.astype(float))
    comm_P = H @ P - P @ H
    comm_P_norm = float(abs(comm_P).max()) if comm_P.nnz else 0.0

    coo = sp.triu(H, k=1).tocoo()
    edges = [(int(r), int(c)) for r, c, v in zip(coo.row, coo.col, coo.data) if abs(v) > 1e-12]
    counts = {"valid_valid": 0, "valid_invalid": 0, "invalid_invalid": 0}
    for r, c in edges:
        vr, vc = valid[r], valid[c]
        if vr and vc:
            counts["valid_valid"] += 1
        elif vr or vc:
            counts["valid_invalid"] += 1
        else:
            counts["invalid_invalid"] += 1
    counts["total"] = len(edges)

    # per-constraint commutators (row / column one-hot for E1, the single sum for E2/E3)
    per_constraint = []
    for c in problem.constraints:
        diag = np.array([sum(a * v for a, v in zip(c.coeffs, bits(b, n))) for b in range(dim)], float)
        comm = H @ sp.diags(diag) - sp.diags(diag) @ H
        norm = float(abs(comm).max()) if comm.nnz else 0.0
        per_constraint.append({"commutator_max_abs": norm, "preserved": norm < 1e-12})

    # penalty QAOA starts from |+>^n : every basis state is in the support
    support = set(range(dim))
    adj = [[] for _ in range(dim)]
    for r, c in edges:
        adj[r].append(c)
        adj[c].append(r)
    seen, queue = set(support), deque(support)
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                queue.append(v)
    valid_reach = sum(valid[b] for b in seen)

    return {
        "experiment": name,
        "constraint_type": problem.constraint_type,
        "n_qubits": n,
        "mixer": {"description": f"standard X mixer  H_M = sum_i X_i  over the {n} "
                                 f"{'one-hot' if name == 'E1' else 'selection'} qubits"},
        "initial_state": {"description": f"|+>^{n}  (uniform over all {dim} states)"},
        "valid_states": int(valid.sum()),
        "optimal_states": [state_label(name, b, n) for b in optimal],
        "feasibility_projector_commutator": comm_P_norm,
        "per_constraint": per_constraint,
        "transitions": counts,
        "reachability": {"valid_reachable_any_path": int(valid_reach),
                         "optimum_reachable_any_path": all(b in seen for b in optimal)},
        "classification": "NOT CONSTRAINT-PRESERVING",
        "_graph": {"edges": edges, "valid": valid, "optimal": set(optimal), "support": support},
    }


def draw_e1_summary(r: dict, out_dir: Path) -> Path:
    """E1: one X flip on the optimal permutation + summary box."""
    name, n = r["experiment"], r["n_qubits"]
    opt = r["optimal_states"][0]
    before = [row.index("1") for row in opt.split("|")]
    flip_row, flip_col = N - 1, before[N - 2]           # set x_{4,p3} where p3 = D3's position
    extra = (flip_row, flip_col)

    fig = plt.figure(figsize=(14, 5.4), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=0.3)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]

    def grid(ax, ones, title, bad_row=None, bad_col=None):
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
            ax.text(-0.15, y + 0.5, f"D{i + 1}", ha="right", va="center", fontsize=9, color=C_TEXT2,
                    fontweight="bold" if i == bad_row else "normal")
            for pcol in range(N):
                one = (i, pcol) in ones
                face = "white"
                if one:
                    face = C_VI if (i == bad_row or pcol == bad_col) else C_VALID
                ax.add_patch(plt.Rectangle((pcol, y), 1, 1, facecolor=face,
                                           edgecolor="#bbbbbb", linewidth=0.8))
                ax.text(pcol + 0.5, y + 0.5, "1" if one else "0", ha="center", va="center",
                        fontsize=10, color="white" if one else "#b0b0b0",
                        fontweight="bold" if one else "normal")
        if bad_row is not None:
            ax.add_patch(plt.Rectangle((0, N - 1 - bad_row), N, 1, fill=False, edgecolor=C_VI,
                                       linewidth=2.2, linestyle="--", zorder=5))
        if bad_col is not None:
            ax.add_patch(plt.Rectangle((bad_col, 0), 1, N, fill=False, edgecolor=C_VI,
                                       linewidth=2.2, linestyle="--", zorder=5))

    ones_before = {(i, p) for i, p in enumerate(before)}
    grid(axes[0], ones_before, "valid permutation (optimum)")
    axes[0].text(N / 2, -0.35, "every row = 1, every column = 1", ha="center", va="top",
                 fontsize=8.5, color=C_TEXT2)
    grid(axes[1], ones_before | {extra}, f"after one X flip on x_{flip_row + 1},{flip_col + 1}",
         bad_row=flip_row, bad_col=flip_col)
    axes[1].text(N / 2, -0.35,
                 f"row D{flip_row + 1} now has two 1s and column p{flip_col + 1} has two 1s\n"
                 "a single bit flip can never keep a one-hot row",
                 ha="center", va="top", fontsize=8.5, color=C_TEXT2)
    fig.text(0.355, 0.52, "→", ha="center", va="center", fontsize=26, color=C_TEXT)
    fig.text(0.355, 0.60, f"X on x_{flip_row + 1},{flip_col + 1}", ha="center", va="bottom",
             fontsize=8, color=C_TEXT2)

    ax = axes[2]
    ax.axis("off")
    t, rc, pc = r["transitions"], r["reachability"], r["per_constraint"]
    rows_ok = all(c["preserved"] for c in pc[:N])
    cols_ok = all(c["preserved"] for c in pc[N:])
    rows_comm = max(c["commutator_max_abs"] for c in pc[:N])
    cols_comm = max(c["commutator_max_abs"] for c in pc[N:])
    lines = [
        ("Mixer", "X on every qubit (penalty QAOA)"),
        ("Initial state", f"|+>^{n}, all {2 ** n} states"),
        ("Row one-hot", f"[H_M, C] = {rows_comm:g}  →  {'preserved' if rows_ok else 'NOT preserved'}"),
        ("Column one-hot", f"[H_M, C] = {cols_comm:g}  →  {'preserved' if cols_ok else 'NOT preserved'}"),
        ("Valid → valid", f"{t['valid_valid']}"),
        ("Valid → invalid", f"{t['valid_invalid']}"),
        ("Valid reachable", f"{rc['valid_reachable_any_path']} / {r['valid_states']}  (all in initial state)"),
        ("Optimum reachable", "yes" if rc["optimum_reachable_any_path"] else "no"),
        ("Classification", r["classification"]),
    ]
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#f7f8fa",
                               edgecolor="#d0d4da", linewidth=1.0))
    ax.text(0.05, 0.93, "Summary", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=C_TEXT, va="top")
    y0, dy = 0.84, 0.075
    for k, (label, value) in enumerate(lines):
        y = y0 - k * dy
        ax.text(0.05, y, label, transform=ax.transAxes, fontsize=9, color=C_TEXT2, va="center")
        color = C_TEXT
        if label in ("Row one-hot", "Column one-hot", "Valid → invalid"):
            color = C_VI
        if label == "Classification":
            color = C_OPT
        ax.text(0.42, y, value, transform=ax.transAxes, fontsize=9, color=color, va="center",
                fontweight="bold" if label in ("Classification", "Valid → valid", "Valid → invalid") else "normal")
    ax.text(0.05, 0.10, "Reason: one bit flip changes a row sum and a column sum,\n"
            "so no one-hot constraint is preserved.\nOnly the penalty term enforces them.",
            transform=ax.transAxes, fontsize=8.5, color=C_TEXT, va="center", style="italic")

    fig.suptitle(f"{name} X mixer (penalty QAOA) constraint support: {r['constraint_type']} constraint   "
                 f"[{r['classification']}]", fontsize=13, fontweight="bold", color=C_TEXT, y=0.99)
    out = out_dir / f"{name}_x_mixer_graph.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="X-mixer (penalty QAOA) transition graphs.")
    parser.add_argument("--out", type=Path, default=Path("direct_penalty/verification"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("E1", "E2", "E3"):
        r = analyse(name)
        t = r["transitions"]
        print(f"{name} X mixer: {t['total']} transitions = {t['valid_valid']} valid->valid, "
              f"{t['valid_invalid']} valid->invalid, {t['invalid_invalid']} invalid->invalid")
        print(f"    [H_M, P_valid] = {r['feasibility_projector_commutator']:g}  (0 would mean preserved)")
        print(f"    valid reachable {r['reachability']['valid_reachable_any_path']} / {r['valid_states']}, "
              f"optimum reachable: {r['reachability']['optimum_reachable_any_path']}")
        if name == "E1":
            out = draw_e1_summary(r, args.out)
        else:
            out = draw_graph(r, args.out, mixer_label="X-mixer (penalty QAOA)",
                             filename=f"{name}_x_mixer_graph.png")
        print(f"    Graph: {out}")


if __name__ == "__main__":
    main()
