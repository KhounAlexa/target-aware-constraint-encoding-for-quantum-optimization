"""Measured-state figures: where the 5 000 ideal-simulation shots actually landed.

Run-time counterpart of the mixer transition graphs.  For every experiment one
figure with two panels (Direct Penalty QAOA | XY-QAOA):

    E2 / E3   all 16 basis states in the same layered layout as the mixer graphs
              (rows = Hamming weight).  Circle area is proportional to the number of
              shots on that state; valid states are blue, invalid states grey, the
              classical optimum has an orange ring.  Shot counts are written below
              each state.
    E1        65 536 states do not fit, so the most-measured states are listed as a
              horizontal bar chart (valid = blue, invalid = grey, optimum = orange
              ring), followed by the rest of the valid / invalid shots as two
              aggregated bars.

Everything is read from the saved results JSONs (`simulation.counts`); nothing is
re-run.  Bitstrings are Qiskit little-endian (rightmost character = x_1), so a
count key is reversed to obtain the variable vector; state labels are written in
variable order x_1 .. x_n exactly as in the mixer graphs (E1: one 4-bit block per
destination row).  Feasibility and distance use the original constraints of
generate_problem.py.  Sums are asserted against the stored feasible / optimal shot
numbers and printed.

Run:
    python visualize_measured_states.py              # findings/E{n}_measured_states.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from generate_problem import DEPOT, NODES
from plot_style import C_GRID
from xy_constraint_support import C_OPT, C_TEXT, C_TEXT2, C_VALID, PROBLEMS, _layer_of, index, state_label

DIRECT_JSON = Path("direct_penalty/simulation/direct_penalty_qaoa_results.json")
XY_JSON = Path("xy_qaoa/simulation/xy_qaoa_results.json")
DP, XY = "Direct Penalty QAOA", "XY-QAOA"
C_INVALID_FILL, C_INVALID_EDGE = "#f2f2f2", "#9a9a9a"
DPI = 300
TOP_E1 = 12                                   # most-measured states listed for E1


# ---------------------------------------------------------------------------
# data (read-only)
# ---------------------------------------------------------------------------


def load(name: str) -> dict:
    problem = PROBLEMS[name]
    n = problem.n_vars
    out = {"name": name, "problem": problem, "n": n}
    for label, path in ((DP, DIRECT_JSON), (XY, XY_JSON)):
        blk = json.loads(path.read_text())[name]
        sim = blk["simulation"]
        out.setdefault("constraint", blk["constraint_type"])
        out.setdefault("shots", sim["shots"])
        out.setdefault("classical", sim["classical_optimum"])
        counts = {}
        for bitstr, c in sim["counts"].items():
            x = tuple(int(ch) for ch in reversed(bitstr))      # Qiskit little-endian -> x_1 .. x_n
            counts[index(x)] = counts.get(index(x), 0) + c
        valid = {b: problem.is_feasible(tuple((b >> k) & 1 for k in range(n))) for b in counts}
        dist = {b: problem.evaluate(tuple((b >> k) & 1 for k in range(n))) for b in counts if valid[b]}
        feasible = sum(c for b, c in counts.items() if valid[b])
        optimal = sum(c for b, c in counts.items() if valid[b] and dist[b][0] == sim["classical_optimum"])
        assert sum(counts.values()) == sim["shots"]
        assert feasible == sim["feasible_shots"] and optimal == sim["optimal_shots"]
        out[label] = {"counts": counts, "valid": valid, "dist": dist, "feasible": feasible,
                      "optimal": optimal, "rate": sim["feasible_rate"] * 100}
    return out


def _state_info(name: str, n: int, b: int) -> tuple[int, ...]:
    return tuple((b >> k) & 1 for k in range(n))


# ---------------------------------------------------------------------------
# E2 / E3: layered state map (same positions as the mixer graphs)
# ---------------------------------------------------------------------------


def _positions(name: str, n: int, problem) -> dict[int, tuple[float, float]]:
    """Rows = Hamming weight (as in the mixer graphs), states spread evenly along each row."""
    layers: dict[int, list[int]] = {}
    for b in range(2 ** n):
        layers.setdefault(_layer_of(name, b, n), []).append(b)
    pos = {}
    for L, members in layers.items():
        members.sort(key=lambda b: (not problem.is_feasible(_state_info(name, n, b)), b))
        m = len(members)
        for k, b in enumerate(members):
            pos[b] = ((k - (m - 1) / 2) * 0.4, float(L))
    return pos


def panel_state_map(ax, d: dict, label: str) -> None:
    name, n, problem, shots = d["name"], d["n"], d["problem"], d["shots"]
    r = d[label]
    pos = _positions(name, n, problem)
    for b, (x, y) in pos.items():
        xv = _state_info(name, n, b)
        valid = problem.is_feasible(xv)
        c = r["counts"].get(b, 0)
        size = 90 + 2600 * c / shots
        is_opt = valid and problem.evaluate(xv)[0] == d["classical"]
        ax.scatter(x, y, s=size, c=C_VALID if valid else C_INVALID_FILL,
                   edgecolors=C_VALID if valid else C_INVALID_EDGE, linewidths=1.2,
                   alpha=1.0 if c else 0.35, zorder=5)
        if is_opt:
            ax.scatter(x, y, s=size * 1.9 + 120, facecolors="none", edgecolors=C_OPT, linewidths=2.2, zorder=4)
        ax.text(x, y, state_label(name, b, n), ha="center", va="center", fontsize=7.5, fontweight="bold",
                color="white" if (valid and c) else C_TEXT, alpha=1.0 if c else 0.5, zorder=6)
        ax.text(x, y - 0.2 - 0.12 * np.sqrt(size / 2690), f"{c:,}" if c else "0", ha="center", va="top",
                fontsize=8, color=C_TEXT if c else C_TEXT2, fontweight="bold" if c else "normal", zorder=6)
    layers = sorted({_layer_of(name, b, n) for b in pos})
    ax.set_yticks(layers, [str(L) for L in layers])
    ax.set_ylabel("Hamming weight (number of selected destinations)", fontsize=9, color=C_TEXT2)
    ax.set_xticks([])
    for s_ in ("top", "right", "bottom"):
        ax.spines[s_].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.tick_params(axis="y", length=0, labelsize=9, colors=C_TEXT)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(min(layers) - 0.7, max(layers) + 0.5)
    ax.set_title(f"{label}\n{r['feasible']:,} of {shots:,} shots valid ({r['rate']:.2f} %)  ·  "
                 f"{r['optimal']:,} shots on the optimum", fontsize=10.5, fontweight="bold", color=C_TEXT, pad=10)


# ---------------------------------------------------------------------------
# E1: most-measured states as bars
# ---------------------------------------------------------------------------


def _route_text(problem, xv) -> str:
    _, route = problem.evaluate(xv)
    return " → ".join(NODES[k] for k in (DEPOT, *route, DEPOT))


def panel_top_states(ax, d: dict, label: str) -> None:
    name, n, problem, shots = d["name"], d["n"], d["problem"], d["shots"]
    r = d[label]
    ranked = sorted(r["counts"].items(), key=lambda kv: (-kv[1], kv[0]))
    top = ranked[:TOP_E1]
    rest = ranked[TOP_E1:]
    rest_valid = [(b, c) for b, c in rest if r["valid"][b]]
    rest_invalid = [(b, c) for b, c in rest if not r["valid"][b]]

    rows = []                                                   # (label, count, colour, edge, is_opt)
    for b, c in top:
        xv = _state_info(name, n, b)
        valid = r["valid"][b]
        txt = state_label(name, b, n)
        if valid:
            dist, _ = problem.evaluate(xv)
            txt += f"   {_route_text(problem, xv)}  ({dist} km)"
        is_opt = valid and problem.evaluate(xv)[0] == d["classical"]
        rows.append((txt, c, C_VALID if valid else C_INVALID_FILL, C_VALID if valid else C_INVALID_EDGE, is_opt))
    rows.append((f"other valid states ({len(rest_valid)} states)", sum(c for _, c in rest_valid), C_VALID, C_VALID, False))
    rows.append((f"other invalid states ({len(rest_invalid):,} states)", sum(c for _, c in rest_invalid),
                 C_INVALID_FILL, C_INVALID_EDGE, False))

    y = np.arange(len(rows))[::-1]
    for yi, (txt, c, fc, ec, is_opt) in zip(y, rows):
        ax.barh(yi, c, 0.72, color=fc, edgecolor=C_OPT if is_opt else ec, linewidth=2.2 if is_opt else 1.0, zorder=3)
        ax.text(c + shots * 0.006, yi, f"{c:,}", va="center", ha="left", fontsize=8.5, color=C_TEXT)
    ax.set_yticks(y, [t for t, *_ in rows], fontsize=7.6)
    ax.set_xlim(0, max(c for _, c, *_ in rows) * 1.18)
    ax.set_xlabel("shots", fontsize=9, color=C_TEXT2)
    ax.xaxis.grid(True, color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.spines["bottom"].set_color(C_GRID)
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors=C_TEXT)
    ax.set_title(f"{label}\n{r['feasible']:,} of {shots:,} shots valid ({r['rate']:.2f} %)  ·  "
                 f"{r['optimal']:,} shots on the optimum\n{len(r['counts']):,} distinct states measured",
                 fontsize=10.5, fontweight="bold", color=C_TEXT, pad=10)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------


def figure(d: dict, out_dir: Path) -> Path:
    name = d["name"]
    is_map = name != "E1"
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2) if is_map else (16, 7.6), facecolor="white")
    fig.suptitle(f"{name} · {d['constraint']}  —  measured states (p = 1, {d['shots']:,} shots, ideal simulation)",
                 fontsize=13, fontweight="bold", color=C_TEXT, y=0.985)
    for ax, label in zip(axes, (DP, XY)):
        (panel_state_map if is_map else panel_top_states)(ax, d, label)

    handles = [Line2D([], [], marker="o", color="w", markerfacecolor=C_VALID, markersize=10, label="valid state"),
               Line2D([], [], marker="o", color="w", markerfacecolor=C_INVALID_FILL, markeredgecolor=C_INVALID_EDGE,
                      markersize=10, label="invalid state"),
               Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_OPT,
                      markeredgewidth=2, markersize=12, label=f"classical optimum ({d['classical']} km)")]
    note = ("circle area ∝ shots on the state  ·  state label = x₁x₂x₃x₄ (1 = destination selected)" if is_map else
            f"the {TOP_E1} most-measured states per method  ·  state label = one 4-bit block per destination row "
            "(D1 | D2 | D3 | D4), bit position = tour position")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.012, note, ha="center", va="bottom", fontsize=8.5, color=C_TEXT2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95), w_pad=3.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_measured_states.png"
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def summary(d: dict) -> None:
    print(f"\n{d['name']} ({d['constraint']}), {d['shots']} shots, classical optimum {d['classical']} km")
    for label in (DP, XY):
        r = d[label]
        top = sorted(r["counts"].items(), key=lambda kv: -kv[1])[:5]
        print(f"  {label}: valid {r['feasible']} ({r['rate']:.2f} %), optimal {r['optimal']}, "
              f"distinct states {len(r['counts'])}")
        for b, c in top:
            xv = _state_info(d['name'], d['n'], b)
            tag = f"valid, {d['problem'].evaluate(xv)[0]} km" if r["valid"][b] else "invalid"
            print(f"      {state_label(d['name'], b, d['n'])}  {c:5d} shots  ({tag})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measured-state figures from the saved results (no re-run).")
    parser.add_argument("--out", type=Path, default=Path("findings"))
    args = parser.parse_args()
    for n in ("E1", "E2", "E3"):
        d = load(n)
        print(f"Saved: {figure(d, args.out)}")
        summary(d)


if __name__ == "__main__":
    main()
