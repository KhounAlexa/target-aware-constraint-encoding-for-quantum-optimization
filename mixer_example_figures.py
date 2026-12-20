"""Small single-move example figures for E2 / E3 (companion to the full 16-state graphs).

Same layout as the E1 grid figures: the optimal selection on the left, one mixer move,
the resulting state on the right, and a summary box.  E2 / E3 have only 4 selection
variables x1..x4 (one per destination), so a state is drawn as a 1 x 4 row of cells.

    direct_penalty/verification/E{n}_x_mixer_example.png     X mixer  (one bit flip)
    xy_qaoa/verification/E{n}_xy_mixer_example.png           XY mixer (move one 1)

Summary values (preserved / reachable / classification) are taken from the same analysis
functions that produce the full graphs (x_mixer_transition_graph.analyse and
xy_constraint_support.verify); feasibility of the example states is checked with the
original constraints of generate_problem.py.  Nothing is re-run and no JSON is written.

Run:
    python mixer_example_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import x_mixer_transition_graph as xm
import xy_constraint_support as xy
from xy_constraint_support import C_OPT, C_TEXT, C_TEXT2, C_VALID, C_VI, C_VV, PROBLEMS

C_ZERO_EDGE, C_ZERO_TXT = "#bbbbbb", "#9a9a9a"

# one worked example per (experiment, mixer): start = optimal selection 1010 (D1, D3)
EXAMPLES = {
    ("E2", "X"): dict(before=(1, 0, 1, 0), after=(1, 1, 1, 0), changed=(1,),
                      move="Flip one bit\nD2 (0 → 1)", title="Example: Select D2 (0 → 1)"),
    ("E2", "XY"): dict(before=(1, 0, 1, 0), after=(0, 1, 1, 0), changed=(0, 1),
                       move="Move 1\nD1 → D2\n(10 → 01)", title="Example: Replace D1 with D2"),
    ("E3", "X"): dict(before=(1, 0, 1, 0), after=(0, 0, 1, 0), changed=(0,),
                      move="Flip one bit\nD1 (1 → 0)", title="Example: Deselect D1 (1 → 0)"),
    ("E3", "XY"): dict(before=(1, 0, 1, 0), after=(1, 0, 0, 1), changed=(2, 3),
                       move="Move 1\nD3 → D4\n(10 → 01)", title="Example: Replace D3 with D4"),
}

CONSTRAINT_TEXT = {"E2": "Exactly 2 Selected", "E3": "x1 + 2x2 + 3x3 + 2x4 ≥ 4"}

REASON = {
    ("E2", "X"): "Reason: The X mixer flips one bit, which changes the\n"
                 "number of selected destinations, so the constraint\n"
                 "is not preserved.",
    ("E2", "XY"): "Reason: The XY mixer moves a 1 from one destination\n"
                  "to another, so the number of selected destinations\n"
                  "never changes.",
    ("E3", "X"): "Reason: The X mixer flips one bit, which can drop\n"
                 "the weighted sum below 4.",
    ("E3", "XY"): "Reason: The XY mixer keeps 2 destinations selected,\n"
                  "but moving the 1 to a lighter destination can drop\n"
                  "the weighted sum below 4.",
}

CLASS_TEXT = {"NOT CONSTRAINT-PRESERVING": "Not constraint-preserving",
              "SUPPORTED": "Supported", "PARTIAL": "Partial support"}


def _record(name: str, mixer: str) -> dict:
    if mixer == "X":
        r = xm.analyse(name)
        preserved = all(c["preserved"] for c in r["per_constraint"])
    else:
        r = xy.verify(name)
        preserved = all(c["preserved"] for c in r["constraint_preservation"]["per_constraint"])
    return {"classification": r["classification"], "preserved": preserved,
            "optimal_value": r["optimal_value"],
            "optimum_reachable": r["reachability"]["optimum_reachable_any_path"],
            "constraint_type": r["constraint_type"], "optimal_states": r["optimal_states"]}


def _caption(name: str, x: tuple[int, ...]) -> str:
    problem = PROBLEMS[name]
    valid = problem.is_feasible(x)
    sel = [f"D{i + 1}" for i, v in enumerate(x) if v]
    if name == "E2":
        body = f"selected: {', '.join(sel) or 'none'}  ·  {sum(x)} selected"
    else:
        coeffs = problem.constraints[0].coeffs
        terms = [str(c) for c, v in zip(coeffs, x) if v]
        total = sum(c * v for c, v in zip(coeffs, x))
        expr = f"{' + '.join(terms)} = {total}" if len(terms) > 1 else f"{total}"
        body = f"weight: {expr}  {'≥' if total >= 4 else '<'} 4"
    return body + ("  ·  valid" if valid else "  ·  invalid"), valid


def _cells(ax, x: tuple[int, ...], title: str, changed=(), outline=None) -> None:
    n = len(x)
    ax.set_xlim(-0.2, n + 0.2)
    ax.set_ylim(-1.3, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, v in enumerate(x):
        face = C_VALID if v else "white"
        edge = C_VALID if v else C_ZERO_EDGE
        if i in changed and outline == C_VI and v:
            face = edge = C_VI
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, facecolor=face, edgecolor=edge, linewidth=1.2, zorder=2))
        ax.text(i + 0.5, 0.5, str(v), ha="center", va="center", fontsize=14,
                fontweight="bold" if v else "normal", color="white" if v else C_ZERO_TXT, zorder=3)
        ax.text(i + 0.5, 1.12, f"D{i + 1}", ha="center", va="bottom", fontsize=9.5,
                color=C_TEXT if i in changed else C_TEXT2, fontweight="bold" if i in changed else "normal")
    if outline:
        ax.add_patch(plt.Rectangle((-0.08, -0.08), n + 0.16, 1.16, fill=False, edgecolor=outline,
                                   linewidth=2.4, linestyle="--" if outline == C_VI else "-", zorder=4))
    ax.set_title(title, fontsize=11, fontweight="bold", color=C_TEXT, pad=14)


def draw(name: str, mixer: str, out_dir: Path) -> Path:
    ex, rec = EXAMPLES[(name, mixer)], _record(name, mixer)
    before, after = ex["before"], ex["after"]
    assert "".join(map(str, before)) in rec["optimal_states"], "example must start at the optimum"
    cap_b, ok_b = _caption(name, before)
    cap_a, ok_a = _caption(name, after)
    assert ok_b, "start state must be valid"
    expect_valid = (name, mixer) == ("E2", "XY")
    assert ok_a == expect_valid, f"{name} {mixer}: unexpected feasibility of the example move"

    fig = plt.figure(figsize=(14, 5.0), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6], wspace=0.3)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    _cells(axes[0], before, f"Optimal Valid Selection ({rec['optimal_value']:g} km)", outline=C_VV)
    axes[0].text(2, -0.35, cap_b, ha="center", va="top", fontsize=8.5, color=C_TEXT2)
    outline = C_VV if ok_a else C_VI
    _cells(axes[1], after, ex["title"], changed=ex["changed"], outline=outline)
    axes[1].text(2, -0.35, cap_a, ha="center", va="top", fontsize=8.5, color=C_TEXT2)
    fig.text(0.345, 0.50, "→", ha="center", va="center", fontsize=26, color=C_TEXT)
    fig.text(0.345, 0.57, ex["move"], ha="center", va="bottom", fontsize=8, color=C_TEXT2)

    # summary box (same rows as the E1 figures)
    ax = axes[2]
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0.14), 1, 0.76, transform=ax.transAxes, facecolor="#f7f8fa",
                               edgecolor="#d0d4da", linewidth=1.0))
    ax.text(0.05, 0.86, "Summary", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=C_TEXT, va="top")
    lines = [
        ("Mixer", f"{mixer} mixer", C_TEXT, "normal"),
        ("Constraint", CONSTRAINT_TEXT[name], C_TEXT, "normal"),
        ("Constraint preserved", "Preserved" if rec["preserved"] else "Not preserved",
         C_VV if rec["preserved"] else C_VI, "normal"),
        ("Optimal Solution Included\nin Search Space", "Yes" if rec["optimum_reachable"] else "No",
         C_TEXT, "normal"),
    ]
    y0, dy = 0.74, 0.085
    for k, (label, value, colour, weight) in enumerate(lines):
        y = y0 - k * dy
        ax.text(0.05, y, label, transform=ax.transAxes, fontsize=9, color=C_TEXT2, va="center")
        ax.text(0.58, y, value, transform=ax.transAxes, color=colour, va="center",
                fontsize=9, fontweight=weight)
    ax.text(0.05, 0.30, REASON[(name, mixer)], transform=ax.transAxes, fontsize=8.5,
            color=C_TEXT, va="center", style="italic")

    label = "X mixer (penalty QAOA)" if mixer == "X" else "XY mixer"
    fig.suptitle(f"{name} {label} constraint support: {rec['constraint_type']} constraint   "
                 f"[{rec['classification']}]", fontsize=13, fontweight="bold", color=C_TEXT, y=0.88)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_{mixer.lower()}_mixer_example.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for name in ("E2", "E3"):
        print(draw(name, "X", Path("direct_penalty/verification")))
        print(draw(name, "XY", Path("xy_qaoa/verification")))


if __name__ == "__main__":
    main()
