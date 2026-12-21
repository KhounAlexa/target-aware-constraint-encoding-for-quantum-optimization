"""Route-style version of the mixer verification figures (X mixer and XY mixer).

Same content as the matrix / cell figures in direct_penalty/verification/ and
xy_qaoa/verification/ (E1_*_mixer_graph.png, E2/E3_*_mixer_example.png): one valid
selection, the same selection after one mixer move, and a summary box.  Here the
selections are drawn as routes on the problem map (like assets/E{n}_visualization.png)
instead of 0/1 cells.  Nothing is recomputed: summary values come from
`x_mixer_transition_graph.analyse` (X) and `xy_constraint_support.verify` (XY), the
E2 / E3 example moves are the ones of `mixer_example_figures.EXAMPLES`, the E1 moves
are the ones of the original E1 figures, and feasibility is checked with the original
constraints of generate_problem.py.

Output
    findings/verification/E{1,2,3}_x_mixer_route.png      Penalty QAOA, X mixer
    findings/verification/E{1,2,3}_xy_mixer_route.png     XY-QAOA, XY mixer

Run:
    python verification_route_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

from generate_problem import DEPOT, DISTANCE, NODES, WEIGHT
from mixer_example_figures import CLASS_TEXT, CONSTRAINT_TEXT, EXAMPLES, REASON
from visualize_problem import (C_ROUTE, POS, R_DEST, _curvature, _draw_nodes, _draw_route,
                               _edge_label)
from x_mixer_transition_graph import analyse
from xy_constraint_support import C_OPT, C_TEXT, C_TEXT2, C_VI, C_VV, N, PROBLEMS, verify

OUT_DIR = Path("findings/verification")
C_FADE = "#a9d8b3"      # light green: extra selection that is not a route leg (E2 X)
C_VI_LIGHT = "#e8a09c"  # light red: would-be legs through an invalid move (E3 XY)
METHOD = {"X": "Penalty QAOA (X mixer)", "XY": "XY-QAOA (XY mixer)"}
E1_REASON = {
    "X": "Reason: The X mixer can change individual bits,\nwhich may violate both One-Hot constraints.",
    "XY": "Reason: The XY mixer moves a 1 between positions\nwithin a row, preserving the row constraint but\n"
          "potentially violating the column constraint.",
}


# ---------------------------------------------------------------------------------------
# small drawing helpers
# ---------------------------------------------------------------------------------------
def _badge(ax, node: int, text: str, color: str) -> None:
    """Small tag just outside a destination circle (position for E1, weight for E3)."""
    x, y = POS[node]
    dy = R_DEST + 0.10 if y > 0.5 else -(R_DEST + 0.10)
    ax.text(x, y + dy, text, ha="center", va="center", fontsize=8, fontweight="bold",
            color="white", zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))


def _panel(ax, title: str, caption: str) -> None:
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=C_TEXT, pad=10)
    ax.text(0.5, -0.42, caption, ha="center", va="center", fontsize=8.2, color=C_TEXT2,
            linespacing=1.45)
    ax.set_xlim(-0.32, 1.32)
    ax.set_ylim(-0.6, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")


def _faded_route(ax, route: tuple[int, ...]) -> None:
    path = [DEPOT, *route, DEPOT]
    for a, b in zip(path, path[1:]):
        (xa, ya), (xb, yb) = POS[a], POS[b]
        ax.plot([xa, xb], [ya, yb], color=C_FADE, lw=3.2, zorder=2, solid_capstyle="round")


def _ring(ax, node: int, colour: str) -> None:
    ax.add_patch(Circle(POS[node], R_DEST + 0.035, fc="none", ec=colour, lw=2.4, ls="--",
                        zorder=3.5))


def _highlight(ax, node: int, text: str, colour: str, dx: float | None = None,
               dy: float | None = None) -> None:
    """Dashed ring around a destination plus a short note next to it (red = invalid)."""
    _ring(ax, node, colour)
    x, y = POS[node]
    if dx is None:
        dx = 0.17 if x < 0.5 else -0.17
    if dy is None:
        dy = -0.265 if y > 0.5 else 0.265
    ax.text(x + dx, y + dy, text, ha="center", va="center", fontsize=7.5, fontweight="bold",
            color=colour, zorder=6, linespacing=1.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=colour, lw=1.2))


def _assignment_line(ax, node: int, text: str) -> None:
    """Thin red dashed line depot -> destination: an extra position claim, NOT a route leg
    (so no distance is written on it)."""
    (xa, ya), (xb, yb) = POS[DEPOT], POS[node]
    ax.plot([xa, xb], [ya, yb], color=C_VI, lw=1.8, ls=(0, (5, 3)), zorder=2.5)
    # label beside the line (lower-left of its midpoint), so the dashes stay visible
    ax.text(xa + 0.5 * (xb - xa) - 0.03, ya + 0.5 * (yb - ya) - 0.10, text, ha="right",
            va="center", fontsize=7.5, fontweight="bold", color=C_VI, zorder=6, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))


def _route_from_state(label: str) -> tuple[int, ...]:
    """'0001|0010|1000|0100' -> destination visited at p1, p2, p3, p4."""
    rows = label.split("|")
    pos_of = {d + 1: row.index("1") for d, row in enumerate(rows)}
    return tuple(sorted(pos_of, key=pos_of.get))


def _summary(ax, rows: list[tuple[str, str, str]], reason: str) -> None:
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0.02), 1, 0.96, transform=ax.transAxes, facecolor="#f7f8fa",
                               edgecolor="#d0d4da", linewidth=1.0))
    ax.text(0.06, 0.91, "Summary", transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=C_TEXT, va="top")
    y0, dy = 0.78, 0.105
    for k, (label, value, colour) in enumerate(rows):
        y = y0 - k * dy
        ax.text(0.06, y, label, transform=ax.transAxes, fontsize=9.5, color=C_TEXT2, va="center")
        ax.text(0.57, y, value, transform=ax.transAxes, color=colour, va="center",
                fontsize=9.5, linespacing=1.3,
                fontweight="bold" if label == "Mixer classification" else "normal")
    ax.text(0.06, 0.12, reason, transform=ax.transAxes, fontsize=9.5, color=C_TEXT,
            va="center", style="italic")


def _figure():
    fig = plt.figure(figsize=(12.2, 4.6), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.22,
                          left=0.02, right=0.99, top=0.86, bottom=0.03)
    return fig, [fig.add_subplot(gs[0, k]) for k in range(3)]


def _move_arrow(fig, axes, text: str) -> None:
    """Arrow + label centred in the gap between panel 1 and panel 2, level with the depot."""
    xm = (axes[0].get_position().x1 + axes[1].get_position().x0) / 2
    ym = fig.transFigure.inverted().transform(axes[0].transData.transform(POS[DEPOT]))[1]
    fig.text(xm, ym, "→", ha="center", va="center", fontsize=26, color=C_TEXT)
    fig.text(xm, ym + 0.08, text, ha="center", va="bottom", fontsize=8, color=C_TEXT2)


def _finish(fig, r: dict, mixer: str) -> Path:
    fig.suptitle(f"{METHOD[mixer]} constraint support: "
                 f"{r['constraint_type']} constraint   [{r['classification']}]",
                 fontsize=13, fontweight="bold", color=C_TEXT, y=0.98)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{r['experiment']}_{mixer.lower()}_mixer_route.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def _record(name: str, mixer: str) -> dict:
    """Summary values from the same analysis that produced the original figures."""
    if mixer == "X":
        r = analyse(name)
        per = r["per_constraint"]
    else:
        r = verify(name)
        per = r["constraint_preservation"]["per_constraint"]
    r["_preserved"] = [c["preserved"] for c in per]
    return r


def _class_row(r: dict) -> tuple[str, str, str]:
    text = CLASS_TEXT[r["classification"]].replace("-", "-\n")
    return ("Mixer classification", text, C_VV if r["classification"] == "SUPPORTED" else C_OPT)


# ---------------------------------------------------------------------------------------
# E1: one-hot (destination x position)
# ---------------------------------------------------------------------------------------
def draw_e1(mixer: str) -> Path:
    r = _record("E1", mixer)
    route = _route_from_state(r["optimal_states"][0])  # (D at p1, D at p2, D at p3, D at p4)
    pos_of = {d: p + 1 for p, d in enumerate(route)}
    dest, target = N, pos_of[N - 1]                        # D4 onto D3's position (as original)
    src = pos_of[dest]
    clash = route[target - 1]                              # destination already at that position
    names = " → ".join(NODES[i] for i in (DEPOT, *route, DEPOT))

    fig, axes = _figure()

    ax = axes[0]
    _draw_nodes(ax)
    _draw_route(ax, route)
    for d, p in pos_of.items():
        _badge(ax, d, f"p{p}", C_TEXT2)
    _panel(ax, f"Optimal Delivery Route ({r['optimal_value']:g} km)",
           f"{names}\nevery destination once · every position once")

    ax = axes[1]
    _draw_nodes(ax)
    _draw_route(ax, route)                                  # valid route kept exactly as on the left
    if mixer == "X":                                        # bit set: D4 at p1 AND still at p2
        _ring(ax, dest, C_VI)
        _assignment_line(ax, dest, f"{NODES[dest]} also\nassigned to p{target}")
        tag_dest = f"p{target} · p{src}"
        title = f"after one X flip: {NODES[dest]} at p{target} (0 → 1)"
        caption = (f"{NODES[dest]} now at p{target} and p{src} · "
                   f"p{target} holds both {NODES[clash]} and {NODES[dest]}\n"
                   "not a route any more: one bit flip never keeps one-hot")
        move = f"Flip one bit\n{NODES[dest]}, P{target}\n(0 → 1)"
    else:                                                   # 1 moved within row D4: p2 -> p1
        _ring(ax, dest, C_VI)
        _assignment_line(ax, dest, f"{NODES[dest]} now\nassigned to p{target}")
        tag_dest = f"p{target}"
        title = f"after one XY swap: {NODES[dest]} P{src} → P{target}"
        caption = (f"row {NODES[dest]} still one-hot · p{target} now holds "
                   f"{NODES[clash]} and {NODES[dest]}, p{src} is empty\n"
                   "the XY move keeps each destination one-hot, not each position")
        move = f"Move {NODES[dest]}\nP{src} → P{target}\n(01 → 10)"
    for d, p in pos_of.items():
        if d == dest:
            _badge(ax, d, tag_dest, C_VI)
        elif d == clash:
            _badge(ax, d, f"p{p}", C_VI)
        else:
            _badge(ax, d, f"p{p}", C_TEXT2)
    _panel(ax, title, caption)
    _move_arrow(fig, axes, move)

    rows_ok, cols_ok = all(r["_preserved"][:N]), all(r["_preserved"][N:])
    _summary(axes[2], [
        ("Experiment", f"{r['experiment']} ({r['constraint_type']})", C_TEXT),
        ("Mixer", f"{mixer} mixer", C_TEXT),
        ("Row One-Hot", "Preserved" if rows_ok else "Not preserved", C_VV if rows_ok else C_VI),
        ("Column One-Hot", "Preserved" if cols_ok else "Not preserved", C_VV if cols_ok else C_VI),
        ("Optimal solution reachable",
         "Yes" if r["reachability"]["optimum_reachable_any_path"] else "No", C_TEXT),
        _class_row(r),
    ], E1_REASON[mixer])
    return _finish(fig, r, mixer)


# ---------------------------------------------------------------------------------------
# E2 / E3: selection variables x1..x4 (one per destination)
# ---------------------------------------------------------------------------------------
def _selection_caption(name: str, x: tuple[int, ...]) -> tuple[str, bool]:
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


def draw_selection(name: str, mixer: str) -> Path:
    r, problem, ex = _record(name, mixer), PROBLEMS[name], EXAMPLES[(name, mixer)]
    before, after = ex["before"], ex["after"]
    assert "".join(map(str, before)) in r["optimal_states"], "example must start at the optimum"
    cap_b, ok_b = _selection_caption(name, before)
    cap_a, ok_a = _selection_caption(name, after)
    assert ok_b, "start state must be valid"
    assert ok_a == ((name, mixer) == ("E2", "XY")), f"{name} {mixer}: unexpected feasibility"
    dist_b, route_b = problem.evaluate(before)
    assert dist_b == r["optimal_value"]
    visited_a = {i + 1 for i, v in enumerate(after) if v}
    names = " → ".join(NODES[i] for i in (DEPOT, *route_b, DEPOT))
    weight_after = sum(c * v for c, v in zip(problem.constraints[0].coeffs, after))

    fig, axes = _figure()

    ax = axes[0]
    _draw_nodes(ax, set(route_b))
    _draw_route(ax, route_b)
    if name == "E3":
        for d in range(1, N + 1):
            _badge(ax, d, f"w = {WEIGHT[d]}", C_TEXT2)
    _panel(ax, f"Optimal Delivery Route ({r['optimal_value']:g} km)", f"{names}\n{cap_b}")

    ax = axes[1]
    _draw_nodes(ax, visited_a)
    if mixer == "X":
        (changed,) = ex["changed"]
        dest, added = changed + 1, after[changed] == 1
        if name == "E2":
            # the optimal route stays exactly as on the left; the newly selected destination
            # is attached by a light-green dashed line (not a route leg, so no distance)
            _draw_route(ax, route_b)
            (xa, ya), (xb, yb) = POS[DEPOT], POS[dest]
            ax.plot([xa, xb], [ya, yb], color=C_FADE, lw=2.4, ls=(0, (5, 3)), zorder=2.5)
            note = f"{NODES[dest]} also selected\n— Invalid\n({sum(after)} selected)"
            tail = "not exactly 2 any more: one bit flip always changes the count"
            place = dict(dx=0.02, dy=-0.5)               # under the new node, clear of the dashed line
        else:
            # only the leg to the remaining selected destination is drawn (optimal-route
            # colour); the legs that touched the removed destination are not shown
            for keep in visited_a:
                (xa, ya), (xb, yb) = POS[DEPOT], POS[keep]
                ax.plot([xa, xb], [ya, yb], color=C_ROUTE, lw=3.2, zorder=2.2,
                        solid_capstyle="round")
                _edge_label(ax, (xa + xb) / 2, (ya + yb) / 2, f"{DISTANCE[DEPOT][keep]} km",
                            C_ROUTE, bold=True)
            place = {}
            note = f"{NODES[dest]} removed\n— Invalid (weight {weight_after} < 4)"
            tail = "one bit flip can drop the weighted sum below 4"
        _highlight(ax, dest, note, C_VI, **place)
        red = {dest}
        verb = "select" if added else "deselect"
        title = f"after one X flip: {verb} {NODES[dest]} ({int(not added)} → {int(added)})"
        move = f"Flip one bit\n{NODES[dest]} ({int(not added)} → {int(added)})"
    else:
        src_i, dst_i = ex["changed"]                     # 1 moved from src to dst
        src, dst = src_i + 1, dst_i + 1
        if ok_a:                                         # still valid: draw the new route
            dist_a, route_a = problem.evaluate(after)
            _draw_route(ax, route_a)
            note = f"{NODES[src]} replaced by {NODES[dst]}\n— still valid ({sum(after)} selected)"
            tail = f"the XY move keeps the count at 2  ·  new route {dist_a:g} km"
            colour, red = C_VV, set()
            place = dict(dx=-0.5, dy=0.235)              # above the top edge, off the new legs
        else:
            # kept destination: solid optimal-route leg; moved-to destination: light-green
            # dashed line (not a route leg, so no distance); legs via the removed one not shown
            for keep in visited_a - {dst}:
                (xa, ya), (xb, yb) = POS[DEPOT], POS[keep]
                ax.plot([xa, xb], [ya, yb], color=C_ROUTE, lw=3.2, zorder=2.2,
                        solid_capstyle="round")
                _edge_label(ax, (xa + xb) / 2, (ya + yb) / 2, f"{DISTANCE[DEPOT][keep]} km",
                            C_ROUTE, bold=True)
            # would-be tour through the new destination: kept -> dst -> depot, dashed
            for a_, b_ in ((max(visited_a - {dst}), dst), (dst, DEPOT)):
                (xa, ya), (xb, yb) = POS[a_], POS[b_]
                rad = _curvature(a_, b_)
                if rad is None:
                    ax.plot([xa, xb], [ya, yb], color=C_VI_LIGHT, lw=2.4, ls=(0, (5, 3)),
                            zorder=2.5)
                else:
                    ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-",
                                                 connectionstyle=f"arc3,rad={rad}",
                                                 color=C_VI_LIGHT, lw=2.4, ls=(0, (5, 3)),
                                                 zorder=2.5))
            note = f"{NODES[src]} replaced by {NODES[dst]}\n— Invalid\n(weight {weight_after} < 4)"
            tail = "2 still selected, but the lighter destination drops the sum below 4"
            colour, red = C_VI, {dst}
            place = dict(dx=-0.53, dy=0.0)               # midway between the bottom nodes (ring included)
        _highlight(ax, dst, note, colour, **place)
        title = f"after one XY move: replace {NODES[src]} with {NODES[dst]}"
        move = f"Move 1\n{NODES[src]} → {NODES[dst]}\n(10 → 01)"
    if name == "E3":
        for d in range(1, N + 1):
            _badge(ax, d, f"w = {WEIGHT[d]}", C_VI if d in red else C_TEXT2)
    _panel(ax, title, f"{cap_a}\n{tail}")
    _move_arrow(fig, axes, move)

    preserved = all(r["_preserved"])
    _summary(axes[2], [
        ("Experiment", f"{r['experiment']} ({r['constraint_type']})", C_TEXT),
        ("Mixer", f"{mixer} mixer", C_TEXT),
        ("Constraint", CONSTRAINT_TEXT[name].replace(" ≥", "\n≥"), C_TEXT),
        ("Constraint preserved", "Preserved" if preserved else "Not preserved",
         C_VV if preserved else C_VI),
        ("Optimal solution reachable",
         "Yes" if r["reachability"]["optimum_reachable_any_path"] else "No", C_TEXT),
        _class_row(r),
    ], REASON[(name, mixer)])
    return _finish(fig, r, mixer)


def main() -> None:
    for mixer in ("X", "XY"):
        print("wrote", draw_e1(mixer))
        for name in ("E2", "E3"):
            print("wrote", draw_selection(name, mixer))


if __name__ == "__main__":
    main()
