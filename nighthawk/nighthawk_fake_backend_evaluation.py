#!/usr/bin/env python3
"""
Constraint encodings on IBM Nighthawk fake backends (FakeMiami, FakeNighthawk).

Extends heron/heron_fake_backend_evaluation.py (same circuits, parameters, protocol and evaluation rules):
the circuit builders, the compile wrapper, the checks and the evaluation function are imported from the Heron
script unchanged, so every number here is produced by the same code path as the Heron results.

Run with the dedicated environment (FakeMiami ships with qiskit-ibm-runtime >= 0.53; the base environment keeps
0.46.1 so the Heron experiments stay untouched):

    /home/ubuntu/.venvs/qiskit-runtime-0.53/bin/python nighthawk/nighthawk_fake_backend_evaluation.py \
        [--only E2 E3 E1] [--backends miami nighthawk] [--figures-only]

Backends
    FakeMiami      Nighthawk r1 snapshot of ibm_miami (120 qubits, CZ native; calibration data of a real device)
                   -> compiled resources AND noisy simulation (AerSimulator.from_backend noise model).
    FakeNighthawk  Nighthawk r1 architecture (same coupling map and basis gates); qiskit-ibm-runtime warns that its
                   properties are "not intended to represent typical Nighthawk error values"
                   -> compiled resources only (depth, physical qubits, native CZ, SWAPs, connectivity); no noisy run.

Protocol (identical to the Heron evaluation)
    p = 1 for Direct Penalty QAOA, XY-QAOA, Choco-Q; the authors' original repeated-and-pruned circuit for Rasengan;
    ideal-optimised parameters reused (no re-optimisation); barriers removed; generate_preset_pass_manager(
    optimization_level=3, seed_transpiler=12345); 5 000 shots; seed_simulator=42; feasibility = original constraints of
    generate_problem.py; E3 slack equality reported separately for Choco-Q / Rasengan.

Additional references
    all-to-all reference   the same circuit compiled to the native gate set without a coupling map (no routing):
                           the part of the compiled CZ count / depth that is due to routing is the difference.
    Heron recompilation    the Heron backends are recompiled in this environment and compared with the stored Heron
                           compilation (identical -> the two environments compile identically).

Outputs (nighthawk/)
    results/nighthawk_results.json, results/nighthawk_results.csv, results/run.log
    figures/FakeMiami_circuit_resources_all.png, FakeNighthawk_circuit_resources_all.png, FakeMiami_results_all.png,
            heron_vs_nighthawk_resources.png, heron_vs_nighthawk_qubits.png, heron_vs_nighthawk_results.png
    NIGHTHAWK_FINDINGS.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "heron"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from qiskit import transpile
from qiskit.transpiler.passes import RemoveBarriers
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez, FakeMarrakesh, FakeMiami, FakeNighthawk, FakeTorino

import heron_fake_backend_evaluation as H
from heron_fake_backend_evaluation import (BUILDERS, CQ, DP, EXPS, METHOD_NOTE, OPT_LEVEL, PROBLEMS, RS, SEED_SIM, SEED_TRANSPILER,
                                           SERIES, SHOTS, XY, backend_info, compile_for, compiled_ideal_check, evaluate, noise_check)
from plot_style import C_TEXT, C_TEXT2, FS_LABEL, FS_TICK, FS_TITLE, _bar_axes

warnings.filterwarnings("ignore")

OUT = ROOT / "nighthawk"
RES_DIR, FIG_DIR = OUT / "results", OUT / "figures"
RESULTS_JSON, RESULTS_CSV = RES_DIR / "nighthawk_results.json", RES_DIR / "nighthawk_results.csv"
REPORT = OUT / "NIGHTHAWK_FINDINGS.md"
HERON_JSON = ROOT / "heron" / "results" / "heron_results.json"

BACKENDS = {"miami": FakeMiami, "nighthawk": FakeNighthawk}
BACKEND_LABEL = {"miami": "FakeMiami", "nighthawk": "FakeNighthawk"}
SIMULATE_NOISE = {"miami": True, "nighthawk": False}
NOISE_NOTE = {"miami": "noisy simulation with the FakeMiami noise model (calibration snapshot of ibm_miami)",
              "nighthawk": "compiled resources only: qiskit-ibm-runtime warns that the properties of fake_nighthawk are not intended "
                           "to represent typical Nighthawk error values, so no noisy results are reported for it"}
HERON_BACKENDS = {"torino": FakeTorino, "fez": FakeFez, "marrakesh": FakeMarrakesh}
HERON_LABEL = {"torino": "FakeTorino", "fez": "FakeFez", "marrakesh": "FakeMarrakesh"}
NATIVE = ["cz", "rz", "sx", "x"]


# ---------------------------------------------------------------------------
# 1. backend profile (topology, native gates, calibration data)
# ---------------------------------------------------------------------------
def backend_profile(be) -> dict:
    info = backend_info(be)
    und = {tuple(sorted(e)) for e in be.coupling_map.get_edges()}
    deg = collections.Counter()
    for a, b in und:
        deg[a] += 1
        deg[b] += 1
    p = be.properties()
    n = be.num_qubits
    t1 = [p.t1(q) * 1e6 for q in range(n)]
    t2 = [p.t2(q) * 1e6 for q in range(n)]
    ro = [p.readout_error(q) for q in range(n)]
    g2 = [g for g in p.gates if len(g.qubits) == 2]
    e2 = [next(x.value for x in g.parameters if x.name == "gate_error") for g in g2]
    d2 = [next(x.value for x in g.parameters if x.name == "gate_length") for g in g2]
    e1 = [next(x.value for x in g.parameters if x.name == "gate_error") for g in p.gates if g.gate == "sx"]
    info.update({
        "coupling_edges_undirected": len(und), "coupling_edges_directed": len(be.coupling_map.get_edges()),
        "degree_histogram": {str(k): v for k, v in sorted(collections.Counter(deg.values()).items())},
        "max_degree": max(deg.values()),
        "calibration": {"t1_us_median": round(statistics.median(t1), 1), "t2_us_median": round(statistics.median(t2), 1),
                        "readout_error_median": round(statistics.median(ro), 5), "readout_error_max": round(max(ro), 4),
                        "two_qubit_gate": g2[0].gate if g2 else None, "two_qubit_entries": len(g2),
                        "two_qubit_error_median": round(statistics.median(e2), 5), "two_qubit_error_min": round(min(e2), 5),
                        "two_qubit_error_max": round(max(e2), 5), "two_qubit_entries_error_ge_0.5": int(sum(e >= 0.5 for e in e2)),
                        "two_qubit_length_ns_median": round(statistics.median(d2), 1),
                        "sx_error_median": float(f"{statistics.median(e1):.3e}"), "sx_error_max": float(f"{max(e1):.3e}"),
                        "sx_entries_error_ge_0.5": int(sum(e >= 0.5 for e in e1))},
    })
    return info


# ---------------------------------------------------------------------------
# 2. references: all-to-all compilation (no routing), logical interaction graph, Heron recompilation
# ---------------------------------------------------------------------------
def all_to_all_reference(bound) -> dict:
    """Same native gate set, no coupling map -> no routing. Differences to a backend compilation are routing overhead
    plus the layout-dependent part of the optimisation."""
    c = transpile(RemoveBarriers()(bound), basis_gates=NATIVE, optimization_level=OPT_LEVEL, seed_transpiler=SEED_TRANSPILER)
    ops = {k: int(v) for k, v in c.count_ops().items() if k not in ("barrier", "measure", "delay")}
    return {"depth": c.depth(), "depth_gates_only": c.depth(lambda i: i.operation.name not in ("barrier", "measure")),
            "native_two_qubit_gates_cz": ops.get("cz", 0), "n_native_gates": int(sum(ops.values())), "gates": ops}


def interaction_graph(bound) -> dict:
    qc = RemoveBarriers()(bound)
    pairs, deg = set(), collections.Counter()
    for inst in qc.data:
        if len(inst.qubits) == 2 and inst.operation.name != "measure":
            a, b = sorted(qc.find_bit(q).index for q in inst.qubits)
            pairs.add((a, b))
    for a, b in pairs:
        deg[a] += 1
        deg[b] += 1
    return {"distinct_two_qubit_pairs": len(pairs), "max_degree": max(deg.values()) if deg else 0,
            "note": "two-qubit interaction graph of the logical circuit (pairs of qubits that share a multi-qubit gate after "
                    "decomposition to the circuit's own gate set; a pair needs a direct coupling or SWAPs on hardware)"}


def heron_recompilation_check(methods: dict, heron: dict, hb: dict) -> dict:
    """Recompile every circuit for the Heron backends in THIS environment and compare with the stored Heron compilation."""
    out = {}
    for key, m in methods.items():
        for k, be in hb.items():
            _, cst = compile_for(m.bound, be, m.n_orig)
            old = heron["runs"][key]["noisy"][k]["compilation"]
            same = all(cst[f] == old[f] for f in ("compiled_depth", "compiled_gates", "swaps_inserted_by_routing", "physical_qubits"))
            out[f"{key}|{k}"] = same
    return {"all_identical": all(out.values()), "per_circuit": out,
            "note": "Heron fake backends recompiled with qiskit-ibm-runtime 0.53.0 (this environment) vs the stored Heron compilation "
                    "(0.46.1): the conf/props snapshot files of FakeTorino/FakeFez/FakeMarrakesh are byte-identical in both versions"}


# ---------------------------------------------------------------------------
# 3. driver
# ---------------------------------------------------------------------------
def _dump(results: dict) -> None:
    RESULTS_JSON.write_text(json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))


def run_all(only, backends, cache: dict) -> dict:
    results = cache
    results.setdefault("settings", {"shots": SHOTS, "seed_simulator": SEED_SIM, "seed_transpiler": SEED_TRANSPILER, "optimization_level": OPT_LEVEL,
                                    "parameters": "ideal-optimised parameters reused, no re-optimisation under noise",
                                    "barriers": "removed before compilation", "noise": NOISE_NOTE,
                                    "feasibility": "original constraints of generate_problem.py; E3 slack equality reported separately",
                                    "heron_reference": str(HERON_JSON.relative_to(ROOT))})
    import qiskit, qiskit_aer, qiskit_ibm_runtime
    results["environment"] = {"python": sys.version.split()[0], "python_executable": sys.executable, "qiskit": qiskit.__version__,
                              "qiskit_aer": qiskit_aer.__version__, "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
                              "note": "separate virtual environment on top of the base site-packages; the base environment keeps "
                                      "qiskit-ibm-runtime 0.46.1 (FakeMiami is only shipped from 0.53)"}
    results.setdefault("backends", {})
    results.setdefault("runs", {})
    bes = {k: BACKENDS[k]() for k in backends}
    sims = {k: AerSimulator.from_backend(be, seed_simulator=SEED_SIM) for k, be in bes.items() if SIMULATE_NOISE[k]}
    for k, be in bes.items():
        results["backends"][k] = backend_profile(be)
        results["backends"][k]["role"] = NOISE_NOTE[k]
    heron = json.loads(HERON_JSON.read_text())
    hb = {k: cls() for k, cls in HERON_BACKENDS.items()}
    for k, be in hb.items():
        results["backends"].setdefault("heron_" + k, backend_profile(be))
    built = {}
    for name in only:
        for label, builder in BUILDERS.items():
            t0 = time.time()
            m = builder(name)
            print(f"[{name} / {label}] built; ideal counts reproduced with saved parameters: {m.repro}  ({time.time() - t0:.1f}s)", flush=True)
            assert m.repro, f"{name} {label}: ideal counts not reproduced -> circuit/parameters differ from the saved experiment"
            key = f"{name}|{label}"
            built[key] = m
            entry = results["runs"].setdefault(key, {})
            entry["experiment"], entry["method"], entry["method_note"] = name, label, METHOD_NOTE[label]
            entry["logical"] = m.logical
            entry["ideal_reproduction_check"] = m.repro
            entry["ideal"] = heron["runs"][key]["ideal"]
            entry["interaction_graph"] = interaction_graph(m.bound)
            entry["all_to_all_reference"] = all_to_all_reference(m.bound)
            entry.setdefault("compiled", {})
            entry.setdefault("noisy", {})
            for k, be in bes.items():
                if k in entry["compiled"] and entry["compiled"][k].get("complete") and (not SIMULATE_NOISE[k] or entry["noisy"].get(k, {}).get("complete")):
                    print(f"    {BACKEND_LABEL[k]}: cached", flush=True)
                    continue
                t0 = time.time()
                compiled, cst = compile_for(m.bound, be, m.n_orig)
                cchk = compiled_ideal_check(compiled, m.bound, m.ideal["counts"])
                assert cchk["ok"], f"{key} {k}: compiled circuit does not reproduce the logical distribution (exact TVD {cchk['tvd_exact_compiled_vs_logical']})"
                ref = entry["all_to_all_reference"]
                entry["compiled"][k] = {"backend": BACKEND_LABEL[k], "compilation": cst, "compiled_ideal_check": cchk,
                                        "routing_overhead": {"extra_cz_vs_all_to_all": cst["native_two_qubit_gates_cz"] - ref["native_two_qubit_gates_cz"],
                                                             "extra_depth_vs_all_to_all": cst["compiled_depth"] - ref["depth"],
                                                             "routing_only_physical_qubits": cst["physical_qubit_parts"]["routing"]},
                                        "complete": True}
                line = (f"    {BACKEND_LABEL[k]}: depth {cst['compiled_depth']} (all-to-all {ref['depth']}), CZ {cst['native_two_qubit_gates_cz']} "
                        f"(all-to-all {ref['native_two_qubit_gates_cz']}), swaps {cst['swaps_inserted_by_routing']}, phys {cst['n_physical_qubits']} "
                        f"{cst['physical_qubit_parts']}, exact TVD {cchk['tvd_exact_compiled_vs_logical']:.1e}")
                if SIMULATE_NOISE[k]:
                    nchk = noise_check(sims[k], be, cst["physical_qubits"])
                    assert nchk["physical_qubits_all_have_noise"], f"{key} {k}: physical qubits without noise entries {nchk['physical_qubits_without_noise']}"
                    t1 = time.time()
                    res = sims[k].run(compiled, shots=SHOTS).result()
                    counts = res.get_counts()
                    meta = res.results[0].metadata
                    ev = evaluate(m, name, counts)
                    entry["noisy"][k] = {"backend": BACKEND_LABEL[k], "noise_check": nchk,
                                         "simulation": {"method": meta.get("method"), "num_qubits_simulated": meta.get("num_qubits"),
                                                        "seconds": round(time.time() - t1, 1), "shots": SHOTS, "seed_simulator": SEED_SIM},
                                         "results": ev, "counts": counts, "complete": True}
                    mv = ev["mean_distance_valid_shots"]
                    line += (f"; feasible {ev['feasible_shots']}/{SHOTS} ({100 * ev['feasible_rate']:.2f} %), mean valid "
                             f"{'%.2f km' % mv if mv is not None else 'Undefined'}, optimal {ev['optimal_shots']}  [sim {meta.get('method')}, {time.time() - t1:.0f}s]")
                print(line + f"  [{time.time() - t0:.0f}s]", flush=True)
                _dump(results)
    if built and all(f"{n}|{l}" in built for n in EXPS for l, _ in SERIES):
        results["heron_recompilation_check"] = heron_recompilation_check(built, heron, hb)
        print(f"Heron recompilation check in this environment: all identical = {results['heron_recompilation_check']['all_identical']}", flush=True)
        _dump(results)
    return results


# ---------------------------------------------------------------------------
# 4. CSV
# ---------------------------------------------------------------------------
def write_csv(results: dict, heron: dict) -> None:
    rows = []
    for key, e in results["runs"].items():
        name, label = key.split("|")
        L = e["logical"]
        base = {"experiment": name, "method": label, "circuit": e["method_note"], "qubits_declared": L["qubits_declared"], "qubits_active": L["qubits_active"],
                "logical_depth": L["logical_depth"], "multi_qubit_gates_logical": L["n_multi_qubit_gates"],
                "all_to_all_depth": e["all_to_all_reference"]["depth"], "all_to_all_cz": e["all_to_all_reference"]["native_two_qubit_gates_cz"]}
        ideal = e["ideal"]
        rows.append({**base, "backend": "ideal", "family": "ideal", "noisy_results": "ideal statevector",
                     "feasible_shots": ideal["feasible_shots"], "feasible_rate_pct": round(100 * ideal["feasible_rate"], 2),
                     "mean_valid_distance_km": round(ideal["mean_distance_valid_shots"], 2) if ideal["mean_distance_valid_shots"] is not None else "Undefined",
                     "optimal_shots": ideal["optimal_shots"]})
        for fam, src, labels in (("Heron", heron["runs"][key]["noisy"], HERON_LABEL), ("Nighthawk", e["compiled"], BACKEND_LABEL)):
            for k, r in src.items():
                c = r["compilation"]
                row = {**base, "backend": labels[k], "family": fam, "physical_qubits": c["n_physical_qubits"],
                       "phys_data": c["physical_qubit_parts"]["data"], "phys_slack": c["physical_qubit_parts"]["slack"],
                       "phys_ancilla": c["physical_qubit_parts"]["ancilla"], "phys_routing_only": c["physical_qubit_parts"]["routing"],
                       "compiled_depth": c["compiled_depth"], "native_cz": c["native_two_qubit_gates_cz"], "swaps": c["swaps_inserted_by_routing"],
                       "extra_cz_vs_all_to_all": c["native_two_qubit_gates_cz"] - base["all_to_all_cz"]}
                v = r.get("results") if fam == "Heron" else e["noisy"].get(k, {}).get("results")
                if v:
                    row.update({"noisy_results": "yes", "feasible_shots": v["feasible_shots"], "feasible_rate_pct": round(100 * v["feasible_rate"], 2),
                                "mean_valid_distance_km": round(v["mean_distance_valid_shots"], 2) if v["mean_distance_valid_shots"] is not None else "Undefined",
                                "optimal_shots": v["optimal_shots"]})
                else:
                    row["noisy_results"] = "not run (properties not representative)"
                rows.append(row)
    cols = ["experiment", "method", "circuit", "backend", "family", "qubits_declared", "qubits_active", "physical_qubits", "phys_data", "phys_slack",
            "phys_ancilla", "phys_routing_only", "logical_depth", "all_to_all_depth", "compiled_depth", "multi_qubit_gates_logical", "all_to_all_cz",
            "native_cz", "extra_cz_vs_all_to_all", "swaps", "noisy_results", "feasible_shots", "feasible_rate_pct", "mean_valid_distance_km", "optimal_shots"]
    with RESULTS_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 5. figures (same style as heron/ and findings/comparison/)
# ---------------------------------------------------------------------------
def _comp(results: dict, n: str, l: str, k: str) -> dict:
    return results["runs"][f"{n}|{l}"]["compiled"][k]["compilation"]


def _hcomp(heron: dict, n: str, l: str, k: str) -> dict:
    return heron["runs"][f"{n}|{l}"]["noisy"][k]["compilation"]


def fig_resources_all(results: dict, k: str) -> Path:
    """Same layout as heron/figures/{Backend}_circuit_resources_all.png."""
    names = [f"{n}\n{PROBLEMS[n].constraint_type.replace(' ', chr(10))}" for n in EXPS]
    runs = {n: {l: _comp(results, n, l, k) for l, _ in SERIES} for n in EXPS}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), facecolor="white")
    axes = axes.ravel()
    fig.suptitle(f"E1 · E2 · E3  —  circuit resources compiled for {BACKEND_LABEL[k]} (Nighthawk, optimization level {OPT_LEVEL})",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    panels = [("Physical qubits used (compiled: data + slack + ancilla + routing-only)", None),
              ("Compiled depth (incl. measurement)", lambda c: c["compiled_depth"]),
              ("Native two-qubit gates CZ (compiled)", lambda c: c["native_two_qubit_gates_cz"]),
              ("Total native gates (compiled)", lambda c: c["n_compiled_gates"])]
    for ax, (title, get) in zip(axes, panels):
        if get is None:
            H._qubit_panel(ax, names, [(label, colour, [runs[n][label]["physical_qubit_parts"] for n in EXPS]) for label, colour in SERIES],
                           with_parts_text=True, ylim_factor=1.5, fs=6.6)
        else:
            H._grouped(ax, names, [(label, colour, [get(runs[n][label]) for n in EXPS]) for label, colour in SERIES], lambda v: f"{int(v)}")
        _bar_axes(ax, title, "")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [Patch(color=colour, label=label) for label, colour in SERIES] + H._qubit_legend_extra()
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955))
    sw = ";  ".join(f"{n}: " + ", ".join(f"{l.split()[0]} {runs[n][l]['swaps_inserted_by_routing']}" for l, _ in SERIES) for n in EXPS)
    fig.text(0.5, 0.012, f"SWAPs inserted by layout/routing — {sw}", ha="center", va="bottom", fontsize=8.5, color=C_TEXT2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.09, wspace=0.22, hspace=0.45)
    path = FIG_DIR / f"{BACKEND_LABEL[k]}_circuit_resources_all.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_results_all(results: dict, k: str) -> Path:
    """Same layout as heron/figures/{Backend}_results_all.png (noisy results of one backend)."""
    names = [f"{n}\n{PROBLEMS[n].constraint_type}" for n in EXPS]
    runs = {n: {l: results["runs"][f"{n}|{l}"] for l, _ in SERIES} for n in EXPS}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), facecolor="white")
    fig.suptitle(f"E1 · E2 · E3  —  noisy simulation results on {BACKEND_LABEL[k]} (Nighthawk; {SHOTS} shots, Aer with the fake-backend noise model)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    panels = [("1. Feasible-Shot Rate (%)   ↑", "percentage of shots that satisfy the constraints",
               lambda e: 100 * e["noisy"][k]["results"]["feasible_rate"], H._pct, f"feasible shots / {SHOTS} shots  (%)"),
              ("2. Expected Solution Quality (km)   ↓", "average travel distance of valid shots",
               lambda e: e["noisy"][k]["results"]["mean_distance_valid_shots"], lambda v: f"{v:.1f}", "mean distance of valid shots  (km)")]
    for ax, (title, desc, get, fmt, ylabel) in zip(axes, panels):
        H._grouped(ax, names, [(label, colour, [get(runs[n][label]) for n in EXPS]) for label, colour in SERIES], fmt)
        _bar_axes(ax, title, ylabel)
        if "Feasible" in title:
            ax.set_ylim(0, 112)
            ax.set_yticks(range(0, 101, 20))
        ax.set_title(title, fontsize=FS_LABEL, fontweight="bold", color=C_TEXT, loc="left", pad=34)
        ax.text(0, 1.08, desc, transform=ax.transAxes, fontsize=FS_TICK - 0.5, color=C_TEXT2, ha="left", va="bottom")
    opts = {n: runs[n][DP]["ideal"]["classical_optimum"] for n in EXPS}
    for i, n in enumerate(EXPS):
        axes[1].hlines(opts[n], i - 0.42, i + 0.42, colors=C_TEXT, linestyles="--", lw=1.4, zorder=3)
    handles = [Patch(color=colour, label=label) for label, colour in SERIES]
    handles.append(Line2D([], [], color=C_TEXT, ls="--", lw=1.4, label="classical optimum (brute force)"))
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.945))
    axes[1].text(0.5, -0.24, "classical optimum (brute force): " + ",  ".join(f"{n} {opts[n]:g} km" for n in EXPS),
                 transform=axes[1].transAxes, fontsize=8.5, color=C_TEXT2, ha="center", va="top")
    axes[0].text(0.5, -0.24, "feasibility = original constraints of generate_problem.py (Choco-Q, Rasengan E3: slack bits ignored)",
                 transform=axes[0].transAxes, fontsize=8.5, color=C_TEXT2, ha="center", va="top")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.71, bottom=0.2, wspace=0.24)
    path = FIG_DIR / f"{BACKEND_LABEL[k]}_results_all.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def _all_backends(results: dict, heron: dict) -> list[tuple[str, str, str]]:
    """(group label, family, getter-key) for the five fake backends, Heron first."""
    return [(HERON_LABEL[k], "heron", k) for k in HERON_LABEL] + [(BACKEND_LABEL[k], "nighthawk", k) for k in BACKEND_LABEL if k in results["backends"]]


def _stat(results: dict, heron: dict, n: str, l: str, fam: str, k: str) -> dict:
    return _hcomp(heron, n, l, k) if fam == "heron" else _comp(results, n, l, k)


def fig_heron_vs_nighthawk_resources(results: dict, heron: dict) -> Path:
    """3 rows (E1, E2, E3) x 3 panels (compiled depth, native CZ, SWAPs); groups = all-to-all reference + five fake backends."""
    bks = _all_backends(results, heron)
    groups = ["all-to-all\n(no routing)"] + [f"{lab}\n({'Heron' if fam == 'heron' else 'Nighthawk'})" for lab, fam, _ in bks]
    fig, axes = plt.subplots(3, 3, figsize=(19, 13.5), facecolor="white")
    fig.suptitle("E1 · E2 · E3  —  compiled circuit resources: IBM Heron (FakeTorino, FakeFez, FakeMarrakesh) vs Nighthawk (FakeMiami, FakeNighthawk), "
                 f"optimization level {OPT_LEVEL}", fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.995)
    panels = [("compiled depth (incl. measurement)   ↓", lambda c: c["compiled_depth"], lambda r: r["depth"]),
              ("native two-qubit gates CZ   ↓", lambda c: c["native_two_qubit_gates_cz"], lambda r: r["native_two_qubit_gates_cz"]),
              ("SWAPs inserted by layout/routing   ↓", lambda c: c["swaps_inserted_by_routing"], lambda r: 0)]
    for row, n in enumerate(EXPS):
        for col, (title, get, get_ref) in enumerate(panels):
            ax = axes[row, col]
            series = []
            for l, c in SERIES:
                ref = results["runs"][f"{n}|{l}"]["all_to_all_reference"]
                series.append((l, c, [get_ref(ref)] + [get(_stat(results, heron, n, l, fam, k)) for _, fam, k in bks]))
            H._grouped(ax, groups, series, lambda v: f"{int(v)}", lab_fs=6.4)
            _bar_axes(ax, f"{n} · {PROBLEMS[n].constraint_type} — {title}", "")
            ax.tick_params(axis="x", labelsize=FS_TICK - 1)
    handles = [Patch(color=c, label=f"{l} ({METHOD_NOTE[l]})") for l, c in SERIES]
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965))
    fig.text(0.5, 0.008, "all-to-all = the same circuit compiled to the native gate set (CZ, RZ, SX, X) without a coupling map, i.e. without routing; "
             "Heron: heavy-hex lattice (max degree 3); Nighthawk: square lattice (max degree 4)", ha="center", va="bottom", fontsize=8.5, color=C_TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.945), h_pad=2.2, w_pad=2.0)
    path = FIG_DIR / "heron_vs_nighthawk_resources.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_heron_vs_nighthawk_qubits(results: dict, heron: dict) -> Path:
    """1 x 3 (E1, E2, E3): physical qubits stacked by type per backend (logical declared bar first)."""
    bks = _all_backends(results, heron)
    groups = ["logical\n(declared)"] + [f"{lab}\n({'Heron' if fam == 'heron' else 'Nighthawk'})" for lab, fam, _ in bks]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), facecolor="white")
    fig.suptitle("E1 · E2 · E3  —  qubits by type: declared (logical) → physical qubits used on Heron and Nighthawk fake backends",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.99)
    for ax, n in zip(axes, EXPS):
        series = []
        for l, c in SERIES:
            L = results["runs"][f"{n}|{l}"]["logical"]
            series.append((l, c, [H._logical_parts(L)] + [_stat(results, heron, n, l, fam, k)["physical_qubit_parts"] for _, fam, k in bks]))
        H._qubit_panel(ax, groups, series, with_parts_text=False, ylim_factor=1.25)
        _bar_axes(ax, f"{n} · {PROBLEMS[n].constraint_type}   ↓", "qubits")
        ax.tick_params(axis="x", labelsize=FS_TICK - 1)
    handles = [Patch(color=c, label=l) for l, c in SERIES] + H._qubit_legend_extra()
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=(0, 0.01, 1, 0.84), w_pad=2.5)
    path = FIG_DIR / "heron_vs_nighthawk_qubits.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_heron_vs_nighthawk_results(results: dict, heron: dict) -> Path:
    """heron_overview layout: rows FakeTorino, FakeFez, FakeMarrakesh (Heron), FakeMiami (Nighthawk), ideal statevector."""
    rows = [(f"{HERON_LABEL[k]} (Heron)", lambda n, l, k=k: heron["runs"][f"{n}|{l}"]["noisy"][k]["results"]) for k in HERON_LABEL]
    rows += [(f"{BACKEND_LABEL[k]} (Nighthawk)", lambda n, l, k=k: results["runs"][f"{n}|{l}"]["noisy"][k]["results"]) for k in BACKEND_LABEL
             if SIMULATE_NOISE[k] and all(k in results["runs"][f"{n}|{l}"]["noisy"] for n in EXPS for l, _ in SERIES)]
    rows += [("Ideal statevector (no noise)", lambda n, l: results["runs"][f"{n}|{l}"]["ideal"])]
    return H._overview(results, rows, f"E1 · E2 · E3  —  noisy results on IBM Heron and Nighthawk fake backends, and ideal statevector results ({SHOTS} shots)",
                       FIG_DIR / "heron_vs_nighthawk_results.png")


# ---------------------------------------------------------------------------
# 6. tables and report
# ---------------------------------------------------------------------------
def _km(v) -> str:
    return "Undefined" if v is None else f"{v:.2f} km"


def _pp(v: float) -> str:
    return f"{100 * v:.2f} %"


def tables(results: dict, heron: dict) -> dict[str, str]:
    R, HR = results["runs"], heron["runs"]
    nk = [k for k in BACKEND_LABEL if k in results["backends"]]
    T = {}
    # 1. Nighthawk compiled resources (+ all-to-all reference)
    t = ["| Exp | Method | Circuit | Qubits decl/active | Logical depth / multi-q | All-to-all depth / CZ |"
         + "".join(f" {BACKEND_LABEL[k]} depth / CZ / SWAP / phys (routing-only) |" for k in nk),
         "|---|---|---|---|---|---|" + "---|" * len(nk)]
    for n in EXPS:
        for l, _ in SERIES:
            e = R[f"{n}|{l}"]
            L, ref = e["logical"], e["all_to_all_reference"]
            cells = "".join(f" {c['compiled_depth']} / {c['native_two_qubit_gates_cz']} / {c['swaps_inserted_by_routing']} / {c['n_physical_qubits']} "
                            f"({c['physical_qubit_parts']['routing']}) |" for c in (_comp(results, n, l, k) for k in nk))
            t.append(f"| {n} | {l} | {e['method_note']} | {L['qubits_declared']} / {L['qubits_active']} | {L['logical_depth']} / {L['n_multi_qubit_gates']} | "
                     f"{ref['depth']} / {ref['native_two_qubit_gates_cz']} |{cells}")
    T["nighthawk_resources"] = "\n".join(t)
    # 2. FakeMiami noisy results
    t = ["| Exp | Method | Ideal feasible % | Ideal mean km | Ideal optimal shots | FakeMiami feasible (shots) | FakeMiami mean km | FakeMiami optimal shots | Simulator |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in EXPS:
        for l, _ in SERIES:
            e = R[f"{n}|{l}"]
            i, v, s = e["ideal"], e["noisy"]["miami"]["results"], e["noisy"]["miami"]["simulation"]
            t.append(f"| {n} | {l} | {_pp(i['feasible_rate'])} | {_km(i['mean_distance_valid_shots'])} | {i['optimal_shots']} | "
                     f"{_pp(v['feasible_rate'])} ({v['feasible_shots']}) | {_km(v['mean_distance_valid_shots'])} | {v['optimal_shots']} | "
                     f"{s['method']}, {s['num_qubits_simulated']} q, {s['seconds']:.0f} s |")
    T["miami_results"] = "\n".join(t)
    # 3. Heron vs Nighthawk compiled resources
    bks = _all_backends(results, heron)
    t = ["| Exp | Method | All-to-all depth / CZ |" + "".join(f" {lab} depth / CZ / SWAP / phys |" for lab, _, _ in bks) + " Depth: best Heron → FakeMiami | CZ: best Heron → FakeMiami | SWAP: best Heron → FakeMiami |",
         "|---|---|---|" + "---|" * len(bks) + "---|---|---|"]
    for n in EXPS:
        for l, _ in SERIES:
            ref = R[f"{n}|{l}"]["all_to_all_reference"]
            st = {lab: _stat(results, heron, n, l, fam, k) for lab, fam, k in bks}
            cells = "".join(f" {c['compiled_depth']} / {c['native_two_qubit_gates_cz']} / {c['swaps_inserted_by_routing']} / {c['n_physical_qubits']} |" for c in st.values())
            hs = [st[HERON_LABEL[k]] for k in HERON_LABEL]
            mi = st["FakeMiami"]
            def chg(f):
                b = min(h[f] for h in hs)
                return f"{b} → {mi[f]} ({100 * (mi[f] - b) / b:+.0f} %)" if b else f"{b} → {mi[f]}"
            t.append(f"| {n} | {l} | {ref['depth']} / {ref['native_two_qubit_gates_cz']} |{cells} {chg('compiled_depth')} | {chg('native_two_qubit_gates_cz')} | {chg('swaps_inserted_by_routing')} |")
    T["heron_vs_nighthawk_resources"] = "\n".join(t)
    # 4. noisy results Heron vs FakeMiami
    t = ["| Exp | Method | Ideal |" + "".join(f" {HERON_LABEL[k]} |" for k in HERON_LABEL) + " FakeMiami |", "|---|---|---|" + "---|" * (len(HERON_LABEL) + 1)]
    for n in EXPS:
        for l, _ in SERIES:
            e = R[f"{n}|{l}"]
            def cell(v):
                return f"{_pp(v['feasible_rate'])} ({v['feasible_shots']}) / {_km(v['mean_distance_valid_shots'])}"
            t.append(f"| {n} | {l} | {cell(e['ideal'])} |" + "".join(f" {cell(HR[f'{n}|{l}']['noisy'][k]['results'])} |" for k in HERON_LABEL)
                     + f" {cell(e['noisy']['miami']['results'])} |")
    T["heron_vs_miami_results"] = "\n".join(t)
    # 5. E3 slack equality
    t = ["| Method | Backend | Shots slack equality | Shots original inequality | Both | Inequality only | Equality only | Neither |", "|---|---|---|---|---|---|---|---|"]
    for l in (CQ, RS):
        for name, q in [("ideal statevector", None)] + [(HERON_LABEL[k], HR[f"E3|{l}"]["noisy"][k]["results"]["slack_equality"]) for k in HERON_LABEL] \
                + [("FakeMiami", R[f"E3|{l}"]["noisy"]["miami"]["results"]["slack_equality"])]:
            if q is None:
                path = ROOT / ("choco_q/simulation/choco_q_results.json" if l == CQ else "rasengan/simulation/rasengan_results.json")
                q = json.loads(path.read_text())["E3"]["simulation"]["slack_equality"]
                g = lambda key: q.get(key, "")
                t.append(f"| {l} | {name} | {g('shots_slack_equality')} | {g('shots_original_inequality')} | {g('shots_both')} | {g('shots_inequality_only')} | {g('shots_equality_only')} | {g('shots_neither')} |")
            else:
                t.append(f"| {l} | {name} | {q['shots_slack_equality']} | {q['shots_original_inequality']} | {q['shots_both']} | {q['shots_inequality_only']} | {q['shots_equality_only']} | {q['shots_neither']} |")
    T["slack_equality"] = "\n".join(t)
    # 6. backends
    t = ["| Backend | Family | Class | Qubits | Version | Calibration snapshot | Couplings (undirected) | Degree histogram | Median T1 / T2 (µs) | Median readout err | Median CZ err (entries ≥ 0.5) | Median CZ length (ns) | Role |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, b in results["backends"].items():
        fam = "Heron" if k.startswith("heron_") else "Nighthawk"
        c = b["calibration"]
        proc = b["processor"]
        proc = f"{proc['family']} r{proc['revision']}" if isinstance(proc, dict) else proc
        t.append(f"| {b['class']} | {fam} ({proc}) | `{b['name']}` | {b['num_qubits']} | {b['backend_version']} | {b['calibration_last_update'][:19]} | {b['coupling_edges_undirected']} | "
                 f"{', '.join(f'{d}: {v}' for d, v in b['degree_histogram'].items())} | {c['t1_us_median']:.0f} / {c['t2_us_median']:.0f} | {c['readout_error_median']:.4f} | "
                 f"{c['two_qubit_error_median']:.4f} ({c['two_qubit_entries_error_ge_0.5']} of {c['two_qubit_entries']}) | {c['two_qubit_length_ns_median']:.0f} | "
                 f"{b.get('role', 'Heron reference (stored results)')} |")
    T["backends"] = "\n".join(t)
    return T


def _e1_summary(results: dict, heron: dict) -> list[str]:
    out = []
    for n in EXPS:
        for l, _ in SERIES:
            hs = [_hcomp(heron, n, l, k) for k in HERON_LABEL]
            mi, nh = _comp(results, n, l, "miami"), _comp(results, n, l, "nighthawk")
            ref = results["runs"][f"{n}|{l}"]["all_to_all_reference"]
            out.append(f"- **{n} {l}**: all-to-all {ref['depth']} depth / {ref['native_two_qubit_gates_cz']} CZ; Heron depth {min(h['compiled_depth'] for h in hs)}–{max(h['compiled_depth'] for h in hs)}, "
                       f"CZ {min(h['native_two_qubit_gates_cz'] for h in hs)}–{max(h['native_two_qubit_gates_cz'] for h in hs)}, SWAPs {min(h['swaps_inserted_by_routing'] for h in hs)}–{max(h['swaps_inserted_by_routing'] for h in hs)}; "
                       f"FakeMiami {mi['compiled_depth']} / {mi['native_two_qubit_gates_cz']} / {mi['swaps_inserted_by_routing']}; FakeNighthawk {nh['compiled_depth']} / {nh['native_two_qubit_gates_cz']} / {nh['swaps_inserted_by_routing']}.")
    return out


FINDINGS_TEXT = {  # written from the numbers of results/nighthawk_results.json and heron/results/heron_results.json
    "E1": "The one-hot circuits are the only ones whose two-qubit interaction graph is far denser than either lattice (Direct Penalty 84 distinct "
          "pairs, max degree 12; XY-QAOA 60 / 9; Choco-Q 54 / 10; Rasengan 13 / 6), so routing dominates their cost and the square lattice "
          "(max degree 4) helps all four methods: SWAPs fall by 34–49 % against the best Heron backend (Direct Penalty 89 → 45, XY-QAOA 90 → 47, "
          "Choco-Q 338 → 222, Rasengan 131 → 93), native CZ by 13–30 % and depth by 10–25 %. The routing overhead is still large: Direct Penalty needs "
          "291 CZ on Nighthawk against 168 without routing (401 on Heron). FakeMiami and FakeNighthawk give identical CZ, SWAP and physical-qubit "
          "counts (same coupling map); only the depth differs by a few layers through the calibration-dependent layout scoring. The noisy E1 feasible "
          "rates on FakeMiami are the highest of the four noisy backends for Rasengan (31.7 % vs 5.7–21.8 %), Choco-Q (7.1 % vs 0.8–3.4 %) and Direct "
          "Penalty (1.36 % vs 0.82–1.14 %), and within the Heron range for XY-QAOA (0.66 % vs 0.60–0.80 %). The method ordering is the same as on "
          "Heron (Rasengan > Choco-Q > Direct Penalty ≈ XY-QAOA). Mean distances of the valid shots stay close to the ideal values for the QAOA methods "
          "and Choco-Q; Rasengan's valid shots average 45.1 km on FakeMiami (ideal 42.1 km, Heron 46.2–48.5 km). As on Heron, the one-hot encoding "
          "remains unusable under noise for the QAOA methods (≈ 1 % feasible shots).",
    "E2": "The 4-qubit cardinality circuits need almost no routing on either lattice (0–7 SWAPs); the interaction graphs (≤ 6 pairs, max degree 3) fit "
          "a heavy-hex line as well as a square lattice. Nighthawk changes CZ counts by 0 to −5 % and depth by −11 % to +8 %; Direct Penalty and "
          "XY-QAOA are placed on 5 and 6 physical qubits (1–2 routing-only qubits) with the same or fewer SWAPs, a layout choice without CZ cost. "
          "The noisy FakeMiami results lie inside the Heron range for every method (Direct Penalty 69.5 % vs 68.0–70.3 %; XY-QAOA 86.5 % vs "
          "80.4–88.0 %; Choco-Q 91.0 % vs 88.8–93.0 %; Rasengan 94.7 % vs 93.6–96.3 %), the ordering Rasengan > Choco-Q > XY-QAOA > Direct Penalty "
          "is unchanged, and the mean distances agree with Heron within 0.1 km. For this constraint type the target architecture makes no measurable "
          "difference; the encoding does.",
    "E3": "The 4-qubit penalty / XY circuits behave like E2 (CZ unchanged at 45 / 93, SWAPs 7 → 5 and 13 → 11). The 8-qubit Choco-Q and Rasengan "
          "circuits (4 data + 4 slack qubits; interaction graphs with max degree 7) gain from the square lattice: Rasengan's SWAPs fall from 16 to 6 "
          "(−62 %), its CZ from 80 to 54 (−32 %) and its depth from 249 to 224; Choco-Q's depth falls by 12 % (390 → 342) with 15 instead of 18 SWAPs, "
          "while its CZ count is 125 against 122 on Heron (the optimiser traded a slightly higher CZ count for lower depth). The noisy FakeMiami "
          "results again sit inside the Heron range (Direct Penalty 69.0 %, XY-QAOA 73.5 %, Choco-Q 88.6 %, Rasengan 92.7 %) with the same ordering "
          "(Rasengan > Choco-Q > XY-QAOA > Direct Penalty). XY-QAOA gives the best mean distance on every noisy backend (26.4 km on FakeMiami, "
          "26.8–27.5 km on Heron; ideal 25.3 km). Slack equality under noise: Choco-Q 3739 shots (Heron 3149–3882), Rasengan 3310 shots (Heron "
          "2567–3164). The optimal shots of Choco-Q (16) and Rasengan (93) on FakeMiami are noise-induced, as on Heron (ideal: 0 and 46).",
    "across": "Whether an encoding is feasible and how the four methods rank is set by the constraint type, not by the chip: the feasible-rate "
              "ordering of the methods is the same on all four noisy backends in all three experiments (one tie on FakeTorino E1), and the "
              "encoding-specific effects (penalty QAOA ≈ 70 % feasible in E2 / E3, XY-QAOA's best distances in E3, Choco-Q / Rasengan ≈ 100 % "
              "feasibility in the ideal case) appear unchanged on Nighthawk. What the architecture changes is the cost of the encoding and, where "
              "that cost dominates, the noisy feasibility level: the square lattice cuts routing most for the large, densely connected one-hot "
              "circuits (E1: −34 to −49 % SWAPs) and for the 8-qubit slack circuits of E3, and not at all for the 4-qubit E2 circuits; "
              "correspondingly FakeMiami improves the noisy feasible rate clearly only in E1 (Rasengan 31.7 % vs ≤ 21.8 %, Choco-Q 7.1 % vs ≤ 3.4 %) "
              "while its E2 / E3 results fall inside the spread of the three Heron backends. Because FakeMiami's calibration (April 2026) differs "
              "from the Heron snapshots (February 2025), the noisy-level differences cannot be attributed to connectivity alone; the compiled "
              "resources — identical on FakeMiami and FakeNighthawk — can. The answer to the research question is therefore: constraint type "
              "decides which encoding works; target architecture decides what it costs, and the cost difference is large enough to change the "
              "noisy outcome only for the largest encoding (one-hot).",
}


def write_report(results: dict, heron: dict) -> Path:
    R, S, T = results["runs"], results["settings"], tables(results, heron)
    env, henv = results["environment"], heron["environment"]
    rc = results.get("heron_recompilation_check", {})
    L = []
    L += ["# Constraint encodings on IBM Nighthawk fake backends — findings", "",
          "Extension of the Heron evaluation (`heron/HERON_FINDINGS.md`) to two Nighthawk fake backends. The same three experiments "
          "(E1 One-Hot, E2 Cardinality, E3 Weighted Inequality), the same four methods (Direct Penalty QAOA, XY-QAOA, Choco-Q with p = 1; "
          "Rasengan with the authors' original repeated-and-pruned circuit), the same saved circuits and ideal-optimised parameters, and the same "
          "protocol: barriers removed, `generate_preset_pass_manager(optimization_level=3, seed_transpiler=12345)`, "
          f"{S['shots']} shots, `AerSimulator.from_backend(...)` with `seed_simulator=42`, no re-optimisation under noise. "
          "The builders, compile wrapper, checks and evaluation function are imported from `heron/heron_fake_backend_evaluation.py` unchanged. "
          "Research question: does constraint-encoding performance depend on both the constraint type and the target QPU architecture?", "",
          "## 1. Backends, environment, verification", "",
          "**Roles.** FakeMiami is the snapshot of the real `ibm_miami` Nighthawk device with its calibration data: compiled resources *and* "
          "noisy simulation. FakeNighthawk has the real Nighthawk coupling map and basis gates, but qiskit-ibm-runtime raises the warning "
          "\"Properties of fake_nighthawk are not intended to represent typical nighthawk error values\": it is used for compiled resources "
          "(depth, physical qubits, native CZ, SWAPs, connectivity) only, and no noisy results are reported for it. Both Nighthawk backends have "
          "the same 120-qubit square-lattice coupling map (218 couplings; max degree 4) versus the heavy-hex Heron lattices (max degree 3).", "",
          T["backends"], "",
          f"**Environment.** Nighthawk runs: Python {env['python']}, qiskit {env['qiskit']}, qiskit-aer {env['qiskit_aer']}, qiskit-ibm-runtime "
          f"{env['qiskit_ibm_runtime']} in a separate virtual environment (`{env['python_executable']}`) created on top of the base site-packages "
          f"because FakeMiami is only shipped from qiskit-ibm-runtime 0.53. The base environment (qiskit-ibm-runtime {henv['qiskit_ibm_runtime']}, "
          "used for the Heron evaluation) was not changed. The Heron snapshot files (conf/props JSON of FakeTorino, FakeFez, FakeMarrakesh) and the "
          "FakeNighthawk snapshot are byte-identical in both versions.", ""]
    checks = {
        "ideal counts reproduced with the saved circuits and parameters (12/12)": all(e["ideal_reproduction_check"] for e in R.values()),
        "compiled circuits reproduce the logical distribution exactly (max TVD "
        f"{max(c['compiled_ideal_check']['tvd_exact_compiled_vs_logical'] for e in R.values() for c in e['compiled'].values()):.1e})":
            all(c["compiled_ideal_check"]["ok"] for e in R.values() for c in e["compiled"].values()),
        "all FakeMiami physical qubits covered by the noise model": all(r["noise_check"]["physical_qubits_all_have_noise"] for e in R.values() for r in e["noisy"].values()),
        "Heron backends recompiled in this environment identical to the stored Heron compilation (36/36)": rc.get("all_identical", False),
    }
    L += ["**Verification.**"] + [f"- {k}: **{'yes' if v else 'NO'}**" for k, v in checks.items()] + [""]
    L += ["## 2. Compiled circuit resources on the Nighthawk backends", "",
          "`All-to-all` = the same circuit compiled to the native gate set (CZ, RZ, SX, X) at optimization level 3 without a coupling map, i.e. without "
          "routing; the difference to a backend compilation is the routing overhead (plus the layout-dependent part of the optimisation). "
          "`phys (routing-only)` = physical qubits touched, and in brackets those that carry no logical qubit in the initial layout (pulled in by SWAPs only). "
          "Logical depths and multi-qubit counts are NOT hardware-native numbers.", "", T["nighthawk_resources"], "",
          "![FakeMiami compiled resources](figures/FakeMiami_circuit_resources_all.png)", "",
          "![FakeNighthawk compiled resources](figures/FakeNighthawk_circuit_resources_all.png)", "",
          "## 3. Noisy simulation results on FakeMiami", "",
          f"{S['shots']} shots with the FakeMiami noise model; feasibility = original constraints of `generate_problem.py` (Choco-Q / Rasengan E3: slack bits ignored). "
          "Optimal shots are reported for completeness; for Choco-Q and Rasengan E3 an optimal shot under noise is noise-induced (the ideal circuits give 0 "
          "and 46 optimal shots) and is not a merit of the method.", "", T["miami_results"], "",
          "![FakeMiami results](figures/FakeMiami_results_all.png)", "",
          "**E3 slack equality** (Choco-Q / Rasengan expanded equality `x1 + 2x2 + 3x3 + 2x4 − s = 4` with the 4 unary slack bits):", "", T["slack_equality"], "",
          "## 4. Heron vs Nighthawk", "",
          "### 4.1 Compiled resources (connectivity effect)", "",
          "The change columns compare FakeMiami with the best (lowest) of the three Heron backends.", "", T["heron_vs_nighthawk_resources"], "",
          "![Heron vs Nighthawk resources](figures/heron_vs_nighthawk_resources.png)", "",
          "![Heron vs Nighthawk qubits](figures/heron_vs_nighthawk_qubits.png)", "",
          "### 4.2 Noisy results: Heron backends vs FakeMiami", "",
          "Feasible-shot rate (valid shots) / mean distance of the valid shots. The calibration snapshots differ (Heron: February 2025; FakeMiami: April 2026) and the "
          "noise characteristics differ (see the backend table), so differences between the rows mix architecture, calibration date and device quality.", "",
          T["heron_vs_miami_results"], "",
          "![Heron vs Nighthawk results](figures/heron_vs_nighthawk_results.png)", "",
          "## 5. Findings", "", "Resource summary per circuit (all-to-all reference; Heron range over the three backends; FakeMiami; FakeNighthawk — depth / CZ / SWAPs):", ""]
    L += _e1_summary(results, heron) + [""]
    for n in EXPS:
        if n in FINDINGS_TEXT:
            L += [f"**{n} — {PROBLEMS[n].constraint_type}.** " + FINDINGS_TEXT[n], ""]
    if "across" in FINDINGS_TEXT:
        L += ["**Across constraint types and architectures.** " + FINDINGS_TEXT["across"], ""]
    L += ["## 6. Limitations", ""] + LIMITATIONS + [""]
    REPORT.write_text("\n".join(L) + "\n")
    return REPORT


LIMITATIONS = [
    "- **Fake backends, not hardware.** Noise models are built from stored calibration snapshots (FakeMiami: `ibm_miami` 2026-04-17; Heron: 2025-02-26); "
    "no real QPU run was made. Noisy numbers are simulator estimates with one noise seed and one 5 000-shot sample.",
    "- **FakeNighthawk has no representative error data.** Its properties carry an explicit warning from qiskit-ibm-runtime, `refresh()` is not implemented "
    "(\"fake_nighthawk does not have calibration data to pull\"), and it is therefore used for compilation only. No noisy FakeNighthawk results are reported.",
    "- **Different calibration dates and devices.** The Heron vs FakeMiami comparison of noisy results mixes architecture (heavy-hex vs square lattice), "
    "calibration date and device quality; only the compiled-resource comparison (depth, CZ, SWAPs, physical qubits) isolates the connectivity effect.",
    "- **Same compilation convention as the Heron evaluation.** Barriers removed, SWAP count read from the layout/routing stage of the preset pass manager "
    "(SabreLayout / SabreSwap, seed 12345); native CZ already includes the routing overhead; one transpiler seed only.",
    "- **No re-optimisation under noise.** Ideal-optimised parameters are reused, as in the Heron task, so the noisy results show the effect of noise on the "
    "ideal-tuned circuits, not the best each method could reach with noise-aware tuning.",
    "- **Known encoding issues carried over unchanged.** Choco-Q E1 and E3 ideal circuits give 0 optimal shots; the Rasengan E3 driver does not preserve the "
    "slack-equality subspace (see the Rasengan findings); optimal shots seen under noise for these circuits are noise-induced.",
    "- **Separate software environment.** FakeMiami needs qiskit-ibm-runtime >= 0.53 (new dependency set, e.g. qiskit-mitigation); it was installed in a "
    "separate virtual environment on top of the base packages. The Heron backends were recompiled there and matched the stored Heron compilation exactly, "
    "and the Heron snapshot files are identical in both versions, so the two sets of results are directly comparable at the compilation level.",
    "- **Faulty-edge calibration entries.** The snapshots contain CZ entries with gate error 1.0 (see the backend table): FakeMiami 14 of 436, but the Heron "
    "snapshots far more (FakeTorino 322 of 600, FakeFez 112 of 704, FakeMarrakesh 162 of 704). The preset pass manager's layout scoring avoids such edges "
    "where possible, but they are part of the noise models and are one more reason why the Heron vs FakeMiami noisy comparison mixes device quality with architecture.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["E2", "E3", "E1"])
    ap.add_argument("--backends", nargs="*", default=list(BACKENDS))
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cache = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}
    results = cache if args.figures_only else run_all(args.only, args.backends, cache)
    heron = json.loads(HERON_JSON.read_text())
    complete = all(f"{n}|{l}" in results.get("runs", {}) and all(k in results["runs"][f"{n}|{l}"]["compiled"] for k in BACKENDS)
                   and "miami" in results["runs"][f"{n}|{l}"]["noisy"] for n in EXPS for l, _ in SERIES)
    if not complete:
        print("Run incomplete: no CSV / figures / report yet.")
        return
    write_csv(results, heron)
    for k in BACKENDS:
        print(fig_resources_all(results, k))
    print(fig_results_all(results, "miami"))
    print(fig_heron_vs_nighthawk_resources(results, heron))
    print(fig_heron_vs_nighthawk_qubits(results, heron))
    print(fig_heron_vs_nighthawk_results(results, heron))
    T = tables(results, heron)
    print("\nNighthawk compiled resources\n" + T["nighthawk_resources"] + "\n\nFakeMiami noisy results\n" + T["miami_results"])
    print(write_report(results, heron))
    print(f"\nSaved: {RESULTS_JSON}\n       {RESULTS_CSV}")


if __name__ == "__main__":
    main()
