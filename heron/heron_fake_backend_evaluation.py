#!/usr/bin/env python3
"""Noisy evaluation of the four constraint-encoding methods on IBM Heron fake backends.

Methods (original implementations, nothing re-optimised):
    Direct Penalty QAOA  p = 1   direct_penalty_qaoa.py          angles from direct_penalty/simulation/direct_penalty_qaoa_results.json
    XY-QAOA              p = 1   xy_qaoa.py / xy_qaoa_simulation.py   angles from xy_qaoa/simulation/xy_qaoa_results.json
    Choco-Q              p = 1   choco_q_circuit.py (authors' components)  angles from choco_q/simulation/choco_q_results.json
    Rasengan             original repeated-and-pruned circuit (authors' RasenganCircuit, NOT p = 1)
                                 angles from rasengan/simulation/rasengan_results.json (authors' optimiser settings)

Backends: FakeTorino, FakeFez, FakeMarrakesh (qiskit_ibm_runtime.fake_provider; Heron r1 / r2 snapshots).

Protocol (fixed settings of the task)
    1. rebuild every circuit and bind the saved ideal-optimised parameters; verify that the rebuilt
       logical circuit matches the saved construction JSON and that an ideal Aer run with the saved
       seed reproduces the stored ideal counts bit for bit (same circuit, same parameters)
    2. compile for each backend: generate_preset_pass_manager(optimization_level=3, backend,
       seed_transpiler=12345); barriers (visual aids of the logical builders) are removed first;
       the compiled circuit is verified to have exactly the output distribution of the logical circuit
       (noiseless statevector of the compiled circuit on its measured physical qubits, TVD < 1e-6)
    3. execute the compiled circuit on AerSimulator.from_backend(backend) (noise model + coupling map
       + basis gates of the fake backend), 5000 shots, seed_simulator=42
    4. evaluate every shot with the ORIGINAL constraints of generate_problem.py (slack bits ignored);
       for E3 the expanded slack equality A.x = b of Choco-Q / Rasengan is checked separately
    5. resources: declared / active / physical qubits, logical and compiled depth, multi-qubit gates
       before and after compilation (native CZ), SWAPs inserted by layout/routing

Outputs (heron/):
    results/heron_results.json      everything (per method x experiment x backend, plus ideal reference)
    results/heron_results.csv       flat table of the main metrics
    figures/heron_overview.png
    ../findings/comparison/heron_overview_with_ideal.png   (heron_overview.png + a row with the ideal statevector results)
    figures/{Backend}_circuit_resources_all.png, {Backend}_results_all.png   (same layout as the ideal
                                    findings/comparison/circuit_resources_all.png and ideal_results_all.png)
    HERON_FINDINGS.md               short findings report (written by write_report())

Run (from the project root):
    python heron/heron_fake_backend_evaluation.py [--only E1 E2] [--backends torino fez] [--figures-only]
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.transpiler.passes import RemoveBarriers
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeFez, FakeMarrakesh, FakeTorino

from generate_problem import DEPOT, NODES
from plot_style import C_1, C_2, C_3, C_TEXT, C_TEXT2, FS_LABEL, FS_TICK, FS_TITLE, _bar_axes, _label
from xy_constraint_support import PROBLEMS

warnings.filterwarnings("ignore")

SHOTS = 5000
SEED_SIM = 42
SEED_TRANSPILER = 12345
OPT_LEVEL = 3
OUT = ROOT / "heron"
RES_DIR, FIG_DIR = OUT / "results", OUT / "figures"
RESULTS_JSON, RESULTS_CSV = RES_DIR / "heron_results.json", RES_DIR / "heron_results.csv"
REPORT = OUT / "HERON_FINDINGS.md"

DP, XY, CQ, RS = "Direct Penalty QAOA", "XY-QAOA", "Choco-Q", "Rasengan"
C_4 = "#8e44ad"
SERIES = [(DP, C_2), (XY, C_1), (CQ, C_3), (RS, C_4)]          # orange, blue, green, purple
METHOD_NOTE = {DP: "p = 1", XY: "p = 1", CQ: "p = 1", RS: "original pruned circuit"}
BACKENDS = {"torino": FakeTorino, "fez": FakeFez, "marrakesh": FakeMarrakesh}
BACKEND_LABEL = {"torino": "FakeTorino", "fez": "FakeFez", "marrakesh": "FakeMarrakesh"}
EXPS = ("E1", "E2", "E3")
WEIGHTS = (1, 2, 3, 2)


# ---------------------------------------------------------------------------
# 1. circuits with the saved ideal parameters (+ reproduction check of the ideal counts)
# ---------------------------------------------------------------------------
class Method:
    """label, order ('little_endian' | 'authors'), n_data, n_orig, slack matrix A (or None), bound circuit,
    ideal reference block, logical stats, reproduction check result."""

    def __init__(self, label, order, n_data, n_orig, A, bound, ideal, logical, repro):
        self.label, self.order, self.n_data, self.n_orig, self.A = label, order, n_data, n_orig, A
        self.bound, self.ideal, self.logical, self.repro = bound, ideal, logical, repro


IDEAL_SHOTS = 5000      # shots of the saved ideal experiments (reproduction check)


def _ideal_counts_match(bound, stored_counts, how="direct") -> bool:
    sim = AerSimulator(seed_simulator=SEED_SIM)
    circ = bound if how == "direct" else transpile(bound, sim, optimization_level=0, seed_transpiler=0)
    return sim.run(circ, shots=IDEAL_SHOTS).result().get_counts() == stored_counts


def build_direct(name: str) -> Method:
    import direct_penalty_qaoa as dpq
    rec = json.loads(dpq.VERIFICATION_JSON.read_text())[name]
    res = json.loads((ROOT / "direct_penalty/simulation/direct_penalty_qaoa_results.json").read_text())[name]
    H, _ = dpq.load_hamiltonian(name, rec)
    qc, gamma, beta = dpq.qaoa_circuit(H)
    st = dpq.circuit_stats(qc)
    assert st["logical_depth"] == res["circuit"]["logical_depth"] and st["gates"] == res["circuit"]["gates"]
    s = res["simulation"]
    bound = qc.assign_parameters({gamma: s["gamma"], beta: s["beta"]})
    repro = _ideal_counts_match(bound, s["counts"])
    logical = {"qubits_declared": qc.num_qubits, "qubits_active": qc.num_qubits, "logical_depth": res["circuit"]["logical_depth"],
               "logical_depth_gates_only": res["circuit"]["logical_depth_gates_only"], "gates": res["circuit"]["gates"],
               "multi_qubit_gates": res["circuit"]["multi_qubit_gates"], "n_multi_qubit_gates": res["circuit"]["n_multi_qubit_gates"],
               "parameters": {"gamma": s["gamma"], "beta": s["beta"]}, "p": 1}
    return Method(DP, "little_endian", qc.num_qubits, PROBLEMS[name].n_vars, None, bound, s, logical, repro)


def build_xy(name: str) -> Method:
    import xy_qaoa_simulation as xys
    rec = json.loads(xys.VERIFICATION_JSON.read_text())[name]
    res = json.loads((ROOT / "xy_qaoa/simulation/xy_qaoa_results.json").read_text())[name]
    H, pairs, qc, gamma, beta, st = xys.build(name, rec)
    assert st["logical_depth"] == res["circuit"]["logical_depth"] and st["gates"] == res["circuit"]["gates"]
    s = res["simulation"]
    bound = qc.assign_parameters({gamma: s["gamma"], beta: s["beta"]})
    repro = _ideal_counts_match(bound, s["counts"], how="aer_decomposed")   # ideal run used transpile(bound, sim, level 0, seed 0)
    logical = {"qubits_declared": qc.num_qubits, "qubits_active": qc.num_qubits, "logical_depth": res["circuit"]["logical_depth"],
               "logical_depth_gates_only": res["circuit"]["logical_depth_gates_only"], "gates": res["circuit"]["gates"],
               "multi_qubit_gates": res["circuit"]["multi_qubit_gates"], "n_multi_qubit_gates": res["circuit"]["n_multi_qubit_gates"],
               "parameters": {"gamma": s["gamma"], "beta": s["beta"]}, "p": 1}
    return Method(XY, "little_endian", qc.num_qubits, PROBLEMS[name].n_vars, None, bound, s, logical, repro)


_CQ = {}


def build_chocoq(name: str) -> Method:
    import choco_q_simulation as cqs
    from choco_q_constraint_support import load_chocoq
    if not _CQ:
        _CQ["cq"] = load_chocoq()
        _CQ["cc"] = importlib.import_module("chocoq.solvers.qiskit.circuit.circuit_components")
    rec = json.loads(cqs.CIRCUIT_JSON.read_text())[name]
    res = json.loads((ROOT / "choco_q/simulation/choco_q_results.json").read_text())[name]
    md, qc, gamma, beta, st = cqs.build(name, _CQ["cq"], _CQ["cc"], rec)
    c = res["circuit"]
    assert st["logical_depth"] == c["logical_depth"] and st["gates"] == c["gates"]
    s = res["simulation"]
    bound = qc.assign_parameters({gamma: s["gamma"], beta: s["beta"]})
    repro = _ideal_counts_match(bound, s["counts"])
    logical = {"qubits_declared": c["n_qubits_declared"], "qubits_active": c["n_qubits_active"], "logical_depth": c["logical_depth"],
               "logical_depth_gates_only": c["logical_depth_gates_only"], "gates": c["gates"], "multi_qubit_gates": c["multi_qubit_gates"],
               "n_multi_qubit_gates": c["n_multi_qubit_gates"], "parameters": {"gamma": s["gamma"], "beta": s["beta"]}, "p": 1,
               "n_slack_qubits": c["n_slack_qubits"], "n_ancillas_declared": 2, "n_ancillas_active": c["n_ancillas_active"]}
    return Method(CQ, "authors", md["n"], md["n_orig"], md["A"], bound, s, logical, repro)


_RS = {}


def build_rasengan(name: str) -> Method:
    import rasengan_simulation as rsim
    from rasengan_constraint_support import load_rasengan
    if not _RS:
        _RS["rs"] = load_rasengan()
        _RS["au"] = rsim.load_authors(_RS["rs"])
    rec = json.loads(rsim.CIRCUIT_JSON.read_text())[name]
    res = json.loads(rsim.RESULTS.read_text())[name]
    md, qc, sp, params, name_to_block, st = rsim.build(name, _RS["rs"], _RS["au"], rec)
    c, s = res["circuit"], res["simulation"]
    assert st["logical_depth"] == c["logical_depth"] and st["gates"] == c["gates"]
    assert "NOT the one-pass p = 1" in c["sequence_type"] and s["optimisation"]["method"].startswith("authors' CobylaOptimizer")
    thetas = np.array(s["optimisation"]["optimized_parameters"])
    bound = rsim.bind(qc, params, name_to_block, thetas)
    repro = _ideal_counts_match(bound, s["counts"])
    logical = {"qubits_declared": c["n_qubits_declared"], "qubits_active": c["n_qubits_active"], "logical_depth": c["logical_depth"],
               "logical_depth_gates_only": c["logical_depth_gates_only"], "gates": c["gates"], "multi_qubit_gates": c["multi_qubit_gates"],
               "n_multi_qubit_gates": c["n_multi_qubit_gates"], "parameters": {"theta": thetas.tolist()},
               "p": None, "sequence": "original repeated-and-pruned (authors' RasenganSolver pruning), not p = 1",
               "driver_operators": c["driver_operators"], "n_slack_qubits": c["n_slack_qubits"],
               "n_ancillas_declared": 2, "n_ancillas_active": c["n_ancillas_active"]}
    return Method(RS, "authors", md["n"], md["n_orig"], md["A"], bound, s, logical, repro)


BUILDERS = {DP: build_direct, XY: build_xy, RS: build_rasengan, CQ: build_chocoq}   # run order (Choco-Q E1 is the slowest)


# ---------------------------------------------------------------------------
# 2. compilation and noise model
# ---------------------------------------------------------------------------
def backend_info(be) -> dict:
    props = be.properties()
    try:
        proc = be.configuration().processor_type
    except Exception:
        proc = None
    return {"name": be.name, "class": type(be).__name__, "num_qubits": be.num_qubits, "backend_version": be.backend_version,
            "processor": proc, "online_date": str(getattr(be, "online_date", "")), "calibration_last_update": str(props.last_update_date),
            "basis_gates": sorted(be.operation_names), "two_qubit_gate": "cz"}


def _physical_qubit_parts(compiled, logical, phys: list[int], n_orig: int | None) -> dict:
    """Split the physical qubits touched by the compiled circuit by what the compiler's initial layout put on them:
    data (measured logical qubit with index < n_orig), slack (measured, index >= n_orig), ancilla (unmeasured logical
    qubit that has a gate), routing (image of no logical qubit: pulled in only by the SWAPs of layout/routing)."""
    n_orig = logical.num_qubits if n_orig is None else n_orig
    measured = {logical.find_bit(q).index for inst in logical.data for q in inst.qubits if inst.operation.name == "measure"}
    gated = {logical.find_bit(q).index for inst in logical.data for q in inst.qubits if inst.operation.name not in ("measure", "barrier")}
    kind = {i: (("data" if i < n_orig else "slack") if i in measured else "ancilla") for i in range(logical.num_qubits)}
    v2p = {logical.find_bit(v).index: pq for v, pq in compiled.layout.initial_layout.get_virtual_bits().items() if v in logical.qubits}
    image = {pq: kind[i] for i, pq in v2p.items() if i in measured or i in gated}
    parts = {"data": 0, "slack": 0, "ancilla": 0, "routing": 0}
    for pq in phys:
        parts[image.get(pq, "routing")] += 1
    assert sum(parts.values()) == len(phys)
    return parts


def compile_for(bound, be, n_orig: int | None = None):
    pm = generate_preset_pass_manager(optimization_level=OPT_LEVEL, backend=be, seed_transpiler=SEED_TRANSPILER)
    logical = RemoveBarriers()(bound)
    t0 = time.time()
    compiled = pm.run(logical)
    t_comp = time.time() - t0
    # SWAPs inserted by layout / routing (before basis translation turns them into CZ)
    laid = pm.layout.run(pm.init.run(logical))             # SabreLayout (level 3) routes inside the layout stage
    swaps = int(laid.count_ops().get("swap", 0))
    try:
        routed = pm.routing.run(laid)
        swaps = max(swaps, int(routed.count_ops().get("swap", 0)))
    except Exception:
        pass
    ops = {k: int(v) for k, v in compiled.count_ops().items()}
    gates = {k: v for k, v in ops.items() if k not in ("barrier", "measure", "delay")}
    phys = sorted({compiled.find_bit(q).index for inst in compiled.data for q in inst.qubits if inst.operation.name != "barrier"})
    two_q = sum(v for k, v in gates.items() if k == "cz")
    assert set(gates) <= {"cz", "rz", "sx", "x"}, f"unexpected native gate: {gates}"
    stats = {"compiled_depth": compiled.depth(), "compiled_depth_gates_only": compiled.depth(lambda i: i.operation.name not in ("barrier", "measure")),
             "compiled_depth_2q_only": compiled.depth(lambda i: i.operation.name == "cz"),
             "compiled_gates": gates, "n_compiled_gates": int(sum(gates.values())), "native_two_qubit_gates_cz": int(two_q),
             "single_qubit_native_gates": int(sum(gates.values()) - two_q),
             "swaps_inserted_by_routing": swaps, "swap_two_qubit_equivalent_cz": 3 * swaps,
             "physical_qubits": phys, "n_physical_qubits": len(phys),
             "physical_qubit_parts": _physical_qubit_parts(compiled, logical, phys, n_orig), "transpile_seconds": round(t_comp, 1)}
    return compiled, stats


def add_physical_qubit_parts(results: dict, backends: list[str]) -> None:
    """Runs stored before `physical_qubit_parts` existed: recompile (same pass manager and seed -> same circuit), check
    that depth, gates, SWAPs and physical qubits are identical to the stored compilation, and add the breakdown.
    No simulation is rerun and no result changes."""
    todo = [(key, k) for key, e in results.get("runs", {}).items() for k in backends
            if k in e.get("noisy", {}) and "physical_qubit_parts" not in e["noisy"][k]["compilation"]]
    if not todo:
        return
    bes = {k: BACKENDS[k]() for k in sorted({k for _, k in todo})}
    built = {}
    for key, k in todo:
        name, label = key.split("|")
        if key not in built:
            built[key] = BUILDERS[label](name)
            assert built[key].repro, f"{key}: ideal counts not reproduced"
        m = built[key]
        _, cst = compile_for(m.bound, bes[k], m.n_orig)
        old = results["runs"][key]["noisy"][k]["compilation"]
        for f in ("compiled_depth", "compiled_gates", "swaps_inserted_by_routing", "physical_qubits"):
            assert cst[f] == old[f], f"{key} {k}: recompiled {f} differs from the stored compilation"
        old["physical_qubit_parts"] = cst["physical_qubit_parts"]
        print(f"[{key}] {BACKEND_LABEL[k]}: physical qubits {old['n_physical_qubits']} = {cst['physical_qubit_parts']}")
    RESULTS_JSON.write_text(json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))


def _measured_probabilities(circ, exact_statevector: bool) -> dict:
    """Exact output probabilities of `circ` marginalised on its measured qubits, keyed like get_counts()
    (rightmost character = classical bit 0). Works for the logical circuit (Statevector) and for the
    compiled circuit on the backend's full register (Aer statevector, idle qubits truncated)."""
    cl2q = {}
    for inst in circ.data:
        if inst.operation.name == "measure":
            cl2q[circ.find_bit(inst.clbits[0]).index] = circ.find_bit(inst.qubits[0]).index
    qubits = [cl2q[i] for i in range(len(cl2q))]
    qc = QuantumCircuit(circ.num_qubits)
    for inst in circ.data:
        if inst.operation.name not in ("measure", "barrier"):
            qc.append(inst.operation, [circ.find_bit(q).index for q in inst.qubits])
    if exact_statevector:
        return {str(k): float(v) for k, v in Statevector(qc).probabilities_dict(qargs=qubits).items()}
    qc.save_probabilities_dict(qubits=qubits)
    d = AerSimulator(method="statevector").run(qc).result().data()["probabilities"]
    return {format(int(k), f"0{len(qubits)}b"): float(v) for k, v in d.items()}


def compiled_ideal_check(compiled, bound, stored_ideal_counts: dict) -> dict:
    """Exact check that compilation preserved the circuit: output probabilities of the COMPILED circuit
    (noiseless statevector on the measured physical qubits) vs the exact probabilities of the logical
    circuit -> TVD must be ~0. A sampled 5000-shot TVD is NOT a valid check for the 16-qubit E1 circuits
    (two samples of one distribution spread over thousands of bitstrings differ by TVD ~0.3-0.4),
    so it is only reported for information."""
    p_comp = _measured_probabilities(compiled, exact_statevector=False)
    p_log = _measured_probabilities(bound, exact_statevector=True)
    tvd = 0.5 * sum(abs(p_comp.get(k, 0.0) - p_log.get(k, 0.0)) for k in set(p_comp) | set(p_log))
    n = sum(stored_ideal_counts.values())
    tvd_s = 0.5 * sum(abs(stored_ideal_counts.get(k, 0) / n - p_log.get(k, 0.0)) for k in set(stored_ideal_counts) | set(p_log))
    return {"tvd_exact_compiled_vs_logical": float(tvd), "ok": tvd < 1e-6,
            "tvd_stored_ideal_counts_vs_exact_logical_probabilities_(sampling_noise_only)": round(tvd_s, 4)}


def noise_check(sim, be, phys: list[int]) -> dict:
    nm: NoiseModel = sim.options.noise_model
    nq = set(nm.noise_qubits)
    missing = [q for q in phys if q not in nq]
    return {"noise_model_basis_gates": sorted(nm.basis_gates), "noise_instructions": sorted(nm.noise_instructions),
            "noise_qubits_total": len(nq), "physical_qubits_all_have_noise": not missing, "physical_qubits_without_noise": missing,
            "simulator_num_qubits": be.num_qubits}


# ---------------------------------------------------------------------------
# 3. evaluation (same rules as the ideal scripts)
# ---------------------------------------------------------------------------
def evaluate(m: Method, name: str, counts: dict) -> dict:
    problem, n, n_orig = PROBLEMS[name], m.n_data, m.n_orig
    classical_opt = problem.brute_force()["optimal_distance"]
    total = sum(counts.values())
    feasible = optimal = slack_eq = both = 0
    dist_sum = 0.0
    sols, best = {}, None
    for bitstr, c in counts.items():
        assert len(bitstr) == n
        x = tuple(int(ch) for ch in bitstr) if m.order == "authors" else tuple(int(ch) for ch in reversed(bitstr))
        xo = x[:n_orig]
        eq_ok = bool(np.all(np.asarray(x) @ m.A[:, :-1].T == m.A[:, -1])) if m.A is not None and len(m.A) else None
        if eq_ok:
            slack_eq += c
        if problem.is_feasible(xo):
            feasible += c
            both += c if eq_ok else 0
            d, route = problem.evaluate(xo)
            dist_sum += c * d
            optimal += c if d == classical_opt else 0
            key = "".join(map(str, xo))
            sols.setdefault(key, {"x": list(xo), "distance": d, "shots": 0, "route": [NODES[i] for i in (DEPOT, *route, DEPOT)]})
            sols[key]["shots"] += c
            if best is None or d < best:
                best = d
    r = {"shots": total, "feasible_shots": feasible, "feasible_rate": feasible / total, "invalid_shots": total - feasible,
         "optimal_shots": optimal, "optimal_rate": optimal / total,
         "mean_distance_valid_shots": (dist_sum / feasible) if feasible else None,
         "mean_distance_valid_shots_note": None if feasible else "Undefined: no feasible shots",
         "best_valid_distance": best, "classical_optimum": classical_opt, "distinct_valid_solutions": len(sols),
         "distinct_bitstrings": len(counts),
         "valid_solutions": sorted(sols.values(), key=lambda s: (s["distance"], -s["shots"])),
         "feasibility_rule": "original constraints of generate_problem.py" + (" (slack bits ignored)" if m.A is not None else "")}
    if m.A is not None and len(m.A) and n > n_orig:
        r["slack_equality"] = {"shots_slack_equality": slack_eq, "shots_original_inequality": feasible, "shots_both": both,
                               "shots_inequality_only": feasible - both, "shots_equality_only": slack_eq - both,
                               "shots_neither": total - feasible - slack_eq + both}
    return r


# ---------------------------------------------------------------------------
# 4. driver
# ---------------------------------------------------------------------------
def run_all(only, backends, cache: dict) -> dict:
    results = cache
    results.setdefault("settings", {"shots": SHOTS, "seed_simulator": SEED_SIM, "seed_transpiler": SEED_TRANSPILER,
                                    "optimization_level": OPT_LEVEL, "parameters": "ideal-optimised parameters reused, no re-optimisation under noise",
                                    "barriers": "removed before compilation (visual aids of the logical builders only)",
                                    "noise": "AerSimulator.from_backend(fake backend): noise model, coupling map and basis gates of the snapshot",
                                    "feasibility": "original constraints of generate_problem.py; E3 slack equality reported separately"})
    results.setdefault("environment", {})
    results.setdefault("backends", {})
    results.setdefault("runs", {})
    import qiskit, qiskit_aer, qiskit_ibm_runtime
    results["environment"] = {"qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__, "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
                              "python": sys.version.split()[0]}
    bes = {k: BACKENDS[k]() for k in backends}
    sims = {k: AerSimulator.from_backend(be, seed_simulator=SEED_SIM) for k, be in bes.items()}
    for k, be in bes.items():
        results["backends"][k] = backend_info(be)
    for name in only:
        for label, builder in BUILDERS.items():
            t0 = time.time()
            m = builder(name)
            print(f"[{name} / {label}] built; ideal counts reproduced with saved parameters: {m.repro}  ({time.time() - t0:.1f}s)")
            assert m.repro, f"{name} {label}: ideal counts not reproduced -> circuit/parameters differ from the saved experiment"
            key = f"{name}|{label}"
            entry = results["runs"].setdefault(key, {})
            entry["experiment"], entry["method"], entry["method_note"] = name, label, METHOD_NOTE[label]
            entry["logical"] = m.logical
            entry["ideal_reproduction_check"] = m.repro
            entry["ideal"] = {"feasible_shots": m.ideal["feasible_shots"], "feasible_rate": m.ideal["feasible_rate"],
                              "mean_distance_valid_shots": m.ideal["mean_distance_valid_shots"] if "mean_distance_valid_shots" in m.ideal
                              else evaluate(m, name, m.ideal["counts"])["mean_distance_valid_shots"],
                              "optimal_shots": m.ideal["optimal_shots"], "classical_optimum": m.ideal["classical_optimum"]}
            entry.setdefault("noisy", {})
            for k, be in bes.items():
                if k in entry["noisy"] and entry["noisy"][k].get("complete"):
                    print(f"    {BACKEND_LABEL[k]}: cached")
                    continue
                t0 = time.time()
                compiled, cst = compile_for(m.bound, be, m.n_orig)
                nchk = noise_check(sims[k], be, cst["physical_qubits"])
                assert nchk["physical_qubits_all_have_noise"], f"{key} {k}: physical qubits without noise entries {nchk['physical_qubits_without_noise']}"
                cchk = compiled_ideal_check(compiled, m.bound, m.ideal["counts"])
                assert cchk["ok"], f"{key} {k}: compiled circuit does not reproduce the logical distribution (exact TVD {cchk['tvd_exact_compiled_vs_logical']})"
                t1 = time.time()
                res = sims[k].run(compiled, shots=SHOTS).result()
                counts = res.get_counts()
                meta = res.results[0].metadata
                ev = evaluate(m, name, counts)
                entry["noisy"][k] = {"backend": BACKEND_LABEL[k], "compilation": cst, "noise_check": nchk, "compiled_ideal_check": cchk,
                                     "simulation": {"method": meta.get("method"), "num_qubits_simulated": meta.get("num_qubits"),
                                                    "seconds": round(time.time() - t1, 1), "shots": SHOTS, "seed_simulator": SEED_SIM},
                                     "results": ev, "counts": counts, "complete": True}
                mv = ev["mean_distance_valid_shots"]
                print(f"    {BACKEND_LABEL[k]}: depth {cst['compiled_depth']} (logical {m.logical['logical_depth']}), CZ {cst['native_two_qubit_gates_cz']}, "
                      f"compiled-vs-logical exact TVD {cchk['tvd_exact_compiled_vs_logical']:.1e}, "
                      f"swaps {cst['swaps_inserted_by_routing']}, phys qubits {cst['n_physical_qubits']}; feasible {ev['feasible_shots']}/{SHOTS} "
                      f"({100 * ev['feasible_rate']:.2f} %), mean valid {'%.2f km' % mv if mv is not None else 'Undefined'}, optimal {ev['optimal_shots']}  "
                      f"[{time.time() - t0:.0f}s, sim {meta.get('method')}]")
                RESULTS_JSON.write_text(json.dumps(results, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else list(o)))
    return results


def write_csv(results: dict) -> None:
    rows = []
    for key, e in results["runs"].items():
        name, label = key.split("|")
        L = e["logical"]
        rows.append({"experiment": name, "method": label, "circuit": e["method_note"], "backend": "ideal", "qubits_declared": L["qubits_declared"],
                     "qubits_active": L["qubits_active"], "physical_qubits": "", "phys_data": "", "phys_slack": "", "phys_ancilla": "", "phys_routing_only": "",
                     "logical_depth": L["logical_depth"], "compiled_depth": "",
                     "multi_qubit_gates_logical": L["n_multi_qubit_gates"], "native_cz": "", "swaps": "",
                     "feasible_shots": e["ideal"]["feasible_shots"], "feasible_rate_pct": round(100 * e["ideal"]["feasible_rate"], 2),
                     "mean_valid_distance_km": e["ideal"]["mean_distance_valid_shots"] if e["ideal"]["mean_distance_valid_shots"] is not None else "Undefined",
                     "optimal_shots": e["ideal"]["optimal_shots"]})
        for k, r in e["noisy"].items():
            c, v = r["compilation"], r["results"]
            rows.append({"experiment": name, "method": label, "circuit": e["method_note"], "backend": r["backend"], "qubits_declared": L["qubits_declared"],
                         "qubits_active": L["qubits_active"], "physical_qubits": c["n_physical_qubits"],
                         "phys_data": c["physical_qubit_parts"]["data"], "phys_slack": c["physical_qubit_parts"]["slack"],
                         "phys_ancilla": c["physical_qubit_parts"]["ancilla"], "phys_routing_only": c["physical_qubit_parts"]["routing"],
                         "logical_depth": L["logical_depth"],
                         "compiled_depth": c["compiled_depth"], "multi_qubit_gates_logical": L["n_multi_qubit_gates"],
                         "native_cz": c["native_two_qubit_gates_cz"], "swaps": c["swaps_inserted_by_routing"],
                         "feasible_shots": v["feasible_shots"], "feasible_rate_pct": round(100 * v["feasible_rate"], 2),
                         "mean_valid_distance_km": round(v["mean_distance_valid_shots"], 2) if v["mean_distance_valid_shots"] is not None else "Undefined",
                         "optimal_shots": v["optimal_shots"]})
    with RESULTS_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 5. figures
# ---------------------------------------------------------------------------
def _grouped(ax, groups, series, fmt, undefined=None, ylim_top=None, lab_fs=None):
    """groups: tick labels; series: [(label, colour, values)] with None = undefined.
    A value label that would overlap the label of the bar to its left (in points) is raised above it."""
    x = np.arange(len(groups))
    k = len(series)
    w = 0.8 / k
    top = max([v for _, _, vals in series for v in vals if v is not None] + [1])
    ylim = ylim_top or top * 1.25
    ax.set_ylim(0, ylim)
    fs = lab_fs or 7.2
    fig = ax.figure
    ppu = ax.get_position().height * fig.get_figheight() * 72 * 0.78 / ylim      # points per data unit (approx., before tight_layout)
    line = fs + 1.5
    for xi in range(len(groups)):
        prev_base, prev_txt = None, ""
        for s_, (label, colour, vals) in enumerate(series):
            off = (s_ - (k - 1) / 2) * w
            v = vals[xi]
            if v is None:
                ax.annotate("Undef.", (x[xi] + off, 0), textcoords="offset points", xytext=(0, 3), ha="center", va="bottom",
                            fontsize=fs - 0.5, color=C_TEXT2, rotation=90)
                prev_base, prev_txt = None, ""
                continue
            ax.bar(x[xi] + off, v, w * 0.92, color=colour, label=label if xi == 0 else None)
            txt = fmt(v)
            dy = 3.0
            base = v * ppu + dy
            if prev_base is not None and len(txt) + len(prev_txt) >= 6 and abs(base - prev_base) < line:
                base = prev_base + line
                dy = base - v * ppu
            ax.annotate(txt, (x[xi] + off, v), textcoords="offset points", xytext=(0, dy), ha="center", va="bottom", fontsize=fs, color=C_TEXT)
            prev_base, prev_txt = base, txt
    ax.set_xticks(x, groups)


C_SLACK = {CQ: "#8fdcc9", RS: "#c9a6dc"}      # slack-qubit tints of visualize_comparison.py (ideal figure)
H_ANC, H_ROUT = "////", "..."                  # ancilla qubits hatched (as in the ideal figure); routing-only physical qubits dotted


def _logical_parts(L: dict) -> dict:
    """Declared qubits of the logical circuit, split as in the ideal figure: data + slack + ancilla (declared)."""
    slack, anc = L.get("n_slack_qubits", 0), L.get("n_ancillas_declared", 0)
    return {"data": L["qubits_declared"] - slack - anc, "slack": slack, "ancilla": anc, "routing": 0}


def _parts_text(parts: dict, total: int) -> str:
    lines = [str(total)] + [t for t, v in ((f"{parts['slack']} slk", parts["slack"]), (f"{parts['ancilla']} anc", parts["ancilla"]),
                                           (f"+{parts['routing']} rout", parts["routing"])) if v]
    return "\n".join(lines)


def _qubit_stack(ax, xpos, w, label, colour, parts: dict, text: str, fs=7.2) -> int:
    """One stacked qubit bar: data (solid) + slack (light tint) + ancilla (hatched) + routing-only (dotted)."""
    base = 0
    for part, style in (("data", dict(color=colour)), ("slack", dict(color=C_SLACK.get(label, colour))),
                        ("ancilla", dict(facecolor="white", edgecolor=colour, hatch=H_ANC, lw=0.8)),
                        ("routing", dict(facecolor="white", edgecolor=colour, hatch=H_ROUT, lw=0.8))):
        if parts.get(part, 0):
            ax.bar(xpos, parts[part], w, bottom=base, **style)
            base += parts[part]
    ax.annotate(text, (xpos, base), textcoords="offset points", xytext=(0, 3), ha="center", va="bottom", fontsize=fs,
                color=C_TEXT, linespacing=1.15)
    return base


def _qubit_panel(ax, groups, series_parts, with_parts_text: bool, ylim_factor: float, fs=7.2) -> None:
    """series_parts: [(label, colour, [parts per group])]. Stacked bars per the ideal figure's convention; the label is
    the total, followed by the slack / ancilla / routing lines when with_parts_text."""
    x = np.arange(len(groups))
    k = len(series_parts)
    w = 0.8 / k
    top = 1
    for s_, (label, colour, plist) in enumerate(series_parts):
        off = (s_ - (k - 1) / 2) * w
        for xi, parts in enumerate(plist):
            total = sum(parts.values())
            top = max(top, total)
            _qubit_stack(ax, x[xi] + off, w * 0.92, label, colour, parts, _parts_text(parts, total) if with_parts_text else str(total), fs)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, top * ylim_factor)


def _qubit_legend_extra() -> list:
    return [Patch(color=C_SLACK[CQ], label="slack qubits (E3 inequality; light tint)"),
            Patch(facecolor="white", edgecolor=C_TEXT2, hatch=H_ANC, label="ancilla qubits (hatched)"),
            Patch(facecolor="white", edgecolor=C_TEXT2, hatch=H_ROUT, label="routing-only physical qubits (dotted; SWAPs of layout/routing)")]


def _pct(v: float) -> str:
    return f"{v:.0f}" if v >= 99.95 else f"{v:.1f}"


def _legend(fig, y=0.93, extra=()):
    handles = [Patch(color=c, label=f"{l} ({METHOD_NOTE[l]})") for l, c in SERIES] + list(extra)
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, y))


def _overview(results: dict, rows: list, title: str, path: Path) -> Path:
    """One row per entry of `rows` = (row label, getter(experiment, method) -> result block with feasible_rate and
    mean_distance_valid_shots); left: feasible-shot rate, right: mean valid distance with the classical optimum."""
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 3.9 * len(rows)), facecolor="white")
    fig.suptitle(title, fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.995)
    groups = [f"{n}\n{PROBLEMS[n].constraint_type}" for n in EXPS]
    top = 0.94 if len(rows) <= 3 else 0.955
    for row, (label, get) in enumerate(rows):
        a, b = axes[row]
        fr = [(l, c, [100 * get(n, l)["feasible_rate"] for n in EXPS]) for l, c in SERIES]
        _grouped(a, groups, fr, _pct, ylim_top=118)
        a.set_yticks(range(0, 101, 20))
        _bar_axes(a, f"{label} — feasible-shot rate (%)   ↑", "%")
        mv = [(l, c, [get(n, l)["mean_distance_valid_shots"] for n in EXPS]) for l, c in SERIES]
        _grouped(b, groups, mv, lambda v: f"{v:.1f}")
        for i, n in enumerate(EXPS):
            b.hlines(results["runs"][f"{n}|{DP}"]["ideal"]["classical_optimum"], i - 0.42, i + 0.42, colors=C_TEXT, linestyles="--", lw=1.2, zorder=3)
        _bar_axes(b, f"{label} — mean distance of valid shots (km)   ↓", "km")
    _legend(fig, top + 0.025, extra=[Line2D([], [], color=C_TEXT, ls="--", lw=1.2, label="classical optimum")])
    fig.tight_layout(rect=(0, 0.01, 1, top), h_pad=2.5, w_pad=2.5)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def _noisy_rows(results: dict, backends: list[str]) -> list:
    return [(BACKEND_LABEL[k], lambda n, l, k=k: results["runs"][f"{n}|{l}"]["noisy"][k]["results"]) for k in backends]


def fig_overview(results: dict, backends: list[str]) -> Path:
    """Feasible-shot rate and mean valid distance, all experiments; each backend is a row."""
    return _overview(results, _noisy_rows(results, backends),
                     f"E1 · E2 · E3 on IBM Heron fake backends  —  noisy results ({SHOTS} shots)", FIG_DIR / "heron_overview.png")


COMPARISON_DIR = ROOT / "findings" / "comparison"


def fig_overview_with_ideal(results: dict, backends: list[str]) -> Path:
    """heron_overview.png plus a fourth row with the ideal statevector results of the previous (noise-free) experiments,
    written next to the other comparison figures in findings/comparison/."""
    rows = _noisy_rows(results, backends) + [("Ideal statevector (no noise)", lambda n, l: results["runs"][f"{n}|{l}"]["ideal"])]
    return _overview(results, rows, f"E1 · E2 · E3  —  noisy results on IBM Heron fake backends and ideal statevector results ({SHOTS} shots)",
                     COMPARISON_DIR / "heron_overview_with_ideal.png")


def fig_resources_all_backend(results: dict, k: str) -> Path:
    """Same layout as findings/comparison/circuit_resources_all.png (2 x 2, E1 / E2 / E3 grouped, four methods),
    with the COMPILED resources of one fake backend instead of the logical ones."""
    from visualize_comparison import _grouped as _grouped_vc
    from matplotlib.ticker import MaxNLocator
    names = [f"{n}\n{PROBLEMS[n].constraint_type.replace(' ', chr(10))}" for n in EXPS]
    runs = {n: {l: results["runs"][f"{n}|{l}"]["noisy"][k]["compilation"] for l, _ in SERIES} for n in EXPS}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), facecolor="white")
    axes = axes.ravel()
    fig.suptitle(f"E1 · E2 · E3  —  circuit resources compiled for {BACKEND_LABEL[k]} (optimization level {OPT_LEVEL})",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    panels = [("Physical qubits used (compiled: data + slack + ancilla + routing-only)", None),
              ("Compiled depth (incl. measurement)", lambda c: c["compiled_depth"]),
              ("Native two-qubit gates CZ (compiled)", lambda c: c["native_two_qubit_gates_cz"]),
              ("Total native gates (compiled)", lambda c: c["n_compiled_gates"])]
    for ax, (title, get) in zip(axes, panels):
        if get is None:
            _qubit_panel(ax, names, [(label, colour, [runs[n][label]["physical_qubit_parts"] for n in EXPS]) for label, colour in SERIES],
                         with_parts_text=True, ylim_factor=1.5, fs=6.6)
        else:
            _grouped_vc(ax, names, [(label, colour, [get(runs[n][label]) for n in EXPS]) for label, colour in SERIES], lambda v: f"{int(v)}")
        _bar_axes(ax, title, "")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [Patch(color=colour, label=label) for label, colour in SERIES] + _qubit_legend_extra()
    fig.legend(handles=handles, frameon=False, fontsize=FS_TICK + 0.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955))
    sw = ";  ".join(f"{n}: " + ", ".join(f"{l.split()[0]} {runs[n][l]['swaps_inserted_by_routing']}" for l, _ in SERIES) for n in EXPS)
    fig.text(0.5, 0.012, f"SWAPs inserted by layout/routing — {sw}", ha="center", va="bottom", fontsize=8.5, color=C_TEXT2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.09, wspace=0.22, hspace=0.45)
    path = FIG_DIR / f"{BACKEND_LABEL[k]}_circuit_resources_all.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def fig_results_all_backend(results: dict, k: str) -> Path:
    """Same layout as findings/comparison/ideal_results_all.png (1 x 2, E1 / E2 / E3 grouped, four methods),
    with the NOISY results of one fake backend."""
    from visualize_comparison import _grouped as _grouped_vc
    names = [f"{n}\n{PROBLEMS[n].constraint_type}" for n in EXPS]
    runs = {n: {l: results["runs"][f"{n}|{l}"] for l, _ in SERIES} for n in EXPS}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), facecolor="white")
    fig.suptitle(f"E1 · E2 · E3  —  noisy simulation results on {BACKEND_LABEL[k]} ({SHOTS} shots, Aer with the fake-backend noise model)",
                 fontsize=FS_TITLE + 1, fontweight="bold", color=C_TEXT, y=0.985)
    panels = [("1. Feasible-Shot Rate (%)   ↑", "percentage of shots that satisfy the constraints",
               lambda e: 100 * e["noisy"][k]["results"]["feasible_rate"], lambda v: f"{round(v, 1):g}", f"feasible shots / {SHOTS} shots  (%)"),
              ("2. Expected Solution Quality (km)   ↓", "average travel distance of valid shots",
               lambda e: e["noisy"][k]["results"]["mean_distance_valid_shots"], lambda v: f"{v:.1f}", "mean distance of valid shots  (km)")]
    for ax, (title, desc, get, fmt, ylabel) in zip(axes, panels):
        _grouped_vc(ax, names, [(label, colour, [get(runs[n][label]) for n in EXPS]) for label, colour in SERIES], fmt)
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


# ---------------------------------------------------------------------------
# 6. report tables
# ---------------------------------------------------------------------------
def tables(results: dict, backends: list[str]) -> tuple[str, str]:
    r1 = ["| Exp | Method | Circuit | Qubits decl/active | Logical depth | Logical multi-q |" + "".join(f" {BACKEND_LABEL[k]} depth / CZ / SWAP / phys |" for k in backends),
          "|---|---|---|---|---|---|" + "---|" * len(backends)]
    r2 = ["| Exp | Method | Ideal feasible % | Ideal mean km |" + "".join(f" {BACKEND_LABEL[k]} feasible (shots) / mean km |" for k in backends),
          "|---|---|---|---|" + "---|" * len(backends)]
    for n in EXPS:
        for l, _ in SERIES:
            e = results["runs"].get(f"{n}|{l}")
            if not e:
                continue
            L = e["logical"]
            cells = "".join(f" {e['noisy'][k]['compilation']['compiled_depth']} / {e['noisy'][k]['compilation']['native_two_qubit_gates_cz']} / "
                            f"{e['noisy'][k]['compilation']['swaps_inserted_by_routing']} / {e['noisy'][k]['compilation']['n_physical_qubits']} |" for k in backends)
            r1.append(f"| {n} | {l} | {e['method_note']} | {L['qubits_declared']} / {L['qubits_active']} | {L['logical_depth']} | {L['n_multi_qubit_gates']} |{cells}")
            im = e["ideal"]["mean_distance_valid_shots"]
            cells = "".join(f" {100 * e['noisy'][k]['results']['feasible_rate']:.2f} % ({e['noisy'][k]['results']['feasible_shots']}) / "
                            f"{('%.2f' % e['noisy'][k]['results']['mean_distance_valid_shots']) if e['noisy'][k]['results']['mean_distance_valid_shots'] is not None else 'Undefined'} |"
                            for k in backends)
            r2.append(f"| {n} | {l} | {100 * e['ideal']['feasible_rate']:.2f} % | {('%.2f' % im) if im is not None else 'Undefined'} |{cells}")
    return "\n".join(r1), "\n".join(r2)


# ---------------------------------------------------------------------------
# 7. findings report (Markdown, generated from heron_results.json)
# ---------------------------------------------------------------------------
def _spearman(x: list[float], y: list[float]) -> float:
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _km(v) -> str:
    return "Undefined" if v is None else f"{v:.2f} km"


def write_report(results: dict, backends: list[str]) -> Path:
    R, S = results["runs"], results["settings"]
    t1, t2 = tables(results, backends)
    L = []
    L += ["# Constraint encodings on IBM Heron fake backends — findings", "",
          "Noisy evaluation of the four constraint-encoding methods (Direct Penalty QAOA, XY-QAOA, Choco-Q, Rasengan) on the "
          "IBM Heron fake backends FakeTorino, FakeFez and FakeMarrakesh. The circuits and parameters are the saved ideal "
          "experiments: nothing was re-optimised under noise. Direct Penalty QAOA, XY-QAOA and Choco-Q are the p = 1 "
          "circuits of the ideal experiments; Rasengan is the authors' original repeated-and-pruned circuit (not a p = 1 "
          "adaptation). Everything in this report is generated from `heron/results/heron_results.json` by "
          "`write_report()` in `heron/heron_fake_backend_evaluation.py`.", "",
          "## 1. Protocol", "",
          f"- shots: {S['shots']} per circuit and backend; simulator seed {S['seed_simulator']}; transpiler optimization level "
          f"{S['optimization_level']}, seed {S['seed_transpiler']}; noise model, coupling map and native gates of the fake backend "
          f"(`AerSimulator.from_backend`); native two-qubit gate CZ.",
          "- parameters: the ideal-optimised angles of every saved experiment are reused unchanged (no re-optimisation under noise).",
          "- verification before every noisy run: (i) the rebuilt logical circuit with the saved parameters reproduces the stored "
          "ideal counts exactly (same Aer seed) — `ideal_reproduction_check`; (ii) the compiled circuit has exactly the output "
          "distribution of the logical circuit (noiseless statevector on the measured physical qubits, total variation distance "
          "< 1e-6) — `compiled_ideal_check`; (iii) every physical qubit of the compiled circuit has noise entries in the noise "
          "model — `noise_check`.",
          "- feasibility of a shot = the ORIGINAL constraint of generate_problem.py (E1 one-hot, E2 cardinality, E3 weighted "
          "inequality); for Choco-Q / Rasengan on E3 the slack bits are ignored for this metric and the expanded slack equality "
          "A·x = b is reported separately (`slack_equality_shots` in the JSON).",
          "- mean distance of valid shots is reported as Undefined when no shot is feasible.", ""]
    L += ["### Backends (qiskit_ibm_runtime fake provider snapshots)", "",
          "| backend | class | qubits | backend_version | processor | calibration snapshot |", "|---|---|---|---|---|---|"]
    for k in backends:
        b = results["backends"][k]
        proc = b["processor"]
        if isinstance(proc, dict):
            proc = f"{proc.get('family', '')} r{proc.get('revision', '')}"
        L.append(f"| {b['name']} | {b['class']} | {b['num_qubits']} | {b['backend_version']} | {proc} | {b['calibration_last_update']} |")
    env = results["environment"]
    L += ["", "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()), ""]
    rep = all(e["ideal_reproduction_check"] for e in R.values())
    cmp_ok = all(r["compiled_ideal_check"]["ok"] for e in R.values() for r in e["noisy"].values())
    nz_ok = all(r["noise_check"]["physical_qubits_all_have_noise"] for e in R.values() for r in e["noisy"].values())
    L += ["### Verification outcome", "",
          f"- stored ideal counts reproduced bit for bit by the rebuilt circuits with the saved parameters: **{'all ' + str(len(R)) + ' runs' if rep else 'FAILED'}**",
          f"- compiled circuits reproduce the logical output distribution exactly (max exact TVD "
          f"{max(r['compiled_ideal_check']['tvd_exact_compiled_vs_logical'] for e in R.values() for r in e['noisy'].values()):.1e}): **{'yes' if cmp_ok else 'NO'}**",
          f"- all physical qubits covered by the noise model: **{'yes' if nz_ok else 'NO'}**", ""]
    L += ["## 2. Compiled circuit resources", "",
          "Logical values are the untranspiled circuits of the ideal experiments (`qubits decl/active` = declared / touched by a gate; "
          "`multi-q` = multi-qubit gates of the logical circuit, which are NOT hardware-native counts). Compiled values are after "
          "`generate_preset_pass_manager(optimization_level=3)` for the given backend: depth including measurement, native CZ count, "
          "SWAPs inserted by layout/routing (each SWAP becomes 3 CZ before further optimisation), physical qubits touched.", "", t1, ""]
    rout = [(n, l, BACKEND_LABEL[k], R[f"{n}|{l}"]["noisy"][k]["compilation"]["physical_qubit_parts"]) for n in EXPS for l, _ in SERIES for k in backends
            if R[f"{n}|{l}"]["noisy"][k]["compilation"]["physical_qubit_parts"]["routing"]]
    L += ["In the figures the qubit bars are stacked as in the ideal comparison figure: data (solid) + slack (light tint) + ancilla (hatched), "
          "plus a dotted part for **routing-only physical qubits** — physical qubits that carry no logical qubit in the initial layout and are "
          "touched only by the SWAPs of layout/routing (`physical_qubit_parts` in the JSON, read from the compiler's initial layout). "
          "The 2 ancilla qubits that Choco-Q / Rasengan declare are idle in E2 / E3 (no gate) and are not placed on the hardware; in E1 one "
          "ancilla is used. Routing-only qubits occur in: "
          + ("; ".join(f"{n} {l} on {b}: {p['data']} data + {p['ancilla']} ancilla + {p['routing']} routing-only = {sum(p.values())}"
                       for n, l, b, p in rout) if rout else "none") + ".", ""]
    for k in backends:
        L.append(f"![{BACKEND_LABEL[k]} compiled resources](figures/{BACKEND_LABEL[k]}_circuit_resources_all.png)")
    L += ["", "## 3. Noisy simulation results", "",
          f"Feasible-shot rate (%) with the number of valid shots in brackets, and mean distance of the valid shots (km); {S['shots']} shots each.", "", t2, ""]
    for k in backends:
        L.append(f"![{BACKEND_LABEL[k]} results](figures/{BACKEND_LABEL[k]}_results_all.png)")
    L += ["", "![overview](figures/heron_overview.png)", ""]
    # E3 slack equality
    L += ["### E3: expanded slack equality (Choco-Q, Rasengan)", "",
          "| Method | run | shots with A·x = b (slack equality) | both (equality and original inequality) | inequality only (slack wrong) | equality only | neither |",
          "|---|---|---|---|---|---|---|"]
    for l in (CQ, RS):
        e = R.get(f"E3|{l}")
        if not e:
            continue
        for k in backends:
            q = e["noisy"][k]["results"]["slack_equality"]
            L.append(f"| {l} | {BACKEND_LABEL[k]} | {q['shots_slack_equality']} ({100 * q['shots_slack_equality'] / S['shots']:.2f} %) | {q['shots_both']} | "
                     f"{q['shots_inequality_only']} | {q['shots_equality_only']} | {q['shots_neither']} |")
    for l, path in ((CQ, ROOT / "choco_q/simulation/choco_q_results.json"), (RS, ROOT / "rasengan/simulation/rasengan_results.json")):
        q = json.loads(path.read_text())["E3"]["simulation"]["slack_equality"]
        L.append(f"| {l} | ideal (saved) | {q['shots_slack_equality']} ({100 * q['shots_slack_equality'] / S['shots']:.2f} %) | {q['shots_both']} | "
                 f"{q['shots_inequality_only']} | {q['shots_equality_only']} | {q['shots_neither']} |")
    L.append("")
    # research questions
    L += ["## 4. Research questions", ""]
    L += ["### Q1 — lowest compiled depth per constraint and backend", "", "| Exp | backend | lowest compiled depth | fewest native CZ |", "|---|---|---|---|"]
    for n in EXPS:
        for k in backends:
            d = {l: R[f"{n}|{l}"]["noisy"][k]["compilation"]["compiled_depth"] for l, _ in SERIES if f"{n}|{l}" in R}
            c = {l: R[f"{n}|{l}"]["noisy"][k]["compilation"]["native_two_qubit_gates_cz"] for l, _ in SERIES if f"{n}|{l}" in R}
            bd, bc = min(d, key=d.get), min(c, key=c.get)
            L.append(f"| {n} | {BACKEND_LABEL[k]} | {bd} ({d[bd]}) | {bc} ({c[bc]}) |")
    L += ["", "### Q2 — highest feasible-shot rate under noise", "", "| Exp | backend | highest feasible rate | runner-up |", "|---|---|---|---|"]
    for n in EXPS:
        for k in backends:
            f = {l: R[f"{n}|{l}"]["noisy"][k]["results"]["feasible_rate"] for l, _ in SERIES if f"{n}|{l}" in R}
            o = sorted(f, key=f.get, reverse=True)
            L.append(f"| {n} | {BACKEND_LABEL[k]} | {o[0]} ({100 * f[o[0]]:.2f} %) | {o[1]} ({100 * f[o[1]]:.2f} %) |")
    L += ["", "### Q3 — how noise changes the mean distance of valid shots", "",
          "| Exp | Method | ideal | " + " | ".join(BACKEND_LABEL[k] for k in backends) + " | change (noisy − ideal, range) |", "|---|---|---|" + "---|" * len(backends) + "---|"]
    for n in EXPS:
        for l, _ in SERIES:
            e = R.get(f"{n}|{l}")
            if not e:
                continue
            iv = e["ideal"]["mean_distance_valid_shots"]
            nv = [e["noisy"][k]["results"]["mean_distance_valid_shots"] for k in backends]
            ch = [v - iv for v in nv if v is not None and iv is not None]
            chs = f"{min(ch):+.2f} … {max(ch):+.2f} km" if ch else "n/a"
            L.append(f"| {n} | {l} | {_km(iv)} | " + " | ".join(_km(v) for v in nv) + f" | {chs} |")
    L += ["", "### Q4 — does lower compiled depth go with better noisy performance?", "",
          "Spearman rank correlation across the four methods (per experiment and backend) between the compiled depth / native CZ count "
          "and (a) the noisy feasible-shot rate, (b) the drop of the feasible-shot rate from ideal to noisy (percentage points). "
          "A negative value in (a) and a positive value in (b) would mean 'shallower = better'.", "",
          "| Exp | backend | ρ(depth, noisy feasible) | ρ(CZ, noisy feasible) | ρ(depth, feasible-rate drop) | ρ(CZ, feasible-rate drop) |", "|---|---|---|---|---|---|"]
    for n in EXPS:
        for k in backends:
            ls = [l for l, _ in SERIES if f"{n}|{l}" in R]
            d = [R[f"{n}|{l}"]["noisy"][k]["compilation"]["compiled_depth"] for l in ls]
            c = [R[f"{n}|{l}"]["noisy"][k]["compilation"]["native_two_qubit_gates_cz"] for l in ls]
            f = [R[f"{n}|{l}"]["noisy"][k]["results"]["feasible_rate"] for l in ls]
            drop = [R[f"{n}|{l}"]["ideal"]["feasible_rate"] - R[f"{n}|{l}"]["noisy"][k]["results"]["feasible_rate"] for l in ls]
            L.append(f"| {n} | {BACKEND_LABEL[k]} | {_spearman(d, f):+.2f} | {_spearman(c, f):+.2f} | {_spearman(d, drop):+.2f} | {_spearman(c, drop):+.2f} |")
    L += ["", "Feasible-rate drop (ideal − noisy, percentage points) per method:", "",
          "| Exp | Method | ideal feasible % | " + " | ".join(f"{BACKEND_LABEL[k]} drop" for k in backends) + " | compiled depth (" + "/".join(BACKEND_LABEL[k].replace('Fake', '') for k in backends) + ") |",
          "|---|---|---|" + "---|" * len(backends) + "---|"]
    for n in EXPS:
        for l, _ in SERIES:
            e = R.get(f"{n}|{l}")
            if not e:
                continue
            L.append(f"| {n} | {l} | {100 * e['ideal']['feasible_rate']:.2f} | " + " | ".join(f"{100 * (e['ideal']['feasible_rate'] - e['noisy'][k]['results']['feasible_rate']):+.2f}" for k in backends)
                     + " | " + " / ".join(str(e["noisy"][k]["compilation"]["compiled_depth"]) for k in backends) + " |")
    L += ["", "### Q5 — most suitable encoding per constraint and QPU (both metrics)", "",
          "| Exp | backend | highest feasible rate | lowest mean valid distance | optimal shots (max) |", "|---|---|---|---|---|"]
    for n in EXPS:
        for k in backends:
            ls = [l for l, _ in SERIES if f"{n}|{l}" in R]
            f = {l: R[f"{n}|{l}"]["noisy"][k]["results"]["feasible_rate"] for l in ls}
            m = {l: R[f"{n}|{l}"]["noisy"][k]["results"]["mean_distance_valid_shots"] for l in ls if R[f"{n}|{l}"]["noisy"][k]["results"]["mean_distance_valid_shots"] is not None}
            o = {l: R[f"{n}|{l}"]["noisy"][k]["results"]["optimal_shots"] for l in ls}
            bf, bm, bo = max(f, key=f.get), min(m, key=m.get), max(o, key=o.get)
            L.append(f"| {n} | {BACKEND_LABEL[k]} | {bf} ({100 * f[bf]:.2f} %) | {bm} ({m[bm]:.2f} km) | {bo} ({o[bo]}) |")
    L += ["", "The feasible-shot rate alone does not single out one method: the method with the highest feasible rate is not the one with "
          "the lowest mean valid distance in every experiment (see table), so the two metrics have to be read together.", ""]
    L += ["## 5. Conclusions per experiment", ""]
    L += CONCLUSIONS
    L += ["", "## 6. Limitations", ""]
    L += LIMITATIONS
    REPORT.write_text("\n".join(L) + "\n")
    return REPORT


# Written from the measured numbers of heron/results/heron_results.json (run of 2026-12-29; every number below is in the
# tables above). If the JSON is regenerated with other settings, re-read these paragraphs against the new tables.
CONCLUSIONS: list[str] = [
    "**E1 — One-Hot (16 variables).** The compiled circuits are large for every method: 394–407 native CZ with ~90 SWAPs for "
    "Direct Penalty QAOA and XY-QAOA (compiled depth 494–614 on 16–17 physical qubits), 580–620 CZ for Rasengan (depth 1631–1651, "
    "17–20 qubits) and 1390–1413 CZ for Choco-Q (depth 3089–3188, 17–21 qubits). Under noise all four methods are far from usable: "
    "Direct Penalty 0.82–1.14 % feasible (ideal 2.30 %), XY-QAOA 0.60–0.80 % (ideal 1.62 %), Choco-Q 0.82–3.38 % (ideal 100 %) and "
    "Rasengan 5.70–21.80 % (ideal 100 %). The feasibility guarantee of the constraint-preserving circuits (Choco-Q, Rasengan) does not "
    "survive 600–1400 noisy CZ gates; Rasengan keeps the highest feasible rate because its compiled circuit is less than half of "
    "Choco-Q's. The mean valid distance stays in a 46–53 km band (optimum 40 km) for every method and backend and the optimal route is "
    "sampled at most 8 times in 5000 shots (Rasengan 0), so on E1 the only discriminating metric is the feasible-shot rate, and the "
    "shallowest circuits (XY-QAOA, Direct Penalty) are NOT the best under noise because their ideal feasible rate is already ≈ 2 %.",
    "",
    "**E2 — Cardinality (4 variables).** This is the constraint where the methods differ least in resources and most favourably in "
    "robustness. Rasengan compiles to the smallest circuit on all three backends (depth 39–42, 8 CZ, no SWAP), followed by Direct "
    "Penalty (66–69, 18 CZ), Choco-Q (92–95, 27 CZ) and XY-QAOA (215–218, 66 CZ). The noisy feasible rates follow the same order: "
    "Rasengan 93.6–96.3 %, Choco-Q 88.8–93.0 %, XY-QAOA 80.4–88.0 % (all 100 % ideal), Direct Penalty 68.0–70.3 % (73.3 % ideal). "
    "Noise changes the mean valid distance by at most 0.6 km: Choco-Q and Rasengan stay at ≈ 24 km, XY-QAOA at 25.7–26.0 km and Direct "
    "Penalty at ≈ 31 km (optimum 22 km). XY-QAOA still returns the optimum most often (2156–2452 shots; Choco-Q 576–642, Direct "
    "Penalty 557–610, Rasengan 454–472). Most suitable on every backend: Rasengan or Choco-Q when both metrics are weighted equally, "
    "XY-QAOA when the number of optimal samples matters more than the feasible rate.",
    "",
    "**E3 — Weighted inequality with slack (4 original variables, 8 data qubits for Choco-Q / Rasengan).** Direct Penalty QAOA compiles "
    "to the shallowest circuit (depth 156–159, 45 CZ, 4 physical qubits), then Rasengan (249–293, 80–96 CZ, 8 qubits), XY-QAOA "
    "(317–323, 93–95 CZ, 4 qubits) and Choco-Q (390–391, 122 CZ, 8 qubits). The drop of the feasible rate from ideal to noisy follows "
    "the compiled depth exactly (Spearman +1.00 on every backend): Direct Penalty −0.7 … −2.2 pp, XY-QAOA −5.3 … −8.1 pp, Rasengan "
    "−3.9 … −7.8 pp, Choco-Q −11.1 … −20.2 pp. The absolute ranking under noise is Rasengan 89.9–93.7 % > Choco-Q 79.8–88.9 % > XY-QAOA "
    "71.3–74.1 % > Direct Penalty 68.1–69.5 %, but the mean valid distance ranks the other way round: XY-QAOA 26.8–27.5 km (ideal 25.3), "
    "Choco-Q 29.1–29.8 km (ideal 28.0), Direct Penalty ≈ 34 km, Rasengan 38.4–38.9 km (ideal 39.2, optimum 22 km). Rasengan's high "
    "feasible rate therefore comes with routes ≈ 17 km above the optimum, a consequence of its driver leaking out of the slack subspace "
    "already in the ideal run. The expanded slack equality is kept by 63–78 % of the Choco-Q shots (100 % ideal) and 51–63 % of the "
    "Rasengan shots (83.8 % ideal). The optimal 22 km route appears in the noisy Choco-Q (25–49 shots) and Rasengan (111–200 shots) "
    "samples more often than in their ideal runs (0 and 46): these are noise-induced bit flips landing on a feasible state, not an "
    "improvement of the encodings, and must not be read as such. Most suitable on every backend: XY-QAOA for solution quality, "
    "Rasengan or Choco-Q for feasibility; no single encoding wins on both metrics.",
    "",
    "**Across backends.** FakeTorino (Heron r1 snapshot) gives the lowest feasible rate in 11 of the 12 method × experiment "
    "combinations (exception: E3 Direct Penalty, where the three backends lie within 1.5 pp) and FakeMarrakesh (Heron r2) the highest in "
    "10 of 12 (exceptions: XY-QAOA E1 and Rasengan E1, where the FakeFez layout is better — for Rasengan E1 FakeFez uses 17 physical "
    "qubits and 580 CZ against 20 qubits and 620 CZ on FakeTorino). The ranking of the four methods is the same on all three backends "
    "in every experiment (one tie: Direct Penalty and Choco-Q both 41 valid shots on FakeTorino E1).",
    "",
    "**Depth vs noisy performance (Q4).** Within one experiment the loss of feasibility caused by noise grows monotonically with the "
    "compiled depth (Spearman +1.00 between depth and the feasible-rate drop in E1 and E3, +0.80 in E2, on every backend). The absolute "
    "noisy feasible rate, however, is not ordered by depth: in E1 the correlation is even positive (+0.80), because the deepest circuits "
    "(Choco-Q, Rasengan) start from 100 % ideal feasibility while the shallow QAOA circuits start from ≈ 2 %. Lower compiled depth is a "
    "necessary condition for keeping feasibility under noise, not a sufficient one for good noisy performance.",
]
LIMITATIONS: list[str] = [
    "- **Fake backends, not hardware.** FakeTorino / FakeFez / FakeMarrakesh are calibration snapshots (dates in Section 1) with the "
    "Aer noise model built from them (gate errors, readout errors, T1/T2 relaxation). Real-device results drift with calibration and "
    "include effects the model does not contain (crosstalk, leakage, drift during a job). No real QPU job was run.",
    "- **No re-optimisation under noise.** The ideal-optimised parameters are reused; a noise-aware optimisation could change the ranking "
    "of the methods. This is by design of the task (same circuits as the ideal experiments).",
    "- **Different circuit families.** Direct Penalty QAOA, XY-QAOA and Choco-Q are p = 1 circuits; Rasengan is the authors' repeated-and-pruned "
    "mixer-only circuit with its own classical loop. Depth and gate counts are therefore not 'same algorithm, different encoding' comparisons.",
    "- **Known encoding issues carry over unchanged.** The Rasengan E3 driver leaks out of the slack-equality subspace (see "
    "`rasengan/verification/rasengan_constraint_support.json`), and Choco-Q E1 / E3 and Rasengan E1 reach 100 % ideal feasibility but "
    "never sample the optimum (0 optimal shots in the ideal runs); noise is added on top of these ideal behaviours.",
    "- **Compiled-circuit check.** The equivalence of the compiled and the logical circuit is verified on exact output probabilities "
    "(noiseless statevector of the compiled circuit on its measured physical qubits). A first attempt compared two 5 000-shot samples; "
    "that is not a valid check for the 16-qubit E1 circuits (TVD ≈ 0.36 between the stored ideal sample and the exact distribution) and "
    "was replaced before the final run; all E2/E3 numbers of the first attempt were reproduced identically.",
    "- **Compilation convention.** Barriers of the logical builders are removed before compilation (they would block optimisation level 3). "
    "The SWAP count is read from the layout/routing stage of the preset pass manager (SabreLayout / SabreSwap); after basis translation and "
    "optimisation the SWAPs are absorbed into the CZ count, so 'native CZ' already includes routing overhead. Logical depths and "
    "logical multi-qubit gate counts are NOT hardware-native numbers.",
    "- **XY-QAOA ideal run convention.** The XY-QAOA ideal experiment decomposed the XY mixer with `transpile(optimization_level=0)` before "
    "simulation; the same decomposed circuit is the logical input here, so the reproduction check holds, but its logical depth counts that decomposition.",
    "- **Simulation cost.** Aer selects density_matrix for the 4- and 8-qubit circuits and statevector trajectories for the 16–21-qubit E1 circuits; "
    "the E1 Choco-Q circuit (≈3 000 compiled gates on 21 physical qubits) dominates the runtime. Results are seeded and reproducible but a different "
    "simulator seed changes the counts by sampling noise (TVD of a 5 000-shot sample vs the exact distribution: see "
    "`tvd_stored_ideal_counts_vs_exact_logical_probabilities` in the JSON).",
    "- **Single parameter set, single seed.** One optimised parameter set per method (from the ideal experiments), one noisy sample of 5 000 shots per backend; "
    "no error bars across optimisation restarts or noise seeds.",
    "- **Software.** mqt.ddsim, nevergrad and gurobipy are not installed and are stubbed for the authors' Rasengan / Choco-Q imports (not used by these circuits).",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(EXPS))
    ap.add_argument("--backends", nargs="*", default=list(BACKENDS))
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--shots", type=int, default=None, help="override for smoke tests only; results are then written to a scratch JSON")
    args = ap.parse_args()
    global SHOTS, RESULTS_JSON, RESULTS_CSV
    if args.shots:
        SHOTS = args.shots
        RESULTS_JSON = RES_DIR / f"smoke_{args.shots}.json"
        RESULTS_CSV = RES_DIR / f"smoke_{args.shots}.csv"
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cache = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}
    results = cache if args.figures_only else run_all(args.only, args.backends, cache)
    add_physical_qubit_parts(results, args.backends)
    write_csv(results)
    if all(f"{n}|{l}" in results["runs"] for n in EXPS for l, _ in SERIES):
        print(fig_overview(results, args.backends))
        print(fig_overview_with_ideal(results, args.backends))
        for k in args.backends:
            print(fig_resources_all_backend(results, k))
            print(fig_results_all_backend(results, k))
    t1, t2 = tables(results, args.backends)
    print("\nCompiled circuit resources\n" + t1 + "\n\nNoisy simulation results\n" + t2)
    if not args.shots and all(f"{n}|{l}" in results["runs"] for n in EXPS for l, _ in SERIES):
        print(write_report(results, args.backends))
    print(f"\nSaved: {RESULTS_JSON}\n       {RESULTS_CSV}")


if __name__ == "__main__":
    main()
