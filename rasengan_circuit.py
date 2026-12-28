#!/usr/bin/env python3
"""Construct and verify the ORIGINAL Rasengan circuits for E1, E2 and E3.

The circuits are built by the authors' own class `RasenganCircuit.create_circuit`
(https://github.com/JanusQ/rasengan, checked out at RASENGAN_ROOT) exactly as RasenganSolver
would call it after its pruning step:

  * model data      : LinearConstrainedBinaryOptimization -> feasible state, null-space basis,
                      slack handling for the E3 inequality (same model class as Choco-Q)
  * driver sequence : the pruned operator list of RasenganSolver(opt_mode=[1, 1]):
                      greedy simplification -> np.tile(basis, (m, 1)) -> slice [min_id, max_id)
                      with the kept range stored in rasengan/verification/
                      rasengan_constraint_support.json (E1: V9 V1 V2 V3 V4, E2: V2 V3 V1 V2,
                      E3: V1..V7 three times)
  * circuit         : X gates on the feasible state, new_compnt (one driver_component per
                      operator, its own Parameter, mcx mode 'constant' = 2 ancillas), measure
                      x_i -> c_{n-1-i}.  There is NO cost layer: Rasengan evaluates the
                      objective classically from the measured samples.
  * compilation     : the authors' provider.transpile (hardware compilation) is replaced by the
                      identity, so the circuit is the LOGICAL circuit; no Heron compilation.

This is the original repeated-and-pruned Rasengan circuit, NOT our one-pass p = 1 adaptation
(one application of every basis vector) used for the constraint verification figures.  The
distinction is recorded in the JSON (`sequence_type`).

Nothing is optimised, simulated for performance or sampled.  The checks are classical:
  * initial state      : X gates sit exactly on the ones of the authors' feasible state, A.x = b
                         and the original constraints hold
  * driver sequence    : the operator list equals the saved pruned sequence (vector numbers,
                         qubits, patterns) and equals the authors' tile-and-slice rule
  * driver components  : every operator block of the assembled circuit is gate-for-gate the
                         authors' driver_component, and its unitary on its own qubits equals
                         exp(-i theta H_v) with the ancillas returned to |00>
  * structure          : X block + operator blocks + measurement only; one Parameter per
                         operator; no cost layer, no extra gates
  * transitions        : the state vector of the whole circuit at theta = pi/4 (the authors'
                         exploration angle) and at random angles equals the exact ordered
                         product of the transition operators; the pi/4 support equals the one
                         stored in the constraint-verification JSON

Outputs: rasengan/circuits/E{n}_rasengan_circuit.png             (operator overview)
         rasengan/circuits/E{n}_rasengan_circuit_full.png        (every gate)
         rasengan/circuits/E{n}_rasengan_driver_op1.png          (first operator expanded)
         rasengan/verification/rasengan_circuit_verification.json
         rasengan/verification/rasengan_circuit_resources.png    (resource table)
"""
from __future__ import annotations

import importlib
import json
import sys
import types
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator, Statevector
from scipy.linalg import expm

from choco_q_constraint_support import build_model
from generate_problem import NODES
from rasengan_constraint_support import OUT_JSON as SUPPORT_JSON
from rasengan_constraint_support import apply_term_exact, driver_terms, load_rasengan, term_edges

warnings.filterwarnings("ignore")   # qiskit deprecation of mcx(mode='recursion') used by the authors

CIRC_DIR = Path("rasengan/circuits")
OUT_JSON = Path("rasengan/verification/rasengan_circuit_verification.json")
TABLE_PNG = Path("rasengan/verification/rasengan_circuit_resources.png")
T_EXPLORE = np.pi / 4                      # authors' exploration angle (QtoExplorerCircuit.inference)
THETA_TEST = 0.7                           # numeric value used only inside the classical checks
SKIP = ("barrier", "measure")
MULTI_Q = ("cx", "cp", "ccx")              # same multi-qubit gate set as choco_q_simulation.py
MAX_OPERATOR_QUBITS = 12
RNG_SEED = 7


# ---------------------------------------------------------------------------------------
# 0. the authors' circuit class
# ---------------------------------------------------------------------------------------
class LogicalProvider:
    """Stands in for the authors' Provider: transpile = identity (logical circuit, no hardware
    compilation); counts are never requested here."""
    backend = None

    def transpile(self, qc):
        return qc

    def get_counts(self, qc, shots):
        raise RuntimeError("no sampling in the circuit-construction step")


def load_authors(rs):
    """RasenganCircuit, ChCircuitOption, ModelOption and the circuit components from the
    authors' package (nevergrad, used only by their SPSA optimiser, is stubbed)."""
    ng = types.ModuleType("nevergrad")
    ng.optimizers, ng.p = types.SimpleNamespace(), types.SimpleNamespace()
    sys.modules.setdefault("nevergrad", ng)
    bc = importlib.import_module("rasengan.solvers.qiskit.circuit.build_circuit")
    sys.modules["rasengan.solvers.qiskit.circuit"].QiskitCircuit = bc.QiskitCircuit
    ras = importlib.import_module("rasengan.solvers.qiskit.rasengan")
    opts = importlib.import_module("rasengan.solvers.options.circuit_option")
    cc = importlib.import_module("rasengan.solvers.qiskit.circuit.circuit_components")
    return types.SimpleNamespace(RasenganCircuit=ras.RasenganCircuit, ChCircuitOption=opts.ChCircuitOption,
                                 ModelOption=opts.ModelOption, cc=cc, hdi=rs.hdi)


# ---------------------------------------------------------------------------------------
# 1. model data + the saved pruned sequence
# ---------------------------------------------------------------------------------------
def model_data(name: str, rs) -> dict:
    m, problem = build_model(name, rs)
    n = len(m.variables)
    terms, U, Us = driver_terms(m, rs)
    sq = json.loads(SUPPORT_JSON.read_text())[name]["authors_sequence"]
    mm = len(Us)
    assert sq["n_terms"] == mm
    # RasenganSolver.__init__ after the explorer: tile m rounds, keep [min_id, max_id)
    min_id, max_id = sq["kept_range"]
    tiled = np.tile(Us, (mm, 1))
    pruned = [item for i, item in enumerate(tiled) if i >= min_id and i < max_id]
    pruned_terms = [next(k + 1 for k in range(mm) if np.array_equal(Us[k], v)) for v in pruned]
    assert pruned_terms == sq["kept_operator_terms"], (pruned_terms, sq["kept_operator_terms"])
    return {
        "model": m, "problem": problem, "n": n, "n_orig": problem.n_vars, "n_slack": n - problem.n_vars,
        "feasible": [int(v) for v in m.get_feasible_solution()],
        "A": np.asarray(m.lin_constr_mtx, float), "basis": U, "basis_simplified": Us, "terms": terms,
        "m": mm, "pruned": pruned, "pruned_terms": pruned_terms, "kept_range": [min_id, max_id],
        "saved_sequence": sq,
    }


def build_circuit(md: dict, au) -> tuple[QuantumCircuit, object]:
    """Exactly RasenganSolver -> RasenganCircuit(circuit_option, model_option).create_circuit."""
    mo = au.ModelOption(num_qubits=md["n"], feasible_state=md["feasible"], Hd_bitstr_list=md["pruned"],
                        lin_constr_mtx=md["A"].tolist())
    co = au.ChCircuitOption(provider=LogicalProvider(), num_layers=md["m"], shots=1024, mcx_mode="constant")
    rc = au.RasenganCircuit(co, mo)
    return rc.inference_circuit, rc


# ---------------------------------------------------------------------------------------
# 2. metrics (same definitions as choco_q_circuit.py / choco_q_simulation.py)
# ---------------------------------------------------------------------------------------
def metrics(qc: QuantumCircuit) -> dict:
    ops = {}
    arity = {"1-qubit": 0, "2-qubit": 0, "3+-qubit": 0}
    for inst in qc.data:
        nm = inst.operation.name
        if nm in SKIP:
            continue
        ops[nm] = ops.get(nm, 0) + 1
        k = len(inst.qubits)
        arity["1-qubit" if k == 1 else "2-qubit" if k == 2 else "3+-qubit"] += 1
    gates = dict(sorted(ops.items()))
    return {"logical_depth": qc.depth(),
            "logical_depth_gates_only": qc.depth(lambda inst: inst.operation.name not in SKIP),
            "n_gates_logical": sum(gates.values()), "count_ops": gates, "by_qubit_count": arity,
            "multi_qubit_gates": {k: v for k, v in gates.items() if k in MULTI_Q},
            "n_multi_qubit_gates": int(sum(v for k, v in gates.items() if k in MULTI_Q))}


def touched(qc: QuantumCircuit) -> list[int]:
    return sorted({qc.find_bit(q).index for inst in qc.data if inst.operation.name not in SKIP for q in inst.qubits})


# ---------------------------------------------------------------------------------------
# 3. checks
# ---------------------------------------------------------------------------------------
def split_blocks(md: dict, qc: QuantumCircuit, au) -> dict:
    """Cut the assembled circuit into: X block | one block per operator | measurement.
    The operator block lengths come from the authors' driver_component on a fresh circuit."""
    n, anc = md["n"], [md["n"], md["n"] + 1]
    data = list(qc.data)
    ones = [i for i, v in enumerate(md["feasible"]) if v]
    pos = 0
    x_block = data[pos:pos + len(ones)]
    pos += len(ones)
    blocks, refs = [], []
    for k, v in enumerate(md["pruned"]):
        qubits = np.nonzero(v)[0].tolist()
        pattern = [0 if e == -1 else 1 for e in v if e != 0]
        ref = QuantumCircuit(n + 2)
        au.hdi.driver_component(ref, qubits, anc, pattern, Parameter(f"t{k}"), "constant")
        L = len(ref.data)
        blocks.append(data[pos:pos + L])
        refs.append((ref, qubits, pattern))
        pos += L
    meas = data[pos:]
    return {"x_block": x_block, "blocks": blocks, "refs": refs, "measure": meas}


def check_initial(md: dict, x_block) -> dict:
    x, A = md["feasible"], md["A"]
    xg = sorted(md["_qc"].find_bit(q).index for inst in x_block for q in inst.qubits)
    ones = [i for i, v in enumerate(x) if v]
    orig = tuple(x[:md["n_orig"]])
    eq = bool(np.all(A[:, :-1] @ np.array(x) == A[:, -1])) if len(A) else True
    return {"feasible_state": "".join(map(str, x)), "x_gates_on_qubits": xg, "ones_of_feasible_state": ones,
            "x_gates_match_state": xg == ones, "all_gates_are_x": all(i.operation.name == "x" for i in x_block),
            "A_x_equals_b": eq, "original_constraints_satisfied": bool(md["problem"].is_feasible(orig)),
            "selection": [NODES[i + 1] for i, v in enumerate(orig) if v] if md["n_orig"] <= 4 else None,
            "value_km": float(md["problem"].evaluate(orig)[0])}


def check_sequence(md: dict) -> dict:
    sq = md["saved_sequence"]
    ops = []
    for k, (v, tno) in enumerate(zip(md["pruned"], md["pruned_terms"])):
        ops.append({"operator": k + 1, "vector_number": tno, "vector": [int(e) for e in v],
                    "qubits": np.nonzero(v)[0].tolist(), "pattern": "".join("0" if e == -1 else "1" for e in v if e != 0)})
    return {"sequence_type": "original Rasengan: m rounds of the m basis vectors, pruned to [min_id, max_id) "
                             "(RasenganSolver opt_mode=[1, 1]); NOT the one-pass p = 1 adaptation",
            "basis_vectors": md["m"], "greedy_simplification_changed_basis": not np.array_equal(md["basis"], md["basis_simplified"]),
            "kept_range": md["kept_range"], "operators": ops, "operator_vector_numbers": md["pruned_terms"],
            "matches_saved_json": md["pruned_terms"] == sq["kept_operator_terms"] and len(ops) == sq["operators_kept"],
            "authors_tile_and_slice_reproduced": True,
            "source": str(SUPPORT_JSON)}


def term_hamiltonian(n: int, qubits, pattern) -> np.ndarray:
    dim = 2 ** n
    mask = sum(1 << q for q in qubits)
    H = np.zeros((dim, dim))
    for i in range(dim):
        b = [(i >> q) & 1 for q in qubits]
        if b == pattern or b == [1 - p for p in pattern]:
            H[i ^ mask, i] = 1.0
    return H


def block_unitary_check(qc: QuantumCircuit, block, qubits, pattern, theta: float) -> dict:
    """Unitary of the operator block of the ASSEMBLED circuit (its gates, remapped onto the
    qubits it touches) against exp(-i theta H_v); ancillas must return to |00>."""
    anc_all = [qc.num_qubits - 2, qc.num_qubits - 1]
    used = sorted({qc.find_bit(q).index for inst in block for q in inst.qubits})
    k = len(qubits)
    local = {q: i for i, q in enumerate(qubits)}
    anc_local = {}
    for q in used:
        if q not in local:
            assert q in anc_all, f"operator block touches a foreign qubit {q}"
            anc_local[q] = k + len(anc_local)
    sub = QuantumCircuit(k + len(anc_local))
    params = set()
    for inst in block:
        qs = [local.get(qc.find_bit(q).index, anc_local.get(qc.find_bit(q).index)) for q in inst.qubits]
        op = inst.operation
        params |= set(op.params[0].parameters) if op.params and hasattr(op.params[0], "parameters") else set()
        sub.append(op, qs)
    if params:
        sub = sub.assign_parameters({p: theta for p in params})
    U = Operator(sub).data
    dim = 2 ** k
    U00, leak = U[:dim, :dim], float(np.max(np.abs(U[dim:, :dim]))) if U.shape[0] > dim else 0.0
    s = sum(b << i for i, b in enumerate(pattern))
    H = np.zeros((dim, dim))
    H[s, s ^ (dim - 1)] = H[s ^ (dim - 1), s] = 1.0
    ref = expm(-1j * theta * H)
    nz = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    err = float(np.max(np.abs(U00 - (U00[nz] / ref[nz]) * ref)))
    return {"touches_qubits": used, "uses_ancilla": bool(anc_local), "parameters_in_block": sorted(p.name for p in params),
            "max_abs_error_vs_exp(-i theta H_v)": err, "ancilla_leak": leak,
            "ok": bool(err < 1e-8 and leak < 1e-8 and len(params) == 1)}


def check_components(md: dict, qc: QuantumCircuit, sp: dict) -> dict:
    per = []
    for k, (block, (ref, qubits, pattern)) in enumerate(zip(sp["blocks"], sp["refs"])):
        same = len(block) == len(ref.data) and all(
            a.operation.name == b.operation.name
            and [qc.find_bit(q).index for q in a.qubits] == [ref.find_bit(q).index for q in b.qubits]
            and len(a.operation.params) == len(b.operation.params)
            for a, b in zip(block, ref.data))
        chk = block_unitary_check(qc, block, qubits, pattern, THETA_TEST)
        tm = metrics(QuantumCircuit.from_instructions(block, qubits=qc.qubits) if False else _block_qc(qc, block))
        per.append({"operator": k + 1, "vector_number": md["pruned_terms"][k], "qubits": qubits,
                    "pattern": "".join(map(str, pattern)),
                    "entries_outside_{-1,0,1}": sorted({int(e) for e in md["pruned"][k] if e not in (-1, 0, 1)}),
                    "gate_for_gate_equals_authors_driver_component": bool(same),
                    "n_gates_logical": tm["n_gates_logical"], "depth_logical": tm["logical_depth_gates_only"],
                    "count_ops": tm["count_ops"], **chk})
    return {"n_operators": len(per), "operators": per,
            "all_ok": all(p["gate_for_gate_equals_authors_driver_component"] and p["ok"] for p in per),
            "implementation": "authors' driver_component (apply_convert, decompose_phase_gate with mcx mode 'constant', "
                              "apply_reverse) via new_compnt, one Parameter per operator"}


def _block_qc(qc: QuantumCircuit, block) -> QuantumCircuit:
    sub = QuantumCircuit(qc.num_qubits)
    for inst in block:
        sub.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    return sub


def check_structure(md: dict, qc: QuantumCircuit, sp: dict, rc) -> dict:
    n = md["n"]
    names = [i.operation.name for i in qc.data]
    n_x, n_blocks = len(sp["x_block"]), sum(len(b) for b in sp["blocks"])
    seq_ok = (names[:n_x] == ["x"] * n_x
              and names[n_x + n_blocks:] == ["measure"] * n and len(names) == n_x + n_blocks + n)
    meas = [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.clbits[0]).index) for i in sp["measure"]]
    params = sorted(p.name for p in qc.parameters)
    per_block_params = [sorted({p.name for inst in b for prm in inst.operation.params
                                if hasattr(prm, "parameters") for p in prm.parameters}) for b in sp["blocks"]]
    gate_set = sorted(set(names) - set(SKIP))
    return {"layer_sequence": ["X on feasible state", f"{len(sp['blocks'])} driver operators (pruned sequence)", "measure"],
            "sequence_ok": bool(seq_ok), "no_cost_layer": bool(seq_ok),
            "gates_per_part": {"init": n_x, "driver_operators": n_blocks, "measure": n},
            "gate_set": gate_set, "unexpected_gates": sorted(set(gate_set) - {"x", "cx", "h", "cp", "ccx", "rz", "p"}),
            "n_parameters": len(params), "parameters": params, "num_params_reported_by_authors_class": rc.get_num_params(),
            "one_parameter_per_operator": all(len(p) == 1 for p in per_block_params) and len(set(sum(per_block_params, []))) == len(sp["blocks"]),
            "measurement_map": {f"x{q}": f"c{c}" for q, c in meas},
            "measurement_reversed_as_authors": meas == [(q, n - 1 - q) for q in range(n)],
            "declared_qubits": qc.num_qubits, "classical_bits": qc.num_clbits,
            "ancillas_touched": [q for q in touched(qc) if q >= n]}


def check_transitions(md: dict, qc: QuantumCircuit, sp: dict) -> dict:
    """Whole-circuit state vector (no measurement) against the exact ordered product of the
    transition operators exp(-i t_k H_{v_k}) applied to the feasible state."""
    n = md["n"]
    dim = 1 << n
    bitmat = ((np.arange(dim)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    term_list = [(v, np.nonzero(v)[0].tolist(), [0 if e == -1 else 1 for e in v if e != 0]) for v in md["pruned"]]
    edges = term_edges(term_list, bitmat)
    init_b = sum(b << i for i, b in enumerate(md["feasible"]))
    body = QuantumCircuit(qc.num_qubits)
    for inst in sp["x_block"] + sum(sp["blocks"], []):
        body.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    order = list(qc.parameters)   # qiskit sorts parameters by name; map each to its operator
    name_to_block = {}
    for k, b in enumerate(sp["blocks"]):
        for inst in b:
            for prm in inst.operation.params:
                if hasattr(prm, "parameters"):
                    for p in prm.parameters:
                        name_to_block[p.name] = k
    rng = np.random.default_rng(RNG_SEED)
    out = {}
    for label, thetas in (("pi_over_4", np.full(len(sp["blocks"]), T_EXPLORE)),
                          ("random", rng.uniform(0.1, 1.4, len(sp["blocks"])))):
        bound = body.assign_parameters({p: float(thetas[name_to_block[p.name]]) for p in order})
        psi = Statevector(bound).data
        amp = np.zeros(dim, complex)
        amp[init_b] = 1.0
        for k, pairs in enumerate(edges):
            amp = apply_term_exact(amp, pairs, float(thetas[k]))
        psi_data = psi[:dim]                                    # ancillas = |00> block (highest qubits)
        leak = float(np.sqrt(np.sum(np.abs(psi[dim:]) ** 2)))
        nz = int(np.argmax(np.abs(amp)))
        ph = psi_data[nz] / amp[nz]
        err = float(np.max(np.abs(psi_data - ph * amp)))
        support = {int(b) for b in np.nonzero(np.abs(psi_data) > 1e-9)[0]}
        out[label] = {"thetas": [float(t) for t in thetas], "max_abs_error_vs_exact_product": err,
                      "ancilla_population": leak, "support_states": len(support),
                      "ok": bool(err < 1e-8 and leak < 1e-10)}
        if label == "pi_over_4":
            saved = md["saved_sequence"]["support_after_kept_sequence_at_t_pi4"]
            valid = [b for b in support if md["problem"].is_feasible(tuple(int(t) for t in bitmat[b, :md["n_orig"]]))]
            origs_valid = {tuple(int(t) for t in bitmat[b, :md["n_orig"]]) for b in valid}
            origs_inv = {tuple(int(t) for t in bitmat[b, :md["n_orig"]]) for b in support} - origs_valid
            out[label]["support_matches_constraint_verification_json"] = bool(
                len(support) == saved["states"] and len(origs_valid) == saved["valid_assignments"]
                and len(origs_inv) == saved["invalid_assignments"])
            out[label]["valid_assignments_in_support"] = len(origs_valid)
            out[label]["invalid_assignments_in_support"] = len(origs_inv)
    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict)) and out["pi_over_4"]["support_matches_constraint_verification_json"]
    return out


# ---------------------------------------------------------------------------------------
# 4. diagrams
# ---------------------------------------------------------------------------------------
def save_fig(fig, path: Path, dpi: int) -> None:
    CIRC_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_overview(name: str, md: dict, sp: dict) -> Path:
    n = md["n"]
    qc = QuantumCircuit(QuantumRegister(n, "x"), QuantumRegister(2, "anc"), ClassicalRegister(n, "c"))
    for i in np.nonzero(md["feasible"])[0]:
        qc.x(int(i))
    qc.barrier(label="|feasible⟩")
    for k, (ref, qubits, pattern) in enumerate(sp["refs"]):
        tq = sorted({md["_qc"].find_bit(q).index for inst in sp["blocks"][k] for q in inst.qubits})
        qc.append(QuantumCircuit(len(tq), name=f"V{md['pruned_terms'][k]}").to_instruction(
            label=f"      V{md['pruned_terms'][k]}(θ{k + 1})"), tq)   # leading spaces: keep clear of wire indices
    qc.barrier()
    qc.measure(range(n), range(n)[::-1])
    K = len(sp["blocks"])
    fold = -1 if K <= 6 else 26                                   # E3: 21 operators -> 3 rows
    fig = qc.draw(output="mpl", fold=fold, scale=0.9 if n <= 8 else 0.7, initial_state=True)
    fig.suptitle(f"Rasengan circuit, {name} (original pruned sequence: {md['m']} basis vectors → {K} driver operators; "
                 f"{n} data + 2 ancilla qubits; no cost layer)", y=1.02, fontsize=11)
    out = CIRC_DIR / f"{name}_rasengan_circuit.png"
    save_fig(fig, out, 200)
    return out


def draw_full(name: str, md: dict, qc: QuantumCircuit, sp: dict) -> Path:
    n = md["n"]
    d = QuantumCircuit(QuantumRegister(n, "x"), QuantumRegister(2, "anc"), ClassicalRegister(n, "c"))
    for inst in sp["x_block"]:
        d.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    d.barrier(label="|feasible⟩")
    for k, b in enumerate(sp["blocks"]):
        for inst in b:
            d.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
        d.barrier(label=f"V{md['pruned_terms'][k]}")
    d.measure(range(n), range(n)[::-1])
    fold = 45 if n <= 4 else 70 if n <= 8 else 130
    fig = d.draw(output="mpl", fold=fold, scale=0.7 if n <= 4 else 0.55 if n <= 8 else 0.4)
    fig.suptitle(f"Rasengan circuit, {name} (all gates; one symbolic parameter per operator)", y=1.0, fontsize=11)
    out = CIRC_DIR / f"{name}_rasengan_circuit_full.png"
    save_fig(fig, out, 110 if n > 8 else 150)
    return out


def draw_op1(name: str, md: dict, qc: QuantumCircuit, sp: dict) -> Path:
    ref, qubits, pattern = sp["refs"][0]
    sub = _block_qc(qc, sp["blocks"][0])
    fig = sub.draw(output="mpl", fold=-1, scale=0.8)
    v = md["pruned"][0]
    fig.suptitle(f"{name}: driver operator 1 = V{md['pruned_terms'][0]}, v = {np.array(v, int).tolist()}, qubits {qubits}, "
                 f"pattern {''.join(map(str, pattern))}  (authors' driver_component, mcx mode 'constant')",
                 y=1.02, fontsize=10)
    out = CIRC_DIR / f"{name}_rasengan_driver_op1.png"
    save_fig(fig, out, 180)
    return out


def draw_table(rows: list[dict]) -> Path:
    cols = ["Experiment", "Declared\nqubits", "Active logical\nqubits", "Ancilla qubits\n(declared / used)",
            "Logical\ndepth", "Multi-qubit\ngates", "Total\ngates", "Driver-term applications\nafter pruning"]
    cells = [[r["experiment"], r["declared_qubits"], r["active_qubits"], f"{r['ancillas_declared']} / {r['ancillas_used']}",
              r["logical_depth"], r["multi_qubit_gates"], r["total_gates"], r["driver_term_applications"]] for r in rows]
    fig, ax = plt.subplots(figsize=(15, 2.8))
    ax.axis("off")
    widths = [0.17, 0.09, 0.11, 0.13, 0.09, 0.10, 0.08, 0.17]
    tb = ax.table(cellText=[[str(c) for c in row] for row in cells], colLabels=cols, loc="center", cellLoc="center",
                  colWidths=widths)
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1.0, 1.9)
    for (r_, c_), cell in tb.get_celld().items():
        cell.set_edgecolor("#d0d4da")
        if r_ == 0:
            cell.set_facecolor("#f0f2f5")
            cell.set_text_props(fontweight="bold")
    fig.suptitle("Rasengan circuits (original pruned sequence) — logical resources, untranspiled", fontsize=12,
                 fontweight="bold", y=0.98)
    fig.text(0.5, 0.02, "logical depth = qiskit depth incl. measurement; multi-qubit gates = cx + cp + ccx (mcx 'recursion' "
                        "with 2 controls = ccx, counted as one gate); total gates exclude measurements; same conventions as "
                        "the Choco-Q resource analysis", ha="center", fontsize=8, color="#555555")
    TABLE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(TABLE_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return TABLE_PNG


# ---------------------------------------------------------------------------------------
def run(name: str, rs, au) -> dict:
    md = model_data(name, rs)
    qc, rc = build_circuit(md, au)
    md["_qc"] = qc
    sp = split_blocks(md, qc, au)
    full = metrics(qc)
    active = touched(qc)
    rec = {
        "experiment": name, "constraint_type": md["problem"].constraint_type,
        "method": "original Rasengan (RasenganCircuit.create_circuit on the pruned operator list)",
        "sequence_type": "repeated-and-pruned (m rounds, authors' pruning); not the one-pass p = 1 adaptation",
        "parameters": f"{len(sp['blocks'])} symbolic Parameters, one per driver operator (authors' naming Hd_params[i, j])",
        "mcx_mode": "constant (2 ancillas)", "compilation": "none (logical circuit; authors' provider.transpile replaced by identity)",
        "qubits": {"data": md["n"], "original_variables": md["n_orig"], "slack_variables": md["n_slack"], "ancillas": 2,
                   "logical_total": md["n"] + 2, "active": len(active), "ancillas_active": len([q for q in active if q >= md["n"]]),
                   "classical_bits": md["n"]},
        "initial_state": check_initial(md, sp["x_block"]),
        "driver_sequence": check_sequence(md),
        "driver_components": check_components(md, qc, sp),
        "structure": check_structure(md, qc, sp, rc),
        "transitions": check_transitions(md, qc, sp),
        "full_circuit": full,
    }
    rec["full_circuit"]["note"] = ("logical gates as built by the authors' components; mcx(mode='recursion') with 2 controls "
                                   "appears as ccx and is counted as one gate; no hardware compilation; depth includes the "
                                   "measurement layer (as in choco_q_simulation.py), gates-only depth also given")
    rec["figures"] = {"overview": str(draw_overview(name, md, sp)), "full": str(draw_full(name, md, qc, sp)),
                      "driver_op1": str(draw_op1(name, md, qc, sp))}
    issues = []
    bad = sorted({p["vector_number"] for p in rec["driver_components"]["operators"] if p["entries_outside_{-1,0,1}"]})
    if bad:
        issues.append(f"basis vectors {bad} have entries outside {{-1,0,1}}; the authors' pattern rule maps them to 1, so "
                      "these operators do not preserve A.x = b (see rasengan_constraint_support.json)")
    if rec["qubits"]["ancillas_active"] == 0:
        issues.append("all operators act on 2 qubits (cp gates); the 2 ancillas are allocated but never used")
    if full["by_qubit_count"]["3+-qubit"]:
        issues.append("qiskit 2.4 marks mcx(mode='recursion') as deprecated; the authors' code still uses it (warning suppressed)")
    issues.append("RasenganSolver ignores its num_layers argument (always m rounds before pruning); the pruned length is "
                  "taken from the exact-amplitude replication of the authors' explorer in rasengan_constraint_support.json "
                  "(their DDSIM-sampled run is not reproducible here: mqt.ddsim is not installed)")
    if name == "E2":
        issues.append("at the authors' exploration angle pi/4 the kept sequence reaches 5 of 6 selections (amplitude "
                      "cancellation); 6/6 needs other parameter values")
    rec["issues"] = issues
    ok = (rec["initial_state"]["x_gates_match_state"] and rec["initial_state"]["A_x_equals_b"]
          and rec["initial_state"]["original_constraints_satisfied"] and rec["driver_sequence"]["matches_saved_json"]
          and rec["driver_components"]["all_ok"] and rec["structure"]["sequence_ok"]
          and rec["structure"]["one_parameter_per_operator"] and not rec["structure"]["unexpected_gates"]
          and rec["structure"]["measurement_reversed_as_authors"] and rec["transitions"]["all_ok"])
    rec["all_checks_passed"] = bool(ok)
    return rec


def main(argv) -> None:
    rs = load_rasengan()
    au = load_authors(rs)
    names = argv[1:] or ["E1", "E2", "E3"]
    store = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    rows = []
    for name in names:
        r = run(name, rs, au)
        store[name] = r
        q, fc, ini, ds, dc, st, tr = (r["qubits"], r["full_circuit"], r["initial_state"], r["driver_sequence"],
                                      r["driver_components"], r["structure"], r["transitions"])
        print(f"\n=== {name} ({r['constraint_type']}) — original Rasengan circuit (pruned sequence) ===")
        print(f"qubits: {q['data']} data ({q['original_variables']} original + {q['slack_variables']} slack) + 2 ancillas "
              f"= {q['logical_total']} declared, {q['active']} active ({q['ancillas_active']} ancillas used)")
        print(f"initial state {ini['feasible_state']}  X on {ini['x_gates_on_qubits']}  A.x=b: {ini['A_x_equals_b']}  "
              f"original feasible: {ini['original_constraints_satisfied']}  ({ini['value_km']:g} km)")
        print(f"driver sequence: {ds['basis_vectors']} basis vectors -> {len(ds['operators'])} operators "
              f"{' '.join('V%d' % v for v in ds['operator_vector_numbers'])}  matches JSON: {ds['matches_saved_json']}")
        print(f"driver components: gate-for-gate authors' driver_component and unitary = exp(-i theta H_v): {dc['all_ok']}")
        print(f"structure: X + operators + measure only: {st['sequence_ok']}, gate set {st['gate_set']}, "
              f"{st['n_parameters']} parameters (authors' get_num_params = {st['num_params_reported_by_authors_class']}), "
              f"one per operator: {st['one_parameter_per_operator']}, measurement reversed: {st['measurement_reversed_as_authors']}")
        print(f"transitions: pi/4 err {tr['pi_over_4']['max_abs_error_vs_exact_product']:.1e}, support "
              f"{tr['pi_over_4']['support_states']} states (matches constraint JSON: "
              f"{tr['pi_over_4']['support_matches_constraint_verification_json']}); random angles err "
              f"{tr['random']['max_abs_error_vs_exact_product']:.1e}; ancilla population {tr['pi_over_4']['ancilla_population']:.1e}")
        print(f"full circuit: depth {fc['logical_depth']} ({fc['logical_depth_gates_only']} gates only), gates {fc['n_gates_logical']} "
              f"{fc['count_ops']}, multi-qubit {fc['n_multi_qubit_gates']}")
        print(f"all checks passed: {r['all_checks_passed']}")
        for s in r["issues"]:
            print(f"  issue: {s}")
        print("figures:", *r["figures"].values())
        rows.append({"experiment": f"{name} ({r['constraint_type']})", "declared_qubits": q["logical_total"], "active_qubits": q["active"],
                     "ancillas_declared": 2, "ancillas_used": q["ancillas_active"], "logical_depth": fc["logical_depth"],
                     "multi_qubit_gates": fc["n_multi_qubit_gates"], "total_gates": fc["n_gates_logical"],
                     "driver_term_applications": len(ds["operators"])})
    if len(rows) == 3:
        store["resource_table"] = {"rows": rows, "figure": str(draw_table(rows)),
                                   "conventions": "identical to choco_q_simulation.py: logical depth = qc.depth() incl. measurement, "
                                                  "multi-qubit gates = cx + cp + ccx, total gates exclude measurement, "
                                                  "declared qubits = data + 2 ancillas, active = touched by a gate"}
        print(f"\nresource table: {TABLE_PNG}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(store, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main(sys.argv)
