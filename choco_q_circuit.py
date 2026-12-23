#!/usr/bin/env python3
"""Construct and verify the Choco-Q QAOA circuits (p = 1) for E1, E2 and E3.

Everything comes from the authors' original implementation (https://github.com/JanusQ/Choco-Q,
checked out at CHOCOQ_ROOT) applied to the project's own problem definitions:

  * model data   : LinearConstrainedBinaryOptimization  -> feasible state, objective dictionary,
                   driver vectors (null-space basis), slack handling for inequalities
  * circuit      : the same sequence as ChocoCircuit.search_circuit
                     X gates on the feasible state
                     obj_compnt(qc, gamma, obj_dct)                    cost layer  exp(-i gamma H_O)
                     commute_compnt(qc, beta, Hd_bitstr_list, anc, "constant")   driver layer, 2 ancillas
                     measure x_i -> c_{n-1-i}
  * parameters   : gamma (cost) and beta (driver) stay symbolic (qiskit Parameters)

Nothing is optimised, simulated or sampled here.  The checks are classical:
  * initial state      : X gates sit exactly on the ones of the authors' feasible state, A.x = b holds and
                         the original constraints hold
  * cost layer         : the layer is diagonal (CX / RZ only); its phase on every basis state is tracked
                         classically and compared with -gamma * objective(x) up to a global phase
                         (for E2 / E3 the full unitary is also compared with qiskit's Operator)
  * driver operations  : each driver_component is compared with exp(-i beta H_v) on its own qubits
                         (no ancilla leakage); for E2 / E3 the whole driver layer is compared with the
                         ordered product of the term exponentials
  * structure          : layer order, which qubits each layer touches, measurement mapping
Outputs: choco_q/circuits/E{n}_chocoq_circuit_p1.png            (layer overview)
         choco_q/circuits/E{n}_chocoq_circuit_p1_full.png       (every gate)
         choco_q/circuits/E{n}_chocoq_driver_term1.png          (first driver term expanded)
         choco_q/verification/choco_q_circuit_verification.json
"""
from __future__ import annotations

import importlib
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator
from scipy.linalg import expm

from choco_q_constraint_support import build_model, driver_terms, load_chocoq, verify_term_circuit
from generate_problem import NODES
from mathematical_encoding import FORMULATIONS
from xy_constraint_support import PROBLEMS

warnings.filterwarnings("ignore")   # qiskit deprecation of mcx(mode='recursion') used by the authors

CIRC_DIR = Path("choco_q/circuits")
OUT_JSON = Path("choco_q/verification/choco_q_circuit_verification.json")
P_LAYERS = 1
GAMMA_TEST, BETA_TEST = 0.37, 0.7          # numeric values used only inside the classical checks
MAX_OPERATOR_QUBITS = 12                   # full-unitary checks only below this size (E2: 6, E3: 10 qubits)


# ---------------------------------------------------------------------------------------
# 1. model data from the authors' model (no Gurobi: to_model_option() is not called because it
#    evaluates best_cost with the Gurobi optimiser; the same fields are read directly)
# ---------------------------------------------------------------------------------------
def model_data(name: str, cq) -> dict:
    m, problem = build_model(name, cq)
    n = len(m.variables)
    return {
        "model": m, "problem": problem,
        "n": n, "n_orig": problem.n_vars, "n_slack": n - problem.n_vars,
        "feasible": [int(v) for v in m.get_feasible_solution()],
        "obj_dct": m.obj_dct,                         # {degree: [(var indices, coeff), ...]}
        "hd": [np.asarray(v, float) for v in m.driver_bitstr],
        "A": np.asarray(m.lin_constr_mtx, float),
        "terms": driver_terms(m, cq),                 # (vector, qubits, pattern) with the authors' conversion
    }


# ---------------------------------------------------------------------------------------
# 2. circuit construction (same calls and order as ChocoCircuit.search_circuit, p = 1)
# ---------------------------------------------------------------------------------------
def fresh(n: int) -> QuantumCircuit:
    return QuantumCircuit(QuantumRegister(n, "x"), QuantumRegister(2, "anc"))


def build_layers(md: dict, cc, gamma: Parameter, beta: Parameter) -> dict:
    n, anc = md["n"], [md["n"], md["n"] + 1]
    init = fresh(n)
    for i in np.nonzero(md["feasible"])[0]:
        init.x(int(i))
    cost = fresh(n)
    cc.obj_compnt(cost, gamma, md["obj_dct"])
    driver = fresh(n)
    cc.commute_compnt(driver, beta, md["hd"], anc, "constant")
    per_term = []
    for v in md["hd"]:
        t = fresh(n)
        cc.commute_compnt(t, beta, [v], anc, "constant")
        per_term.append(t)
    return {"init": init, "cost": cost, "driver": driver, "per_term": per_term}


def assemble(md: dict, layers: dict, barriers: bool) -> QuantumCircuit:
    n = md["n"]
    qc = QuantumCircuit(QuantumRegister(n, "x"), QuantumRegister(2, "anc"), ClassicalRegister(n, "c"))
    qc.compose(layers["init"], inplace=True)
    if barriers:
        qc.barrier(label="feasible state")
    for _ in range(P_LAYERS):
        qc.compose(layers["cost"], inplace=True)
        if barriers:
            qc.barrier(label="cost  exp(-iγH_O)")
        qc.compose(layers["driver"], inplace=True)
        if barriers:
            qc.barrier(label="driver  exp(-iβH_D)")
    qc.measure(range(n), range(n)[::-1])                 # authors' mapping: x_i -> c_{n-1-i}
    return qc


# ---------------------------------------------------------------------------------------
# 3. metrics (logical gates as built; mcx_recursive / mcx counted as one gate; no compilation)
# ---------------------------------------------------------------------------------------
SKIP = ("barrier", "measure")


def metrics(qc: QuantumCircuit) -> dict:
    ops = {}
    arity = {"1-qubit": 0, "2-qubit": 0, "3+-qubit": 0}
    for inst in qc.data:
        name = inst.operation.name
        if name in SKIP:
            continue
        ops[name] = ops.get(name, 0) + 1
        k = len(inst.qubits)
        arity["1-qubit" if k == 1 else "2-qubit" if k == 2 else "3+-qubit"] += 1
    return {
        "depth_logical": qc.depth(lambda inst: inst.operation.name not in SKIP),
        "n_gates_logical": sum(ops.values()),
        "count_ops": dict(sorted(ops.items())),
        "by_qubit_count": arity,
    }


def touched(qc: QuantumCircuit) -> list[int]:
    return sorted({qc.find_bit(q).index for inst in qc.data if inst.operation.name not in SKIP for q in inst.qubits})


# ---------------------------------------------------------------------------------------
# 4. checks
# ---------------------------------------------------------------------------------------
def objective_values(name: str, n: int) -> np.ndarray:
    """objective(x) for every basis index of the n data qubits (bit q of the index = x_q)."""
    terms = FORMULATIONS[name].objective.terms
    dim = 2 ** n
    bits = ((np.arange(dim)[:, None] >> np.arange(n)) & 1).astype(float)
    f = np.zeros(dim)
    for idx, coeff in terms.items():
        f += coeff * np.prod(bits[:, list(idx)], axis=1) if idx else coeff
    return f


def check_cost_layer(name: str, md: dict, cost: QuantumCircuit, gamma: Parameter) -> dict:
    n = md["n"]
    qc = cost.assign_parameters({gamma: GAMMA_TEST})
    dim = 2 ** n
    bits = ((np.arange(dim)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    start = bits.copy()
    phase = np.zeros(dim)
    names = set()
    for inst in qc.data:
        nm = inst.operation.name
        names.add(nm)
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if nm == "cx":
            bits[:, qs[1]] ^= bits[:, qs[0]]
        elif nm == "rz":
            th = float(inst.operation.params[0])
            phase += -th / 2 * (1 - 2 * bits[:, qs[0]])        # RZ(th) = diag(e^{-i th/2}, e^{+i th/2})
        else:
            raise RuntimeError(f"unexpected gate in cost layer: {nm}")
    bits_restored = bool(np.array_equal(bits, start))
    f = objective_values(name, n)
    d = phase + GAMMA_TEST * f
    d = (d - d[0] + np.pi) % (2 * np.pi) - np.pi                  # must be a constant (global phase)
    rec = {
        "gates": sorted(names), "diagonal": True, "cx_ladders_restored": bits_restored,
        "gamma_test": GAMMA_TEST, "basis_states_checked": int(dim),
        "max_phase_error_vs_exp(-i gamma f(x))": float(np.max(np.abs(d))),
        "touches_qubits": touched(cost),
        "touches_only_original_variables": all(q < md["n_orig"] for q in touched(cost)),
    }
    rec["phase_ok"] = bool(rec["max_phase_error_vs_exp(-i gamma f(x))"] < 1e-9 and bits_restored)
    if n + 2 <= MAX_OPERATOR_QUBITS:                              # independent cross-check with the full unitary
        U = Operator(qc).data
        off = np.max(np.abs(U - np.diag(np.diag(U))))
        ang = np.angle(np.diag(U))[:dim]                          # ancillas = 00 block (lowest indices)
        dd = ang - phase
        dd = (dd - dd[0] + np.pi) % (2 * np.pi) - np.pi
        rec["operator_check"] = {"max_offdiagonal": float(off), "max_phase_diff_vs_tracking": float(np.max(np.abs(dd))),
                                 "ok": bool(off < 1e-9 and np.max(np.abs(dd)) < 1e-9)}
    return rec


def term_hamiltonian(n: int, qubits: list[int], pattern: list[int]) -> np.ndarray:
    dim = 2 ** n
    mask = sum(1 << q for q in qubits)
    H = np.zeros((dim, dim))
    for i in range(dim):
        b = [(i >> q) & 1 for q in qubits]
        if b == pattern or b == [1 - p for p in pattern]:
            H[i ^ mask, i] = 1.0
    return H


def check_driver(md: dict, cq, layers: dict, beta: Parameter) -> dict:
    n, anc = md["n"], [md["n"], md["n"] + 1]
    per = []
    for k, ((v, qubits, pattern), tqc) in enumerate(zip(md["terms"], layers["per_term"])):
        chk = verify_term_circuit(cq, qubits, pattern, theta=BETA_TEST)     # same driver_component, own circuit
        tm = metrics(tqc)
        per.append({
            "term": k + 1, "vector": [int(x) for x in v], "qubits": list(qubits),
            "pattern": "".join(map(str, pattern)),
            "entries_outside_{-1,0,1}": sorted({int(x) for x in v if x not in (-1, 0, 1)}),
            "touches_qubits": touched(tqc), "uses_ancilla": any(q in anc for q in touched(tqc)),
            "only_term_qubits_and_ancillas": set(touched(tqc)) <= set(qubits) | set(anc),
            "depth_logical": tm["depth_logical"], "n_gates_logical": tm["n_gates_logical"],
            "count_ops": tm["count_ops"],
            "unitary_matches_exp(-i beta H_v)": bool(chk["circuit_ok"]),
            "max_abs_error": float(chk["max_abs_error_vs_exp(-i theta H)"]), "ancilla_leak": float(chk["ancilla_leak"]),
        })
    rec = {"n_terms": len(per), "terms": per,
           "all_terms_ok": all(t["unitary_matches_exp(-i beta H_v)"] and t["only_term_qubits_and_ancillas"] for t in per),
           "layer_order": "terms applied in the authors' order (vector 1 first)"}
    if n + 2 <= MAX_OPERATOR_QUBITS:
        U = Operator(layers["driver"].assign_parameters({beta: BETA_TEST})).data
        dim = 2 ** n
        U00, leak = U[:dim, :dim], float(np.max(np.abs(U[dim:, :dim])))
        expected = np.eye(dim, dtype=complex)
        for v, qubits, pattern in md["terms"]:
            expected = expm(-1j * BETA_TEST * term_hamiltonian(n, qubits, pattern)) @ expected
        i, j = np.unravel_index(np.argmax(np.abs(expected)), expected.shape)
        ph = U00[i, j] / expected[i, j]
        err = float(np.max(np.abs(U00 - ph * expected)))
        rec["layer_unitary_check"] = {"beta_test": BETA_TEST, "max_abs_error_vs_ordered_product": err,
                                      "ancilla_leak": leak, "ok": bool(err < 1e-9 and leak < 1e-12)}
    return rec


def check_initial(md: dict, init: QuantumCircuit) -> dict:
    x = md["feasible"]
    A = md["A"]
    xg = sorted(init.find_bit(q).index for inst in init.data for q in inst.qubits if inst.operation.name == "x")
    ones = [i for i, v in enumerate(x) if v]
    orig = tuple(x[:md["n_orig"]])
    eq = bool(np.all(A[:, :-1] @ np.array(x) == A[:, -1])) if len(A) else True
    return {"feasible_state": "".join(map(str, x)), "x_gates_on_qubits": xg, "ones_of_feasible_state": ones,
            "x_gates_match_state": xg == ones, "all_gates_are_x": all(i.operation.name == "x" for i in init.data),
            "A_x_equals_b": eq, "original_constraints_satisfied": bool(md["problem"].is_feasible(orig)),
            "selection": [NODES[i + 1] for i, v in enumerate(orig) if v] if md["n_orig"] <= 4 else None,
            "value_km": float(md["problem"].evaluate(orig)[0])}


def check_structure(md: dict, layers: dict, qc: QuantumCircuit) -> dict:
    n = md["n"]
    names = [i.operation.name for i in qc.data if i.operation.name != "barrier"]
    n_init, n_cost, n_drv = len(layers["init"].data), len(layers["cost"].data), len(layers["driver"].data)
    seq_ok = (names[:n_init] == ["x"] * n_init
              and names[n_init:n_init + n_cost] == [i.operation.name for i in layers["cost"].data]
              and names[n_init + n_cost:n_init + n_cost + n_drv] == [i.operation.name for i in layers["driver"].data]
              and names[n_init + n_cost + n_drv:] == ["measure"] * n)
    meas = [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.clbits[0]).index)
            for i in qc.data if i.operation.name == "measure"]
    return {"layer_sequence": ["X on feasible state", "cost layer", "driver layer", "measure"], "sequence_ok": bool(seq_ok),
            "gates_per_layer": {"init": n_init, "cost": n_cost, "driver": n_drv, "measure": n},
            "measurement_map": {f"x{q}": f"c{c}" for q, c in meas},
            "measurement_reversed_as_authors": meas == [(q, n - 1 - q) for q in range(n)],
            "driver_terms_equal_vectors": sum(len(t.data) for t in layers["per_term"]) == n_drv,
            "ancillas_touched_by_driver": [q for q in touched(layers["driver"]) if q >= n],
            "ancillas_touched_by_cost": [q for q in touched(layers["cost"]) if q >= n]}


# ---------------------------------------------------------------------------------------
# 5. diagrams
# ---------------------------------------------------------------------------------------
def save_fig(fig, path: Path, dpi: int) -> None:
    CIRC_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_overview(name: str, md: dict, layers: dict, gamma, beta) -> Path:
    n, anc = md["n"], [md["n"], md["n"] + 1]
    qc = QuantumCircuit(QuantumRegister(n, "x"), QuantumRegister(2, "anc"), ClassicalRegister(n, "c"))
    qc.compose(layers["init"], inplace=True)
    qc.barrier(label="|feasible⟩")
    cq_ = touched(layers["cost"])
    qc.append(QuantumCircuit(len(cq_), name=f"U_C(γ)").to_instruction(label="   U_C(γ)  cost   "), cq_)
    for k, tqc in enumerate(layers["per_term"]):
        tq = touched(tqc)
        qc.append(QuantumCircuit(len(tq), name=f"U_D{k + 1}(β)").to_instruction(label=f"   U_D{k + 1}(β)   "), tq)
    qc.barrier()
    qc.measure(range(n), range(n)[::-1])
    fig = qc.draw(output="mpl", fold=-1, scale=0.9 if n <= 8 else 0.7, initial_state=True)
    fig.suptitle(f"Choco-Q circuit, {name}, p = 1 (layer overview, {n} data + 2 ancilla qubits)", y=1.02, fontsize=11)
    out = CIRC_DIR / f"{name}_chocoq_circuit_p1.png"
    save_fig(fig, out, 200)
    return out


def draw_full(name: str, md: dict, qc: QuantumCircuit) -> Path:
    n = md["n"]
    fold = 45 if n <= 4 else 70 if n <= 8 else 130
    fig = qc.draw(output="mpl", fold=fold, scale=0.7 if n <= 4 else 0.55 if n <= 8 else 0.4)
    fig.suptitle(f"Choco-Q circuit, {name}, p = 1 (all gates; parameters γ, β symbolic)", y=1.0, fontsize=11)
    out = CIRC_DIR / f"{name}_chocoq_circuit_p1_full.png"
    save_fig(fig, out, 110 if n > 8 else 150)
    return out


def draw_term(name: str, md: dict, layers: dict) -> Path:
    tqc = layers["per_term"][0]
    v, qubits, pattern = md["terms"][0]
    fig = tqc.draw(output="mpl", fold=-1, scale=0.8)
    fig.suptitle(f"{name}: driver term 1, v = {np.array(v, int).tolist()}, qubits {list(qubits)}, "
                 f"pattern {''.join(map(str, pattern))}  (authors' driver_component, mcx mode 'constant')",
                 y=1.02, fontsize=10)
    out = CIRC_DIR / f"{name}_chocoq_driver_term1.png"
    save_fig(fig, out, 180)
    return out


# ---------------------------------------------------------------------------------------
def run(name: str, cq, cc) -> dict:
    md = model_data(name, cq)
    gamma, beta = Parameter("γ"), Parameter("β")
    layers = build_layers(md, cc, gamma, beta)
    qc_plain = assemble(md, layers, barriers=False)         # exactly the authors' sequence
    qc_diagram = assemble(md, layers, barriers=True)

    rec = {
        "experiment": name, "constraint_type": md["problem"].constraint_type,
        "p_layers": P_LAYERS, "parameters": {"cost": "γ (symbolic)", "driver": "β (symbolic)"},
        "mcx_mode": "constant (2 ancillas)",
        "qubits": {"data": md["n"], "original_variables": md["n_orig"], "slack_variables": md["n_slack"],
                   "ancillas": 2, "logical_total": md["n"] + 2, "classical_bits": md["n"]},
        "initial_state": check_initial(md, layers["init"]),
        "cost_layer": {**metrics(layers["cost"]), **check_cost_layer(name, md, layers["cost"], gamma)},
        "driver_layer": {**metrics(layers["driver"]), **check_driver(md, cq, layers, beta)},
        "full_circuit": metrics(qc_plain),
        "structure": check_structure(md, layers, qc_plain),
    }
    rec["full_circuit"]["note"] = ("logical gates as built by the authors' components; mcx_recursive (2 controls = Toffoli-type) "
                                   "counted as one gate; no hardware compilation")
    rec["figures"] = {"overview": str(draw_overview(name, md, layers, gamma, beta)),
                      "full": str(draw_full(name, md, qc_diagram)),
                      "driver_term1": str(draw_term(name, md, layers))}
    issues = []
    bad = [t["term"] for t in rec["driver_layer"]["terms"] if t["entries_outside_{-1,0,1}"]]
    if bad:
        issues.append(f"driver vectors {bad} have entries outside {{-1,0,1}}; the authors' pattern rule maps them to 1, "
                      "so these terms do not preserve A.x = b (see choco_q_constraint_support.json)")
    if not any(t["uses_ancilla"] for t in rec["driver_layer"]["terms"]):
        issues.append("all driver terms act on 2 qubits (cp gates); the 2 ancillas are allocated but never used")
    if rec["driver_layer"]["by_qubit_count"]["3+-qubit"]:
        issues.append("qiskit 2.4 marks mcx(mode='recursion') as deprecated; the authors' code still uses it (warning suppressed)")
    rec["issues"] = issues
    ok = (rec["initial_state"]["x_gates_match_state"] and rec["initial_state"]["A_x_equals_b"]
          and rec["cost_layer"]["phase_ok"] and rec["driver_layer"]["all_terms_ok"] and rec["structure"]["sequence_ok"]
          and rec["cost_layer"].get("operator_check", {"ok": True})["ok"]
          and rec["driver_layer"].get("layer_unitary_check", {"ok": True})["ok"])
    rec["all_checks_passed"] = bool(ok)
    return rec


def main(argv) -> None:
    cq = load_chocoq()
    cc = importlib.import_module("chocoq.solvers.qiskit.circuit.circuit_components")
    names = argv[1:] or ["E1", "E2", "E3"]
    store = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    for name in names:
        r = run(name, cq, cc)
        store[name] = r
        q, fc, cl, dl, ini = r["qubits"], r["full_circuit"], r["cost_layer"], r["driver_layer"], r["initial_state"]
        print(f"\n=== {name} ({r['constraint_type']}) — Choco-Q circuit, p = 1 ===")
        print(f"qubits: {q['data']} data ({q['original_variables']} original + {q['slack_variables']} slack) + 2 ancillas "
              f"= {q['logical_total']} logical")
        print(f"initial state {ini['feasible_state']}  X on {ini['x_gates_on_qubits']}  A.x=b: {ini['A_x_equals_b']}  "
              f"original feasible: {ini['original_constraints_satisfied']}  ({ini['value_km']:g} km)")
        print(f"cost layer: {cl['n_gates_logical']} gates {cl['count_ops']}, depth {cl['depth_logical']}, "
              f"phase check max err {cl['max_phase_error_vs_exp(-i gamma f(x))']:.1e} -> {cl['phase_ok']}"
              + (f", operator check {cl['operator_check']['ok']}" if "operator_check" in cl else ""))
        print(f"driver layer: {dl['n_terms']} terms, {dl['n_gates_logical']} gates {dl['count_ops']}, depth {dl['depth_logical']}, "
              f"all terms match exp(-i beta H): {dl['all_terms_ok']}"
              + (f", layer unitary {dl['layer_unitary_check']['ok']}" if "layer_unitary_check" in dl else ""))
        print(f"full circuit: depth {fc['depth_logical']}, gates {fc['n_gates_logical']}, {fc['by_qubit_count']}")
        print(f"structure ok: {r['structure']['sequence_ok']}   all checks passed: {r['all_checks_passed']}")
        for s in r["issues"]:
            print(f"  issue: {s}")
        print("figures:", *r["figures"].values())
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(store, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main(sys.argv)
