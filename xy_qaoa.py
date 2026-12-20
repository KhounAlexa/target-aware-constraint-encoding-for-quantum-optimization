"""XY-QAOA circuits (p = 1) for E1, E2 and E3 — construction and verification only.

Builds on the constraint-support verification of `xy_constraint_support.py`
(xy_qaoa/verification/xy_constraint_support.json) and uses the objectives of
`mathematical_encoding.py` unchanged.  No penalty, no QUBO, no extra qubits.

Per experiment (mixer / initial state exactly as verified before)
    E1  16 qubits   |W_4>^(x4)  product of four W states (one per destination row)
                    row-wise XY mixer: complete graph inside each row, 4 x 6 = 24 pairs
                    conserved quantity: the Hamming weight of every row   (PARTIAL support)
    E2   4 qubits   |D(4,2)>  Dicke state over the 6 valid selections
                    complete XY mixer, 6 pairs; conserved: Hamming weight   (SUPPORTED)
    E3   4 qubits   |D(4,2)>, complete XY mixer, 6 pairs; conserved: Hamming weight
                    (PARTIAL: 4 of the 6 initial states are valid, 5 valid states unreachable)

Circuit  (p = 1)
    1. initial state   deterministic Dicke preparation of Baertschi & Eidenbenz (2019),
                       |0^(n-k) 1^k> -> SCS_{n,k} ... SCS_{k+1,k} SCS_{k,k-1} ... SCS_{2,1}
                       built from X, CX, CRY, CCRY  (W state = Dicke(4,1))
    2. cost layer      U_C(gamma) = exp(-i gamma H_C),  H_C = objective with x_i = (I - Z_i)/2
                       Z -> RZ, ZZ -> RZZ, Z^k (k >= 3, E3 only) -> CNOT ladder + RZ + ladder^-1
    3. mixer layer     U_M(beta) = prod_{(i,j) in pairs} exp(-i beta (X_i X_j + Y_i Y_j)/2)
                       one XXPlusYY(2 beta) gate per pair
    4. measurement

Mixer implementation — product formula, documented
    exp(-i beta H_M) with H_M = sum_pairs (XX+YY)/2 is NOT a product of pair
    exponentials (pair terms sharing a qubit do not commute).  The circuit implements
    the first-order product formula  U_M^prod = prod_pairs exp(-i beta (XX+YY)_ij/2),
    each factor exact (standard gate-level XY mixer, Hadfield et al. 2019).  Every
    factor conserves the Hamming weight of the qubits it acts on, so the product
    conserves the same quantity as H_M: the feasibility-sector guarantee is exact even
    though U_M^prod != exp(-i beta H_M).  The deviation is measured and reported.
    For E1 the mixer is a tensor product of four independent 4-qubit row mixers, so
    the unitary checks are done on one row block (identical for all rows); the full
    16-qubit behaviour is checked on statevectors.

Verification (numerical, exact statevectors / unitaries)
    1. initial state support = the verified initial support (256 / 6 / 6 states),
       uniform probabilities, fidelity with the exact Dicke / W-product vector
    2. <z|H_C|z> = f(x) for all basis states;  U_C phases = exp(-i gamma f(x))
    3. U_M^prod(beta) block-diagonal in the conserved quantity for several beta
    4. full circuit at representative (gamma, beta): zero probability outside the
       initial sector; probability on valid states and on the optimum reported
    5. qubit count, p = 1, gate counts, LOGICAL depth (no transpilation)

Outputs
    xy_qaoa/circuits/E{1,2,3}_xy_qaoa_circuit.png
    xy_qaoa/verification/xy_qaoa_circuit_verification.json

Run:
    python xy_qaoa.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import RYGate, XXPlusYYGate
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from scipy.linalg import expm

from direct_penalty_hamiltonian import CostHamiltonian, polynomial_to_hamiltonian
from direct_penalty_qaoa import _apply_z_term
from mathematical_encoding import FORMULATIONS
from xy_constraint_support import N, PROBLEMS, bits, build_mixer, initial_support, state_label

SUPPORT_JSON = Path("xy_qaoa/verification/xy_constraint_support.json")
BETAS = [0.3, 0.7, 1.1, np.pi / 4, 1.9, 2.6]

CONFIG = {
    "E1": {"n": 16, "init": "product of four W states |W_4>^(x4) = Dicke(4,1) per row",
           "init_label": "|W_4>^(x4)", "sector": "Hamming weight of every row (4-tuple)",
           "support_text": "all 256 row-one-hot states", "fold": 62},
    "E2": {"n": 4, "init": "Dicke state |D(4,2)>", "init_label": "Dicke |D(4,2)>",
           "sector": "Hamming weight", "support_text": "the 6 weight-2 states (= all valid selections)",
           "fold": 19},
    "E3": {"n": 4, "init": "Dicke state |D(4,2)>", "init_label": "Dicke |D(4,2)>",
           "sector": "Hamming weight", "support_text": "the 6 weight-2 states (4 valid, 2 invalid)",
           "fold": 30},
}


# ---------------------------------------------------------------------------
# 1. Dicke / W state preparation (Baertschi & Eidenbenz, arXiv:1904.07358)
# ---------------------------------------------------------------------------


def _scs(qc: QuantumCircuit, n: int, k: int) -> None:
    """SCS_{n,k} on the last k+1 of the first n qubits (0-indexed):
    |0^{k+1-l} 1^l> -> sqrt(l/n)|0^{k+1-l} 1^l> + sqrt((n-l)/n)|1 0^{k-l} 1^{l-1}>, l = 1..k"""
    top = n - 1
    theta = 2 * np.arccos(np.sqrt(1 / n))
    qc.cx(top, top - 1)
    qc.append(RYGate(-theta).control(1), [top - 1, top])
    qc.cx(top, top - 1)
    for l in range(2, k + 1):
        theta = 2 * np.arccos(np.sqrt(l / n))
        a, b = top - l, top - l + 1
        qc.cx(top, a)
        qc.append(RYGate(-theta).control(2), [a, b, top])
        qc.cx(top, a)


def dicke_circuit(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name=f"Dicke|D({n},{k})>")
    for q in range(n - k, n):
        qc.x(q)
    for m in range(n, k, -1):            # SCS_{n,k} ... SCS_{k+1,k}
        _scs(qc, m, k)
    for m in range(k, 1, -1):            # SCS_{k,k-1} ... SCS_{2,1}
        _scs(qc, m, m - 1)
    return qc


def initial_state_circuit(name: str) -> QuantumCircuit:
    n = CONFIG[name]["n"]
    qc = QuantumCircuit(n)
    if name == "E1":                     # W state on each row of 4 position qubits
        w = dicke_circuit(N, 1)
        for i in range(N):
            qc.compose(w, qubits=list(range(i * N, (i + 1) * N)), inplace=True)
    else:
        qc.compose(dicke_circuit(n, 2), inplace=True)
    return qc


def exact_initial_vector(name: str) -> np.ndarray:
    n = CONFIG[name]["n"]
    _, support = initial_support(name, n)
    v = np.zeros(2 ** n)
    for b in support:
        v[b] = 1.0
    return v / np.linalg.norm(v)


def sector_of(name: str, b: int, n: int):
    x = bits(b, n)
    if name == "E1":
        return tuple(sum(x[i * N:(i + 1) * N]) for i in range(N))
    return sum(x)


# ---------------------------------------------------------------------------
# 2-3. cost Hamiltonian (objective only) and XY mixer
# ---------------------------------------------------------------------------


def cost_hamiltonian(name: str) -> CostHamiltonian:
    return polynomial_to_hamiltonian(name, FORMULATIONS[name].objective)


def mixer_pairs(name: str) -> list[tuple[int, int]]:
    mixer = build_mixer(name, PROBLEMS[name])
    saved = json.loads(SUPPORT_JSON.read_text())[name]["mixer"]["pairs"]
    assert [list(p) for p in mixer.pairs] == saved, f"{name}: mixer pairs differ from {SUPPORT_JSON}"
    return [tuple(p) for p in mixer.pairs]


def xy_qaoa_circuit(name: str, H: CostHamiltonian, pairs):
    gamma, beta = Parameter("γ"), Parameter("β")
    n = H.n_qubits
    qc = QuantumCircuit(n, n)
    qc.barrier(label=CONFIG[name]["init_label"])
    qc.compose(initial_state_circuit(name), inplace=True)
    qc.barrier(label="U_C(γ)")
    for T, coef in sorted(H.z_terms.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if len(T) >= 1:
            _apply_z_term(qc, T, 2 * gamma * coef)
    qc.barrier(label="U_M(β) XY")
    for i, j in pairs:                   # XXPlusYY(θ) = exp(-i θ/2 (XX+YY)/2)
        qc.append(XXPlusYYGate(2 * beta), [i, j])
    qc.barrier(label="measure")
    qc.measure(range(n), range(n))
    return qc, gamma, beta


def _bound(qc, gamma, beta, g, b) -> QuantumCircuit:
    c = qc.assign_parameters({gamma: g, beta: b})
    c.remove_final_measurements()
    return c


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------


def verify(name: str, qc, gamma, beta, H: CostHamiltonian, pairs) -> dict:
    n = H.n_qubits
    dim = 2 ** n
    problem = PROBLEMS[name]
    f = FORMULATIONS[name].objective
    valid = np.array([problem.is_feasible(bits(b, n)) for b in range(dim)])
    f_all = np.array([f.evaluate(bits(b, n)) for b in range(dim)])
    f_opt = f_all[valid].min()
    optimal = valid & np.isclose(f_all, f_opt)
    _, support_expected = initial_support(name, n)
    sector_init = sector_of(name, next(iter(support_expected)), n)
    in_sector = np.array([sector_of(name, b, n) == sector_init for b in range(dim)])

    # 1. initial state ------------------------------------------------------
    psi0 = Statevector(initial_state_circuit(name)).data
    probs0 = np.abs(psi0) ** 2
    support = set(np.flatnonzero(probs0 > 1e-12).tolist())
    sup = sorted(support)
    target = exact_initial_vector(name)
    m = len(support_expected)
    init = {
        "description": CONFIG[name]["init"],
        "support_size": len(support),
        "expected_support_size": m,
        "support_equals_verified_initial_support": support == support_expected,
        "support_states": ([state_label(name, b, n) for b in sup] if m <= 8
                           else f"{len(support)} states ({CONFIG[name]['support_text']})"),
        "probability_min": float(probs0[sup].min()),
        "probability_max": float(probs0[sup].max()),
        "max_probability_error_vs_uniform": float(np.abs(probs0[sup] - 1 / m).max()),
        "probability_outside_sector": float(probs0[~in_sector].sum()),
        "probability_on_valid": float(probs0[valid].sum()),
        "probability_on_optimum": float(probs0[optimal].sum()),
        "fidelity_with_exact_target": float(abs(np.vdot(target, psi0)) ** 2),
        "max_amplitude_error_vs_exact_target": float(np.abs(psi0 - target).max()),
    }

    # 2. cost layer ---------------------------------------------------------
    diag = H.diagonal_direct()
    energy_err = float(np.abs(diag - f_all).max())
    g_test = np.pi / (2 * (f_all.max() - f_all.min()))
    uc = QuantumCircuit(n)
    uc.h(range(n))
    for T, coef in H.z_terms.items():
        if len(T) >= 1:
            _apply_z_term(uc, T, 2 * g_test * coef)
    psi = Statevector(uc).data
    rel = np.angle(psi * np.conj(psi[0]))
    expected = -g_test * (f_all - f_all[0])
    phase_err = float(np.abs(np.angle(np.exp(1j * (rel - expected)))).max())
    cost = {
        "n_pauli_terms": H.n_pauli_terms,
        "terms_by_order": {str(k): sum(1 for T in H.z_terms if len(T) == k) for k in range(H.max_z_order + 1)},
        "max_z_order": H.max_z_order,
        "penalty_terms": 0,
        "max_energy_error_all_states": energy_err,
        "max_phase_error_U_C": phase_err,
        "classical_optimum": float(f_opt),
    }

    # 3. mixer: conservation by the product-form unitary ----------------------
    # E1: rows are disjoint tensor factors -> check one 4-qubit row block
    blk_pairs = [p for p in pairs if max(p) < N] if name == "E1" else pairs
    blk_n = N if name == "E1" else n
    blk_dim = 2 ** blk_n
    blk_weight = np.array([sum(bits(b, blk_n)) for b in range(blk_dim)])
    H_blk = SparsePauliOp.from_sparse_list(
        [(s, [i, j], 0.5) for i, j in blk_pairs for s in ("XX", "YY")], num_qubits=blk_n).to_matrix()
    number_op = np.diag(blk_weight.astype(float))
    per_beta = []
    for b in BETAS:
        mc = QuantumCircuit(blk_n)
        for i, j in blk_pairs:
            mc.append(XXPlusYYGate(2 * b), [i, j])
        U = Operator(mc).data
        leak = max(abs(U[r, c]) for r in range(blk_dim) for c in range(blk_dim) if blk_weight[r] != blk_weight[c])
        comm = float(np.abs(U @ number_op - number_op @ U).max())
        U_exact = expm(-1j * b * H_blk)
        per_beta.append({"beta": float(b), "max_cross_sector_amplitude": float(leak),
                         "commutator_with_number_operator": comm,
                         "deviation_from_exact_exp(-i beta H_M)_opnorm": float(np.linalg.norm(U - U_exact, 2))})
    pair_err = 0.0
    h2 = (SparsePauliOp("XX") + SparsePauliOp("YY")).to_matrix() / 2
    for b in BETAS:
        g2 = QuantumCircuit(2)
        g2.append(XXPlusYYGate(2 * b), [0, 1])
        pair_err = max(pair_err, float(np.abs(Operator(g2).data - expm(-1j * b * h2)).max()))
    mixer = {
        "pairs": [list(p) for p in pairs],
        "n_pairs": len(pairs),
        "conserved_quantity": CONFIG[name]["sector"],
        "implementation": "first-order product formula: one XXPlusYY(2*beta) gate per pair, "
                          "pairs in the order of xy_constraint_support.json",
        "exact_per_pair": True,
        "exact_for_full_mixer_graph": False,
        "unitary_check_block": (f"one 4-qubit row block ({len(blk_pairs)} pairs); the 16-qubit mixer is the "
                                "tensor product of four identical row blocks" if name == "E1"
                                else f"full {n}-qubit mixer"),
        "max_pair_gate_error_vs_exp": pair_err,
        "per_beta": per_beta,
        "max_cross_sector_amplitude_all_betas": max(p["max_cross_sector_amplitude"] for p in per_beta),
        "max_commutator_with_number_operator": max(p["commutator_with_number_operator"] for p in per_beta),
    }

    # 4. full circuit: sector conservation on statevectors -------------------
    rng = np.random.default_rng(7)
    cases = []
    for g, b in [(0.05, 0.3), (0.01, 1.1), (0.2, 2.0)] + [tuple(rng.uniform(0, np.pi, 2)) for _ in range(5)]:
        p = np.abs(Statevector(_bound(qc, gamma, beta, g, b)).data) ** 2
        pv = p[valid].sum()
        cases.append({"gamma": float(g), "beta": float(b),
                      "probability_outside_sector": float(p[~in_sector].sum()),
                      "probability_on_valid": float(pv),
                      "probability_on_optimum": float(p[optimal].sum()),
                      "expected_objective_on_valid": float(p[valid] @ f_all[valid] / pv) if pv > 1e-12 else None})
    full = {"cases": cases,
            "max_probability_outside_sector": max(c["probability_outside_sector"] for c in cases),
            "min_probability_on_valid": min(c["probability_on_valid"] for c in cases),
            "max_probability_on_valid": max(c["probability_on_valid"] for c in cases)}

    # 5. circuit resources ---------------------------------------------------
    ops = {k: int(v) for k, v in qc.count_ops().items()}
    gates = {k: v for k, v in ops.items() if k not in ("barrier", "measure")}
    decomposed = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0, seed_transpiler=0)
    d_ops = {k: int(v) for k, v in decomposed.count_ops().items() if k not in ("barrier", "measure")}
    circuit = {
        "n_qubits": qc.num_qubits, "p": 1, "parameters": sorted(p.name for p in qc.parameters),
        "logical_depth": qc.depth(),
        "logical_depth_gates_only": qc.depth(lambda inst: inst.operation.name not in ("barrier", "measure")),
        "gates": gates,
        "n_two_qubit_gates_logical": sum(v for k, v in gates.items() if k in ("cx", "rzz", "xx_plus_yy", "cry")),
        "n_three_qubit_gates_logical": gates.get("ccry", 0),
        "generic_basis_decomposition": {
            "basis": ["rz", "sx", "x", "cx"],
            "note": "no coupling map, no hardware; NOT a compiled Heron depth",
            "depth": decomposed.depth(lambda inst: inst.operation.name not in ("barrier", "measure")),
            "gates": d_ops, "cx_count": d_ops.get("cx", 0)},
        "depth_note": "logical_depth = untranspiled circuit incl. barriers/measure; "
                      "compiled hardware depth is a later step",
    }

    checks = {
        "1_initial_state_verified_support_uniform": bool(init["support_equals_verified_initial_support"]
                                                         and init["max_probability_error_vs_uniform"] < 1e-9),
        "2_cost_layer_matches_objective": bool(energy_err < 1e-9 and phase_err < 1e-8),
        "3_mixer_conserves_sector": bool(mixer["max_cross_sector_amplitude_all_betas"] < 1e-9),
        "4_full_circuit_stays_in_sector": bool(full["max_probability_outside_sector"] < 1e-9),
        "5_qubits_and_p1": bool(qc.num_qubits == CONFIG[name]["n"] and len(qc.parameters) == 2),
    }
    checks["all_pass"] = all(checks.values())
    support_rec = json.loads(SUPPORT_JSON.read_text())[name]
    return {"experiment": name, "constraint_type": problem.constraint_type,
            "xy_support_classification": support_rec["classification"],
            "encoding": f"XY-QAOA: objective-only cost, {CONFIG[name]['init']}, "
                        f"{support_rec['mixer']['description']}, product-formula mixer, p = 1",
            "initial_state": init, "cost_layer": cost, "mixer": mixer,
            "full_circuit": full, "circuit": circuit, "checks": checks}


# ---------------------------------------------------------------------------
# diagram
# ---------------------------------------------------------------------------


def save_circuit_diagram(name: str, qc: QuantumCircuit, out: Path) -> Path:
    fig = qc.draw("mpl", fold=CONFIG[name]["fold"], style="clifford")
    fig.suptitle(f"{name}: XY-QAOA circuit (p = 1, {qc.num_qubits} qubits): {CONFIG[name]['init_label']} → "
                 f"U_C(γ) → XY mixer U_M(β) → measure", fontsize=12, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="XY-QAOA circuit construction + verification (E1-E3).")
    parser.add_argument("--figures", type=Path, default=Path("xy_qaoa/circuits"))
    parser.add_argument("--results", type=Path,
                        default=Path("xy_qaoa/verification/xy_qaoa_circuit_verification.json"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in ("E1", "E2", "E3"):
        H = cost_hamiltonian(name)
        pairs = mixer_pairs(name)
        qc, gamma, beta = xy_qaoa_circuit(name, H, pairs)
        v = verify(name, qc, gamma, beta, H, pairs)
        results[name] = v

        print("=" * 72 + f"\n{name} — XY-QAOA circuit (p = 1, {qc.num_qubits} qubits)  "
              f"[XY support: {v['xy_support_classification']}]\n" + "=" * 72)
        i = v["initial_state"]
        print(f"1. Initial state  {i['description']}")
        print(f"   support {i['support_size']} states (expected {i['expected_support_size']}), equals verified "
              f"support: {i['support_equals_verified_initial_support']}, max |p - uniform| = "
              f"{i['max_probability_error_vs_uniform']:.2e}, fidelity = {i['fidelity_with_exact_target']:.12f}")
        print(f"   probability on valid states {i['probability_on_valid']:.4f}, on optimum {i['probability_on_optimum']:.4f}")
        c = v["cost_layer"]
        print(f"2. Cost layer  {c['n_pauli_terms']} Pauli terms by order {c['terms_by_order']}, penalty terms 0")
        print(f"   max |<z|H_C|z> - f(x)| = {c['max_energy_error_all_states']:g}, "
              f"max phase error = {c['max_phase_error_U_C']:.2e} rad")
        mx = v["mixer"]
        print(f"3. XY mixer  {mx['n_pairs']} pairs, conserves {mx['conserved_quantity']}")
        print(f"   unitary check on {mx['unitary_check_block']}; pair gate vs exact: {mx['max_pair_gate_error_vs_exp']:.2e}")
        print(f"   {'beta':>6} {'cross-sector amp':>17} {'[U,N]':>10} {'|U_prod-U_exact|':>18}")
        for pb in mx["per_beta"]:
            print(f"   {pb['beta']:>6.3f} {pb['max_cross_sector_amplitude']:>17.2e} "
                  f"{pb['commutator_with_number_operator']:>10.2e} "
                  f"{pb['deviation_from_exact_exp(-i beta H_M)_opnorm']:>18.4f}")
        fc = v["full_circuit"]
        print(f"4. Full circuit  {len(fc['cases'])} (γ, β) cases: max probability outside sector = "
              f"{fc['max_probability_outside_sector']:.2e}; probability on valid in "
              f"[{fc['min_probability_on_valid']:.4f}, {fc['max_probability_on_valid']:.4f}]")
        cc = v["circuit"]
        print(f"5. Circuit  {cc['n_qubits']} qubits, p = 1, logical depth {cc['logical_depth']} "
              f"({cc['logical_depth_gates_only']} gates only), gates: "
              + ", ".join(f"{k}={n_}" for k, n_ in cc["gates"].items()))
        gb = cc["generic_basis_decomposition"]
        print(f"   generic {gb['basis']} decomposition (no hardware): depth {gb['depth']}, cx = {gb['cx_count']}")
        print("Checks")
        for k, ok in v["checks"].items():
            print(f"   {k:<44s} {'PASS' if ok else 'FAIL'}")
        print(f"Diagram : {save_circuit_diagram(name, qc, args.figures / f'{name}_xy_qaoa_circuit.png')}\n")

    args.results.write_text(json.dumps(results, indent=2))
    print(f"Saved : {args.results}\n")
    hdr = (f"{'Exp':<4} {'Qubits':>6} {'Init':>8} {'Pairs':>5} {'Pauli':>5} {'Zmax':>4} {'Depth':>6} "
           f"{'Gates':>6} {'2q+3q':>6} {'P(valid) init':>13} {'Checks':>7}")
    print(hdr)
    print("-" * len(hdr))
    for name, v in results.items():
        cc, i = v["circuit"], v["initial_state"]
        print(f"{name:<4} {cc['n_qubits']:>6} {('W^x4' if name == 'E1' else 'D(4,2)'):>8} {v['mixer']['n_pairs']:>5} "
              f"{v['cost_layer']['n_pauli_terms']:>5} {v['cost_layer']['max_z_order']:>4} {cc['logical_depth']:>6} "
              f"{sum(cc['gates'].values()):>6} {cc['n_two_qubit_gates_logical'] + cc['n_three_qubit_gates_logical']:>6} "
              f"{i['probability_on_valid']:>13.4f} {'PASS' if v['checks']['all_pass'] else 'FAIL':>7}")
    print("(depth = logical, untranspiled)")


if __name__ == "__main__":
    main()
