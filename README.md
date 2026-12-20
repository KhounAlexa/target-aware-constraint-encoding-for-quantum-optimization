# T-Aware Constraints Encoding for Quantum Optimization

A small, fully reproducible study of how three constraint types of a single-vehicle
routing problem can be encoded for QAOA, comparing the **direct penalty approach**
(constraints added to the cost Hamiltonian, standard X mixer) with the
**XY-QAOA approach** (constraints built into the initial state and mixer, no penalty).

Everything is derived from one source of truth, `generate_problem.py`, and every
step is verified against a classical brute-force search before the next step is built.

## Problem

One vehicle, one depot, four destinations D1–D4, symmetric distance matrix (km):

|       | Depot | D1 | D2 | D3 | D4 |
|-------|------:|---:|---:|---:|---:|
| Depot |   0   |  8 | 18 |  5 | 12 |
| D1    |   8   |  0 | 10 |  9 |  4 |
| D2    |  18   | 10 |  0 | 17 |  6 |
| D3    |   5   |  9 | 17 |  0 | 11 |
| D4    |  12   |  4 |  6 | 11 |  0 |

Three experiments, each with a different constraint type:

| Experiment | Constraint type | Rule | Variables | Valid solutions | Classical optimum |
|---|---|---|---|---|---|
| **E1** | One-hot | visit every destination exactly once, one per position (TSP) | 16 | 24 | 40 km, Depot → D3 → D4 → D2 → D1 → Depot |
| **E2** | Cardinality | visit exactly 2 of the 4 destinations | 4 | 6 | 22 km, Depot → D1 → D3 → Depot |
| **E3** | Weighted inequality | x1 + 2·x2 + 3·x3 + 2·x4 ≥ 4 | 4 | 9 | 22 km, Depot → D1 → D3 → Depot |

Problem and optimal-solution figures are in `assets/`.

## Pipeline

Each script builds on the previous one and reports its own verification.

| Step | Script | What it does | Verification |
|---|---|---|---|
| 1 | `generate_problem.py` | Defines nodes, distances, decision variables, constraints and objective for E1–E3. Brute-force search over all assignments. | Ground truth for every later step |
| 2 | `visualize_problem.py` | Problem vs. classical optimum figures (`E{n}_visualization.png`). | — |
| 3 | `mathematical_encoding.py` | Explicit algebraic objective per experiment (E3 is degree 4 via Möbius inversion). | 0 mismatches against the code objective on every valid assignment |
| 4 | `x_mixer_transition_graph.py` | Transition graph of the X mixer used by penalty QAOA, on the original variables. | Transitions read from the mixer operator itself |
| 5 | `xy_constraint_support.py` | XY-mixer constraint-support verification: commutators, transition classification, reachability from a Dicke / W initial state. No QAOA simulation. | Transitions read from the mixer operator itself |
| 6 | `direct_penalty_hamiltonian.py` | Direct penalty cost Hamiltonian: objective + P · penalty mapped with x_i = (I − Z_i)/2. No QUBO step, no helper or slack qubits; higher-order Z terms are kept (E3 up to Z⁴). | Diagonal equals f + P·pen on every assignment (error 0); ground states are exactly the classical optima |
| 7 | `direct_penalty_qaoa.py` | p = 1 QAOA circuit with the X mixer (Z^k terms via CNOT ladders). Angle optimisation on the exact statevector, then an ideal 5 000-shot simulation. | Cost-layer phases equal exp(−iγE) for every basis state |
| 8 | `xy_qaoa.py` | XY-QAOA circuit construction: Dicke / W initial state, objective-only cost layer, product-formula XY mixer. No optimisation. | Initial support, cost layer, mixer sector conservation, full-circuit sector conservation |
| 9 | `xy_qaoa_simulation.py` | Ideal 5 000-shot simulation of the XY-QAOA circuits, comparison with the direct penalty QAOA. | Sampled feasibility matches the exact statevector probabilities |
| 10 | `findings_flow.py` | One pipeline figure per experiment (`findings/E{n}_flow_ideal.png`): problem → circuit (qubits, logical gates) → logical depth → measured optimal solution, one row per method. Built only from the saved JSON results; nothing is re-run. | — |
| 11 | `visualize_findings.py` | One presentation figure per experiment **and** method (`findings/E{n}_direct_penalty_pipeline.png`, `findings/E{n}_xy_qaoa_pipeline.png`): problem image (original problem | classical optimal solution) + constraint → qubits + logical gates + logical depth + compiled depth "— (Not yet evaluated)" → result summary. Built only from the saved JSON results; nothing is re-run. | — |
| 12 | `visualize_comparison.py` | Per-experiment 2×2 comparison charts, Direct Penalty vs XY-QAOA (`findings/comparison/E{n}_circuit_resources.png`: active logical qubits, logical depth, multi-qubit gates, logical gate breakdown; `findings/comparison/E{n}_ideal_results.png`: feasible-shot rate, optimal-shot rate, distinct valid solutions, mean valid distance). Direct-penalty distinct/mean values are derived from the stored counts; XY values are verified against the stored counts. | Every plotted value is asserted against the JSON and printed as a table |

Shared modules: `qaoa_optimizer.py` (grid + COBYLA angle optimiser on exact
statevector expectations, used by steps 7 and 9) and `plot_style.py` (figure style).

## Results

All simulations: p = 1, 5 000 shots, Qiskit Aer without noise, seed 42.
Feasibility is always judged with the original constraints of `generate_problem.py`.
Depths are logical (untranspiled); compiled hardware depth is a later step.

### Direct penalty QAOA (X mixer)

| | E1 | E2 | E3 |
|---|---|---|---|
| Qubits | 16 | 4 | 4 |
| Penalty weight P | 429 | 187 | 41 |
| Pauli terms (max Z order) | 101 (2) | 11 (2) | 16 (4) |
| Logical depth / gates / multi-qubit gates | 33 / 132 / 84 | 9 / 18 / 6 | 35 / 45 / 28 |
| Feasible shots | 115 (2.3 %) | 3 663 (73.3 %) | 3 511 (70.2 %) |
| Optimal shots | 27 | 589 | 443 |
| Best measured distance | 40 km | 22 km | 22 km |
| Matches classical optimum | yes | yes | yes |

Full records: `direct_penalty/verification/direct_penalty_hamiltonian_verification.json`,
`direct_penalty/simulation/direct_penalty_qaoa_results.json`.

### XY-QAOA (objective-only cost, XY mixer)

| | E1 | E2 | E3 |
|---|---|---|---|
| Qubits | 16 | 4 | 4 |
| Initial state | four W states | Dicke D(4,2) | Dicke D(4,2) |
| Mixer | row-wise XY, 24 pairs | complete XY, 6 pairs | complete XY, 6 pairs |
| Constraint support | PARTIAL | SUPPORTED | PARTIAL |
| Logical depth / gates / multi-qubit gates | 28 / 116 / 96 | 28 / 33 / 27 | 54 / 60 / 49 |
| Feasible shots | 81 (1.6 %) | 5 000 (100 %) | 3 973 (79.5 %) |
| Invalid shots | 4 919 | 0 | 1 027 |
| Optimal shots | 16 | 2 891 | 2 886 |
| Distinct valid solutions observed | 21 | 6 | 4 |
| Mean distance of valid shots | 47.7 km | 25.4 km | 25.3 km |
| Best measured distance | 40 km | 22 km | 22 km |
| Matches classical optimum | yes | yes | yes |

The XY mixer is implemented as a first-order product formula (one XXPlusYY(2β)
gate per pair). Each pair gate is exact and conserves the Hamming weight, so the
circuit never leaves the initial sector, but the product is not equal to
exp(−iβH_M) for the full mixer graph. The deviation is measured and recorded.

Full records: `xy_qaoa/verification/xy_qaoa_circuit_verification.json`, `xy_qaoa/simulation/xy_qaoa_results.json`.

### Mixer constraint support (original variables)

| | E1 | E2 | E3 |
|---|---|---|---|
| **X mixer** (penalty QAOA) valid → valid / valid → invalid | 0 / 384 | 0 / 24 | 12 / 12 |
| **X mixer** preserves constraint | no | no | no |
| **XY mixer** valid → valid / valid → invalid | 0 / 288 | 12 / 0 | 11 / 6 |
| **XY mixer** valid states reachable | 24 / 24 | 6 / 6 | 4 / 9 |
| **XY mixer** classification | PARTIAL | SUPPORTED | PARTIAL |

- **E1**: the row-wise XY mixer conserves each one-hot row but every swap breaks a column constraint. Optimising the objective alone drives weight onto column-violating states, so the feasible rate is low.
- **E2**: Hamming weight *is* the constraint. Every XY-QAOA shot is valid and the optimum is sampled about five times more often than with the penalty circuit.
- **E3**: Hamming weight is not the constraint. All invalid XY-QAOA shots are the two weight-2 states that violate the weight inequality; the five valid states with 3 or 4 destinations are unreachable from the weight-2 Dicke state.

Full record: `xy_qaoa/verification/xy_constraint_support.json`.

## Repository layout

```
generate_problem.py              problem definition + brute force (source of truth)
mathematical_encoding.py         algebraic objectives
visualize_problem.py             problem / optimum figures
x_mixer_transition_graph.py      X-mixer transition graphs (penalty QAOA)
xy_constraint_support.py         XY-mixer constraint-support verification + graphs
direct_penalty_hamiltonian.py    direct penalty cost Hamiltonians + verification
direct_penalty_qaoa.py           direct penalty QAOA circuits + ideal simulation
xy_qaoa.py                       XY-QAOA circuit construction + verification
xy_qaoa_simulation.py            XY-QAOA ideal simulation + comparison
findings_flow.py                 ideal pipeline flow figures, both methods in one image (from saved results)
visualize_findings.py            presentation figures, one image per experiment and method (from saved results)
visualize_comparison.py          2×2 comparison charts per experiment, Direct Penalty vs XY-QAOA (from saved results)
qaoa_optimizer.py                shared (γ, β) optimiser
plot_style.py                    shared figure style

assets/                          original transportation problem images + classical solutions

direct_penalty/                  Direct Penalty QAOA
  verification/                  direct_penalty_hamiltonian_verification.json, E{n}_x_mixer_graph.png
  circuits/                      E{n}_qaoa_circuit.png
  simulation/                    direct_penalty_qaoa_results.json, qaoa_*.png result charts

xy_qaoa/                         XY-QAOA
  verification/                  xy_constraint_support.json, E{n}_xy_mixer_graph.png,
                                 xy_qaoa_circuit_verification.json
  circuits/                      E{n}_xy_qaoa_circuit.png
  simulation/                    xy_qaoa_results.json, qaoa_*.png result charts

findings/                        E{n}_flow_ideal.png — ideal pipeline flow, both methods side by side
                                 E{n}_direct_penalty_pipeline.png, E{n}_xy_qaoa_pipeline.png — one method per image
  comparison/                    E{n}_circuit_resources.png, E{n}_ideal_results.png — 2×2 comparison charts
```

Generated files are grouped by method and then by category: `verification/`
holds Hamiltonian / mixer / circuit verification records and graphs, `circuits/`
the E1–E3 circuit diagrams, and `simulation/` the ideal-simulation results JSON and
result charts. Python sources stay at the repository root.

## Running

Requirements: Python 3.13, numpy, scipy, matplotlib, qiskit 2.x, qiskit-aer, pylatexenc.

```bash
pip install numpy scipy matplotlib qiskit qiskit-aer pylatexenc
```

Run the steps in order from the repository root. Every script writes to the
folders above by default.

```bash
python generate_problem.py
python visualize_problem.py          --out assets
python mathematical_encoding.py
python x_mixer_transition_graph.py                     # direct_penalty/verification/E{n}_x_mixer_graph.png
python xy_constraint_support.py                        # xy_qaoa/verification/  (JSON + E{n}_xy_mixer_graph.png)
python direct_penalty_hamiltonian.py                   # direct_penalty/verification/direct_penalty_hamiltonian_verification.json
python direct_penalty_qaoa.py                          # direct_penalty/circuits/ + direct_penalty/simulation/
python xy_qaoa.py                                      # xy_qaoa/circuits/ + xy_qaoa/verification/xy_qaoa_circuit_verification.json
python xy_qaoa_simulation.py                           # xy_qaoa/simulation/
python findings_flow.py                                # findings/E{n}_flow_ideal.png (reads the JSONs above)
python visualize_findings.py                           # findings/E{n}_{direct_penalty,xy_qaoa}_pipeline.png (reads the JSONs above)
python visualize_comparison.py                         # findings/comparison/E{n}_{circuit_resources,ideal_results}.png + value table
```

Output locations can be overridden: `direct_penalty_qaoa.py` takes `--circuits`,
`--figures` and `--results`; `xy_qaoa.py` and `xy_qaoa_simulation.py` take
`--figures` and `--results`; `direct_penalty_hamiltonian.py` takes `--out <file>`;
the other figure-producing scripts take `--out <folder>`. The two simulation
scripts take about a minute each; all other scripts finish in a few seconds.
Simulations use a fixed seed, so results are reproducible.

## Conventions

- Qiskit little-endian ordering: bit k of a basis index is qubit k is variable k.
  Measured bitstrings from Aer are therefore reversed relative to variable order.
- Figures are rendered at 300 DPI (circuit diagrams at 200 DPI).
- Nothing in `generate_problem.py` or `mathematical_encoding.py` is modified by
  later steps; they are only imported.
