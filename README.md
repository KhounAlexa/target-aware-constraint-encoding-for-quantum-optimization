# T-Aware Constraints Encoding for Quantum Optimization

A small, fully reproducible study of how three constraint types of a single-vehicle
routing problem can be encoded for QAOA, comparing the **penalty (QUBO) approach**
with the **XY-mixer approach**.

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
| 4 | `qubo_encoding.py` | QUBO with squared-equality penalties. E3 uses 3 slack bits for the inequality and 2 helper variables (Rosenberg quadratization). | Ground energy equals the classical optimum; every infeasible assignment has higher energy |
| 5 | `visualize_qubo.py` | QUBO interaction graph and Q-matrix heatmap (`E{n}_qubo.png`). | Plotted matrices reproduce the QUBO energy for all 2^n assignments |
| 6 | `qubo_penalty_qaoa.py` | QUBO → Ising → p = 1 QAOA circuit with the standard X mixer. Angle optimisation on the exact statevector, then an ideal 5 000-shot simulation. | Hamiltonian diagonal equals QUBO energy (max error 0) |
| 7 | `visualize_qaoa_results.py` | Feasible-shot rate, circuit resources, best measured routes, distance comparison. | — |
| 8 | `x_mixer_transition_graph.py` | Transition graph of the X mixer used by penalty QAOA, on the original variables. | Transitions read from the mixer operator itself |
| 9 | `xy_constraint_support.py` | XY-mixer constraint-support verification: commutators, transition classification, reachability from a Dicke / W initial state. No QAOA simulation. | Transitions read from the mixer operator itself |

## Results

### Penalty QAOA baseline (QUBO, X mixer, p = 1, 5 000 shots)

| | E1 | E2 | E3 |
|---|---|---|---|
| Qubits | 16 | 4 | 9 (4 + 2 helper + 3 slack) |
| Penalty weight | 429 | 187 | 41 |
| Feasible shots (original constraint) | 2.3 % | 73.3 % | 79.9 % |
| Feasible shots (all QUBO rules incl. helper/slack) | 2.3 % | 73.3 % | 6.7 % |
| Best measured distance | 40 km | 22 km | 22 km |
| Matches classical optimum | yes | yes | yes |

Full record, including bitstring counts: `results/qubo_penalty_qaoa_results.json`.

### Mixer constraint support (original variables, no helper/slack)

| | E1 | E2 | E3 |
|---|---|---|---|
| **X mixer** (penalty QAOA) valid → valid / valid → invalid | 0 / 384 | 0 / 24 | 12 / 12 |
| **X mixer** preserves constraint | no | no | no |
| **XY mixer** valid → valid / valid → invalid | 0 / 288 | 12 / 0 | 11 / 6 |
| **XY mixer** valid states reachable | 24 / 24 | 6 / 6 | 4 / 9 |
| **XY mixer** classification | PARTIAL | SUPPORTED | PARTIAL |

- **E1**: the row-wise XY mixer conserves each one-hot row but every swap breaks a column constraint. Columns would still need a penalty.
- **E2**: Hamming weight *is* the constraint. The six valid states form a closed component containing the optimum. Fully supported.
- **E3**: Hamming weight is not the constraint. Swaps leak to invalid states and the five valid states with 3 or 4 destinations are unreachable from the weight-2 Dicke state.

Full record: `results/xy_constraint_support.json`.

## Repository layout

```
generate_problem.py            problem definition + brute force (source of truth)
mathematical_encoding.py       algebraic objectives
qubo_encoding.py               QUBO encodings + verification
qubo_penalty_qaoa.py           QUBO → Ising → QAOA circuit → simulation
visualize_problem.py           problem / optimum figures
visualize_qubo.py              QUBO structure figures
visualize_qaoa_results.py      penalty-QAOA result figures
x_mixer_transition_graph.py    X-mixer transition graphs (penalty baseline)
xy_constraint_support.py       XY-mixer constraint-support verification + graphs

assets/                        problem and optimal-solution figures
qubo/                          QUBO structure, circuit diagrams, penalty-QAOA result figures
visual_of_penalty/             E{n}_x_mixer_graph.png
visual_of_xy_mixer/            E{n}_xy_mixer_graph.png
results/                       JSON records of the two verification/simulation runs
```

## Running

Requirements: Python 3.13, numpy, scipy, matplotlib, qiskit 2.x, qiskit-aer, pylatexenc.

```bash
pip install numpy scipy matplotlib qiskit qiskit-aer pylatexenc
```

Run the steps in order from the repository root. Every figure-producing script
accepts `--out <folder>`; without it, figures are written to the current directory.

```bash
python generate_problem.py
python visualize_problem.py          --out assets
python mathematical_encoding.py
python qubo_encoding.py
python visualize_qubo.py             --out qubo
python qubo_penalty_qaoa.py                            # E{n}_qaoa_circuit.png + results/qubo_penalty_qaoa_results.json
python visualize_qaoa_results.py     --out qubo
python x_mixer_transition_graph.py   --out visual_of_penalty
python xy_constraint_support.py      --out visual_of_xy_mixer
```

`qubo_penalty_qaoa.py` writes its circuit diagrams and the `results/` JSON relative to
`--out`, so it is run without `--out` and the diagrams are then moved into `qubo/`.
It takes about 45 s; all other scripts finish in a few seconds. Simulations use a
fixed seed, so results are reproducible.

## Conventions

- Qiskit little-endian ordering: bit k of a basis index is qubit k is variable k.
  Measured bitstrings from Aer are therefore reversed relative to variable order.
- Circuit diagrams and transition graphs are rendered at 300 DPI.
- Nothing in `generate_problem.py` or `mathematical_encoding.py` is modified by
  later steps; they are only imported.
