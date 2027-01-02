# Constraint encodings on IBM Nighthawk fake backends — findings

Extension of the Heron evaluation (`heron/HERON_FINDINGS.md`) to two Nighthawk fake backends. The same three experiments (E1 One-Hot, E2 Cardinality, E3 Weighted Inequality), the same four methods (Direct Penalty QAOA, XY-QAOA, Choco-Q with p = 1; Rasengan with the authors' original repeated-and-pruned circuit), the same saved circuits and ideal-optimised parameters, and the same protocol: barriers removed, `generate_preset_pass_manager(optimization_level=3, seed_transpiler=12345)`, 5000 shots, `AerSimulator.from_backend(...)` with `seed_simulator=42`, no re-optimisation under noise. The builders, compile wrapper, checks and evaluation function are imported from `heron/heron_fake_backend_evaluation.py` unchanged. Research question: does constraint-encoding performance depend on both the constraint type and the target QPU architecture?

## 1. Backends, environment, verification

**Roles.** FakeMiami is the snapshot of the real `ibm_miami` Nighthawk device with its calibration data: compiled resources *and* noisy simulation. FakeNighthawk has the real Nighthawk coupling map and basis gates, but qiskit-ibm-runtime raises the warning "Properties of fake_nighthawk are not intended to represent typical nighthawk error values": it is used for compiled resources (depth, physical qubits, native CZ, SWAPs, connectivity) only, and no noisy results are reported for it. Both Nighthawk backends have the same 120-qubit square-lattice coupling map (218 couplings; max degree 4) versus the heavy-hex Heron lattices (max degree 3).

| Backend | Family | Class | Qubits | Version | Calibration snapshot | Couplings (undirected) | Degree histogram | Median T1 / T2 (µs) | Median readout err | Median CZ err (entries ≥ 0.5) | Median CZ length (ns) | Role |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FakeMiami | Nighthawk (Nighthawk r1) | `fake_miami` | 120 | 1.0.3 | 2026-04-17 10:46:55 | 218 | 2: 4, 3: 36, 4: 80 | 330 / 242 | 0.0179 | 0.0030 (14 of 436) | 138 | noisy simulation with the FakeMiami noise model (calibration snapshot of ibm_miami) |
| FakeNighthawk | Nighthawk (Nighthawk r1) | `fake_nighthawk` | 120 | 1.0.0 | 2025-12-08 09:37:09 | 218 | 2: 4, 3: 36, 4: 80 | 273 / 342 | 0.0049 | 0.0027 (0 of 436) | 68 | compiled resources only: qiskit-ibm-runtime warns that the properties of fake_nighthawk are not intended to represent typical Nighthawk error values, so no noisy results are reported for it |
| FakeTorino | Heron (Heron r1) | `fake_torino` | 133 | 1.0.54 | 2025-02-26 15:26:08 | 150 | 1: 5, 2: 89, 3: 39 | 185 / 141 | 0.0230 | 1.0000 (322 of 600) | 68 | Heron reference (stored results) |
| FakeFez | Heron (Heron r2) | `fake_fez` | 156 | 1.2.8 | 2025-02-26 15:16:25 | 176 | 1: 8, 2: 100, 3: 48 | 145 / 88 | 0.0076 | 0.0040 (112 of 704) | 84 | Heron reference (stored results) |
| FakeMarrakesh | Heron (Heron r2) | `fake_marrakesh` | 156 | 1.0.7 | 2025-02-26 14:52:45 | 176 | 1: 8, 2: 100, 3: 48 | 197 / 118 | 0.0095 | 0.0036 (162 of 704) | 68 | Heron reference (stored results) |

**Environment.** Nighthawk runs: Python 3.13.12, qiskit 2.4.1, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.53.0 in a separate virtual environment (`/home/ubuntu/.venvs/qiskit-runtime-0.53/bin/python`) created on top of the base site-packages because FakeMiami is only shipped from qiskit-ibm-runtime 0.53. The base environment (qiskit-ibm-runtime 0.46.1, used for the Heron evaluation) was not changed. The Heron snapshot files (conf/props JSON of FakeTorino, FakeFez, FakeMarrakesh) and the FakeNighthawk snapshot are byte-identical in both versions.

**Verification.**
- ideal counts reproduced with the saved circuits and parameters (12/12): **yes**
- compiled circuits reproduce the logical distribution exactly (max TVD 3.3e-10): **yes**
- all FakeMiami physical qubits covered by the noise model: **yes**
- Heron backends recompiled in this environment identical to the stored Heron compilation (36/36): **yes**

## 2. Compiled circuit resources on the Nighthawk backends

`All-to-all` = the same circuit compiled to the native gate set (CZ, RZ, SX, X) at optimization level 3 without a coupling map, i.e. without routing; the difference to a backend compilation is the routing overhead (plus the layout-dependent part of the optimisation). `phys (routing-only)` = physical qubits touched, and in brackets those that carry no logical qubit in the initial layout (pulled in by SWAPs only). Logical depths and multi-qubit counts are NOT hardware-native numbers.

| Exp | Method | Circuit | Qubits decl/active | Logical depth / multi-q | All-to-all depth / CZ | FakeMiami depth / CZ / SWAP / phys (routing-only) | FakeNighthawk depth / CZ / SWAP / phys (routing-only) |
|---|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | p = 1 | 16 / 16 | 33 / 84 | 196 / 168 | 474 / 291 / 45 / 16 (0) | 474 / 291 / 45 / 16 (0) |
| E1 | XY-QAOA | p = 1 | 16 / 16 | 28 / 96 | 128 / 144 | 445 / 277 / 47 / 16 (0) | 445 / 277 / 47 / 16 (0) |
| E1 | Choco-Q | p = 1 | 18 / 17 | 244 / 198 | 1610 / 549 | 2687 / 1080 / 222 / 18 (1) | 2670 / 1080 / 222 / 18 (1) |
| E1 | Rasengan | original pruned circuit | 18 / 13 | 122 / 70 | 882 / 265 | 1226 / 506 / 93 / 19 (2) | 1235 / 506 / 93 / 19 (2) |
| E2 | Direct Penalty QAOA | p = 1 | 4 / 4 | 9 / 6 | 45 / 12 | 68 / 18 / 2 / 5 (1) | 67 / 18 / 2 / 5 (1) |
| E2 | XY-QAOA | p = 1 | 4 / 4 | 28 / 27 | 144 / 47 | 201 / 63 / 6 / 6 (2) | 201 / 63 / 6 / 6 (2) |
| E2 | Choco-Q | p = 1 | 6 / 4 | 47 / 24 | 60 / 18 | 82 / 27 / 3 / 4 (0) | 81 / 27 / 3 / 4 (0) |
| E2 | Rasengan | original pruned circuit | 6 / 4 | 42 / 16 | 42 / 8 | 42 / 8 / 0 / 4 (0) | 42 / 8 / 0 / 4 (0) |
| E3 | Direct Penalty QAOA | p = 1 | 4 / 4 | 35 / 28 | 105 / 32 | 142 / 45 / 5 / 4 (0) | 140 / 45 / 5 / 4 (0) |
| E3 | XY-QAOA | p = 1 | 4 / 4 | 54 / 49 | 206 / 66 | 292 / 93 / 11 / 5 (1) | 292 / 93 / 11 / 5 (1) |
| E3 | Choco-Q | p = 1 | 10 / 8 | 191 / 114 | 244 / 82 | 342 / 125 / 15 / 8 (0) | 345 / 125 / 15 / 8 (0) |
| E3 | Rasengan | original pruned circuit | 10 / 8 | 211 / 84 | 214 / 42 | 224 / 54 / 6 / 8 (0) | 228 / 54 / 6 / 8 (0) |

![FakeMiami compiled resources](figures/FakeMiami_circuit_resources_all.png)

![FakeNighthawk compiled resources](figures/FakeNighthawk_circuit_resources_all.png)

## 3. Noisy simulation results on FakeMiami

5000 shots with the FakeMiami noise model; feasibility = original constraints of `generate_problem.py` (Choco-Q / Rasengan E3: slack bits ignored). Optimal shots are reported for completeness; for Choco-Q and Rasengan E3 an optimal shot under noise is noise-induced (the ideal circuits give 0 and 46 optimal shots) and is not a merit of the method.

| Exp | Method | Ideal feasible % | Ideal mean km | Ideal optimal shots | FakeMiami feasible (shots) | FakeMiami mean km | FakeMiami optimal shots | Simulator |
|---|---|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | 2.30 % | 49.93 km | 27 | 1.36 % (68) | 50.03 km | 12 | statevector, 16 q, 44 s |
| E1 | XY-QAOA | 1.62 % | 47.73 km | 16 | 0.66 % (33) | 48.12 km | 6 | statevector, 16 q, 40 s |
| E1 | Choco-Q | 100.00 % | 52.00 km | 0 | 7.14 % (357) | 52.19 km | 4 | statevector, 18 q, 764 s |
| E1 | Rasengan | 100.00 % | 42.06 km | 0 | 31.74 % (1587) | 45.08 km | 0 | statevector, 19 q, 775 s |
| E2 | Direct Penalty QAOA | 73.26 % | 31.04 km | 589 | 69.48 % (3474) | 30.92 km | 564 | density_matrix, 5 q, 4 s |
| E2 | XY-QAOA | 100.00 % | 25.37 km | 2891 | 86.48 % (4324) | 25.61 km | 2402 | density_matrix, 6 q, 3 s |
| E2 | Choco-Q | 100.00 % | 23.83 km | 684 | 91.04 % (4552) | 23.90 km | 629 | density_matrix, 4 q, 3 s |
| E2 | Rasengan | 100.00 % | 23.97 km | 496 | 94.68 % (4734) | 23.99 km | 454 | density_matrix, 4 q, 3 s |
| E3 | Direct Penalty QAOA | 70.22 % | 33.86 km | 443 | 69.02 % (3451) | 34.23 km | 377 | density_matrix, 4 q, 4 s |
| E3 | XY-QAOA | 79.46 % | 25.26 km | 2886 | 73.50 % (3675) | 26.42 km | 2354 | density_matrix, 5 q, 3 s |
| E3 | Choco-Q | 100.00 % | 28.00 km | 0 | 88.60 % (4430) | 29.05 km | 16 | density_matrix, 8 q, 3 s |
| E3 | Rasengan | 97.62 % | 39.20 km | 46 | 92.72 % (4636) | 38.96 km | 93 | density_matrix, 8 q, 3 s |

![FakeMiami results](figures/FakeMiami_results_all.png)

**E3 slack equality** (Choco-Q / Rasengan expanded equality `x1 + 2x2 + 3x3 + 2x4 − s = 4` with the 4 unary slack bits):

| Method | Backend | Shots slack equality | Shots original inequality | Both | Inequality only | Equality only | Neither |
|---|---|---|---|---|---|---|---|
| Choco-Q | ideal statevector | 5000 | 5000 | 5000 | 0 | 0 | 0 |
| Choco-Q | FakeTorino | 3149 | 3989 | 3149 | 840 | 0 | 1011 |
| Choco-Q | FakeFez | 3504 | 4193 | 3504 | 689 | 0 | 807 |
| Choco-Q | FakeMarrakesh | 3882 | 4443 | 3882 | 561 | 0 | 557 |
| Choco-Q | FakeMiami | 3739 | 4430 | 3739 | 691 | 0 | 570 |
| Rasengan | ideal statevector | 4189 | 4881 | 4189 | 692 | 0 | 119 |
| Rasengan | FakeTorino | 2567 | 4493 | 2567 | 1926 | 0 | 507 |
| Rasengan | FakeFez | 3164 | 4579 | 3164 | 1415 | 0 | 421 |
| Rasengan | FakeMarrakesh | 3142 | 4686 | 3142 | 1544 | 0 | 314 |
| Rasengan | FakeMiami | 3310 | 4636 | 3310 | 1326 | 0 | 364 |

## 4. Heron vs Nighthawk

### 4.1 Compiled resources (connectivity effect)

The change columns compare FakeMiami with the best (lowest) of the three Heron backends.

| Exp | Method | All-to-all depth / CZ | FakeTorino depth / CZ / SWAP / phys | FakeFez depth / CZ / SWAP / phys | FakeMarrakesh depth / CZ / SWAP / phys | FakeMiami depth / CZ / SWAP / phys | FakeNighthawk depth / CZ / SWAP / phys | Depth: best Heron → FakeMiami | CZ: best Heron → FakeMiami | SWAP: best Heron → FakeMiami |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | 196 / 168 | 614 / 401 / 89 / 16 | 533 / 401 / 91 / 16 | 532 / 401 / 91 / 16 | 474 / 291 / 45 / 16 | 474 / 291 / 45 / 16 | 532 → 474 (-11 %) | 401 → 291 (-27 %) | 89 → 45 (-49 %) |
| E1 | XY-QAOA | 128 / 144 | 494 / 407 / 93 / 17 | 506 / 394 / 90 / 16 | 504 / 394 / 90 / 16 | 445 / 277 / 47 / 16 | 445 / 277 / 47 / 16 | 494 → 445 (-10 %) | 394 → 277 (-30 %) | 90 → 47 (-48 %) |
| E1 | Choco-Q | 1610 / 549 | 3188 / 1390 / 338 / 21 | 3089 / 1413 / 343 / 17 | 3111 / 1413 / 343 / 17 | 2687 / 1080 / 222 / 18 | 2670 / 1080 / 222 / 18 | 3089 → 2687 (-13 %) | 1390 → 1080 (-22 %) | 338 → 222 (-34 %) |
| E1 | Rasengan | 882 / 265 | 1651 / 620 / 145 / 20 | 1648 / 580 / 131 / 17 | 1631 / 580 / 131 / 17 | 1226 / 506 / 93 / 19 | 1235 / 506 / 93 / 19 | 1631 → 1226 (-25 %) | 580 → 506 (-13 %) | 131 → 93 (-29 %) |
| E2 | Direct Penalty QAOA | 45 / 12 | 67 / 18 / 2 / 4 | 66 / 18 / 2 / 4 | 69 / 18 / 2 / 4 | 68 / 18 / 2 / 5 | 67 / 18 / 2 / 5 | 66 → 68 (+3 %) | 18 → 18 (+0 %) | 2 → 2 (+0 %) |
| E2 | XY-QAOA | 144 / 47 | 215 / 66 / 7 / 4 | 216 / 66 / 7 / 4 | 218 / 66 / 7 / 4 | 201 / 63 / 6 / 6 | 201 / 63 / 6 / 6 | 215 → 201 (-7 %) | 66 → 63 (-5 %) | 7 → 6 (-14 %) |
| E2 | Choco-Q | 60 / 18 | 95 / 27 / 3 / 4 | 92 / 27 / 3 / 4 | 92 / 27 / 3 / 4 | 82 / 27 / 3 / 4 | 81 / 27 / 3 / 4 | 92 → 82 (-11 %) | 27 → 27 (+0 %) | 3 → 3 (+0 %) |
| E2 | Rasengan | 42 / 8 | 42 / 8 / 0 / 4 | 39 / 8 / 0 / 4 | 42 / 8 / 0 / 4 | 42 / 8 / 0 / 4 | 42 / 8 / 0 / 4 | 39 → 42 (+8 %) | 8 → 8 (+0 %) | 0 → 0 |
| E3 | Direct Penalty QAOA | 105 / 32 | 159 / 45 / 7 / 4 | 157 / 45 / 7 / 4 | 156 / 45 / 7 / 4 | 142 / 45 / 5 / 4 | 140 / 45 / 5 / 4 | 156 → 142 (-9 %) | 45 → 45 (+0 %) | 7 → 5 (-29 %) |
| E3 | XY-QAOA | 206 / 66 | 317 / 93 / 13 / 4 | 317 / 95 / 13 / 4 | 323 / 95 / 13 / 4 | 292 / 93 / 11 / 5 | 292 / 93 / 11 / 5 | 317 → 292 (-8 %) | 93 → 93 (+0 %) | 13 → 11 (-15 %) |
| E3 | Choco-Q | 244 / 82 | 391 / 122 / 18 / 8 | 391 / 122 / 18 / 8 | 390 / 122 / 18 / 8 | 342 / 125 / 15 / 8 | 345 / 125 / 15 / 8 | 390 → 342 (-12 %) | 122 → 125 (+2 %) | 18 → 15 (-17 %) |
| E3 | Rasengan | 214 / 42 | 293 / 96 / 18 / 8 | 249 / 80 / 16 / 8 | 258 / 80 / 16 / 8 | 224 / 54 / 6 / 8 | 228 / 54 / 6 / 8 | 249 → 224 (-10 %) | 80 → 54 (-32 %) | 16 → 6 (-62 %) |

![Heron vs Nighthawk resources](figures/heron_vs_nighthawk_resources.png)

![Heron vs Nighthawk qubits](figures/heron_vs_nighthawk_qubits.png)

### 4.2 Noisy results: Heron backends vs FakeMiami

Feasible-shot rate (valid shots) / mean distance of the valid shots. The calibration snapshots differ (Heron: February 2025; FakeMiami: April 2026) and the noise characteristics differ (see the backend table), so differences between the rows mix architecture, calibration date and device quality.

| Exp | Method | Ideal | FakeTorino | FakeFez | FakeMarrakesh | FakeMiami |
|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | 2.30 % (115) / 49.93 km | 0.82 % (41) / 50.59 km | 0.92 % (46) / 50.48 km | 1.14 % (57) / 50.00 km | 1.36 % (68) / 50.03 km |
| E1 | XY-QAOA | 1.62 % (81) / 47.73 km | 0.60 % (30) / 48.67 km | 0.80 % (40) / 51.05 km | 0.62 % (31) / 49.35 km | 0.66 % (33) / 48.12 km |
| E1 | Choco-Q | 100.00 % (5000) / 52.00 km | 0.82 % (41) / 53.17 km | 1.98 % (99) / 52.53 km | 3.38 % (169) / 52.00 km | 7.14 % (357) / 52.19 km |
| E1 | Rasengan | 100.00 % (5000) / 42.06 km | 5.70 % (285) / 48.48 km | 21.80 % (1090) / 46.15 km | 16.92 % (846) / 46.16 km | 31.74 % (1587) / 45.08 km |
| E2 | Direct Penalty QAOA | 73.26 % (3663) / 31.04 km | 67.98 % (3399) / 31.00 km | 69.80 % (3490) / 31.03 km | 70.28 % (3514) / 30.70 km | 69.48 % (3474) / 30.92 km |
| E2 | XY-QAOA | 100.00 % (5000) / 25.37 km | 80.38 % (4019) / 25.96 km | 84.96 % (4248) / 25.81 km | 88.04 % (4402) / 25.65 km | 86.48 % (4324) / 25.61 km |
| E2 | Choco-Q | 100.00 % (5000) / 23.83 km | 88.80 % (4440) / 24.05 km | 91.68 % (4584) / 23.89 km | 93.00 % (4650) / 23.89 km | 91.04 % (4552) / 23.90 km |
| E2 | Rasengan | 100.00 % (5000) / 23.97 km | 93.58 % (4679) / 23.99 km | 95.68 % (4784) / 24.00 km | 96.34 % (4817) / 23.99 km | 94.68 % (4734) / 23.99 km |
| E3 | Direct Penalty QAOA | 70.22 % (3511) / 33.86 km | 69.12 % (3456) / 34.10 km | 68.06 % (3403) / 34.03 km | 69.48 % (3474) / 34.07 km | 69.02 % (3451) / 34.23 km |
| E3 | XY-QAOA | 79.46 % (3973) / 25.26 km | 71.34 % (3567) / 27.48 km | 72.34 % (3617) / 27.30 km | 74.12 % (3706) / 26.81 km | 73.50 % (3675) / 26.42 km |
| E3 | Choco-Q | 100.00 % (5000) / 28.00 km | 79.78 % (3989) / 29.79 km | 83.86 % (4193) / 29.56 km | 88.86 % (4443) / 29.06 km | 88.60 % (4430) / 29.05 km |
| E3 | Rasengan | 97.62 % (4881) / 39.20 km | 89.86 % (4493) / 38.43 km | 91.58 % (4579) / 38.90 km | 93.72 % (4686) / 38.84 km | 92.72 % (4636) / 38.96 km |

![Heron vs Nighthawk results](figures/heron_vs_nighthawk_results.png)

## 5. Findings

Resource summary per circuit (all-to-all reference; Heron range over the three backends; FakeMiami; FakeNighthawk — depth / CZ / SWAPs):

- **E1 Direct Penalty QAOA**: all-to-all 196 depth / 168 CZ; Heron depth 532–614, CZ 401–401, SWAPs 89–91; FakeMiami 474 / 291 / 45; FakeNighthawk 474 / 291 / 45.
- **E1 XY-QAOA**: all-to-all 128 depth / 144 CZ; Heron depth 494–506, CZ 394–407, SWAPs 90–93; FakeMiami 445 / 277 / 47; FakeNighthawk 445 / 277 / 47.
- **E1 Choco-Q**: all-to-all 1610 depth / 549 CZ; Heron depth 3089–3188, CZ 1390–1413, SWAPs 338–343; FakeMiami 2687 / 1080 / 222; FakeNighthawk 2670 / 1080 / 222.
- **E1 Rasengan**: all-to-all 882 depth / 265 CZ; Heron depth 1631–1651, CZ 580–620, SWAPs 131–145; FakeMiami 1226 / 506 / 93; FakeNighthawk 1235 / 506 / 93.
- **E2 Direct Penalty QAOA**: all-to-all 45 depth / 12 CZ; Heron depth 66–69, CZ 18–18, SWAPs 2–2; FakeMiami 68 / 18 / 2; FakeNighthawk 67 / 18 / 2.
- **E2 XY-QAOA**: all-to-all 144 depth / 47 CZ; Heron depth 215–218, CZ 66–66, SWAPs 7–7; FakeMiami 201 / 63 / 6; FakeNighthawk 201 / 63 / 6.
- **E2 Choco-Q**: all-to-all 60 depth / 18 CZ; Heron depth 92–95, CZ 27–27, SWAPs 3–3; FakeMiami 82 / 27 / 3; FakeNighthawk 81 / 27 / 3.
- **E2 Rasengan**: all-to-all 42 depth / 8 CZ; Heron depth 39–42, CZ 8–8, SWAPs 0–0; FakeMiami 42 / 8 / 0; FakeNighthawk 42 / 8 / 0.
- **E3 Direct Penalty QAOA**: all-to-all 105 depth / 32 CZ; Heron depth 156–159, CZ 45–45, SWAPs 7–7; FakeMiami 142 / 45 / 5; FakeNighthawk 140 / 45 / 5.
- **E3 XY-QAOA**: all-to-all 206 depth / 66 CZ; Heron depth 317–323, CZ 93–95, SWAPs 13–13; FakeMiami 292 / 93 / 11; FakeNighthawk 292 / 93 / 11.
- **E3 Choco-Q**: all-to-all 244 depth / 82 CZ; Heron depth 390–391, CZ 122–122, SWAPs 18–18; FakeMiami 342 / 125 / 15; FakeNighthawk 345 / 125 / 15.
- **E3 Rasengan**: all-to-all 214 depth / 42 CZ; Heron depth 249–293, CZ 80–96, SWAPs 16–18; FakeMiami 224 / 54 / 6; FakeNighthawk 228 / 54 / 6.

**E1 — One-Hot.** The one-hot circuits are the only ones whose two-qubit interaction graph is far denser than either lattice (Direct Penalty 84 distinct pairs, max degree 12; XY-QAOA 60 / 9; Choco-Q 54 / 10; Rasengan 13 / 6), so routing dominates their cost and the square lattice (max degree 4) helps all four methods: SWAPs fall by 34–49 % against the best Heron backend (Direct Penalty 89 → 45, XY-QAOA 90 → 47, Choco-Q 338 → 222, Rasengan 131 → 93), native CZ by 13–30 % and depth by 10–25 %. The routing overhead is still large: Direct Penalty needs 291 CZ on Nighthawk against 168 without routing (401 on Heron). FakeMiami and FakeNighthawk give identical CZ, SWAP and physical-qubit counts (same coupling map); only the depth differs by a few layers through the calibration-dependent layout scoring. The noisy E1 feasible rates on FakeMiami are the highest of the four noisy backends for Rasengan (31.7 % vs 5.7–21.8 %), Choco-Q (7.1 % vs 0.8–3.4 %) and Direct Penalty (1.36 % vs 0.82–1.14 %), and within the Heron range for XY-QAOA (0.66 % vs 0.60–0.80 %). The method ordering is the same as on Heron (Rasengan > Choco-Q > Direct Penalty ≈ XY-QAOA). Mean distances of the valid shots stay close to the ideal values for the QAOA methods and Choco-Q; Rasengan's valid shots average 45.1 km on FakeMiami (ideal 42.1 km, Heron 46.2–48.5 km). As on Heron, the one-hot encoding remains unusable under noise for the QAOA methods (≈ 1 % feasible shots).

**E2 — Cardinality.** The 4-qubit cardinality circuits need almost no routing on either lattice (0–7 SWAPs); the interaction graphs (≤ 6 pairs, max degree 3) fit a heavy-hex line as well as a square lattice. Nighthawk changes CZ counts by 0 to −5 % and depth by −11 % to +8 %; Direct Penalty and XY-QAOA are placed on 5 and 6 physical qubits (1–2 routing-only qubits) with the same or fewer SWAPs, a layout choice without CZ cost. The noisy FakeMiami results lie inside the Heron range for every method (Direct Penalty 69.5 % vs 68.0–70.3 %; XY-QAOA 86.5 % vs 80.4–88.0 %; Choco-Q 91.0 % vs 88.8–93.0 %; Rasengan 94.7 % vs 93.6–96.3 %), the ordering Rasengan > Choco-Q > XY-QAOA > Direct Penalty is unchanged, and the mean distances agree with Heron within 0.1 km. For this constraint type the target architecture makes no measurable difference; the encoding does.

**E3 — Weighted Inequality.** The 4-qubit penalty / XY circuits behave like E2 (CZ unchanged at 45 / 93, SWAPs 7 → 5 and 13 → 11). The 8-qubit Choco-Q and Rasengan circuits (4 data + 4 slack qubits; interaction graphs with max degree 7) gain from the square lattice: Rasengan's SWAPs fall from 16 to 6 (−62 %), its CZ from 80 to 54 (−32 %) and its depth from 249 to 224; Choco-Q's depth falls by 12 % (390 → 342) with 15 instead of 18 SWAPs, while its CZ count is 125 against 122 on Heron (the optimiser traded a slightly higher CZ count for lower depth). The noisy FakeMiami results again sit inside the Heron range (Direct Penalty 69.0 %, XY-QAOA 73.5 %, Choco-Q 88.6 %, Rasengan 92.7 %) with the same ordering (Rasengan > Choco-Q > XY-QAOA > Direct Penalty). XY-QAOA gives the best mean distance on every noisy backend (26.4 km on FakeMiami, 26.8–27.5 km on Heron; ideal 25.3 km). Slack equality under noise: Choco-Q 3739 shots (Heron 3149–3882), Rasengan 3310 shots (Heron 2567–3164). The optimal shots of Choco-Q (16) and Rasengan (93) on FakeMiami are noise-induced, as on Heron (ideal: 0 and 46).

**Across constraint types and architectures.** Whether an encoding is feasible and how the four methods rank is set by the constraint type, not by the chip: the feasible-rate ordering of the methods is the same on all four noisy backends in all three experiments (one tie on FakeTorino E1), and the encoding-specific effects (penalty QAOA ≈ 70 % feasible in E2 / E3, XY-QAOA's best distances in E3, Choco-Q / Rasengan ≈ 100 % feasibility in the ideal case) appear unchanged on Nighthawk. What the architecture changes is the cost of the encoding and, where that cost dominates, the noisy feasibility level: the square lattice cuts routing most for the large, densely connected one-hot circuits (E1: −34 to −49 % SWAPs) and for the 8-qubit slack circuits of E3, and not at all for the 4-qubit E2 circuits; correspondingly FakeMiami improves the noisy feasible rate clearly only in E1 (Rasengan 31.7 % vs ≤ 21.8 %, Choco-Q 7.1 % vs ≤ 3.4 %) while its E2 / E3 results fall inside the spread of the three Heron backends. Because FakeMiami's calibration (April 2026) differs from the Heron snapshots (February 2025), the noisy-level differences cannot be attributed to connectivity alone; the compiled resources — identical on FakeMiami and FakeNighthawk — can. The answer to the research question is therefore: constraint type decides which encoding works; target architecture decides what it costs, and the cost difference is large enough to change the noisy outcome only for the largest encoding (one-hot).

## 6. Limitations

- **Fake backends, not hardware.** Noise models are built from stored calibration snapshots (FakeMiami: `ibm_miami` 2026-04-17; Heron: 2025-02-26); no real QPU run was made. Noisy numbers are simulator estimates with one noise seed and one 5 000-shot sample.
- **FakeNighthawk has no representative error data.** Its properties carry an explicit warning from qiskit-ibm-runtime, `refresh()` is not implemented ("fake_nighthawk does not have calibration data to pull"), and it is therefore used for compilation only. No noisy FakeNighthawk results are reported.
- **Different calibration dates and devices.** The Heron vs FakeMiami comparison of noisy results mixes architecture (heavy-hex vs square lattice), calibration date and device quality; only the compiled-resource comparison (depth, CZ, SWAPs, physical qubits) isolates the connectivity effect.
- **Same compilation convention as the Heron evaluation.** Barriers removed, SWAP count read from the layout/routing stage of the preset pass manager (SabreLayout / SabreSwap, seed 12345); native CZ already includes the routing overhead; one transpiler seed only.
- **No re-optimisation under noise.** Ideal-optimised parameters are reused, as in the Heron task, so the noisy results show the effect of noise on the ideal-tuned circuits, not the best each method could reach with noise-aware tuning.
- **Known encoding issues carried over unchanged.** Choco-Q E1 and E3 ideal circuits give 0 optimal shots; the Rasengan E3 driver does not preserve the slack-equality subspace (see the Rasengan findings); optimal shots seen under noise for these circuits are noise-induced.
- **Separate software environment.** FakeMiami needs qiskit-ibm-runtime >= 0.53 (new dependency set, e.g. qiskit-mitigation); it was installed in a separate virtual environment on top of the base packages. The Heron backends were recompiled there and matched the stored Heron compilation exactly, and the Heron snapshot files are identical in both versions, so the two sets of results are directly comparable at the compilation level.
- **Faulty-edge calibration entries.** The snapshots contain CZ entries with gate error 1.0 (see the backend table): FakeMiami 14 of 436, but the Heron snapshots far more (FakeTorino 322 of 600, FakeFez 112 of 704, FakeMarrakesh 162 of 704). The preset pass manager's layout scoring avoids such edges where possible, but they are part of the noise models and are one more reason why the Heron vs FakeMiami noisy comparison mixes device quality with architecture.

