# Constraint encodings on IBM Heron fake backends — findings

Noisy evaluation of the four constraint-encoding methods (Direct Penalty QAOA, XY-QAOA, Choco-Q, Rasengan) on the IBM Heron fake backends FakeTorino, FakeFez and FakeMarrakesh. The circuits and parameters are the saved ideal experiments: nothing was re-optimised under noise. Direct Penalty QAOA, XY-QAOA and Choco-Q are the p = 1 circuits of the ideal experiments; Rasengan is the authors' original repeated-and-pruned circuit (not a p = 1 adaptation). Everything in this report is generated from `heron/results/heron_results.json` by `write_report()` in `heron/heron_fake_backend_evaluation.py`.

## 1. Protocol

- shots: 5000 per circuit and backend; simulator seed 42; transpiler optimization level 3, seed 12345; noise model, coupling map and native gates of the fake backend (`AerSimulator.from_backend`); native two-qubit gate CZ.
- parameters: the ideal-optimised angles of every saved experiment are reused unchanged (no re-optimisation under noise).
- verification before every noisy run: (i) the rebuilt logical circuit with the saved parameters reproduces the stored ideal counts exactly (same Aer seed) — `ideal_reproduction_check`; (ii) the compiled circuit has exactly the output distribution of the logical circuit (noiseless statevector on the measured physical qubits, total variation distance < 1e-6) — `compiled_ideal_check`; (iii) every physical qubit of the compiled circuit has noise entries in the noise model — `noise_check`.
- feasibility of a shot = the ORIGINAL constraint of generate_problem.py (E1 one-hot, E2 cardinality, E3 weighted inequality); for Choco-Q / Rasengan on E3 the slack bits are ignored for this metric and the expanded slack equality A·x = b is reported separately (`slack_equality_shots` in the JSON).
- mean distance of valid shots is reported as Undefined when no shot is feasible.

### Backends (qiskit_ibm_runtime fake provider snapshots)

| backend | class | qubits | backend_version | processor | calibration snapshot |
|---|---|---|---|---|---|
| fake_torino | FakeTorino | 133 | 1.0.54 | Heron r1 | 2025-02-26 15:26:08-05:00 |
| fake_fez | FakeFez | 156 | 1.2.8 | Heron r2 | 2025-02-26 15:16:25-05:00 |
| fake_marrakesh | FakeMarrakesh | 156 | 1.0.7 | Heron r2 | 2025-02-26 14:52:45-05:00 |

Environment: qiskit 2.4.1, qiskit_aer 0.17.2, qiskit_ibm_runtime 0.46.1, python 3.13.12

### Verification outcome

- stored ideal counts reproduced bit for bit by the rebuilt circuits with the saved parameters: **all 12 runs**
- compiled circuits reproduce the logical output distribution exactly (max exact TVD 3.3e-10): **yes**
- all physical qubits covered by the noise model: **yes**

## 2. Compiled circuit resources

Logical values are the untranspiled circuits of the ideal experiments (`qubits decl/active` = declared / touched by a gate; `multi-q` = multi-qubit gates of the logical circuit, which are NOT hardware-native counts). Compiled values are after `generate_preset_pass_manager(optimization_level=3)` for the given backend: depth including measurement, native CZ count, SWAPs inserted by layout/routing (each SWAP becomes 3 CZ before further optimisation), physical qubits touched.

| Exp | Method | Circuit | Qubits decl/active | Logical depth | Logical multi-q | FakeTorino depth / CZ / SWAP / phys | FakeFez depth / CZ / SWAP / phys | FakeMarrakesh depth / CZ / SWAP / phys |
|---|---|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | p = 1 | 16 / 16 | 33 | 84 | 614 / 401 / 89 / 16 | 533 / 401 / 91 / 16 | 532 / 401 / 91 / 16 |
| E1 | XY-QAOA | p = 1 | 16 / 16 | 28 | 96 | 494 / 407 / 93 / 17 | 506 / 394 / 90 / 16 | 504 / 394 / 90 / 16 |
| E1 | Choco-Q | p = 1 | 18 / 17 | 244 | 198 | 3188 / 1390 / 338 / 21 | 3089 / 1413 / 343 / 17 | 3111 / 1413 / 343 / 17 |
| E1 | Rasengan | original pruned circuit | 18 / 13 | 122 | 70 | 1651 / 620 / 145 / 20 | 1648 / 580 / 131 / 17 | 1631 / 580 / 131 / 17 |
| E2 | Direct Penalty QAOA | p = 1 | 4 / 4 | 9 | 6 | 67 / 18 / 2 / 4 | 66 / 18 / 2 / 4 | 69 / 18 / 2 / 4 |
| E2 | XY-QAOA | p = 1 | 4 / 4 | 28 | 27 | 215 / 66 / 7 / 4 | 216 / 66 / 7 / 4 | 218 / 66 / 7 / 4 |
| E2 | Choco-Q | p = 1 | 6 / 4 | 47 | 24 | 95 / 27 / 3 / 4 | 92 / 27 / 3 / 4 | 92 / 27 / 3 / 4 |
| E2 | Rasengan | original pruned circuit | 6 / 4 | 42 | 16 | 42 / 8 / 0 / 4 | 39 / 8 / 0 / 4 | 42 / 8 / 0 / 4 |
| E3 | Direct Penalty QAOA | p = 1 | 4 / 4 | 35 | 28 | 159 / 45 / 7 / 4 | 157 / 45 / 7 / 4 | 156 / 45 / 7 / 4 |
| E3 | XY-QAOA | p = 1 | 4 / 4 | 54 | 49 | 317 / 93 / 13 / 4 | 317 / 95 / 13 / 4 | 323 / 95 / 13 / 4 |
| E3 | Choco-Q | p = 1 | 10 / 8 | 191 | 114 | 391 / 122 / 18 / 8 | 391 / 122 / 18 / 8 | 390 / 122 / 18 / 8 |
| E3 | Rasengan | original pruned circuit | 10 / 8 | 211 | 84 | 293 / 96 / 18 / 8 | 249 / 80 / 16 / 8 | 258 / 80 / 16 / 8 |

In the figures the qubit bars are stacked as in the ideal comparison figure: data (solid) + slack (light tint) + ancilla (hatched), plus a dotted part for **routing-only physical qubits** — physical qubits that carry no logical qubit in the initial layout and are touched only by the SWAPs of layout/routing (`physical_qubit_parts` in the JSON, read from the compiler's initial layout). The 2 ancilla qubits that Choco-Q / Rasengan declare are idle in E2 / E3 (no gate) and are not placed on the hardware; in E1 one ancilla is used. Routing-only qubits occur in: E1 XY-QAOA on FakeTorino: 16 data + 0 ancilla + 1 routing-only = 17; E1 Choco-Q on FakeTorino: 16 data + 1 ancilla + 4 routing-only = 21; E1 Rasengan on FakeTorino: 16 data + 1 ancilla + 3 routing-only = 20.

![FakeTorino compiled resources](figures/FakeTorino_circuit_resources_all.png)
![FakeFez compiled resources](figures/FakeFez_circuit_resources_all.png)
![FakeMarrakesh compiled resources](figures/FakeMarrakesh_circuit_resources_all.png)

## 3. Noisy simulation results

Feasible-shot rate (%) with the number of valid shots in brackets, and mean distance of the valid shots (km); 5000 shots each.

| Exp | Method | Ideal feasible % | Ideal mean km | FakeTorino feasible (shots) / mean km | FakeFez feasible (shots) / mean km | FakeMarrakesh feasible (shots) / mean km |
|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | 2.30 % | 49.93 | 0.82 % (41) / 50.59 | 0.92 % (46) / 50.48 | 1.14 % (57) / 50.00 |
| E1 | XY-QAOA | 1.62 % | 47.73 | 0.60 % (30) / 48.67 | 0.80 % (40) / 51.05 | 0.62 % (31) / 49.35 |
| E1 | Choco-Q | 100.00 % | 52.00 | 0.82 % (41) / 53.17 | 1.98 % (99) / 52.53 | 3.38 % (169) / 52.00 |
| E1 | Rasengan | 100.00 % | 42.06 | 5.70 % (285) / 48.48 | 21.80 % (1090) / 46.15 | 16.92 % (846) / 46.16 |
| E2 | Direct Penalty QAOA | 73.26 % | 31.04 | 67.98 % (3399) / 31.00 | 69.80 % (3490) / 31.03 | 70.28 % (3514) / 30.70 |
| E2 | XY-QAOA | 100.00 % | 25.37 | 80.38 % (4019) / 25.96 | 84.96 % (4248) / 25.81 | 88.04 % (4402) / 25.65 |
| E2 | Choco-Q | 100.00 % | 23.83 | 88.80 % (4440) / 24.05 | 91.68 % (4584) / 23.89 | 93.00 % (4650) / 23.89 |
| E2 | Rasengan | 100.00 % | 23.97 | 93.58 % (4679) / 23.99 | 95.68 % (4784) / 24.00 | 96.34 % (4817) / 23.99 |
| E3 | Direct Penalty QAOA | 70.22 % | 33.86 | 69.12 % (3456) / 34.10 | 68.06 % (3403) / 34.03 | 69.48 % (3474) / 34.07 |
| E3 | XY-QAOA | 79.46 % | 25.26 | 71.34 % (3567) / 27.48 | 72.34 % (3617) / 27.30 | 74.12 % (3706) / 26.81 |
| E3 | Choco-Q | 100.00 % | 28.00 | 79.78 % (3989) / 29.79 | 83.86 % (4193) / 29.56 | 88.86 % (4443) / 29.06 |
| E3 | Rasengan | 97.62 % | 39.20 | 89.86 % (4493) / 38.43 | 91.58 % (4579) / 38.90 | 93.72 % (4686) / 38.84 |

![FakeTorino results](figures/FakeTorino_results_all.png)
![FakeFez results](figures/FakeFez_results_all.png)
![FakeMarrakesh results](figures/FakeMarrakesh_results_all.png)

![overview](figures/heron_overview.png)

### E3: expanded slack equality (Choco-Q, Rasengan)

| Method | run | shots with A·x = b (slack equality) | both (equality and original inequality) | inequality only (slack wrong) | equality only | neither |
|---|---|---|---|---|---|---|
| Choco-Q | FakeTorino | 3149 (62.98 %) | 3149 | 840 | 0 | 1011 |
| Choco-Q | FakeFez | 3504 (70.08 %) | 3504 | 689 | 0 | 807 |
| Choco-Q | FakeMarrakesh | 3882 (77.64 %) | 3882 | 561 | 0 | 557 |
| Rasengan | FakeTorino | 2567 (51.34 %) | 2567 | 1926 | 0 | 507 |
| Rasengan | FakeFez | 3164 (63.28 %) | 3164 | 1415 | 0 | 421 |
| Rasengan | FakeMarrakesh | 3142 (62.84 %) | 3142 | 1544 | 0 | 314 |
| Choco-Q | ideal (saved) | 5000 (100.00 %) | 5000 | 0 | 0 | 0 |
| Rasengan | ideal (saved) | 4189 (83.78 %) | 4189 | 692 | 0 | 119 |

## 4. Research questions

### Q1 — lowest compiled depth per constraint and backend

| Exp | backend | lowest compiled depth | fewest native CZ |
|---|---|---|---|
| E1 | FakeTorino | XY-QAOA (494) | Direct Penalty QAOA (401) |
| E1 | FakeFez | XY-QAOA (506) | XY-QAOA (394) |
| E1 | FakeMarrakesh | XY-QAOA (504) | XY-QAOA (394) |
| E2 | FakeTorino | Rasengan (42) | Rasengan (8) |
| E2 | FakeFez | Rasengan (39) | Rasengan (8) |
| E2 | FakeMarrakesh | Rasengan (42) | Rasengan (8) |
| E3 | FakeTorino | Direct Penalty QAOA (159) | Direct Penalty QAOA (45) |
| E3 | FakeFez | Direct Penalty QAOA (157) | Direct Penalty QAOA (45) |
| E3 | FakeMarrakesh | Direct Penalty QAOA (156) | Direct Penalty QAOA (45) |

### Q2 — highest feasible-shot rate under noise

| Exp | backend | highest feasible rate | runner-up |
|---|---|---|---|
| E1 | FakeTorino | Rasengan (5.70 %) | Direct Penalty QAOA (0.82 %) |
| E1 | FakeFez | Rasengan (21.80 %) | Choco-Q (1.98 %) |
| E1 | FakeMarrakesh | Rasengan (16.92 %) | Choco-Q (3.38 %) |
| E2 | FakeTorino | Rasengan (93.58 %) | Choco-Q (88.80 %) |
| E2 | FakeFez | Rasengan (95.68 %) | Choco-Q (91.68 %) |
| E2 | FakeMarrakesh | Rasengan (96.34 %) | Choco-Q (93.00 %) |
| E3 | FakeTorino | Rasengan (89.86 %) | Choco-Q (79.78 %) |
| E3 | FakeFez | Rasengan (91.58 %) | Choco-Q (83.86 %) |
| E3 | FakeMarrakesh | Rasengan (93.72 %) | Choco-Q (88.86 %) |

### Q3 — how noise changes the mean distance of valid shots

| Exp | Method | ideal | FakeTorino | FakeFez | FakeMarrakesh | change (noisy − ideal, range) |
|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | 49.93 km | 50.59 km | 50.48 km | 50.00 km | +0.07 … +0.65 km |
| E1 | XY-QAOA | 47.73 km | 48.67 km | 51.05 km | 49.35 km | +0.94 … +3.32 km |
| E1 | Choco-Q | 52.00 km | 53.17 km | 52.53 km | 52.00 km | +0.00 … +1.17 km |
| E1 | Rasengan | 42.06 km | 48.48 km | 46.15 km | 46.16 km | +4.10 … +6.42 km |
| E2 | Direct Penalty QAOA | 31.04 km | 31.00 km | 31.03 km | 30.70 km | -0.34 … -0.01 km |
| E2 | XY-QAOA | 25.37 km | 25.96 km | 25.81 km | 25.65 km | +0.28 … +0.60 km |
| E2 | Choco-Q | 23.83 km | 24.05 km | 23.89 km | 23.89 km | +0.06 … +0.22 km |
| E2 | Rasengan | 23.97 km | 23.99 km | 24.00 km | 23.99 km | +0.02 … +0.03 km |
| E3 | Direct Penalty QAOA | 33.86 km | 34.10 km | 34.03 km | 34.07 km | +0.17 … +0.24 km |
| E3 | XY-QAOA | 25.26 km | 27.48 km | 27.30 km | 26.81 km | +1.54 … +2.21 km |
| E3 | Choco-Q | 28.00 km | 29.79 km | 29.56 km | 29.06 km | +1.06 … +1.79 km |
| E3 | Rasengan | 39.20 km | 38.43 km | 38.90 km | 38.84 km | -0.77 … -0.30 km |

### Q4 — does lower compiled depth go with better noisy performance?

Spearman rank correlation across the four methods (per experiment and backend) between the compiled depth / native CZ count and (a) the noisy feasible-shot rate, (b) the drop of the feasible-shot rate from ideal to noisy (percentage points). A negative value in (a) and a positive value in (b) would mean 'shallower = better'.

| Exp | backend | ρ(depth, noisy feasible) | ρ(CZ, noisy feasible) | ρ(depth, feasible-rate drop) | ρ(CZ, feasible-rate drop) |
|---|---|---|---|---|---|
| E1 | FakeTorino | +0.80 | +0.60 | +1.00 | +0.80 |
| E1 | FakeFez | +0.80 | +0.80 | +1.00 | +1.00 |
| E1 | FakeMarrakesh | +0.80 | +0.80 | +1.00 | +1.00 |
| E2 | FakeTorino | -0.40 | -0.40 | +0.80 | +0.80 |
| E2 | FakeFez | -0.40 | -0.40 | +0.80 | +0.80 |
| E2 | FakeMarrakesh | -0.40 | -0.40 | +0.80 | +0.80 |
| E3 | FakeTorino | +0.40 | +0.80 | +1.00 | +0.80 |
| E3 | FakeFez | +0.40 | +0.40 | +1.00 | +1.00 |
| E3 | FakeMarrakesh | +0.40 | +0.40 | +1.00 | +1.00 |

Feasible-rate drop (ideal − noisy, percentage points) per method:

| Exp | Method | ideal feasible % | FakeTorino drop | FakeFez drop | FakeMarrakesh drop | compiled depth (Torino/Fez/Marrakesh) |
|---|---|---|---|---|---|---|
| E1 | Direct Penalty QAOA | 2.30 | +1.48 | +1.38 | +1.16 | 614 / 533 / 532 |
| E1 | XY-QAOA | 1.62 | +1.02 | +0.82 | +1.00 | 494 / 506 / 504 |
| E1 | Choco-Q | 100.00 | +99.18 | +98.02 | +96.62 | 3188 / 3089 / 3111 |
| E1 | Rasengan | 100.00 | +94.30 | +78.20 | +83.08 | 1651 / 1648 / 1631 |
| E2 | Direct Penalty QAOA | 73.26 | +5.28 | +3.46 | +2.98 | 67 / 66 / 69 |
| E2 | XY-QAOA | 100.00 | +19.62 | +15.04 | +11.96 | 215 / 216 / 218 |
| E2 | Choco-Q | 100.00 | +11.20 | +8.32 | +7.00 | 95 / 92 / 92 |
| E2 | Rasengan | 100.00 | +6.42 | +4.32 | +3.66 | 42 / 39 / 42 |
| E3 | Direct Penalty QAOA | 70.22 | +1.10 | +2.16 | +0.74 | 159 / 157 / 156 |
| E3 | XY-QAOA | 79.46 | +8.12 | +7.12 | +5.34 | 317 / 317 / 323 |
| E3 | Choco-Q | 100.00 | +20.22 | +16.14 | +11.14 | 391 / 391 / 390 |
| E3 | Rasengan | 97.62 | +7.76 | +6.04 | +3.90 | 293 / 249 / 258 |

### Q5 — most suitable encoding per constraint and QPU (both metrics)

| Exp | backend | highest feasible rate | lowest mean valid distance | optimal shots (max) |
|---|---|---|---|---|
| E1 | FakeTorino | Rasengan (5.70 %) | Rasengan (48.48 km) | XY-QAOA (6) |
| E1 | FakeFez | Rasengan (21.80 %) | Rasengan (46.15 km) | XY-QAOA (7) |
| E1 | FakeMarrakesh | Rasengan (16.92 %) | Rasengan (46.16 km) | Direct Penalty QAOA (8) |
| E2 | FakeTorino | Rasengan (93.58 %) | Rasengan (23.99 km) | XY-QAOA (2156) |
| E2 | FakeFez | Rasengan (95.68 %) | Choco-Q (23.89 km) | XY-QAOA (2321) |
| E2 | FakeMarrakesh | Rasengan (96.34 %) | Choco-Q (23.89 km) | XY-QAOA (2452) |
| E3 | FakeTorino | Rasengan (89.86 %) | XY-QAOA (27.48 km) | XY-QAOA (1952) |
| E3 | FakeFez | Rasengan (91.58 %) | XY-QAOA (27.30 km) | XY-QAOA (2092) |
| E3 | FakeMarrakesh | Rasengan (93.72 %) | XY-QAOA (26.81 km) | XY-QAOA (2254) |

The feasible-shot rate alone does not single out one method: the method with the highest feasible rate is not the one with the lowest mean valid distance in every experiment (see table), so the two metrics have to be read together.

## 5. Conclusions per experiment

**E1 — One-Hot (16 variables).** The compiled circuits are large for every method: 394–407 native CZ with ~90 SWAPs for Direct Penalty QAOA and XY-QAOA (compiled depth 494–614 on 16–17 physical qubits), 580–620 CZ for Rasengan (depth 1631–1651, 17–20 qubits) and 1390–1413 CZ for Choco-Q (depth 3089–3188, 17–21 qubits). Under noise all four methods are far from usable: Direct Penalty 0.82–1.14 % feasible (ideal 2.30 %), XY-QAOA 0.60–0.80 % (ideal 1.62 %), Choco-Q 0.82–3.38 % (ideal 100 %) and Rasengan 5.70–21.80 % (ideal 100 %). The feasibility guarantee of the constraint-preserving circuits (Choco-Q, Rasengan) does not survive 600–1400 noisy CZ gates; Rasengan keeps the highest feasible rate because its compiled circuit is less than half of Choco-Q's. The mean valid distance stays in a 46–53 km band (optimum 40 km) for every method and backend and the optimal route is sampled at most 8 times in 5000 shots (Rasengan 0), so on E1 the only discriminating metric is the feasible-shot rate, and the shallowest circuits (XY-QAOA, Direct Penalty) are NOT the best under noise because their ideal feasible rate is already ≈ 2 %.

**E2 — Cardinality (4 variables).** This is the constraint where the methods differ least in resources and most favourably in robustness. Rasengan compiles to the smallest circuit on all three backends (depth 39–42, 8 CZ, no SWAP), followed by Direct Penalty (66–69, 18 CZ), Choco-Q (92–95, 27 CZ) and XY-QAOA (215–218, 66 CZ). The noisy feasible rates follow the same order: Rasengan 93.6–96.3 %, Choco-Q 88.8–93.0 %, XY-QAOA 80.4–88.0 % (all 100 % ideal), Direct Penalty 68.0–70.3 % (73.3 % ideal). Noise changes the mean valid distance by at most 0.6 km: Choco-Q and Rasengan stay at ≈ 24 km, XY-QAOA at 25.7–26.0 km and Direct Penalty at ≈ 31 km (optimum 22 km). XY-QAOA still returns the optimum most often (2156–2452 shots; Choco-Q 576–642, Direct Penalty 557–610, Rasengan 454–472). Most suitable on every backend: Rasengan or Choco-Q when both metrics are weighted equally, XY-QAOA when the number of optimal samples matters more than the feasible rate.

**E3 — Weighted inequality with slack (4 original variables, 8 data qubits for Choco-Q / Rasengan).** Direct Penalty QAOA compiles to the shallowest circuit (depth 156–159, 45 CZ, 4 physical qubits), then Rasengan (249–293, 80–96 CZ, 8 qubits), XY-QAOA (317–323, 93–95 CZ, 4 qubits) and Choco-Q (390–391, 122 CZ, 8 qubits). The drop of the feasible rate from ideal to noisy follows the compiled depth exactly (Spearman +1.00 on every backend): Direct Penalty −0.7 … −2.2 pp, XY-QAOA −5.3 … −8.1 pp, Rasengan −3.9 … −7.8 pp, Choco-Q −11.1 … −20.2 pp. The absolute ranking under noise is Rasengan 89.9–93.7 % > Choco-Q 79.8–88.9 % > XY-QAOA 71.3–74.1 % > Direct Penalty 68.1–69.5 %, but the mean valid distance ranks the other way round: XY-QAOA 26.8–27.5 km (ideal 25.3), Choco-Q 29.1–29.8 km (ideal 28.0), Direct Penalty ≈ 34 km, Rasengan 38.4–38.9 km (ideal 39.2, optimum 22 km). Rasengan's high feasible rate therefore comes with routes ≈ 17 km above the optimum, a consequence of its driver leaking out of the slack subspace already in the ideal run. The expanded slack equality is kept by 63–78 % of the Choco-Q shots (100 % ideal) and 51–63 % of the Rasengan shots (83.8 % ideal). The optimal 22 km route appears in the noisy Choco-Q (25–49 shots) and Rasengan (111–200 shots) samples more often than in their ideal runs (0 and 46): these are noise-induced bit flips landing on a feasible state, not an improvement of the encodings, and must not be read as such. Most suitable on every backend: XY-QAOA for solution quality, Rasengan or Choco-Q for feasibility; no single encoding wins on both metrics.

**Across backends.** FakeTorino (Heron r1 snapshot) gives the lowest feasible rate in 11 of the 12 method × experiment combinations (exception: E3 Direct Penalty, where the three backends lie within 1.5 pp) and FakeMarrakesh (Heron r2) the highest in 10 of 12 (exceptions: XY-QAOA E1 and Rasengan E1, where the FakeFez layout is better — for Rasengan E1 FakeFez uses 17 physical qubits and 580 CZ against 20 qubits and 620 CZ on FakeTorino). The ranking of the four methods is the same on all three backends in every experiment (one tie: Direct Penalty and Choco-Q both 41 valid shots on FakeTorino E1).

**Depth vs noisy performance (Q4).** Within one experiment the loss of feasibility caused by noise grows monotonically with the compiled depth (Spearman +1.00 between depth and the feasible-rate drop in E1 and E3, +0.80 in E2, on every backend). The absolute noisy feasible rate, however, is not ordered by depth: in E1 the correlation is even positive (+0.80), because the deepest circuits (Choco-Q, Rasengan) start from 100 % ideal feasibility while the shallow QAOA circuits start from ≈ 2 %. Lower compiled depth is a necessary condition for keeping feasibility under noise, not a sufficient one for good noisy performance.

## 6. Limitations

- **Fake backends, not hardware.** FakeTorino / FakeFez / FakeMarrakesh are calibration snapshots (dates in Section 1) with the Aer noise model built from them (gate errors, readout errors, T1/T2 relaxation). Real-device results drift with calibration and include effects the model does not contain (crosstalk, leakage, drift during a job). No real QPU job was run.
- **No re-optimisation under noise.** The ideal-optimised parameters are reused; a noise-aware optimisation could change the ranking of the methods. This is by design of the task (same circuits as the ideal experiments).
- **Different circuit families.** Direct Penalty QAOA, XY-QAOA and Choco-Q are p = 1 circuits; Rasengan is the authors' repeated-and-pruned mixer-only circuit with its own classical loop. Depth and gate counts are therefore not 'same algorithm, different encoding' comparisons.
- **Known encoding issues carry over unchanged.** The Rasengan E3 driver leaks out of the slack-equality subspace (see `rasengan/verification/rasengan_constraint_support.json`), and Choco-Q E1 / E3 and Rasengan E1 reach 100 % ideal feasibility but never sample the optimum (0 optimal shots in the ideal runs); noise is added on top of these ideal behaviours.
- **Compiled-circuit check.** The equivalence of the compiled and the logical circuit is verified on exact output probabilities (noiseless statevector of the compiled circuit on its measured physical qubits). A first attempt compared two 5 000-shot samples; that is not a valid check for the 16-qubit E1 circuits (TVD ≈ 0.36 between the stored ideal sample and the exact distribution) and was replaced before the final run; all E2/E3 numbers of the first attempt were reproduced identically.
- **Compilation convention.** Barriers of the logical builders are removed before compilation (they would block optimisation level 3). The SWAP count is read from the layout/routing stage of the preset pass manager (SabreLayout / SabreSwap); after basis translation and optimisation the SWAPs are absorbed into the CZ count, so 'native CZ' already includes routing overhead. Logical depths and logical multi-qubit gate counts are NOT hardware-native numbers.
- **XY-QAOA ideal run convention.** The XY-QAOA ideal experiment decomposed the XY mixer with `transpile(optimization_level=0)` before simulation; the same decomposed circuit is the logical input here, so the reproduction check holds, but its logical depth counts that decomposition.
- **Simulation cost.** Aer selects density_matrix for the 4- and 8-qubit circuits and statevector trajectories for the 16–21-qubit E1 circuits; the E1 Choco-Q circuit (≈3 000 compiled gates on 21 physical qubits) dominates the runtime. Results are seeded and reproducible but a different simulator seed changes the counts by sampling noise (TVD of a 5 000-shot sample vs the exact distribution: see `tvd_stored_ideal_counts_vs_exact_logical_probabilities` in the JSON).
- **Single parameter set, single seed.** One optimised parameter set per method (from the ideal experiments), one noisy sample of 5 000 shots per backend; no error bars across optimisation restarts or noise seeds.
- **Software.** mqt.ddsim, nevergrad and gurobipy are not installed and are stubbed for the authors' Rasengan / Choco-Q imports (not used by these circuits).
