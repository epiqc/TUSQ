#!/usr/bin/env python3
"""
Generate reference statevector fixtures for fastSimulator unit tests.

These fixtures are computed with Qiskit and saved as plain-text files
(one amplitude per line: "real imag").  The C++ test
test_statevector_fixtures.cpp reads them and verifies that circuit_pass()
produces an identical statevector.

Qubit-ordering convention
─────────────────────────
Both Qiskit and cuStatevec (used by fastSimulator) treat qubit 0 as the
LEAST significant bit of the statevector index.  A gate that acts on qubit k
in Qiskit maps directly to add_gate(..., {k}, ...) in fastSimulator.

Circuits included
─────────────────
1. bell_state_2q      – H q[0], CX q[0]→q[1]
2. ghz_state_3q       – H q[0], CX q[0]→q[1], CX q[1]→q[2]
3. rotation_3q        – RX(π/3) q[0], RY(π/4) q[1], RZ(π/6) q[2],
                        CX q[0]→q[1], CX q[1]→q[2]
4. qaoa_4q            – H + RX(2β) + RZZ(2γ) ring,  β=0.8975  γ=1.095
                        (values match test_benchmarking.cpp test_qaoa_sv_4)
"""

import os
import math
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def save_fixture(name: str, qc: QuantumCircuit) -> None:
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    sv = Statevector(qc).data
    path = os.path.join(FIXTURE_DIR, f"{name}.txt")
    with open(path, "w") as f:
        for amp in sv:
            f.write(f"{amp.real:.16f} {amp.imag:.16f}\n")
    n_qubits = int(math.log2(len(sv)))
    print(f"  {name}.txt  ({n_qubits} qubits, {len(sv)} amplitudes)")


# ── 1. Bell state ─────────────────────────────────────────────────────────────
# fastSimulator: c.add_gate(H, {0}); c.add_gate(X, {1}, {0})
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
save_fixture("bell_state_2q", qc)

# ── 2. GHZ state (3 qubits) ───────────────────────────────────────────────────
# fastSimulator: c.add_gate(H, {0}); c.add_gate(X, {1}, {0}); c.add_gate(X, {2}, {1})
qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
save_fixture("ghz_state_3q", qc)

# ── 3. Rotation + entanglement (3 qubits) ─────────────────────────────────────
# fastSimulator:
#   c.add_gate(X, {0}, {}, {M_PI/3})  // RX(π/3) on q0
#   c.add_gate(Y, {1}, {}, {M_PI/4})  // RY(π/4) on q1
#   c.add_gate(Z, {2}, {}, {M_PI/6})  // RZ(π/6) on q2
#   c.add_gate(X, {1}, {0})           // CX control=0, target=1
#   c.add_gate(X, {2}, {1})           // CX control=1, target=2
qc = QuantumCircuit(3)
qc.rx(math.pi / 3, 0)
qc.ry(math.pi / 4, 1)
qc.rz(math.pi / 6, 2)
qc.cx(0, 1)
qc.cx(1, 2)
save_fixture("rotation_3q", qc)

# ── 4. 4-qubit QAOA-style (ring topology) ─────────────────────────────────────
# β=0.8975, γ=1.095  (same parameters as test_benchmarking.cpp test_qaoa_sv_4)
# fastSimulator:
#   for i in 0..3: c.add_gate(H, {i})
#   for i in 0..3: c.add_gate(X, {i}, {}, {2*BETA})
#   for i in 0..3: c.add_gate(Rzz, {i, (i+1)%4}, {}, {2*GAMMA})
BETA  = 0.8975
GAMMA = 1.095
qc = QuantumCircuit(4)
for i in range(4):
    qc.h(i)
for i in range(4):
    qc.rx(2 * BETA, i)
for i in range(4):
    qc.rzz(2 * GAMMA, i, (i + 1) % 4)
save_fixture("qaoa_4q", qc)

print("All fixtures written to", FIXTURE_DIR)
