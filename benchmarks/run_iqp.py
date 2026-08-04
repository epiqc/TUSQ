"""
Cirq -> QASM -> Qiskit -> TUSQ pipeline.

1. Build a circuit in Cirq.
2. Export it to OpenQASM 2.0.
3. Load the QASM into a Qiskit circuit.
4. Transpile to the basis gate set: h, x, sx, y, z, cx, rx, ry, rzz, u2, u3.
5. Run it on the TUSQ GPU simulator (build/tusq) and compute the expectation
   value of Z on qubit 0 (<Z0>) from the returned samples.
"""

import subprocess

import cirq

from qiskit import QuantumCircuit, qasm2, transpile


# Target basis for transpilation. Matches everything src/qasm/qasm_parser.cpp
# recognizes, so the transpiled circuit is guaranteed to be TUSQ-parseable.
BASIS_GATES = ["h", "x", "sx", "y", "z", "cx", "rx", "ry", "rzz", "u2", "u3"]

TUSQ_BINARY = "./build/tusq"
QASM_OUTPUT_PATH = "benchmarks/iqp_circuit.qasm"
N_SHOTS = 10000


def build_cirq_circuit() -> cirq.Circuit:
    """A small example circuit. Replace with your own."""
    # q0, q1 = cirq.LineQubit.range(2)
    # circuit = cirq.Circuit(
    #     cirq.H(q0),
    #     cirq.CNOT(q0, q1),
    #     cirq.rx(0.5).on(q0),
    #     cirq.ry(1.2).on(q1),
    # )
    circuit = cirq.read_json("benchmarks/test.json")
    return circuit


def cirq_to_qasm(circuit: cirq.Circuit) -> str:
    """Export a Cirq circuit to an OpenQASM 2.0 string."""
    return circuit.to_qasm()


def qasm_to_qiskit(qasm_str: str) -> QuantumCircuit:
    """Load an OpenQASM 2.0 string into a Qiskit circuit."""
    return QuantumCircuit.from_qasm_str(qasm_str)


def compile_to_basis(qc: QuantumCircuit) -> QuantumCircuit:
    """Transpile the circuit down to the requested basis gate set."""
    return transpile(qc, basis_gates=BASIS_GATES, optimization_level=1)


def write_qasm(qc: QuantumCircuit, path: str) -> None:
    """Drop measurements/resets and write the circuit out as OpenQASM 2.0."""
    qc = qc.remove_final_measurements(inplace=False)
    with open(path, "w") as f:
        f.write(qasm2.dumps(qc))


def build_tusq() -> None:
    """Build the tusq CLI binary, the same way benchmark.py builds its targets."""
    subprocess.run(
        "cmake -B build && cmake --build build --target tusq",
        shell=True, check=True,
    )


def run_tusq_samples(qasm_path: str, n_shots: int) -> list[str]:
    """Run the circuit on the TUSQ GPU simulator, returning one bitstring per shot."""
    cmd = [TUSQ_BINARY, "--shots", str(n_shots), "--output", "samples", qasm_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running command: {' '.join(cmd)}")
        print(f"Error message: {result.stderr}")
        raise RuntimeError("tusq simulation failed")
    return result.stdout.splitlines()


def expectation_z0_from_samples(samples: list[str]) -> float:
    """<Z0>: expectation value of Z on qubit 0, estimated from sampled bitstrings.

    to_bitstring() (src/tusq.cpp) puts qubit 0 in the last character.
    """
    signs = [1 if bitstring[-1] == "0" else -1 for bitstring in samples]
    return sum(signs) / len(signs)


def main() -> None:
    cirq_circuit = build_cirq_circuit()
    print("=== Cirq circuit ===")
    print(cirq_circuit)

    qasm_str = cirq_to_qasm(cirq_circuit)
    print("\n=== OpenQASM 2.0 ===")
    print(qasm_str)

    qc = qasm_to_qiskit(qasm_str)
    print("=== Qiskit circuit (from QASM) ===")
    print(qc.draw(output="text"))

    qc_basis = compile_to_basis(qc)
    print("\n=== Transpiled to basis gates ===")
    print("basis:", BASIS_GATES)
    print("op counts:", dict(qc_basis.count_ops()))
    print(qc_basis.draw(output="text"))

    write_qasm(qc_basis, QASM_OUTPUT_PATH)
    print(f"\n=== Wrote {QASM_OUTPUT_PATH} ===")

    print("\n=== Building tusq ===")
    build_tusq()

    print(f"\n=== Running on TUSQ ({N_SHOTS} shots) ===")
    samples = run_tusq_samples(QASM_OUTPUT_PATH, N_SHOTS)

    z0 = expectation_z0_from_samples(samples)
    print(f"\n<Z0> = {z0:.6f}")


if __name__ == "__main__":
    main()