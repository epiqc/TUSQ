// This example only compiles when COMPUTATION_BACKEND=distributed_custatevec
// Build:  cmake -DCOMPUTATION_BACKEND=distributed_custatevec ..  &&  make
#ifdef USE_DISTRIBUTED_CUSTATEVEC

#include "gate.hpp"
#include "circuit.hpp"
#include "statevector/dist_csvstatevector.hpp"  // for casting to inspect internals
#include <iostream>
#include <iomanip>
#include <map>

using scalar_type = cuDoubleComplex;

// ---------------------------------------------------------------------------
// Helper: print the sample bitstring distribution (count per outcome)
// ---------------------------------------------------------------------------
static void print_distribution(std::vector<custatevecIndex_t> const& samples,
                               int n_qubits) {
    std::map<custatevecIndex_t, int> counts;
    for (auto idx : samples) counts[idx]++;

    std::cout << "\nMeasurement distribution (" << samples.size() << " shots):\n";
    for (auto const& [idx, cnt] : counts) {
        // Print as a binary bit-string (qubit 0 = LSB)
        std::cout << "  |";
        for (int q = n_qubits - 1; q >= 0; q--)
            std::cout << ((idx >> q) & 1);
        std::cout << "> : " << cnt << "\n";
    }
}

// ---------------------------------------------------------------------------
// Helper: show which GPUs host which sub-statevectors
// ---------------------------------------------------------------------------
static void print_distribution_info(DistCSVStateVector<scalar_type> const& sv) {
    std::cout << "\n--- Multi-GPU distribution ---\n";
    std::cout << "  Total qubits    : " << sv.get_n_qubits()    << "\n";
    std::cout << "  Global bits     : " << sv.get_n_global_bits() << "  (select sub-SV)\n";
    std::cout << "  Local  bits     : " << sv.get_n_local_bits()  << "  (within sub-SV)\n";
    std::cout << "  Sub-SVs (GPUs)  : " << sv.get_n_sub_svs()  << "\n";
    auto const& devs = sv.get_devices();
    for (int i = 0; i < sv.get_n_sub_svs(); i++)
        std::cout << "    sub-SV[" << i << "] -> GPU " << devs[i] << "\n";

    std::cout << "  Logical→physical qubit mapping:\n";
    auto const& l2p = sv.get_logical_to_physical();
    for (int l = 0; l < (int)l2p.size(); l++) {
        int p = l2p[l];
        std::cout << "    q" << l << " -> phys " << p
                  << (p >= sv.get_n_local_bits() ? "  [GLOBAL/pivot]" : "  [local]")
                  << "\n";
    }
    std::cout << "------------------------------\n\n";
}

// ---------------------------------------------------------------------------
// Example 1: Bell state  (2 qubits, potentially 2 GPUs)
// ---------------------------------------------------------------------------
static void example_bell_state(int n_gpus = 0) {
    std::cout << "====================================================\n";
    std::cout << "Example 1 - Bell state  (H on q0, CNOT q0→q1)\n";
    std::cout << "====================================================\n";

    const int n_qubits = 2;

    // Build circuit: |00> -> H(0) -> CNOT(0,1) -> Bell state
    QuantumCircuit<scalar_type> c;
    c.add_gate(GateName::H,  /*targets=*/{0});
    c.add_gate(GateName::Cx, /*targets=*/{0}, /*controls=*/{1});

    // Create distributed statevector, initialised to |00>
    StateVector<scalar_type> sv(n_qubits, {0.0, 0.0}, /*do_init=*/false, n_gpus);
    sv.set_element(0, {1.0, 0.0});   // |00>

    print_distribution_info(static_cast<DistCSVStateVector<scalar_type>&>(sv));

    // Apply the circuit: gates are automatically swapped to local if they
    // target a global qubit – all transparent to the caller.
    c.circuit_pass(sv);

    // Pull results back to CPU and display
    auto const& vals = sv.get_statevec_values();
    std::cout << "State-vector amplitudes after circuit (physical ordering):\n";
    for (std::size_t i = 0; i < vals.size(); i++) {
        std::cout << "  |" << i << "> : ("
                  << std::fixed << std::setprecision(4)
                  << cuCreal(vals[i]) << ", " << cuCimag(vals[i]) << ")\n";
    }

    // Sample the result directly using the low-level sampler API
    const int n_shots = 1000;
    sv.init_sampler(n_shots, /*use_computation_sv=*/false);
    sv.sample_sv(n_shots);
    sv.deinit_sampler(/*keep_compute=*/false);

    print_distribution(sv.get_sample_indices(), n_qubits);
}

// ---------------------------------------------------------------------------
// Example 2: QFT circuit  (n_qubits chosen large enough to exercise global
//                          qubit swaps when more than 1 GPU is available)
// ---------------------------------------------------------------------------
static void example_qft_with_sampling(int n_gpus = 0) {
    std::cout << "\n====================================================\n";
    std::cout << "Example 2 - QFT  (n_qubits=4, circuit_pass + sample)\n";
    std::cout << "====================================================\n";

    const int n_qubits = 4;
    const int n_shots  = 2000;

    // Build a noiseless QFT circuit
    QuantumCircuit<scalar_type> c;
    create_qft_circuit(c, n_qubits, /*add_bitflip=*/false, /*add_depolarizing=*/false, /*prob=*/0.0f);

    // Initialise to |0...0>
    StateVector<scalar_type> sv(n_qubits, {0.0, 0.0}, /*do_init=*/false, n_gpus);
    sv.set_element(0, {1.0, 0.0});

    auto& dist_sv = static_cast<DistCSVStateVector<scalar_type>&>(sv);
    print_distribution_info(dist_sv);

    // circuit_pass: applies every gate.  Gates whose logical target qubit
    // currently maps to a global physical slot are transparently swapped.
    c.circuit_pass(sv);

    // Show state-vector (first 8 elements)
    auto const& vals = sv.get_statevec_values();
    std::cout << "First 8 amplitudes after QFT (physical ordering):\n";
    for (std::size_t i = 0; i < std::min((std::size_t)8, vals.size()); i++) {
        std::cout << "  |" << i << "> : ("
                  << std::fixed << std::setprecision(5)
                  << cuCreal(vals[i]) << ", " << cuCimag(vals[i]) << ")\n";
    }

    // Qubit mapping after circuit (may have changed due to pivot swaps)
    std::cout << "\nQubit mapping after circuit_pass:\n";
    auto const& l2p = dist_sv.get_logical_to_physical();
    for (int l = 0; l < n_qubits; l++) {
        int p = l2p[l];
        std::cout << "  q" << l << " -> phys " << p
                  << (p >= dist_sv.get_n_local_bits() ? " [GLOBAL]" : " [local]")
                  << "\n";
    }

    // Sample using the multi-GPU sampler
    sv.init_sampler(n_shots, /*use_computation_sv=*/false);
    sv.sample_sv(n_shots);
    sv.deinit_sampler();

    print_distribution(sv.get_sample_indices(), n_qubits);
}

// ---------------------------------------------------------------------------
// Example 3: manual gate application + sampling  (no QuantumCircuit wrapper)
// ---------------------------------------------------------------------------
static void example_manual_gates(int n_gpus = 0) {
    std::cout << "\n====================================================\n";
    std::cout << "Example 3 - Manual gate application and sampling\n";
    std::cout << "  Builds GHZ state on 3 qubits: H(0), CX(0->1), CX(0->2)\n";
    std::cout << "====================================================\n";

    const int n_qubits = 3;
    const int n_shots  = 500;

    StateVector<scalar_type> sv(n_qubits, {0.0, 0.0}, /*do_init=*/false, n_gpus);
    sv.set_element(0, {1.0, 0.0});   // |000>

    print_distribution_info(static_cast<DistCSVStateVector<scalar_type>&>(sv));

    // Allocate GPU sub-SVs
    sv.init_computation_sv();

    // H on qubit 0
    HGate<scalar_type> h({}, {0});
    h.apply_gate(sv);

    // CX: control=0, target=1
    CxGate<scalar_type> cx01({0}, {1});
    cx01.apply_gate(sv);

    // CX: control=0, target=2
    CxGate<scalar_type> cx02({0}, {2});
    cx02.apply_gate(sv);

    // Copy result back to CPU
    sv.deinit_computation_sv();

    auto const& vals = sv.get_statevec_values();
    std::cout << "State-vector amplitudes (GHZ state, physical ordering):\n";
    for (std::size_t i = 0; i < vals.size(); i++) {
        double re = cuCreal(vals[i]), im = cuCimag(vals[i]);
        if (std::abs(re) > 1e-6 || std::abs(im) > 1e-6) {
            std::cout << "  |" << i << "> : ("
                      << std::fixed << std::setprecision(4)
                      << re << ", " << im << ")\n";
        }
    }

    // Re-upload and sample
    sv.init_sampler(n_shots, /*use_computation_sv=*/false);
    sv.sample_sv(n_shots);
    sv.deinit_sampler();

    print_distribution(sv.get_sample_indices(), n_qubits);
}

// ---------------------------------------------------------------------------
// Usage: example_distributed_statevec [n_gpus]
//   n_gpus  Number of GPUs to use (must be a power of 2).
//           Omit or pass 0 to auto-detect (all available GPUs).
int main(int argc, char** argv) {
    const int n_gpus = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (n_gpus != 0)
        std::cout << "Using " << n_gpus << " GPU(s) (forced via argv)\n";
    else
        std::cout << "Using auto-detected GPU count\n";

    example_bell_state(n_gpus);
    example_qft_with_sampling(n_gpus);
    example_manual_gates(n_gpus);
    return 0;
}

#else // not USE_DISTRIBUTED_CUSTATEVEC

#include <iostream>
int main() {
    std::cerr << "This example requires COMPUTATION_BACKEND=distributed_custatevec.\n"
              << "Rebuild with:  cmake -DCOMPUTATION_BACKEND=distributed_custatevec ..\n";
    return 1;
}

#endif // USE_DISTRIBUTED_CUSTATEVEC
