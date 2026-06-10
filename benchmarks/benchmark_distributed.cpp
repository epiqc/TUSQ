#ifdef USE_DISTRIBUTED_CUSTATEVEC

#include <cuda_runtime_api.h>
#include <cuComplex.h>
#include <custatevec.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include "gate.hpp"
#include "circuit.hpp"
#include "trie_circuit.hpp"
#include <chrono>
#include <iostream>

#define M_PI 3.14159265358979323846

using scalar_type = cuDoubleComplex;

// Usage: benchmark_distributed [n_gpus]
//   n_gpus  Number of GPUs to use (must be a power of 2).
//           Omit or pass 0 to auto-detect (all available GPUs).
int main(int argc, char** argv) {
    const int    n_qubits     = 33;
    const int    n_shots      = 32000;
    const int    circuit_depth = 2;
    const int    n_gpus       = (argc > 1) ? std::atoi(argv[1]) : 0;

    // Fixed QAOA parameters (one value per depth layer)
    std::vector<float> beta  = {1.135f, 1.135f};
    std::vector<float> gamma = {1.153f, 1.153f};

    std::cerr << "Benchmark: distributed custatevec, QAOA circuit\n";
    std::cerr << "  n_qubits     = " << n_qubits     << "\n";
    std::cerr << "  circuit_depth= " << circuit_depth << "\n";
    std::cerr << "  n_shots      = " << n_shots       << "\n";
    std::cerr << "  n_gpus       = " << (n_gpus == 0 ? "auto" : std::to_string(n_gpus)) << "\n";

    // Build noiseless QAOA circuit
    QuantumCircuit<scalar_type> c{false, 0.1f, 100, true, 64};
    create_qaoa_circuit(c, n_qubits, circuit_depth,
                        beta, gamma,
                        /*add_bitflip=*/true,
                        /*add_depolarizing=*/true,
                        /*prob=*/0.001f);

    // Initialise statevector to |0...0>
    StateVector<scalar_type> sv(n_qubits, {0.0, 0.0}, /*do_init=*/false, n_gpus);
    sv.set_element(0, {1.0, 0.0});

    // Print distribution info (global/local bit split, GPU assignment)
    {
        auto& dist_sv = static_cast<DistCSVStateVector<scalar_type>&>(sv);
        std::cerr << "  n_global_bits= " << dist_sv.get_n_global_bits() << "\n";
        std::cerr << "  n_local_bits = " << dist_sv.get_n_local_bits()  << "\n";
        std::cerr << "  n_sub_svs    = " << dist_sv.get_n_sub_svs()     << "\n";
    }

    auto const t_start = std::chrono::steady_clock::now();

    std::vector<custatevecIndex_t> samples =
        c.circuit_pass_sample(sv, n_shots, /*randomize=*/true, std::nullopt, true, 64);

    auto const t_end = std::chrono::steady_clock::now();
    auto const elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();

    std::cerr << "Time taken (circuit + sampling): " << elapsed_ms << " ms\n";
    // Print just the milliseconds to stdout for easy CSV capture
    std::cout << elapsed_ms << std::endl;

    return 0;
}

#else // not USE_DISTRIBUTED_CUSTATEVEC

#include <iostream>
int main() {
    std::cerr << "benchmark_distributed requires COMPUTATION_BACKEND=distributed_custatevec.\n"
              << "Rebuild with:  cmake -DCOMPUTATION_BACKEND=distributed_custatevec ..\n";
    return 1;
}

#endif // USE_DISTRIBUTED_CUSTATEVEC
