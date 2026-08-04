#include "gate.hpp"
#include "circuit.hpp"
#include "trie_circuit.hpp"
#include "noise_model.hpp"
#include <iostream>

// using scalar_type = std::complex<double>;
using scalar_type = cuDoubleComplex;

int main() {
    /** Example of how the API can be used if you want to load from a QASM file */
    // std::pair<StateVector<scalar_type>, TrieCircuit<scalar_type>> p = parse_qasm_file_trie<scalar_type>("../examples/q4bio_transpiled.qasm", true, true, 0.01f);
    std::pair<StateVector<scalar_type>, TrieCircuit<scalar_type>> p = parse_qasm_file_trie<scalar_type>("../examples/q4bio_transpiled.qasm", true, true, 1e-5f);
    StateVector<scalar_type> sv (std::move(p.first));
    TrieCircuit<scalar_type> c (std::move(p.second));

    int n_shots = 1000000;
    std::chrono::time_point<std::chrono::steady_clock> const start = std::chrono::steady_clock::now();
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, n_shots, true, std::nullopt, true, 64);
    std::chrono::time_point<std::chrono::steady_clock> const end = std::chrono::steady_clock::now();
    std::chrono::duration<double> const diff = end - start;
    std::cerr << "Time taken for circuit pass: " << std::chrono::duration_cast<std::chrono::milliseconds>(diff).count() << " milliseconds\n";
    return 0;
}