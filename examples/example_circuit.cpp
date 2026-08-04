#include "gate.hpp"
#include "circuit.hpp"
#include "noise_model.hpp"
#include <trie_circuit.hpp>
#include <iostream>
#include <optional>

// using scalar_type = std::complex<double>;
using scalar_type = cuDoubleComplex;

int main() {
    /** Example of how the API can be used if you want to programmatically set the circuit and gates */
    TrieCircuit<scalar_type> c {true};
    int n_qubits = 4;
    // create_cuccaro_adder_circuit_complete(c, n_qubits, false, false, 0.0f, std::make_optional(std::vector<bool>{true, false}));
    // create_qft_circuit(c, n_qubits, true, true, 0.0001f);
    create_qaoa_circuit(c, n_qubits, 2, {2.1299f, 2.0242f}, {1.1156f, 1.0171f}, false, false, 0.0f);
    // c.add_gate(GateName::H, {2});
    // c.add_gate(GateName::DepolarizingNoise, {0}, {}, {}, {0.1});
    // c.add_gate(GateName::X, {0}, {1});
    // c.add_gate(GateName::DepolarizingNoise, {0}, {}, {}, {0.7, 0.1, 0.1, 0.1});
    // c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.9, 0.1});
    // c.add_gate(GateName::BitFlipNoise, {1}, {}, {}, {0.9, 0.1});    
    StateVector<scalar_type> sv(n_qubits, {0.0,0.0});
    sv.set_element(0, {1.0,0.0});
    int shots = 10;
    c.circuit_pass(sv);
    auto vec = sv.get_statevec_values();
    for (int i = 0; i < vec.size(); i++) {
        std::cout << i << ": " << "{" << cuCreal(vec[i]) << ", " << cuCimag(vec[i]) << "}\n";
    }
    return 0;
}