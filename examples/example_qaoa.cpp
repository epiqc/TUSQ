#include "gate.hpp"
#include "circuit.hpp"
#include "noise_model.hpp"
#include "utils.h"
#include <iostream>


// using scalar_type = std::complex<double>;
using scalar_type = cuDoubleComplex;

void counter(std::vector<custatevecIndex_t> const& samples){
    std::unordered_map<int, int> counts; // Map to store occurrences
    int number;

    for (custatevecIndex_t const val : samples) {
        number = static_cast<int> (val);
        if (counts.find(number) == counts.end()) {
            counts[number] = 1;
        } else {
            counts[number] += 1;
        }
    }

    // Print frequency of each entry
    std::cout << "Frequency of entries:" << std::endl;
    for (const auto& pair : counts) {
        std::cout << pair.first << ": " << pair.second << " times" << std::endl;
    }

    return;
}


void read_qaoa_qasm_and_sample(char const * const filepath){
    std::pair<StateVector<scalar_type>, QuantumCircuit<scalar_type>> p = parse_qasm_file<scalar_type>(filepath);
    StateVector<scalar_type> sv (std::move(p.first));
    QuantumCircuit<scalar_type> c (std::move(p.second));

    int shots = 100;
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, shots);
    std::cout << "After sampling: " << samples << std::endl;
    counter(samples);
    return;
}

int main() {
    /** Example of how the API can be used if you want to programmatically set the circuit and gates */
    read_qaoa_qasm_and_sample("QAOA_n30.qasm");
    return 0;
}