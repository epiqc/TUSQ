#ifdef USE_CUSTATEVEC

// Do nothing if not defined
int main() {
    return 0;
}

#elif defined(USE_CUTENSORNET)

#include "gate.hpp"
#include "gate.hpp"
#include "circuit.hpp"
#include "noise_model.hpp"
#include "trie_circuit.hpp"
#include <iostream>
#include <optional>
#include <string>
#include <getopt.h>

// using scalar_type = std::complex<double>;
using scalar_type = cuDoubleComplex;

void print_usage(const char* program_name) {
    std::cerr << "Usage: " << program_name << " [OPTIONS]\n"
              << "Options:\n"
              << "  -t, --circuit_type <type>  Circuit type: 'trie' or 'regular' (default: regular)\n"
              << "  -n, --n_qubits <num>       Number of qubits (default: 10)\n"
              << "  -s, --shots <num>          Number of shots (default: 1000)\n"
              << "  -h, --help                 Show this help message\n";
}

int main(int argc, char* argv[]) {
    // Default values
    std::string circuit_type = "regular";
    int n_qubits = 20;
    int shots = 100000;

    // Define long options
    static struct option long_options[] = {
        {"circuit_type", required_argument, 0, 't'},
        {"n_qubits", required_argument, 0, 'n'},
        {"shots", required_argument, 0, 's'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    int option_index = 0;

    while ((opt = getopt_long(argc, argv, "t:n:s:h", long_options, &option_index)) != -1) {
        switch (opt) {
            case 't':
                circuit_type = optarg;
                if (circuit_type != "trie" && circuit_type != "regular") {
                    std::cerr << "Error: Invalid circuit_type '" << circuit_type
                              << "'. Use 'trie' or 'regular'.\n";
                    print_usage(argv[0]);
                    return 1;
                }
                break;
            case 'n':
                n_qubits = std::atoi(optarg);
                if (n_qubits <= 0) {
                    std::cerr << "Error: n_qubits must be a positive integer.\n";
                    print_usage(argv[0]);
                    return 1;
                }
                break;
            case 's':
                shots = std::atoi(optarg);
                if (shots <= 0) {
                    std::cerr << "Error: shots must be a positive integer.\n";
                    print_usage(argv[0]);
                    return 1;
                }
                break;
            case 'h':
                print_usage(argv[0]);
                return 0;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    std::cout << "Using circuit type: " << circuit_type << std::endl;
    std::cout << "Number of qubits: " << n_qubits << std::endl;
    std::cout << "Number of shots: " << shots << std::endl;

    /** Example of how the API can be used if you want to programmatically set the circuit and gates */

    std::unique_ptr<QuantumCircuit<scalar_type>> c;

    if (circuit_type == "trie") {
        c = std::make_unique<TrieCircuit<scalar_type>>(false, 0.1f, 100, true, 64);

    } else {
        c = std::make_unique<QuantumCircuit<scalar_type>>(false, 0.1f, 100, true, 64);
    }

    // c->add_gate(GateName::H, {0});
    // c->add_gate(GateName::DepolarizingNoise, {0}, {}, {}, {0.01});

    // for (int i = 1; i < n_qubits; i++) {
    //     c->add_gate(GateName::Cx, {i-1}, {i});
    //     c->add_gate(GateName::DepolarizingNoise2Qubit, {i-1,i}, {}, {}, {0.01});
    // }
    // for (int i = 0; i < n_qubits; i++) {
    //     c->add_gate(GateName::BitFlipNoise, {i}, {}, {}, {0.01});
    // }
    create_qft_circuit(*c, n_qubits, true, true, 0.01);

    StateVector<scalar_type> sv(n_qubits, {0.0,0.0});
    std::vector<int64_t> bond_dims(n_qubits,2);
    sv.set_bond_dims(bond_dims);

    std::chrono::time_point<std::chrono::steady_clock> start = std::chrono::steady_clock::now();
    auto samples = c->circuit_pass_sample(sv, shots, true, std::nullopt, true, 64);
    std::chrono::time_point<std::chrono::steady_clock> end = std::chrono::steady_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cerr << samples.size() << "\n";
    std::cerr << "Time taken for sample generation: " << std::chrono::duration_cast<std::chrono::milliseconds>(diff).count() << " milliseconds\n";

    return 0;
}

#endif // 