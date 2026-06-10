#include <cuComplex.h>

#include "helper.hpp"
#include "gate.hpp"
#include "noise_model.hpp"
#include "gate_commutation.hpp"
#include "circuit.hpp"
#include "trie_circuit.hpp"

#include <memory>
#include <utility>
#include <vector>
#include <random>
#include <chrono>
#include <getopt.h>
#include <cassert>

using scalar_type = cuDoubleComplex;

static void do_benchmark(TrieCircuit<scalar_type>& c, int const n_qubits, int const n_shots, int const n_threads, std::string const& circuit_type) {
    std::chrono::time_point<std::chrono::steady_clock> start = std::chrono::steady_clock::now();
    std::map<std::vector<uint8_t>, int> realizations = c.generate_circuit_realizations(n_qubits, n_shots, n_threads);
    std::chrono::time_point<std::chrono::steady_clock> end = std::chrono::steady_clock::now();
    std::cerr << "Time taken for sample generation: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " milliseconds\n";
    std::cerr << "Number of realizations: " << realizations.size() << "\n";

    // 1. Naive gate counts (sum over all shots)
    std::size_t num_gates_naive = 0;
    for (auto const& realization : realizations) {
        num_gates_naive += c.get_gate_count(realization.first) * realization.second;
    }

    // 2. ER Tracking gate counts (unique realizations only)
    std::size_t num_gates_er_tracking = 0;
    for (auto const& realization : realizations) {
        num_gates_er_tracking += c.get_gate_count(realization.first);
    }

    // 3. Tracking + Commutation
    start = std::chrono::steady_clock::now();
    CircuitCommuter<scalar_type> er_commuter(c.get_gates(), realizations, n_qubits, n_threads);
    std::map<std::vector<uint8_t>, int> final_realizations = er_commuter();
    end = std::chrono::steady_clock::now();
    std::cerr << "Number of realizations after commutation: " << final_realizations.size() << "\n";
    std::cerr << "Time taken for gate commutation: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " milliseconds\n";

    std::size_t num_gates_tracking_and_commutation = 0;
    for (auto const& realization : final_realizations) {
        num_gates_tracking_and_commutation += c.get_gate_count(realization.first);
    }

    // 4. Tracking + Pruning (smart sampling on realizations, no commutation)
    start = std::chrono::steady_clock::now();
    auto direct_smart_samples = c.apply_smart_sampling(realizations);
    end = std::chrono::steady_clock::now();
    std::cerr << "Time taken for smart sampling (no commutation): " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " milliseconds\n";

    std::size_t num_gates_tracking_and_pruning = 0;
    for (auto const& realization : direct_smart_samples) {
        num_gates_tracking_and_pruning += c.get_gate_count(realization.first);
    }

    // 5. Tracking + Commutation + Pruning
    start = std::chrono::steady_clock::now();
    auto smart_samples = c.apply_smart_sampling(final_realizations);
    end = std::chrono::steady_clock::now();
    std::cerr << "Time taken for smart sampling (after commutation): " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " milliseconds\n";

    std::size_t num_gates_tracking_commutation_and_pruning = 0;
    for (auto const& realization : smart_samples) {
        num_gates_tracking_commutation_and_pruning += c.get_gate_count(realization.first);
    }

    // 6. Tracking + Trie (no commutation, no pruning)
    start = std::chrono::steady_clock::now();
    c.populate_trie(realizations, 1);
    end = std::chrono::steady_clock::now();
    std::cerr << "Time taken for trie creation (no commutation): " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " milliseconds\n";
    std::size_t num_gates_tracking_and_trie = c.get_gate_count_tree();

    // 7. All optimizations (commutation + pruning + trie)
    start = std::chrono::steady_clock::now();
    c.populate_trie(smart_samples, 1);
    end = std::chrono::steady_clock::now();
    std::cerr << "Time taken for trie creation (all optimizations): " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " milliseconds\n";
    std::size_t num_gates_all_optimizations = c.get_gate_count_tree();

    std::cout << circuit_type << "," << n_qubits << "," << n_shots << ","
              << num_gates_naive << ","
              << num_gates_er_tracking << ","
              << num_gates_tracking_and_trie << ","
              << num_gates_tracking_and_pruning << ","
              << num_gates_tracking_and_commutation << ","
              << num_gates_tracking_commutation_and_pruning << ","
              << num_gates_all_optimizations << "\n";
}

// Parses comma-separated floats into a vector<float>
std::vector<float> parse_floats(const std::string& str) {
    std::vector<float> values;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        try {
            values.push_back(std::stof(token));
        } catch (...) {
            std::cerr << "Error: Invalid float value '" << token << "' in input string.\n";
            exit(EXIT_FAILURE);
        }
    }
    return values;
}

int main(int argc , char** argv){
    int n_qubits = 0;
    int n_shots = 0;
    bool add_bitflip_noise = false;
    bool add_depolarizing_noise = false;
    double prob = 0.0;
    std::vector<float> beta;
    std::vector<float> gamma;
    int circuit_depth = 1;
    bool smart_sampling = false;
    bool random_key = true;
    std::string secret_key;
    std::string circuit_type;
    float total_fidelity = 0.0f;
    bool fix_keys = false;
    int num_runs_smart_sampling = 10;
    int global_process_id = 0;

    struct option long_options[] = {
        {"n_qubits", required_argument, 0, 'q'},
        {"n_shots", required_argument, 0, 's'},
        {"add_bitflip_noise", no_argument, 0, 'n'},
        {"add_depolarizing_noise", no_argument, 0, 'd'},
        {"add_smart_sampling", no_argument, 0, 'o'},
        {"prob", required_argument, 0, 'p'},
        {"beta", required_argument, 0, 'b'},
        {"gamma", required_argument, 0, 'g'},
        {"circuit_depth", required_argument, 0, 'c'},
        {"circuit_type", required_argument, 0, 't'},
        {"secret_key", required_argument, 0, 'k'},
        {"fix_keys", no_argument, 0, 'f'},
        {"num_runs_smart_sampling", required_argument, 0, 'r'},
        {"global_process_id", required_argument, 0, 'i'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "q:s:ndop:b:g:c:t:k:fr:i:", long_options, NULL)) != -1) {
        switch (opt) {
            case 'q':
                n_qubits = std::atoi(optarg);
                break;
            case 's':
                n_shots = std::atoi(optarg);
                break;
            case 'n':
                std::cerr << "Adding Bit Flip Noise\n";
                add_bitflip_noise = true;
                break;
            case 'd':
                std::cerr << "Adding Depolarizing Noise\n";
                add_depolarizing_noise = true;
                break;
            case 'o':
                std::cerr << "Using smart sampling\n";
                smart_sampling = true;
                break;
            case 'p':
                prob = std::atof(optarg);
                break;
            case 'b':
                beta = parse_floats(optarg);
                break;
            case 'g':
                gamma = parse_floats(optarg);
                break;
            case 'c':
                circuit_depth = std::atoi(optarg);
                break;
            case 't':
                std::cerr << "Circuit: " << optarg << "\n"; 
                circuit_type = optarg;
                break;
            case 'k':
                secret_key = optarg;
                random_key = false;
                break;
            case 'f':
                fix_keys = true;
                break;
            case 'r':
                num_runs_smart_sampling = std::atoi(optarg);
                break;
            case 'i':
                global_process_id = std::atoi(optarg);
                break;
            default:
                fprintf(stderr, "Usage: %s --n_qubits <int> --n_shots <int> [--add_bitflip_noise] [--add_depolarizing_noise] [--prob <double>] --beta <float> --gamma <float> --circuit_type <string>\n", argv[0]);
                exit(EXIT_FAILURE);
        }
    }

    int n_data = n_qubits;
    if (circuit_type == "bv") {
        n_data = n_qubits - 1;
    } else if (circuit_type == "adder") {
        n_data = n_qubits - 2;
    }
    std::vector<bool> secret_vec (n_data, false);
    

    if (add_depolarizing_noise && prob == 0.0) {
        fprintf(stderr, "Error: --prob must be provided when --add_depolarizing_noise is set.\n");
        exit(EXIT_FAILURE);
    }

    if (random_key) { 
        std::random_device rd;
        std::mt19937 rng(rd());
        std::uniform_int_distribution<int> dist(0, 1);
        for (int32_t i = 0; i < n_data; ++i) {
            secret_vec[i] = static_cast<bool>(dist(rng));
        }
    }
    if (fix_keys) {
        if (circuit_type == "bv") {
            for (int i = 0; i < secret_vec.size(); i++) {
                // Convert to little endian
                    secret_vec[i] = true;
                }
            secret_vec[secret_vec.size() - 1] = false;
            } else if (circuit_type == "adder") {
            for (int i = 0; i < secret_vec.size(); i++) {
                // Convert to little endian, but keep in mind that this is a concatenation of 2 bit strings
                secret_vec[i] = false;
            }
        }
    }

    TrieCircuit<scalar_type> c{true, 0.1f, 100, true, 64};
    if (circuit_type == "qaoa") {
        create_qaoa_circuit(c, n_qubits, circuit_depth, beta, gamma, add_bitflip_noise, add_depolarizing_noise, prob);
    } else if (circuit_type == "adder") {
        create_cuccaro_adder_circuit_complete(c, n_qubits, add_bitflip_noise, add_depolarizing_noise, prob, std::make_optional(secret_vec));   
    } else if (circuit_type == "ghz") {
        create_ghz_circuit(c, n_qubits, add_bitflip_noise, add_depolarizing_noise, prob);
    } else if (circuit_type == "bitcoder") {
        create_bitcoder_circuit(c, n_qubits, circuit_depth, add_bitflip_noise, add_depolarizing_noise, prob);
    } else if (circuit_type == "phasecoder") {
        create_phasecoder_circuit(c, n_qubits, circuit_depth, add_bitflip_noise, add_depolarizing_noise, prob);
    } else if (circuit_type == "bv") {
        create_bv_circuit(c, n_qubits, add_bitflip_noise, add_depolarizing_noise, prob, std::make_optional(secret_vec));
    } else if (circuit_type == "qft") {
        create_qft_circuit(c, n_qubits, add_bitflip_noise, add_depolarizing_noise, prob);
    }

if (circuit_type == "qaoa") {
	circuit_type = circuit_type + "_" + std::to_string(circuit_depth);
    }

    do_benchmark(c, n_qubits, n_shots, 64, circuit_type);
    return 0;
}
