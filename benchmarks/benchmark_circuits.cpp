#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <cstdio>
#include <cstdlib> 
#include <ctime>
#include "gate.hpp"
#include "circuit.hpp"
#include "trie_circuit.hpp"
#include <chrono>
#include <getopt.h>
#include <fstream>

#define M_PI 3.14159265358979323846

#include <vector>
using scalar_type = cuDoubleComplex;

static std::vector<custatevecIndex_t> do_benchmark(QuantumCircuit<scalar_type> &c, 
    int const n_qubits, 
    int const n_shots, 
    bool smart_sampling) {
    StateVector<scalar_type> sv(n_qubits, {0.0,0.0});
    sv.set_element(0, {1.0,0.0});
    std::cerr << "Num Qubits : " << n_qubits << ", Num Shots: " << n_shots << "\n";
    std::chrono::time_point<std::chrono::steady_clock> const start = std::chrono::steady_clock::now();
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, n_shots, true, std::nullopt, smart_sampling, 64);
    std::chrono::time_point<std::chrono::steady_clock> const end = std::chrono::steady_clock::now();
    std::chrono::duration<double> const diff = end - start;
    std::cerr << "Time taken for circuit pass: " << std::chrono::duration_cast<std::chrono::milliseconds>(diff).count() << " milliseconds\n";
    std::cout << std::chrono::duration_cast<std::chrono::milliseconds>(diff).count() << std::endl;
    return std::move(samples);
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
    std::string samples_file;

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
        {"samples_file", required_argument, 0, 'S'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "q:s:ndop:b:g:c:t:k:fr:i:S:", long_options, NULL)) != -1) {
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
            case 'S':
                samples_file = optarg;
                break;
            default:
                fprintf(stderr, "Usage: %s --n_qubits <int> --n_shots <int> [--add_bitflip_noise] [--add_depolarizing_noise] [--prob <double>] --beta <float> --gamma <float> --circuit_type <string> [--samples_file <path>]\n", argv[0]);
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

    TrieCircuit<scalar_type> c{false, 0.01f, 100, true, 64};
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

    std::vector<custatevecIndex_t> samples = do_benchmark(c, n_qubits, n_shots, smart_sampling);

    if (!samples_file.empty()) {
        std::ofstream out(samples_file);
        if (!out.is_open()) {
            fprintf(stderr, "Error: could not open --samples_file '%s' for writing.\n", samples_file.c_str());
            exit(EXIT_FAILURE);
        }
        for (custatevecIndex_t const &sample : samples) {
            out << sample << "\n";
        }
    }
}
