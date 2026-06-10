#include <cstdio>
#include <cstdlib>
#include <getopt.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "circuit.hpp"
#include "gate.hpp"
#include "trie_circuit.hpp"

using scalar_type = cuDoubleComplex;

static void print_usage(char const* prog) {
    fprintf(stderr,
        "Usage: %s [OPTIONS] <circuit.qasm>\n"
        "\n"
        "Options:\n"
        "  -s, --shots N         Number of shots (default: 1000)\n"
        "  -d, --depolarizing    Add depolarizing noise after each gate\n"
        "  -b, --bitflip         Add bit-flip noise after each gate\n"
        "  -p, --noise-prob P    Noise probability (default: 0.01)\n"
        "  -S, --smart-sampling  Enable smart sampling optimisation\n"
        "  -o, --output FORMAT   Output format: counts (default) or samples\n"
        "  -j, --json            Emit JSON instead of plain text\n"
        "  -h, --help            Show this message\n",
        prog);
}

static std::string to_bitstring(custatevecIndex_t idx, int n_qubits) {
    std::string s(n_qubits, '0');
    for (int i = 0; i < n_qubits; i++)
        s[n_qubits - 1 - i] = '0' + static_cast<char>((idx >> i) & 1);
    return s;
}

int main(int argc, char** argv) {
    int n_shots = 1000;
    bool add_depolarizing = false;
    bool add_bitflip = false;
    float noise_prob = 0.01f;
    bool smart_sampling = false;
    bool output_samples = false;
    bool as_json = false;

    static struct option long_options[] = {
        {"shots",           required_argument, 0, 's'},
        {"depolarizing",    no_argument,       0, 'd'},
        {"bitflip",         no_argument,       0, 'b'},
        {"noise-prob",      required_argument, 0, 'p'},
        {"smart-sampling",  no_argument,       0, 'S'},
        {"output",          required_argument, 0, 'o'},
        {"json",            no_argument,       0, 'j'},
        {"help",            no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "s:dbp:So:jh", long_options, nullptr)) != -1) {
        switch (opt) {
            case 's': n_shots        = std::atoi(optarg); break;
            case 'd': add_depolarizing = true;            break;
            case 'b': add_bitflip    = true;              break;
            case 'p': noise_prob     = std::atof(optarg); break;
            case 'S': smart_sampling = true;              break;
            case 'o':
                if (std::string(optarg) == "samples") output_samples = true;
                else if (std::string(optarg) != "counts") {
                    fprintf(stderr, "Unknown --output value '%s'. Use 'counts' or 'samples'.\n", optarg);
                    return EXIT_FAILURE;
                }
                break;
            case 'j': as_json = true; break;
            case 'h': print_usage(argv[0]); return EXIT_SUCCESS;
            default:  print_usage(argv[0]); return EXIT_FAILURE;
        }
    }

    if (optind >= argc) {
        fprintf(stderr, "Error: no QASM file specified.\n\n");
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }
    char const* qasm_path = argv[optind];

    auto p = parse_qasm_file_trie<scalar_type>(qasm_path, add_bitflip, add_depolarizing, noise_prob);
    StateVector<scalar_type> sv(std::move(p.first));
    TrieCircuit<scalar_type> c(std::move(p.second));

    int const n_qubits = static_cast<int>(sv.get_n_qubits());

    std::vector<custatevecIndex_t> raw = c.circuit_pass_sample(sv, n_shots, true, std::nullopt, smart_sampling, 64);

    if (output_samples) {
        if (as_json) {
            std::cout << "[";
            for (std::size_t i = 0; i < raw.size(); i++) {
                if (i) std::cout << ",";
                std::cout << "\"" << to_bitstring(raw[i], n_qubits) << "\"";
            }
            std::cout << "]\n";
        } else {
            for (custatevecIndex_t idx : raw)
                std::cout << to_bitstring(idx, n_qubits) << "\n";
        }
    } else {
        std::map<std::string, int> counts;
        for (custatevecIndex_t idx : raw)
            counts[to_bitstring(idx, n_qubits)]++;

        if (as_json) {
            std::cout << "{";
            bool first = true;
            for (auto const& [bs, cnt] : counts) {
                if (!first) std::cout << ",";
                std::cout << "\"" << bs << "\":" << cnt;
                first = false;
            }
            std::cout << "}\n";
        } else {
            for (auto const& [bs, cnt] : counts)
                std::cout << bs << ": " << cnt << "\n";
        }
    }

    return EXIT_SUCCESS;
}
