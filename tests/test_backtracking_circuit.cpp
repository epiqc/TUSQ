#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include "CUnit/Basic.h"

#include <stdio.h>            // printf
#include <stdlib.h> 
#include <ctime>
#include <random>

#include "circuit.hpp"
#include "trie_circuit.hpp"

using scalar_type = cuDoubleComplex;

void test_basic_circuit() {
    const int nIndexBits = 2;
    int const maxShots = 10;
    int nSvSize = 1 << nIndexBits;

    srand(time(NULL));

    std::vector<double> rand_nums (maxShots);

    for (int i = 0; i < maxShots; i++) {
        rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
    }
    QuantumCircuit<scalar_type> c {true};
    c.add_gate(GateName::H, {1});
    c.add_gate(GateName::X, {0}, {1});
    StateVector<scalar_type> sv {{{1.0, 0.0}, {0.0, 0.0}, 
                                {0.0, 0.0}, {0.0, 0.0}}};
    sv.set_random_buffer(rand_nums);
    int shots = maxShots;
    std::vector<custatevecIndex_t> samples_linear = c.circuit_pass_sample(sv, shots, false, std::nullopt, false, 1); // Do not randomize, instead provide randomizer externally

    TrieCircuit<scalar_type> t {true};
    t.add_gate(GateName::H, {1});
    t.add_gate(GateName::X, {0}, {1});
    StateVector<scalar_type> sv2 {{{1.0, 0.0}, {0.0, 0.0},
                                {0.0, 0.0}, {0.0, 0.0}}};
    sv2.set_random_buffer(rand_nums);
    std::vector<custatevecIndex_t> samples_trie = t.circuit_pass_sample(sv2, shots, false, std::nullopt, false, 1); // Do not randomize, instead provide randomizer externally

    CU_ASSERT_EQUAL(samples_linear.size(), shots);
    CU_ASSERT_EQUAL(samples_trie.size(), shots);
    std::map<custatevecIndex_t, std::size_t> linear_dist = get_distribution(samples_linear);
    std::map<custatevecIndex_t, std::size_t> trie_dist = get_distribution(samples_trie);
    CU_ASSERT_EQUAL(linear_dist.size(), trie_dist.size());
    for (auto const& p : linear_dist) {
        bool found_key = trie_dist.find(p.first) != trie_dist.end();
        CU_ASSERT_EQUAL(found_key, true);
        if (found_key) {
            CU_ASSERT_EQUAL(p.second, trie_dist[p.first]);
        }
    }
}

void test_fixed_qaoa_circuit() {
    const int nIndexBits = 4;
    int const maxShots = 1000;
    int nSvSize = 1 << nIndexBits;

    srand(time(NULL));

    std::vector<double> rand_nums (maxShots);

    for (int i = 0; i < maxShots; i++) {
        rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
    }
    std::random_device rd;
    std::mt19937 mt(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    float beta = dist(mt);
    float gamma = dist(mt);

    QuantumCircuit<scalar_type> c {true};
    create_qaoa_circuit(c, nIndexBits, 1, {beta}, {gamma}, true, true, 0.01f);
    int shots = maxShots;

    // Get the realizations and pass the *same* realizations to both circuits
    auto realizations = c.generate_circuit_realizations(nIndexBits, shots, 1);

    StateVector<scalar_type> sv(nIndexBits, {0.0,0.0});
    sv.set_element(0, {1.0,0.0});

    sv.set_random_buffer(rand_nums);

    // CTAD to make_optional
    std::vector<custatevecIndex_t> samples_linear = c.circuit_pass_sample(sv, shots, false, std::make_optional(realizations), false, 1); // Do not randomize, instead provide randomizer externally

    // Initialize the trie with a fresh statevector and do the same thing.
    TrieCircuit<scalar_type> t {true};
    create_qaoa_circuit(t, nIndexBits, 1, {beta}, {gamma}, true, true, 0.01f);
    StateVector<scalar_type> sv2(nIndexBits, {0.0,0.0});
    sv2.set_element(0, {1.0,0.0});
    sv2.set_random_buffer(rand_nums);
    std::vector<custatevecIndex_t> samples_trie = t.circuit_pass_sample(sv2, shots, false, std::make_optional(realizations), false, 1); // Do not randomize, instead provide randomizer externally

    // The resulting sample distributions should be exactly the same
    CU_ASSERT_EQUAL(samples_linear.size(), shots);
    CU_ASSERT_EQUAL(samples_trie.size(), shots);
    std::map<custatevecIndex_t, std::size_t> linear_dist = get_distribution(samples_linear);
    std::map<custatevecIndex_t, std::size_t> trie_dist = get_distribution(samples_trie);
    CU_ASSERT_EQUAL(linear_dist.size(), trie_dist.size());
    for (auto const& p : linear_dist) {
        bool found_key = trie_dist.find(p.first) != trie_dist.end();
        CU_ASSERT_EQUAL(found_key, true);
        if (found_key) {
            CU_ASSERT_EQUAL(p.second, trie_dist[p.first]);
        }
    }
}

void test_random_circuit() {
    int constexpr MAX_QUBITS = 30;
    int const maxShots = 100000;
    std::random_device rd;
    std::mt19937 mt(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::uniform_int_distribution<int> nqubits_dist(1, MAX_QUBITS);
    int nIndexBits = nqubits_dist(mt);
    int nSvSize = 1 << nIndexBits;

    srand(time(NULL));

    std::vector<double> rand_nums (maxShots);

    for (int i = 0; i < maxShots; i++) {
        rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
    }

    float beta = dist(mt);
    float gamma = dist(mt);

    QuantumCircuit<scalar_type> c {true};
    create_random_circuit(c, nIndexBits);
    StateVector<scalar_type> sv(nIndexBits, {0.0,0.0});
    sv.set_element(0, {1.0,0.0});

    sv.set_random_buffer(rand_nums);
    int shots = maxShots;
    // Get the realizations and pass the *same* realizations to both circuits
    auto realizations = c.generate_circuit_realizations(nIndexBits, shots, 64);

    // CTAD to make_optional
    std::vector<custatevecIndex_t> samples_linear = c.circuit_pass_sample(sv, shots, false, std::make_optional(realizations)); // Do not randomize, instead provide randomizer externally

    // Initialize the trie with a fresh statevector and do the same thing.
    TrieCircuit<scalar_type> t (true);
    create_random_circuit(t, nIndexBits);
    StateVector<scalar_type> sv2(nIndexBits, {0.0,0.0});
    sv2.set_element(0, {1.0,0.0});
    sv2.set_random_buffer(rand_nums);
    std::vector<custatevecIndex_t> samples_trie = t.circuit_pass_sample(sv2, shots, false, std::make_optional(realizations)); // Do not randomize, instead provide randomizer externally

    // The resulting samples should be exactly the same
    CU_ASSERT_EQUAL(samples_linear.size(), shots);
    CU_ASSERT_EQUAL(samples_trie.size(), shots);
    std::map<custatevecIndex_t, std::size_t> linear_dist = get_distribution(samples_linear);
    std::map<custatevecIndex_t, std::size_t> trie_dist = get_distribution(samples_trie);
    CU_ASSERT_EQUAL(linear_dist.size(), trie_dist.size());
    for (auto const& p : linear_dist) {
        bool found_key = trie_dist.find(p.first) != trie_dist.end();
        CU_ASSERT_EQUAL(found_key, true);
        if (found_key) {
            CU_ASSERT_EQUAL(p.second, trie_dist[p.first]);
        }
    }
}

static int init_suite() {
    return 0;
}

static int clean_suite() {
    return 0;
}

int main(int argc, char** argv) {
    /** Initialize the CUnit test registry */ 
    CU_pSuite pSuite = NULL;
    if (CUE_SUCCESS != CU_initialize_registry())
        return CU_get_error();

    /** Add a suite to the registry */
    pSuite = CU_add_suite("Backtracking correctness Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if (    (NULL == CU_add_test(pSuite,"Basic Circuit test", test_basic_circuit))
        ||  (NULL == CU_add_test(pSuite, "Fixed QAOA Circuit test", test_fixed_qaoa_circuit)) 
        // ||  (NULL == CU_add_test(pSuite, "Random Circuit test", test_random_circuit)) /** @todo need to get the random gate to work */
    ) {
    

        CU_cleanup_registry();
        return CU_get_error();
    }
    /* Run all tests using the CUnit Basic interface */
    CU_basic_set_mode(CU_BRM_VERBOSE);
    CU_basic_run_tests();
    CU_cleanup_registry();
    return CU_get_error();
}