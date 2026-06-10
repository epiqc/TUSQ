/**
 * This suite of tests is for the smart sampling algorithm.
 * We basically want to check whether it works as intended
 * @todo In theory this can be totally disjoint from the QuantumCircuit API
 * We should ideally do this. 
 */

#include "gate.hpp"
#include "circuit.hpp"
#include "noise_model.hpp"
#include <iostream>
#include <utility>
#include "CUnit/Basic.h"

using scalar_type = cuDoubleComplex;

static std::pair<std::map<std::vector<uint8_t>, int>, std::map<std::vector<uint8_t>, int>> prepare_samples(float threshold) {
    std::random_device rd;
    std::mt19937 mt(rd());
    int max_samples = 100000;
    std::map<std::vector<uint8_t>, int> refined;
    std::map<std::vector<uint8_t>, int> remainders;
    
    std::uniform_int_distribution dist(1,100);
    std::uniform_int_distribution occ(1,max_samples);
    
    int dim = dist(mt);
    
    // Make at least 1 vector with the max number of samples
    std::vector<uint8_t> samples(dim+1);
    samples[0] = 0;
    for (int i = 0; i < dim; i++) {
        samples[i+1] = dist(mt);
    }

    refined[samples] = max_samples;   

    int n_elts = dist(mt);
    for (int e = 0; e < n_elts; e++) {
        std::vector<uint8_t> s(dim+1);
        samples[0] = e + 1;
        for (int i = 0; i < dim; i++) {
            samples[i+1] = dist(mt);
        }
        int is_probably_refined = occ(mt) & 1;
        int occurences;
        if (!is_probably_refined) {
            occurences = occ(mt);
        } else {
            occurences = dist(mt);
        }
        if (occurences > threshold * max_samples) {
            refined[samples] = occurences;
        } else {
            remainders[samples] = occurences;
        }
    }
    return std::make_pair(refined, remainders);
}

static void test_smart_sampling_simple() {
    int expected_remainders = 5;
    float threshold = 0.01;
    QuantumCircuit<scalar_type> c {false, threshold, expected_remainders, false, 1};

    std::map<std::vector<uint8_t>, int> refined {
        {{0,0,0,0}, 1000},
        {{1,0,0,0}, 1000},
        {{0,1,0,0}, 1000},
        {{0,0,1,0}, 1000},
        {{0,0,0,1}, 1000},
    };

    std::map<std::vector<uint8_t>, int> remainders {
        {{1,1,0,0}, 1},
        {{1,1,3,0}, 1},
        {{1,1,0,2}, 1},
        {{1,1,1,1}, 1},
        {{1,1,0,1}, 1},
        {{1,1,3,1}, 1},
        {{1,1,0,1}, 1},
        {{1,1,1,0}, 1},
    };
    
    std::map<std::vector<uint8_t>, int> inputs {};
    for (auto const& p : refined) {
        inputs[p.first] = p.second;
    }
    for (auto const& p : remainders) {
        inputs[p.first] = p.second;
    }

    std::map<std::vector<uint8_t>, int> observed = c.apply_smart_sampling(inputs);
    
    for (auto const& p : refined) {
        CU_ASSERT_EQUAL(observed.find(p.first) != observed.end(), true);
    }
    int got_remainders = 0;
    for (auto const& p : remainders) {
        if (observed.find(p.first) != observed.end())   got_remainders++;
    }
    CU_ASSERT_EQUAL(got_remainders, expected_remainders);
}

static void test_smart_sampling_random() {
    int expected_remainders = 5;
    float threshold = 0.01;
    QuantumCircuit<scalar_type> c {false, threshold, expected_remainders, false, 1};

    std::pair realization_arr = prepare_samples(threshold);
    std::map<std::vector<uint8_t>, int> inps;
    std::map<std::vector<uint8_t>, int> refined = realization_arr.first;
    std::map<std::vector<uint8_t>, int> remainders = realization_arr.second;
    for (auto const& p : refined) {
        inps[p.first] = p.second;
    }
    for (auto const& p : remainders) {
        inps[p.first] = p.second;
    }

    std::map<std::vector<uint8_t>, int> observed = c.apply_smart_sampling(inps);
    for (auto const& p : refined) {
        CU_ASSERT_EQUAL(observed.find(p.first) != observed.end(), true);
    }

    int got_remainders = 0;
    for (auto const& p : remainders) {
        if (observed.find(p.first) != observed.end())   got_remainders++;
    }    
    CU_ASSERT_EQUAL(got_remainders, std::min(expected_remainders, static_cast<int>(remainders.size())));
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
    pSuite = CU_add_suite("Smart Sampling Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if (    (NULL == CU_add_test(pSuite,"test simple smart sampling", test_smart_sampling_simple))
         || (NULL == CU_add_test(pSuite, "test random smart_sampling", test_smart_sampling_random))  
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