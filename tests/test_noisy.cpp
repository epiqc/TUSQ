/**
 * This suite of tests checks whether the statevector and samples from a 
 * noisy simulation is similar to a base custatevec simulation or not
 * Basically, it checks whether the wrapping around custatevec of our API 
 * is correct or not  
 */

#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <stdio.h>            // printf
#include <stdlib.h> 
#include <ctime>
#include <exception>
#include "gate.hpp"
#include "noise_model.hpp"
#include "circuit.hpp"
#include "utils.h"
#include "CUnit/Basic.h"
#include "simulator_reference.h"

void test_noisy_vs_reference() {
    /******************************************** */
    /**
     * Get samples from reference impl
     */
    using scalar_type = cuDoubleComplex;
    const int nIndexBits = 2;
    int nSvSize = 1 << nIndexBits;
    std::map<std::vector<uint8_t>, int> realizations;
    
    cuDoubleComplex initial_state[] = {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                              {0.0, 0.0}};

    custatevecHandle_t handle;
    custatevecCreate(&handle);
    
    generate_bell_state(initial_state, nIndexBits, handle);
    
    int maxShots = 10000;
    std::vector<custatevecIndex_t> bitStrings (maxShots);

    srand(time(NULL));

    std::vector<double> rand_nums (maxShots);

    for (int i = 0; i < maxShots; i++) {
        rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
    }
    sample_with_noise(initial_state, nIndexBits, maxShots, bitStrings.data(), handle, rand_nums.data(), realizations);
    /******************************************** */

    /******************************************** */
    /**
     * Get samples from library impl
     */
    QuantumCircuit<scalar_type> c {false};
    c.add_gate(GateName::H, {1});
    c.add_gate(GateName::X, {0}, {1});
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.9, 0.1});
    c.add_gate(GateName::BitFlipNoise, {1}, {}, {}, {0.9, 0.1});
    StateVector<scalar_type> sv {{{1.0, 0.0}, {0.0, 0.0}, 
                                {0.0, 0.0}, {0.0, 0.0}}};
    sv.set_random_buffer(rand_nums);
    int shots = maxShots;

    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, shots, false, std::make_optional<std::map<std::vector<uint8_t>, int>>(realizations)); // Do not randomize, instead provide randomizer externally
    
    CU_ASSERT_EQUAL(samples.size(), shots);

    std::map<custatevecIndex_t, std::size_t> ref = get_distribution(bitStrings);
    std::map<custatevecIndex_t, std::size_t> actual = get_distribution(samples);

    CU_ASSERT_EQUAL(ref.size(), actual.size());
    for (auto const& p : ref) {
        bool found_key = actual.find(p.first) != actual.end();
        CU_ASSERT_EQUAL(found_key, true);
        if (found_key) {
            CU_ASSERT_EQUAL(p.second, actual[p.first]);
        }
    }

    // for (int i = 0; i < shots; i++) {
    //     CU_ASSERT_EQUAL(samples[i], bitStrings[i]);
    //     if (samples[i] != bitStrings[i]) {
    //         printf("Not matching at index %d, expected: %ld got %ld\n", i, bitStrings[i], samples[i]);
    //     }
    // }

    // deallocation
    // free(bitStrings);
    custatevecDestroy(handle);
}

/**
 * Single-param constructor: BitFlipNoise({}, {q}, {}, {p}) should store
 * probability = {1-p, p}.
 */
static void test_bitflip_single_param() {
    using scalar_type = cuDoubleComplex;
    double p = 0.2;
    BitFlipNoise<scalar_type> noise({}, {0}, {}, {p});
    std::vector<double> const& prob = noise.get_probability();
    CU_ASSERT_EQUAL(prob.size(), 2u);
    CU_ASSERT_DOUBLE_EQUAL(prob[0], 1.0 - p, 1e-12);
    CU_ASSERT_DOUBLE_EQUAL(prob[1], p, 1e-12);
}

/**
 * Two-param constructor: BitFlipNoise({}, {q}, {}, {p0, p1}) should store
 * probability = {p0, p1} unchanged.
 */
static void test_bitflip_two_param() {
    using scalar_type = cuDoubleComplex;
    double p0 = 0.9, p1 = 0.1;
    BitFlipNoise<scalar_type> noise({}, {0}, {}, {p0, p1});
    std::vector<double> const& prob = noise.get_probability();
    CU_ASSERT_EQUAL(prob.size(), 2u);
    CU_ASSERT_DOUBLE_EQUAL(prob[0], p0, 1e-12);
    CU_ASSERT_DOUBLE_EQUAL(prob[1], p1, 1e-12);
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
    pSuite = CU_add_suite("Noisy Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite,"test vs reference implementation", test_noisy_vs_reference))
        || (NULL == CU_add_test(pSuite, "BitFlipNoise single-param constructor", test_bitflip_single_param))
        || (NULL == CU_add_test(pSuite, "BitFlipNoise two-param constructor", test_bitflip_two_param))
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