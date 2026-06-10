/**
 * This suite of tests checks whether our sampling API is correct or not. 
 * It is similar to the gate tests, but for sampling
 */

#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <stdio.h>            // printf
#include <stdlib.h> 
#include <ctime>
#include "gate.hpp"
#include "circuit.hpp"
#include "CUnit/Basic.h"
#include "simulator_reference.h"

static constexpr const unsigned int n_trials = 100;
static constexpr const std::size_t largest_n_qubits = 2;
static constexpr const std::size_t largest_sv_size = 1 << largest_n_qubits;

void test_sampling_fixed() {
    /******************************************** */
    /**
     * Get samples from reference impl
     */
    using scalar_type = cuDoubleComplex;
    const int nIndexBits = 2;
    int nSvSize = 1 << nIndexBits;
    
    cuDoubleComplex initial_state[] = {{0.0, 0.0}, {0.707107, 0.0}, {0.707107, 0.0},
                              {0.0, 0.0}};

    custatevecHandle_t handle;
    custatevecCreate(&handle);
      
    int maxShots = 10000;
    custatevecIndex_t *bitStrings = (custatevecIndex_t *)malloc(maxShots * sizeof(custatevecIndex_t));
    if (bitStrings == NULL) {
        fprintf(stderr, "Failed to allocate memory for bit strings\n");
        return;
    }

    srand(time(NULL));

    std::vector<double> rand_nums (maxShots);

    for (int i = 0; i < maxShots; i++) {
        rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
    }
    sample_without_noise(initial_state, nIndexBits, maxShots, bitStrings, handle, rand_nums.data());
    /******************************************** */

    /******************************************** */
    /**
     * Get samples from library impl
     */
    QuantumCircuit<scalar_type> c {};
    StateVector<scalar_type> sv {{{0.0, 0.0}, {0.707107, 0.0}, 
                                {0.707107, 0.0}, {0.0, 0.0}}};
    sv.set_random_buffer(rand_nums);
    int shots = maxShots;
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, shots, false); // Do not randomize, instead provide randomizer externally

    CU_ASSERT_EQUAL(samples.size(), shots);
    for (int i = 0; i < shots; i++) {
        CU_ASSERT_EQUAL(samples[i], bitStrings[i]);
    }

    // deallocation
    free(bitStrings);
    custatevecDestroy(handle);
}

std::vector<cuDoubleComplex> get_random_state(std::mt19937& mt, std::size_t n_qubits_expt) {
    std::uniform_real_distribution<> rdist(0.0,1.0);
    std::size_t sv_size = 1 << n_qubits_expt;
    std::vector<cuDoubleComplex> vec (sv_size, {0.0f,0.0f});
    for (std::size_t i = 0; i < sv_size; i++) {
        vec[i] = {rdist(mt), rdist(mt)};
    }
    return vec;
}

void test_sampling_random() {
    using scalar_type = cuDoubleComplex;
    std::random_device rd;
    std::mt19937 mt(rd());
    std::uniform_int_distribution<> dist(1, largest_n_qubits);

    for (unsigned int i = 0; i < n_trials; i++) {
        /******************************************** */
        /**
         * Get samples from reference impl
         */
        std::size_t n_qubits_expt = dist(mt);

        std::vector<cuDoubleComplex> sv_values = get_random_state(mt, n_qubits_expt);
        const int nIndexBits = n_qubits_expt;
        int nSvSize = 1 << nIndexBits;
        
        cuDoubleComplex *initial_state = sv_values.data();

        custatevecHandle_t handle;
        custatevecCreate(&handle);
        
        int maxShots = 10000;
        custatevecIndex_t *bitStrings = (custatevecIndex_t *)malloc(maxShots * sizeof(custatevecIndex_t));
        if (bitStrings == NULL) {
            fprintf(stderr, "Failed to allocate memory for bit strings\n");
            return;
        }

        srand(time(NULL));

        std::vector<double> rand_nums (maxShots);

        for (int i = 0; i < maxShots; i++) {
            rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
        }
        sample_without_noise(initial_state, nIndexBits, maxShots, bitStrings, handle, rand_nums.data());
        /******************************************** */

        /******************************************** */
        /**
         * Get samples from library impl
         */
        QuantumCircuit<scalar_type> c {};
        StateVector<scalar_type> sv (sv_values);
        sv.set_random_buffer(rand_nums);
        int shots = maxShots;
        std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, shots, false); // Do not randomize, instead provide randomizer externally

        CU_ASSERT_EQUAL(samples.size(), shots);
        for (int i = 0; i < shots; i++) {
            CU_ASSERT_EQUAL(samples[i], bitStrings[i]);
        }

        // deallocation
        free(bitStrings);
        custatevecDestroy(handle);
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
    pSuite = CU_add_suite("Sampling Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite,"test vs reference implementation", test_sampling_fixed))
        || (NULL == CU_add_test(pSuite, "Random sampling tests", test_sampling_random)) // and so on.... 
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