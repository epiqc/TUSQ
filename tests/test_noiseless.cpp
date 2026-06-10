/**
 * This suite of tests checks whether the statevector and samples from a 
 * noiseless simulation is similar to a base custatevec simulation or not
 * Basically, it checks whether the wrapping around custatevec of our API 
 * is correct or not  
 */

#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <stdio.h>            // printf
#include <stdlib.h> 
#include <ctime>
#include "simulator_reference.h"
#include "gate.hpp"
#include "circuit.hpp"
#include "CUnit/Basic.h"

void test_noiseless_vs_reference() {
    /******************************************** */
    /**
     * Get samples from reference impl
     */
    using scalar_type = cuDoubleComplex;
    const int nIndexBits = 2;
    int nSvSize = 1 << nIndexBits;
    
    cuDoubleComplex initial_state[] = {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                              {0.0, 0.0}};

    custatevecHandle_t handle;
    custatevecCreate(&handle);
    
    generate_bell_state(initial_state, nIndexBits, handle);
    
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
    QuantumCircuit<scalar_type> c {true};
    c.add_gate(GateName::H, {1});
    c.add_gate(GateName::X, {0}, {1});
    StateVector<scalar_type> sv {{{1.0, 0.0}, {0.0, 0.0}, 
                                {0.0, 0.0}, {0.0, 0.0}}};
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
    pSuite = CU_add_suite("Noiseless Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite,"test vs reference implementation", test_noiseless_vs_reference))
        // || (NULL == CU_add_test(pSuite, "Some other test", some_other_test_func)) // and so on.... 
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