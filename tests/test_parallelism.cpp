/**
 * This suite of tests checks whether adding parallelism in GPUs affects the results or not
 * Care must be taken to ensure the same seeding in both cases
 */

#include "gate.hpp"
#include "circuit.hpp"
#include "noise_model.hpp"
#include <iostream>
#include "CUnit/Basic.h"

using scalar_type = cuDoubleComplex;

static void test_parallel() {
    int n_shots = 10000;
    std::vector<double> rand_nums (n_shots);

    for (int i = 0; i < n_shots; i++) {
        rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
    }

    QuantumCircuit<scalar_type> c_serial {};
    c_serial.add_gate(GateName::H, {2});
    c_serial.add_gate(GateName::X, {0}, {1});
    StateVector<scalar_type> sv_serial(4, {0.0,0.0});
    sv_serial.set_element(0, {1.0,0.0});
    sv_serial.set_random_buffer(rand_nums);
    std::vector<custatevecIndex_t> samples_serial = c_serial.circuit_pass_sample(sv_serial, n_shots, false);

    QuantumCircuit<scalar_type> c_parallel {true};
    c_parallel.add_gate(GateName::H, {2});
    c_parallel.add_gate(GateName::X, {0}, {1});
    StateVector<scalar_type> sv_parallel(4, {0.0,0.0});
    sv_parallel.set_element(0, {1.0,0.0});
    sv_parallel.set_random_buffer(rand_nums);
    std::vector<custatevecIndex_t> samples_parallel = c_parallel.circuit_pass_sample(sv_parallel, n_shots, false);
    CU_ASSERT_EQUAL(samples_serial, samples_parallel);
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
    pSuite = CU_add_suite("Parallelism Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite,"test vs reference implementation", test_parallel))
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