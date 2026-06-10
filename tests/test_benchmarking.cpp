/**
 * This suite of tests whether, for a certain circuit, 
 * the statevector obtained is the same is 
 * the expected statevector.
 */
#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <stdio.h>            // printf
#include <stdlib.h> 
#include <ctime>
#include "gate.hpp"
#include "circuit.hpp"
#include <chrono>
#include <CUnit/Basic.h>

#define M_PI 3.14159265358979323846

#include <vector>
using scalar_type = cuDoubleComplex;

/**
 * @brief Function to compare two complex numbers with a tolerance.
 */
static inline bool complex_equal(cuDoubleComplex a, cuDoubleComplex b, double epsilon = 1e-6) {
    return (std::abs(cuCreal(a) - cuCreal(b)) < epsilon) &&
           (std::abs(cuCimag(a) - cuCimag(b)) < epsilon);
}

template <typename scalar_type = cuDoubleComplex>
StateVector<scalar_type> initialize_statevector(int n_qubits) {
    int num_states = 1 << n_qubits;  // 2^n states
    std::vector<scalar_type> statevector(num_states, make_cuDoubleComplex(0.0, 0.0));
    
    // Set the |000...0⟩ state to amplitude 1
    statevector[0] = make_cuDoubleComplex(1.0, 0.0);

    return StateVector<scalar_type>{statevector};
}

template <typename scalar_type = cuDoubleComplex>
void print_statevector(const std::vector<scalar_type>& sv) {
    int num_states = sv.size();  // 2^n states

    for (int i = 0; i < num_states; ++i) {
        scalar_type val = sv[i];  // Get the complex amplitude at index i
        std::cout << "State |" << i << "⟩: {" 
                  << cuCreal(val) << ", " << cuCimag(val) << "}\n";
    }
}


std::vector<custatevecIndex_t> test_benchmark_qaoa(int nqubits, int maxShots, float beta, float gamma){
    using scalar_type = cuDoubleComplex;
    QuantumCircuit<scalar_type> c {};
    int i = 0;

    for(i = 0; i<nqubits; i++){
        c.add_gate(GateName::H, {i});
    }
    for(i = 0; i<nqubits; i++){
        c.add_gate(GateName::X, {i}, {},{2*beta});
    }
    for(i = 0; i < nqubits-1; i++){
        c.add_gate(GateName::Rzz, {i}, {(i+1)%nqubits}, {2*gamma});
    }
    if(nqubits > 2){
        c.add_gate(GateName::Rzz, {i}, {(i+1)%nqubits}, {2*gamma});
    }
    
    // for(i = 0; i<nqubits; i++){
    //     c.add_gate(GateName::BitFlipNoise, {i}, {}, {}, {0.9, 0.1});
    // }

    StateVector<scalar_type> sv = initialize_statevector(nqubits);

    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, maxShots);
    return samples;
}

static std::vector<scalar_type> test_qaoa_sv_n_qubits(int const nqubits, float beta, float gamma) {
    QuantumCircuit<scalar_type> c {};
    
    for(int i = 0; i<nqubits; i++) {
        c.add_gate(GateName::H, {i});
    }
    for(int i = 0; i<nqubits; i++) {
        c.add_gate(GateName::X, {i}, {},{2*beta});
    }
    for(int i = 0; i < nqubits-1; i++) {
        c.add_gate(GateName::Rzz, {i, (i+1)%nqubits}, {}, {2*gamma});
    } 
    if (nqubits != 2) {
        c.add_gate(GateName::Rzz, {nqubits - 1, 0}, {}, {2*gamma});
    }
    StateVector<scalar_type> sv(nqubits, {0.0, 0.0});
    sv.set_element(0, {1.0,0.0});
    c.circuit_pass(sv);
    return std::move(sv.get_statevec_values());
}

static inline void compare_statevecs(std::vector<scalar_type> const& first, std::vector<scalar_type> const& second) {
    CU_ASSERT_EQUAL(first.size(), second.size());
    for (int i = 0; i < first.size(); i++) {
        CU_ASSERT_EQUAL(complex_equal(first[i], second[i]), true);
    }
    return;
}

static void test_qaoa_sv_2() {
    float beta = 1.054e+00;
    float gamma = 9.684e-01;
    int n_qubits = 2;
    std::vector<scalar_type> expected = {{-0.49893786,-0.03257324},  {0.20897896,-0.45423319},
                                         {0.20897896,-0.45423319}, {-0.49893786,-0.03257324}};
    std::vector<scalar_type> got = test_qaoa_sv_n_qubits(n_qubits, beta, gamma);
    compare_statevecs(expected, got);
}

static void test_qaoa_sv_4() {
    float beta = 8.975e-01;
    float gamma = 1.095e+00;
    int n_qubits = 4;
    
    std::vector<scalar_type> expected = {{-0.02893957,-0.24831935}, {-0.22528468,0.10838272},
                                        {-0.22528468,0.10838272}, {-0.22528468,0.10838272},
                                        {-0.22528468,0.10838272},  {0.17596133,0.17758832},
                                        {-0.22528468,0.10838272}, {-0.22528468,0.10838272},
                                        {-0.22528468,0.10838272}, {-0.22528468,0.10838272},
                                        {0.17596133,0.17758832}, {-0.22528468,0.10838272},
                                        {-0.22528468,0.10838272}, {-0.22528468,0.10838272},
                                        {-0.22528468,0.10838272}, {-0.02893957,-0.24831935}};
    std::vector<scalar_type> got = test_qaoa_sv_n_qubits(n_qubits, beta, gamma);
    compare_statevecs(expected, got);
}

/**
 * @brief Initialize the test suite.
 */
static int init_suite() {
    return 0;
}

/**
 * @brief Cleanup after tests.
 */
static int clean_suite() {
    return 0;
}


int main(int argc , char** argv){
    CU_pSuite pSuite = NULL;

    // Initialize CUnit test registry
    if (CUE_SUCCESS != CU_initialize_registry())
        return CU_get_error();

    // Add a test suite
    pSuite = CU_add_suite("QAOA Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite, "Test 2 Qubit QAOA", test_qaoa_sv_2)) ||
        (NULL == CU_add_test(pSuite, "Test 4 Qubit QAOA", test_qaoa_sv_4))
        ) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    // Run all tests
    CU_basic_set_mode(CU_BRM_VERBOSE);
    CU_basic_run_tests();
    CU_cleanup_registry();
    return CU_get_error();

}