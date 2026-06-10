/**
 * This suite of tests checks whether the gate applications work as 
 * expected or not. So far, we only check the internals of the gate, for instance
 * it's matrix
 * @todo We want to check if the resultant statevector from a particular gate
 * is as expected.
 */

#include <cuda_runtime_api.h> // CUDA API
#include <cuComplex.h>        // Complex numbers
#include <custatevec.h>       // Quantum state vector operations
#include <stdio.h>
#include <stdlib.h>
#include <exception>
#include <CUnit/Basic.h>
#include "gate.hpp"

/**
 * @brief Function to compare two complex numbers with a tolerance.
 */
bool complex_equal(cuDoubleComplex a, cuDoubleComplex b, double epsilon = 1e-6) {
    return (std::abs(cuCreal(a) - cuCreal(b)) < epsilon) &&
           (std::abs(cuCimag(a) - cuCimag(b)) < epsilon);
}
 
/**
 * @brief Test function to validate the SX gate matrix.
 */
void test_sx_gate_matrix() {
    using scalar_type = cuDoubleComplex;

    // Instantiate the SxGate
    SxGate<scalar_type> sx_gate({}, {0});

    // Expected SX (√X) matrix
    const double inv_2 = 1.0 / 2.0;
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(inv_2, inv_2), make_cuDoubleComplex(inv_2, -inv_2),
        make_cuDoubleComplex(inv_2, -inv_2), make_cuDoubleComplex(inv_2, inv_2)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = sx_gate.get_matrix();

    // Assert that both matrices have the same size
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());

    // Compare element by element
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu: Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Hadamard (H) gate matrix.
 */
 void test_h_gate_matrix() {
    using scalar_type = cuDoubleComplex;

    // Instantiate the HGate
    HGate<scalar_type> h_gate({}, {0});

    // Expected Hadamard matrix
    const double inv_sqrt_2 = 1.0 / sqrt(2);
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(inv_sqrt_2, 0.0), make_cuDoubleComplex(inv_sqrt_2, 0.0),
        make_cuDoubleComplex(inv_sqrt_2, 0.0), make_cuDoubleComplex(-inv_sqrt_2, 0.0)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = h_gate.get_matrix();

    // Assert that both matrices have the same size
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());

    // Compare element by element
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu: Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Pauli-X (X) gate matrix.
 */
void test_x_gate_matrix() {
    using scalar_type = cuDoubleComplex;

    // Instantiate the XGate
    XGate<scalar_type> x_gate({}, {0});

    // Expected X gate matrix (Pauli-X)
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(0.0, 0.0), make_cuDoubleComplex(1.0, 0.0),
        make_cuDoubleComplex(1.0, 0.0), make_cuDoubleComplex(0.0, 0.0)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = x_gate.get_matrix();

    // Assert that both matrices have the same size
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());

    // Compare element by element
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu: Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Pauli-Z (Z) gate matrix.
 */
void test_z_gate_matrix() {
    using scalar_type = cuDoubleComplex;

    // Instantiate the ZGate
    ZGate<scalar_type> z_gate({}, {0});

    // Expected Z gate matrix (Pauli-Z)
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(1.0, 0.0), make_cuDoubleComplex(0.0, 0.0),
        make_cuDoubleComplex(0.0, 0.0), make_cuDoubleComplex(-1.0, 0.0)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = z_gate.get_matrix();

    // Assert that both matrices have the same size
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());

    // Compare element by element
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu: Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Identity (I) gate matrix.
 */
void test_i_gate_matrix() {
    using scalar_type = cuDoubleComplex;

    // Instantiate the IGate
    IGate<scalar_type> i_gate({}, {0});

    // Expected Identity gate matrix (I)
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(1.0, 0.0), make_cuDoubleComplex(0.0, 0.0),
        make_cuDoubleComplex(0.0, 0.0), make_cuDoubleComplex(1.0, 0.0)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = i_gate.get_matrix();

    // Assert that both matrices have the same size
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());

    // Compare element by element
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu: Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Rx (rotation around X-axis) gate matrix.
 */
 void test_rx_gate_matrix() {
    using scalar_type = cuDoubleComplex;
    double theta = 3.958;  // Given theta value

    // Instantiate the RxGate
    XGate<scalar_type> rx_gate({0}, {},{theta});

    // Expected Rx matrix
    double cos_half_theta = cos(theta / 2.0);
    double sin_half_theta = sin(theta / 2.0);
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(cos_half_theta, 0.0), make_cuDoubleComplex(0.0, -sin_half_theta),
        make_cuDoubleComplex(0.0, -sin_half_theta), make_cuDoubleComplex(cos_half_theta, 0.0)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = rx_gate.get_matrix();

    // Assert and compare
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu (Rx gate): Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Ry (rotation around Y-axis) gate matrix.
 */
void test_ry_gate_matrix() {
    using scalar_type = cuDoubleComplex;
    double theta = 2.5;  // Given theta value

    // Instantiate the RyGate
    YGate<scalar_type> ry_gate({0}, {}, {theta});

    // Expected Ry matrix
    double cos_half_theta = cos(theta / 2.0);
    double sin_half_theta = sin(theta / 2.0);
    std::vector<scalar_type> expected_matrix = {
        make_cuDoubleComplex(cos_half_theta, 0.0), make_cuDoubleComplex(-sin_half_theta, 0.0),
        make_cuDoubleComplex(sin_half_theta, 0.0), make_cuDoubleComplex(cos_half_theta, 0.0)
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = ry_gate.get_matrix();

    // Assert and compare
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu (Ry gate): Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
}

/**
 * @brief Test function to validate the Rz (rotation around Z-axis) gate matrix.
 */
void test_rz_gate_matrix() {
    using scalar_type = cuDoubleComplex;
    double theta = 2.334;  // Given theta value

    // Instantiate the RzGate
    ZGate<scalar_type> rz_gate({0}, {}, {theta});

    // Expected Rz matrix
    scalar_type exp_neg_half_theta = make_cuDoubleComplex(cos(-theta / 2), sin(-theta / 2));
    scalar_type exp_pos_half_theta = make_cuDoubleComplex(cos(theta / 2), sin(theta / 2));
    std::vector<scalar_type> expected_matrix = {
        exp_neg_half_theta, make_cuDoubleComplex(0, 0),
        make_cuDoubleComplex(0, 0), exp_pos_half_theta
    };

    // Get the actual matrix from the gate
    const std::vector<scalar_type>& actual_matrix = rz_gate.get_matrix();

    // Assert and compare
    CU_ASSERT_EQUAL(expected_matrix.size(), actual_matrix.size());
    for (size_t i = 0; i < expected_matrix.size(); ++i) {
        CU_ASSERT_TRUE(complex_equal(actual_matrix[i], expected_matrix[i]));
        if (!complex_equal(actual_matrix[i], expected_matrix[i])) {
            printf("Mismatch at index %zu (Rz gate): Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected_matrix[i]), cuCimag(expected_matrix[i]),
                   cuCreal(actual_matrix[i]), cuCimag(actual_matrix[i]));
        }
    }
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

/**
 * @brief Main function to run the CUnit test suite.
 */
int main(int argc, char** argv) {
    CU_pSuite pSuite = NULL;

    // Initialize CUnit test registry
    if (CUE_SUCCESS != CU_initialize_registry())
        return CU_get_error();

    // Add a test suite
    pSuite = CU_add_suite("Gate Matrix Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    // Add tests for different gates
    if ((NULL == CU_add_test(pSuite, "Test SX Gate Matrix", test_sx_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Hadamard Gate Matrix", test_h_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Pauli-X Gate Matrix", test_x_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Pauli-Z Gate Matrix", test_z_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Identity Gate Matrix", test_i_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Rx Gate Matrix", test_rx_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Ry Gate Matrix", test_ry_gate_matrix)) ||
        (NULL == CU_add_test(pSuite, "Test Rz Gate Matrix", test_rz_gate_matrix))) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    // Run all tests
    CU_basic_set_mode(CU_BRM_VERBOSE);
    CU_basic_run_tests();
    CU_cleanup_registry();
    return CU_get_error();
}
