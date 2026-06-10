/**
 * This suite of tests checks the integrity of our QASM parser
 */

#include "qasm/qasm_parser.hpp"
#include <cstdio>
#include <fstream>
#include <CUnit/Basic.h>
#include <cstring>
#include <iostream>

/**
 * @brief Creates a temporary file and return it's name
 */
std::string create_temp_file(char const* const contents) {
    char tmp_filename[100];
    char* fp = std::tmpnam(tmp_filename);
    if (fp == nullptr) {
        throw std::runtime_error("Error generating temporary file name");
    }

    std::ofstream tmp_file (fp, std::ios::out);

    if (!tmp_file.is_open()) {
        throw std::runtime_error("Could not open temporary file\n");
    }

    tmp_file.write(contents, std::strlen(contents));    
    return std::string(fp);
}

static void delete_file(char const* const fp) {
    if (std::remove(fp) != 0) {
        throw std::runtime_error("Could not remove file");
    }
}

static void test_init_parser() {
    char const* const contents = "OPENQASM 2.0;\n" \
    "qreg q[3];\n" \
    "creg c[3];\n" \
    "h q[0];\n" \
    "cx q[0], q[1];\n" \
    "measure q[0] -> c[0];\n" \
    "if (c==1) x q[2];\n" \
    "// This is a comment\n";

    std::string filename = create_temp_file(contents);
    // Run the parser
    QASMParser p(filename.c_str());

    // Cleanup
    delete_file(filename.c_str());
}

// Test if parser correctly splits a simple QASM line
static void test_parse_quantum_register() {
    char const * const contents = "qreg q[3];";
    std::string filename = create_temp_file(contents);
    // Run the parser
    QASMParser p(filename.c_str());

    // Cleanup
    delete_file(filename.c_str());
    
    std::unordered_map<std::string, int> expected {{"q",3}};
    std::unordered_map<std::string, int> actual = p.get_qregs();
    CU_ASSERT_EQUAL(actual, expected);
}

// Test if parser correctly splits a simple QASM line
static void test_parse_classical_register() {
    char const * const contents = "creg c[4];";
    std::string filename = create_temp_file(contents);
    // Run the parser
    QASMParser p(filename.c_str());

    // Cleanup
    delete_file(filename.c_str());
    
    std::unordered_map<std::string, int> expected {{"c",4}};
    std::unordered_map<std::string, int> actual = p.get_cregs();
    
    CU_ASSERT_EQUAL(actual, expected);
}

// Test parsing a simple circuit
static void test_parse_simple_circuit() {
    char const* const contents = "OPENQASM 2.0;\n" \
    "qreg q[2];\n" \
    "h q[0];\n" \
    "cx q[0], q[1];\n" \
    "// This is a comment\n";
    std::string filename = create_temp_file(contents);
    // Run the parser
    QASMParser p(filename.c_str());

    // Cleanup
    delete_file(filename.c_str());

    std::unordered_map<std::string, int> actual_qreg = p.get_qregs();
    std::unordered_map<std::string, int> expected_qreg {{"q",2}};
    CU_ASSERT_EQUAL(actual_qreg, expected_qreg);

    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> actual_gates = p.get_gate_applications();
    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> expected_gates {{GateName::H,"q",{0},{}, {}}, {GateName::X, "q", {1}, {0}, {}}};
    CU_ASSERT_EQUAL(actual_gates, expected_gates);
}

// Test parsing a simple gate operation
static void test_parse_single_gate() {
    char const * const contents = "h q[0];";
    std::string filename = create_temp_file(contents);
    // Run the parser
    QASMParser p(filename.c_str());

    // Cleanup
    delete_file(filename.c_str());

    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> actual = p.get_gate_applications();
    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> expected {{GateName::H,"q",{0},{},{}}};
    CU_ASSERT_EQUAL(actual, expected);
}

static void test_qasm_all_gates() {
    char const* const contents = "OPENQASM 2.0;\n" \
    "include \"qelib1.inc\";\n" \
    "qreg q[3];\n" \
    "h q[0];\n" \
    "h q[1];\n" \
    "x q[1];\n" \
    "h q[2];\n" \
    "cx q[0], q[1];\n" \
    "rz(1.145) q[0];\n" \
    "rx(3.958) q[0];\n" \
    "rz(1.145) q[1];\n" \
    "ry(1.958) q[1];\n" \
    "sx q[1];\n" \
    "rz(1.145) q[2];\n" \
    "rx(3.958) q[2];\n" \
    "cx q[1], q[2];\n" \
    "y q[1];\n" \
    "y q[2];\n";

    std::string filename = create_temp_file(contents);
    // Run the parser
    QASMParser p(filename.c_str());

    // Cleanup
    delete_file(filename.c_str());

    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> actual_gates = p.get_gate_applications();
    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> expected {
                                                                                        {GateName::H,"q",{0},{},{}},
                                                                                        {GateName::H,"q",{1},{},{}},
                                                                                        {GateName::X,"q",{1},{},{}},
                                                                                        {GateName::H,"q",{2},{},{}},
                                                                                        {GateName::X,"q",{1},{0},{}},
                                                                                        {GateName::Z,"q",{0},{},{1.145}},
                                                                                        {GateName::X,"q",{0},{},{3.958}},
                                                                                        {GateName::Z,"q",{1},{},{1.145}},
                                                                                        {GateName::Y,"q",{1},{},{1.958}},
                                                                                        {GateName::Sx,"q",{1},{},{}},
                                                                                        {GateName::Z,"q",{2},{},{1.145}},
                                                                                        {GateName::X,"q",{2},{},{3.958}},
                                                                                        {GateName::X,"q",{2},{1},{}},
                                                                                        {GateName::Y,"q",{1},{},{}},
                                                                                        {GateName::Y,"q",{2},{},{}}};
    CU_ASSERT_EQUAL(actual_gates.size(), expected.size());

    for (int i = 0; i < actual_gates.size(); i++) {
        CU_ASSERT_EQUAL(std::get<0>(actual_gates[i]), std::get<0>(expected[i]));
        CU_ASSERT_EQUAL(std::get<1>(actual_gates[i]), std::get<1>(expected[i]));
        CU_ASSERT_EQUAL(std::get<2>(actual_gates[i]), std::get<2>(expected[i]));
        CU_ASSERT_EQUAL(std::get<3>(actual_gates[i]), std::get<3>(expected[i]));
        CU_ASSERT_EQUAL(std::get<4>(actual_gates[i]).size(), std::get<4>(expected[i]).size());

        for (int j = 0; j < std::get<4>(actual_gates[i]).size(); j++) {
            CU_ASSERT_EQUAL(std::abs(std::get<4>(actual_gates[i])[j] - std::get<4>(expected[i])[j]) < 1e-2, true);    
        }
    }

    std::unordered_map<std::string, int> expected_sv {{"q",3}};
    std::unordered_map<std::string, int> actual_sv = p.get_qregs();
    CU_ASSERT_EQUAL(actual_sv, expected_sv);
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
    pSuite = CU_add_suite("QASM Parser Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite,"Basic Initialization", test_init_parser)) ||
        (NULL == CU_add_test(pSuite,"Test Classical Register", test_parse_classical_register)) ||
        (NULL == CU_add_test(pSuite,"Test Quantum Register", test_parse_quantum_register)) ||
        (NULL == CU_add_test(pSuite,"Test Bell State", test_parse_simple_circuit)) || 
        (NULL == CU_add_test(pSuite,"Test Gate Application", test_parse_single_gate)) || 
        (NULL == CU_add_test(pSuite, "Test All Gates in Circuit", test_qasm_all_gates))    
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