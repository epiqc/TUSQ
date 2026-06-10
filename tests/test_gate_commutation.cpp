/**
 * Gate commutation unit tests.
 *
 * Tests are organised at two levels:
 *   1. GateInfo::can_commute() — the commutation rule table
 *   2. CircuitCommuter         — realization reduction / cancellation
 */

#include "gate.hpp"
#include "gate_commutation.hpp"
#include "circuit.hpp"
#include <utility>
#include <memory>
#include "CUnit/Basic.h"

using scalar_type = cuDoubleComplex;
using GI = CircuitInfo<scalar_type>::GateInfo;

// ── helpers ───────────────────────────────────────────────────────────────────

/** Build a GateInfo directly without going through a gate pointer. */
static GI make_gi(GateName sampled, bool is_noisy, int q1, int q2 = -1,
                  GateName real = GateName::I)
{
    GI g;
    g.real_gate       = real;
    g.sampled_gate_id = sampled;
    g.is_noisy        = is_noisy;
    g.qubit1          = q1;
    g.qubit2          = q2;
    return g;
}

// ── GateInfo::can_commute tests ───────────────────────────────────────────────

/** A noiseless gate can never be commuted forward. */
static void test_noiseless_no_commutation() {
    GI h_gate  = make_gi(GateName::H, false, 0);
    GI x_noise = make_gi(GateName::X, true,  0);
    GI cx_gate = make_gi(GateName::Cx, false, 1, /*control*/0);

    CU_ASSERT_EQUAL((uint8_t)h_gate.can_commute(x_noise),
                    (uint8_t)CommutationResult::NO_COMMUTATION);
    CU_ASSERT_EQUAL((uint8_t)h_gate.can_commute(cx_gate),
                    (uint8_t)CommutationResult::NO_COMMUTATION);
}

/** Two identical noisy gates on the same qubit cancel (XX=I, ZZ=I, YY=I). */
static void test_same_noisy_gate_cancels() {
    GI x0 = make_gi(GateName::X, true, 0);
    GI y0 = make_gi(GateName::Y, true, 0);
    GI z0 = make_gi(GateName::Z, true, 0);

    CU_ASSERT_EQUAL((uint8_t)x0.can_commute(x0),
                    (uint8_t)CommutationResult::GATE_CANCELLATION);
    CU_ASSERT_EQUAL((uint8_t)y0.can_commute(y0),
                    (uint8_t)CommutationResult::GATE_CANCELLATION);
    CU_ASSERT_EQUAL((uint8_t)z0.can_commute(z0),
                    (uint8_t)CommutationResult::GATE_CANCELLATION);
}

/** Different noisy Pauli gates on the same qubit do NOT cancel each other. */
static void test_different_noisy_gates_no_cancel() {
    GI x0 = make_gi(GateName::X, true, 0);
    GI z0 = make_gi(GateName::Z, true, 0);

    // X and Z are different — should not be GATE_CANCELLATION
    CommutationResult r = x0.can_commute(z0);
    CU_ASSERT_NOT_EQUAL((uint8_t)r, (uint8_t)CommutationResult::GATE_CANCELLATION);
}

/**
 * CX commutation rules on the CONTROL qubit (qubit2):
 *   X noise → ADD_X_GATE_COMMUTATION
 *   Y noise → NO_COMMUTATION
 *   Z noise → COMMUTATION
 *
 * CX gate: qubit1 = target = 1, qubit2 = control = 0
 */
static void test_cx_control_qubit_commutation() {
    // CX with target=1, control=0
    GI cx = make_gi(GateName::Cx, false, /*target*/1, /*control*/0);

    GI x_ctrl = make_gi(GateName::X, true, 0); // noise on control qubit
    GI y_ctrl = make_gi(GateName::Y, true, 0);
    GI z_ctrl = make_gi(GateName::Z, true, 0);

    CU_ASSERT_EQUAL((uint8_t)x_ctrl.can_commute(cx),
                    (uint8_t)CommutationResult::ADD_X_GATE_COMMUTATION);
    CU_ASSERT_EQUAL((uint8_t)y_ctrl.can_commute(cx),
                    (uint8_t)CommutationResult::NO_COMMUTATION);
    CU_ASSERT_EQUAL((uint8_t)z_ctrl.can_commute(cx),
                    (uint8_t)CommutationResult::COMMUTATION);
}

/**
 * CX commutation rules on the TARGET qubit (qubit1):
 *   X noise → COMMUTATION
 *   Y noise → NO_COMMUTATION
 *   Z noise → NO_COMMUTATION
 */
static void test_cx_target_qubit_commutation() {
    // CX with target=1, control=0
    GI cx = make_gi(GateName::Cx, false, /*target*/1, /*control*/0);

    GI x_tgt = make_gi(GateName::X, true, 1); // noise on target qubit
    GI y_tgt = make_gi(GateName::Y, true, 1);
    GI z_tgt = make_gi(GateName::Z, true, 1);

    CU_ASSERT_EQUAL((uint8_t)x_tgt.can_commute(cx),
                    (uint8_t)CommutationResult::COMMUTATION);
    CU_ASSERT_EQUAL((uint8_t)y_tgt.can_commute(cx),
                    (uint8_t)CommutationResult::NO_COMMUTATION);
    CU_ASSERT_EQUAL((uint8_t)z_tgt.can_commute(cx),
                    (uint8_t)CommutationResult::NO_COMMUTATION);
}

// ── GateInfo sampling tests ───────────────────────────────────────────────────

/** BitFlipNoise: sample_idx=0 → I,  sample_idx=1 → X. */
static void test_gateinfo_bitflip_sampling() {
    QuantumCircuit<scalar_type> c{};
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.5});
    auto const& gates = c.get_gates();

    GI g0{gates[0], 0};
    GI g1{gates[0], 1};

    CU_ASSERT_EQUAL((int)g0.sampled_gate_id, (int)GateName::I);
    CU_ASSERT_EQUAL((int)g1.sampled_gate_id, (int)GateName::X);
    CU_ASSERT_EQUAL(g0.is_noisy, true);
    CU_ASSERT_EQUAL(g1.is_noisy, true);
}

/** DepolarizingNoise: sample_idx 0→I, 1→X, 2→Y, 3→Z. */
static void test_gateinfo_depolarizing_sampling() {
    QuantumCircuit<scalar_type> c{};
    c.add_gate(GateName::DepolarizingNoise, {0}, {}, {}, {0.25});
    auto const& gates = c.get_gates();

    GI g0{gates[0], 0};
    GI g1{gates[0], 1};
    GI g2{gates[0], 2};
    GI g3{gates[0], 3};

    CU_ASSERT_EQUAL((int)g0.sampled_gate_id, (int)GateName::I);
    CU_ASSERT_EQUAL((int)g1.sampled_gate_id, (int)GateName::X);
    CU_ASSERT_EQUAL((int)g2.sampled_gate_id, (int)GateName::Y);
    CU_ASSERT_EQUAL((int)g3.sampled_gate_id, (int)GateName::Z);
}

// ── CircuitCommuter tests ─────────────────────────────────────────────────────

/**
 * Two consecutive BitFlipNoise gates on the same qubit.
 * Raw realizations: {0,0}, {0,1}, {1,0}, {1,1}
 * After commutation:
 *   {0,0} → I,I → empty canonical form
 *   {1,1} → X,X → cancel  → empty canonical form  (merges with {0,0})
 *   {0,1} → I,X → X on q0
 *   {1,0} → X,I → X on q0                         (merges with {0,1})
 * Expect 2 unique canonical forms.
 */
static void test_commuter_xx_cancellation() {
    QuantumCircuit<scalar_type> c{false, 0.0f, -1, false};
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.5});
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.5});
    auto const& gates = c.get_gates();

    std::map<std::vector<uint8_t>, int> raw;
    raw[{0,0}] = 10;
    raw[{0,1}] = 10;
    raw[{1,0}] = 10;
    raw[{1,1}] = 10;

    CircuitCommuter<scalar_type> commuter{gates, raw, /*n_qubits*/1};
    auto reduced = commuter();

    CU_ASSERT_EQUAL(reduced.size(), 2u);

    // The merged counts must still sum to the total shots
    int total = 0;
    for (auto const& p : reduced) total += p.second;
    CU_ASSERT_EQUAL(total, 40);
}

/**
 * A circuit with only noiseless gates has no commutable gates.
 * The commuter must return the same number of realizations it was given.
 */
static void test_commuter_noiseless_no_reduction() {
    QuantumCircuit<scalar_type> c{false, 0.0f, -1, false};
    c.add_gate(GateName::H, {0});
    c.add_gate(GateName::X, {1}, {0}); // CX
    auto const& gates = c.get_gates();

    // Only one possible realization (both gates are deterministic)
    std::map<std::vector<uint8_t>, int> raw;
    raw[{0,0}] = 100;

    CircuitCommuter<scalar_type> commuter{gates, raw, /*n_qubits*/2};
    auto reduced = commuter();

    CU_ASSERT_EQUAL(reduced.size(), raw.size());
}

/**
 * A single DepolarizingNoise gate produces 4 raw realizations (I/X/Y/Z).
 * None of them map to the same canonical form, so no reduction occurs.
 */
static void test_commuter_single_noise_no_reduction() {
    QuantumCircuit<scalar_type> c{false, 0.0f, -1, false};
    c.add_gate(GateName::DepolarizingNoise, {0}, {}, {}, {0.25});
    auto const& gates = c.get_gates();

    std::map<std::vector<uint8_t>, int> raw;
    raw[{0}] = 10; // I
    raw[{1}] = 10; // X
    raw[{2}] = 10; // Y
    raw[{3}] = 10; // Z

    CircuitCommuter<scalar_type> commuter{gates, raw, /*n_qubits*/1};
    auto reduced = commuter();

    // All 4 are distinct — no reduction
    CU_ASSERT_EQUAL(reduced.size(), 4u);
}

// ── existing high-level reduction tests ──────────────────────────────────────

static void test_do_reduction_ghz2() {
    int n_shots = 100000;
    QuantumCircuit<scalar_type> c_regular {false, 0.0f, -1, false};
    c_regular.add_gate(GateName::H, {2});
    c_regular.add_gate(GateName::X, {0}, {1});
    std::map<std::vector<uint8_t>, int> realizations_regular = c_regular.generate_circuit_realizations(4,n_shots);

    QuantumCircuit<scalar_type> c_reduction {false, 0.0f, -1, true};
    c_reduction.add_gate(GateName::H, {2});
    c_reduction.add_gate(GateName::X, {0}, {1});
    std::map<std::vector<uint8_t>, int> realizations_reduced = c_reduction.generate_circuit_realizations(4,n_shots);

    CU_ASSERT_EQUAL(realizations_regular.size() >= realizations_reduced.size(), true);
}

static void test_do_reduction_qaoa() {
    int n_shots = 1000000;
    int n_qubits = 8;
    int p = 2;
    QuantumCircuit<scalar_type> c_regular {false, 0.0f, -1, false};
    create_qaoa_circuit(c_regular, n_qubits, p, {1.15}, {1.3106}, true, true, 0.01);
    std::map<std::vector<uint8_t>, int> realizations_regular = c_regular.generate_circuit_realizations(n_qubits, n_shots, 64);

    QuantumCircuit<scalar_type> c_reduction {false, 0.0f, -1, true};
    create_qaoa_circuit(c_reduction, n_qubits, p, {1.15}, {1.3106}, true, true, 0.01);
    std::map<std::vector<uint8_t>, int> realizations_reduced = c_reduction.generate_circuit_realizations(n_qubits, n_shots, 64);
    std::cerr << "# of realizations changed from " << realizations_regular.size() << " to " << realizations_reduced.size() << "\n";
    CU_ASSERT_EQUAL(realizations_regular.size() >= realizations_reduced.size(), true);
}

// ── CUnit boilerplate ─────────────────────────────────────────────────────────

static int init_suite()  { return 0; }
static int clean_suite() { return 0; }

int main(int argc, char** argv) {
    CU_pSuite pSuite = NULL;
    if (CUE_SUCCESS != CU_initialize_registry())
        return CU_get_error();

    pSuite = CU_add_suite("Gate Commutation Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if (
        (NULL == CU_add_test(pSuite, "Noiseless gate: no commutation",           test_noiseless_no_commutation))       ||
        (NULL == CU_add_test(pSuite, "Same noisy gate: cancels",                  test_same_noisy_gate_cancels))         ||
        (NULL == CU_add_test(pSuite, "Different noisy gates: no cancellation",    test_different_noisy_gates_no_cancel)) ||
        (NULL == CU_add_test(pSuite, "CX control qubit commutation rules",        test_cx_control_qubit_commutation))    ||
        (NULL == CU_add_test(pSuite, "CX target qubit commutation rules",         test_cx_target_qubit_commutation))     ||
        (NULL == CU_add_test(pSuite, "GateInfo: BitFlipNoise sampling",           test_gateinfo_bitflip_sampling))       ||
        (NULL == CU_add_test(pSuite, "GateInfo: DepolarizingNoise sampling",      test_gateinfo_depolarizing_sampling))  ||
        (NULL == CU_add_test(pSuite, "Commuter: XX cancels, 4->2 realizations",   test_commuter_xx_cancellation))        ||
        (NULL == CU_add_test(pSuite, "Commuter: noiseless circuit, no reduction", test_commuter_noiseless_no_reduction)) ||
        (NULL == CU_add_test(pSuite, "Commuter: single noise, no reduction",      test_commuter_single_noise_no_reduction)) ||
        (NULL == CU_add_test(pSuite, "High-level: GHZ reduction",                 test_do_reduction_ghz2))               ||
        (NULL == CU_add_test(pSuite, "High-level: QAOA reduction",                test_do_reduction_qaoa))
    ) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    CU_basic_set_mode(CU_BRM_VERBOSE);
    CU_basic_run_tests();
    CU_cleanup_registry();
    return CU_get_error();
}
