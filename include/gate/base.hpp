#ifndef FAST_SIMULATOR_BASE_GATE_HDR
#define FAST_SIMULATOR_BASE_GATE_HDR

#include <vector>
#include <utility>
#include <complex>
#include <unordered_map>
#include <initializer_list>
#include <cstdint>
#include <iostream>
#include <cassert>
#include "helper.hpp"
#include "matrix.hpp"
#include "statevec.hpp"


/**
 * @brief Base class for all quantum gates.
 * @tparam scalar_type The numeric type used for quantum operations (default: cuDoubleComplex).
 */
template <typename scalar_type>
class BaseQuantumGate{
public:
    /**
     * @brief Constructor for a quantum gate.
     */
    BaseQuantumGate() : gate_id(0), possibilities(1) {}

    /**
     * @brief Constructor to initialize a quantum gate with control and target qubits.
     * @param control_qubit_indices Indices of control qubits.
     * @param target_qubit_indices Indices of target qubits.
     * @param params Parameters for parametric gates.
     * @param prob Probabilities for stochastic noise gates.
     */
	BaseQuantumGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : control_qubit_indices(control_qubit_indices),
												target_qubit_indices(target_qubit_indices),
												parameters(params),
                                                possibilities(1),
                                                probability(prob) { }

    BaseQuantumGate(BaseQuantumGate const& other) : dimension(other.dimension), 
                                            control_qubit_indices(other.control_qubit_indices),
                                            target_qubit_indices(other.target_qubit_indices),
                                            parameters(other.parameters),
                                            possibilities(1),
                                            probability(other.probability) { }

    BaseQuantumGate(BaseQuantumGate&& other) : dimension(std::move(other.dimension)), 
                                            control_qubit_indices(std::move(other.control_qubit_indices)),
                                            target_qubit_indices(std::move(other.target_qubit_indices)),
                                            parameters(std::move(other.parameters)),
                                            possibilities(std::move(other.possibilities)),
                                            probability(std::move(other.probability)) { }

    BaseQuantumGate& operator= (BaseQuantumGate const& other) {
        matrix = other.matrix;
        dimension = other.dimension;
        control_qubit_indices = other.control_qubit_indices;
        target_qubit_indices = other.target_qubit_indices;
        parameters = other.parameters;
        probability = other.probability;
        return *this;
    }

    BaseQuantumGate& operator= (BaseQuantumGate&& other) {
        matrix = std::move(other.matrix);
        dimension = std::move(other.dimension);
        control_qubit_indices = std::move(other.control_qubit_indices);
        target_qubit_indices = std::move(other.target_qubit_indices);
        parameters = std::move(other.parameters);
        probability = std::move(other.probability);
        return *this;
    }

    friend std::ostream& operator<< (std::ostream& os, BaseQuantumGate<scalar_type> const& gate) {
        for (auto const& val : gate.matrix) {
            os << val << " ";   
        }
        return os;
    }

    // Function to return the gate matrix
    virtual const std::vector<scalar_type>& get_matrix(int32_t sample_idx = 0) const {
        return this->matrix;
    }

    virtual std::size_t get_workspace_size_bytes(StateVector<scalar_type>& vec, bool apply_inverse) const {
        #ifdef __NVCC__ 
            std::size_t extraworkspace_size_bytes = 0;
            std::size_t n_qubits = vec.get_n_qubits();
            int32_t adjoint = static_cast<int32_t>(apply_inverse);
            HANDLE_ERROR( custatevecApplyMatrixGetWorkspaceSize(
            vec.get_sv_handle(),          // SV Handle
            CUDA_C_64F,                   // Computation data type
            n_qubits,                     // Number of Index bits of the state vector
            matrix.data(),                // Matrix of values
            CUDA_C_64F,                   // Datatype of Matrix
            CUSTATEVEC_MATRIX_LAYOUT_ROW, // Row Major matrix
            adjoint,                      // Adjoint or not
            target_qubit_indices.size(),  // Number of target qubits
            control_qubit_indices.size(), // Number of control qubits
            CUSTATEVEC_COMPUTE_64F,       // Compute type of matrix multiplication
            &extraworkspace_size_bytes    // Ptr to workspace size which will be updated
            ));
            return extraworkspace_size_bytes;
        #else 
            return 0;
        #endif // __NVCC__
    }

    virtual void set_workspace(void* extraworkspace, std::size_t extraworkspace_size_bytes) {
        extra_workspace = extraworkspace;
        extra_workspace_size_bytes = extraworkspace_size_bytes;
    }

    virtual custatevecStatus_t apply_gate_impl(StateVector<scalar_type>& vec, bool apply_inverse) const {
        #ifdef __NVCC__ 
            bool free_buffer = false;
            if (extra_workspace == nullptr) {
                extra_workspace_size_bytes = get_workspace_size_bytes(vec, apply_inverse);
                if(extra_workspace_size_bytes > 0){
                    HANDLE_CUDA_ERROR( cudaMalloc(&extra_workspace, extra_workspace_size_bytes) );
                }    
                free_buffer = true;
            }

            std::size_t n_qubits = vec.get_n_qubits();
            int32_t adjoint = static_cast<int32_t>(apply_inverse);

            HANDLE_ERROR( custatevecApplyMatrix(
            vec.get_sv_handle(),          // SV Handle
            vec.get_sv_values(),          // SV Values
            CUDA_C_64F,                   // Computation data type
            n_qubits,                     // Number of Qubits
            matrix.data(),                // Matrix of values
            CUDA_C_64F,                   // Datatype of Matrix
            CUSTATEVEC_MATRIX_LAYOUT_ROW, // Row Major matrix
            adjoint,                      // Adjoint or not
            target_qubit_indices.data(),  // Pointer to target qubit indices
            target_qubit_indices.size(),  // Number of target qubits
            control_qubit_indices.data(), // Pointer to control qubit indices
            nullptr,                      // Control qubit values set to 1 by default
            control_qubit_indices.size(), // Number of control_qubits
            CUSTATEVEC_COMPUTE_64F,       // Sizeof computation
            extra_workspace,              // Any extra space for computation
            extra_workspace_size_bytes    // Size of extra work space in bytes
            ));

            if (free_buffer) {
                if (extra_workspace_size_bytes)  HANDLE_CUDA_ERROR( cudaFree(extra_workspace) );
            }
            return CUSTATEVEC_STATUS_SUCCESS;
        #else
            std::cerr << "FATAL: We don't support running the library without nvcc"
            std::terminate();
            return 0;
        #endif // __NVCC__
    }

    /**
     * @brief Applies the gate to a given state vector.
     * @param vec The state vector.
     * @param sample Index used for stochastic gate sampling (default: 0).
     * @return CUDA state vector application status.
     */
    virtual custatevecStatus_t apply_gate(StateVector<scalar_type>& vec, int32_t sample = 0, bool apply_inverse = false) const {
        return apply_gate_impl(vec, apply_inverse);
    }

    /**
     * @brief Initializes the gate with the state vector (for noise models). Just returns for noiseless
     * @param vec The state vector.
     */
    virtual void init_gate(StateVector<scalar_type> const& vec) {
        return;
    }

    /**
     * @brief Checks if the gate is an identity operation.
     * @return True if the gate is an identity, false otherwise.
     */
    bool is_identity() const {
        return this->gate_id == 1;
    }

    /**
     * @brief Whether the gate is invertible (i.e. unitary / adjoint can be applied).
     * Non-invertible gates require the circuit to snapshot the statevector before
     * application so it can be restored during backtracking.
     * @return True for all standard gates; override to false for non-invertible gates.
     */
    virtual bool is_invertible() const {
        return true;
    }

    /**
     * @brief Gets the sample index for the gate realization.
     * @return Sample index.
     */
    int32_t get_sample_idx() const {
        return sample_idx;
    }

    /**
     * @brief Gets the number of possible realizations for the gate.
     * @return Number of realizations.
     */
    std::size_t get_possibilities() const {
        return probability.size();
    }

    std::vector<double> const& get_probability() const {
        return probability;
    }

    int32_t sample_gate_realization(int32_t sample) const {
        double cumulative_prob = 0.0f;
        for (int prob_idx = 0; prob_idx < probability.size(); prob_idx++) {
            double p = probability[prob_idx];
            cumulative_prob += p;
            if (sample < cumulative_prob * static_cast<float>(std::numeric_limits<int32_t>::max())) {
                return prob_idx;
            }
        }
        std::cout << sample << " " << static_cast<int>(this->gate_id) << std::endl;
        throw std::overflow_error("Our sample range exceeds std::numeric_limits<int32_t>::max()!");
    }

    std::vector<int32_t> const& get_target_qubit_indices() const {
        return target_qubit_indices;
    }

    std::vector<int32_t> const& get_control_qubit_indices() const {
        return control_qubit_indices;
    }

    GateName get_gate_id() const {
        return static_cast<GateName>(gate_id);
      }
  

protected:
    QuantumMatrix<scalar_type> matrix;                  // The matrix representation of the gate.
    std::size_t dimension;                              // List of control qubits.
    std::vector<int32_t> control_qubit_indices;         // List of control qubits.
    std::vector<int32_t> target_qubit_indices;          // List of target qubits.
    std::vector<double> parameters;                     // Gate parameters (if applicable).
    uint8_t gate_id;                                    // Unique identifier for the gate type.
    int32_t sample_idx;                                 // This should dictate which noise we use and so on.
    int32_t possibilities;                              // Number of possible outcomes (1 if no noise).
    std::vector<double> probability;                    // Probability with which the gate is applied.

    mutable std::size_t extra_workspace_size_bytes;     // Extra workspace size for gate application
    mutable void* extra_workspace;                      // Extra workspace for gate application


    virtual void set_matrix(QuantumMatrix<scalar_type> const& mat) {
        matrix = mat;
        dimension = matrix.size();
    }

    virtual void set_matrix(QuantumMatrix<scalar_type>&& mat) {
        matrix = std::move(mat);
        dimension = matrix.size();
    }
};

// CTAD Guide for the BaseQuantumGate class
template <typename scalartype>
BaseQuantumGate(QuantumMatrix<scalartype> m) -> BaseQuantumGate<scalartype>; 


#endif // FAST_SIMULATOR_BASE_GATE_HDR