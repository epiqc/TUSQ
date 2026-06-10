#ifndef FAST_SIMULATOR_CTNGATE_HDR
#define FAST_SIMULATOR_CTNGATE_HDR

#include "gate/base.hpp"

template <typename scalar_type>
class CTNQuantumGate : public BaseQuantumGate<scalar_type> {
    public:
        using BaseQuantumGate<scalar_type>::BaseQuantumGate;
        
        virtual std::size_t get_workspace_size_bytes(StateVector<scalar_type>& vec, bool apply_inverse) const override {
            // return this->matrix.size() * sizeof(scalar_type);
            return 0;
        }

        ~CTNQuantumGate() {
            if (this->extra_workspace) {
                cudaFree(this->extra_workspace);
            }
        }

        virtual custatevecStatus_t apply_gate_impl(StateVector<scalar_type>& vec, bool apply_inverse) const override {
        #ifdef __NVCC__ 
            std::size_t n_qubits = vec.get_n_qubits();
            int32_t adjoint = static_cast<int32_t>(apply_inverse);
            int64_t op = 0;
            bool free_mem = false;
            std::size_t required_size = this->matrix.size() * sizeof(scalar_type);
            if (this->extra_workspace == nullptr || this->extra_workspace_size_bytes < required_size) {
                // Free old workspace if it exists
                if (this->extra_workspace != nullptr) {
                    HANDLE_CUDA_ERROR( cudaFree(this->extra_workspace) );
                }
                HANDLE_CUDA_ERROR( cudaMalloc(&(this->extra_workspace), required_size) );
                HANDLE_CUDA_ERROR( cudaMemcpy(this->extra_workspace, this->matrix.data(), required_size, cudaMemcpyHostToDevice) );
                this->extra_workspace_size_bytes = required_size;
            }

            
            if (this->control_qubit_indices.size() == 0) {
                HANDLE_CUTN_ERROR( cutensornetStateApplyTensorOperator(
                    vec.get_tn_handle(),                    // TN Handle
                    vec.get_tn_state(),                     // TN State
                    this->target_qubit_indices.size(),      // Number of control modes
                    this->target_qubit_indices.data(),      // Control qubit indices
                    this->extra_workspace,                  // Matrix of gate operation
                    nullptr,                                // nullptr, indicating 1 for control qubit values for trigger
                    1,                                      // Immutable, yes, the tensor will not change during the lifetime of the operation
                    adjoint,                                // Whether or not to take adjoint of the tensor
                    1,                                      // Unitary - is the tensor operator a unitary ? It always is.
                    &op                                     // Pointer to ID of tensor operator for posterity. 
                    )
                );
            } else {
                HANDLE_CUTN_ERROR( cutensornetStateApplyControlledTensorOperator(
                    vec.get_tn_handle(),                    // TN Handle
                    vec.get_tn_state(),                     // TN State
                    this->control_qubit_indices.size(),     // Number of control modes
                    this->control_qubit_indices.data(),     // Control qubit indices
                    nullptr,                                // nullptr, indicating 1 for control qubit values for trigger
                    this->target_qubit_indices.size(),      // Dimensions
                    this->target_qubit_indices.data(),      // All the involved qubits, first control, and then target
                    this->extra_workspace,                  // Matrix of gate operation
                    nullptr,                                // Stride of the tensormode, we assume columnwise as usual.
                    1,                                      // Immutable, yes, the tensor will not change during the lifetime of the operation
                    adjoint,                                // Whether or not to take adjoint of the tensor
                    1,                                      // Unitary - is the tensor operator a unitary ? It always is.
                    &op                                     // Pointer to ID of tensor operator for posterity. 
                    )
                );
            }

            return CUSTATEVEC_STATUS_SUCCESS;
        #else
            std::cerr << "FATAL: We don't support running the library without nvcc"
            std::terminate();
            return 0;
        #endif // __NVCC__
    }

    protected:
        std::vector<int32_t> all_qubits;
};


#endif // FAST_SIMULATOR_CTNGATE_HDR