#ifndef FAST_SIMULATOR_DIST_CSV_GATE_HDR
#define FAST_SIMULATOR_DIST_CSV_GATE_HDR

#include "gate/base.hpp"
// DistCSVStateVector is visible via the include chain:
//   gate/base.hpp → statevec.hpp → statevector/dist_csvstatevector.hpp

/**
 * @brief Gate implementation for the distributed_custatevec backend.
 *
 * Overrides apply_gate_impl to:
 *   1. Map each logical target/control qubit to its current physical position
 *      using the DistCSVStateVector qubit mapping.
 *   2. Swap any global (pivot) physical qubits to local positions via
 *      DistCSVStateVector::swap_index_bits.  The pivot to evict is chosen as
 *      the highest-index free local qubit (see find_free_local_qubit), which
 *      minimises disruption for circuits whose heavy gates act on low-index
 *      qubits.
 *   3. Apply custatevecApplyMatrix independently to every sub-SV.
 *
 * The workspace is allocated and freed per gate-per-sub-SV call, matching the
 * pattern used in the base class for the single-GPU backend.
 */
template <typename scalar_type>
class DistCSVQuantumGate : public BaseQuantumGate<scalar_type> {
public:
    using BaseQuantumGate<scalar_type>::BaseQuantumGate;

    // Workspace is managed per-sub-SV in apply_gate_impl; nothing to pre-query.
    virtual std::size_t get_workspace_size_bytes(
            StateVector<scalar_type>& /*vec*/, bool /*apply_inverse*/) const override {
        return 0;
    }

    virtual custatevecStatus_t apply_gate_impl(
            StateVector<scalar_type>& vec, bool apply_inverse) const override {
#ifdef __NVCC__
        // Safe: when USE_DISTRIBUTED_CUSTATEVEC is defined,
        // StateVector<T> IS DistCSVStateVector<T>.
        auto& dist_vec = static_cast<DistCSVStateVector<scalar_type>&>(vec);

        const int n_local_bits = dist_vec.get_n_local_bits();
        const int n_sub_svs    = dist_vec.get_n_sub_svs();
        auto&     handles      = dist_vec.get_handles();
        auto&     d_sub_svs    = dist_vec.get_sub_sv_ptrs();

        // ----------------------------------------------------------------
        // Step 1 – Map logical → physical qubits
        // ----------------------------------------------------------------
        std::vector<int32_t> phys_targets, phys_controls;
        phys_targets.reserve(this->target_qubit_indices.size());
        phys_controls.reserve(this->control_qubit_indices.size());

        for (int32_t lq : this->target_qubit_indices)
            phys_targets.push_back(dist_vec.get_physical_qubit(lq));
        for (int32_t lq : this->control_qubit_indices)
            phys_controls.push_back(dist_vec.get_physical_qubit(lq));

        // ----------------------------------------------------------------
        // Step 2 – Bring every global qubit to a local position
        //
        // We maintain a combined list of all currently "in-use" physical
        // qubits so that find_free_local_qubit never picks one we need.
        // ----------------------------------------------------------------
        auto all_in_use = [&]() {
            std::vector<int32_t> used(phys_targets);
            used.insert(used.end(), phys_controls.begin(), phys_controls.end());
            return used;
        };

        // Swap global targets
        for (int32_t& pq : phys_targets) {
            if (dist_vec.is_global_qubit(pq)) {
                auto in_use = all_in_use();
                int swap_local = find_free_local_qubit(n_local_bits, in_use);

                dist_vec.swap_index_bits(swap_local, pq);

                // After the swap the qubit formerly at 'pq' is now at 'swap_local'
                // and vice-versa — update every reference in both lists.
                swap_in_list(phys_targets,  swap_local, pq);
                swap_in_list(phys_controls, swap_local, pq);
                // 'pq' is now a reference to the updated element (= swap_local).
            }
        }

        // Swap global controls
        for (int32_t& pq : phys_controls) {
            if (dist_vec.is_global_qubit(pq)) {
                auto in_use = all_in_use();
                int swap_local = find_free_local_qubit(n_local_bits, in_use);

                dist_vec.swap_index_bits(swap_local, pq);

                swap_in_list(phys_targets,  swap_local, pq);
                swap_in_list(phys_controls, swap_local, pq);
            }
        }

        // ----------------------------------------------------------------
        // Step 3 – Apply gate independently to every sub-SV
        // ----------------------------------------------------------------
        const int32_t adjoint = static_cast<int32_t>(apply_inverse);

        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(dist_vec.get_devices()[iSv]));

            // Query per-sub-SV workspace size
            std::size_t ws_size = 0;
            HANDLE_ERROR(custatevecApplyMatrixGetWorkspaceSize(
                handles[iSv],
                CUDA_C_64F,
                n_local_bits,
                this->matrix.data(),
                CUDA_C_64F,
                CUSTATEVEC_MATRIX_LAYOUT_ROW,
                adjoint,
                static_cast<uint32_t>(phys_targets.size()),
                static_cast<uint32_t>(phys_controls.size()),
                CUSTATEVEC_COMPUTE_64F,
                &ws_size));

            void* ws = nullptr;
            if (ws_size > 0) {
                HANDLE_CUDA_ERROR(cudaMalloc(&ws, ws_size));
            }

            HANDLE_ERROR(custatevecApplyMatrix(
                handles[iSv],
                d_sub_svs[iSv],
                CUDA_C_64F,
                n_local_bits,
                this->matrix.data(),
                CUDA_C_64F,
                CUSTATEVEC_MATRIX_LAYOUT_ROW,
                adjoint,
                phys_targets.data(),
                static_cast<uint32_t>(phys_targets.size()),
                phys_controls.data(),
                /*controlBitValues=*/nullptr,   // default: all control bits active-high
                static_cast<uint32_t>(phys_controls.size()),
                CUSTATEVEC_COMPUTE_64F,
                ws,
                ws_size));

            if (ws_size > 0 && ws != nullptr) {
                HANDLE_CUDA_ERROR(cudaFree(ws));
            }
        }

        return CUSTATEVEC_STATUS_SUCCESS;
#else
        std::cerr << "FATAL: We don't support running the library without nvcc";
        std::terminate();
        return 0;
#endif
    }

private:
    /**
     * @brief Find the highest-index local qubit not appearing in `occupied`.
     *
     * Searching from the top of the local range downward means low-index local
     * qubits (typically the most-used ones in practice) are left undisturbed.
     *
     * @param n_local_bits  Upper bound (exclusive) of local physical indices.
     * @param occupied      Physical indices that must not be chosen.
     * @throws std::runtime_error if every local qubit is occupied.
     */
    static int find_free_local_qubit(int n_local_bits,
                                     std::vector<int32_t> const& occupied) {
        for (int i = n_local_bits - 1; i >= 0; i--) {
            bool in_use = false;
            for (int32_t oq : occupied) {
                if (oq == i) { in_use = true; break; }
            }
            if (!in_use) return i;
        }
        throw std::runtime_error(
            "DistCSVQuantumGate: no free local qubit available for pivot swap");
    }

    /**
     * @brief Replace every occurrence of `from` with `to` and vice-versa in
     *        `list`, reflecting a completed index-bit swap.
     */
    static void swap_in_list(std::vector<int32_t>& list, int from, int to) {
        for (int32_t& q : list) {
            if      (q == from) q = to;
            else if (q == to)   q = from;
        }
    }
};

#endif // FAST_SIMULATOR_DIST_CSV_GATE_HDR
