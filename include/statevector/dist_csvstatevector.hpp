#ifndef FAST_SIMULATOR_DIST_CSV_STATEVECTOR_HDR
#define FAST_SIMULATOR_DIST_CSV_STATEVECTOR_HDR

#include "statevector/base.hpp"
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <algorithm>
#include <stdexcept>

/**
 * @brief Distributed cuStatevec state vector across multiple GPUs.
 *
 * The full statevector of n_qubits is partitioned into nSubSvs = 2^nGlobalBits
 * sub-statevectors, each living on a separate GPU. The upper nGlobalBits of the
 * qubit index select which sub-SV a basis state belongs to; the remaining
 * nLocalBits index within a sub-SV.
 *
 * Gates targeting "global" (pivot) qubits are handled by first swapping them to
 * local positions via custatevecMultiDeviceSwapIndexBits, then applying the gate
 * independently on every sub-SV, exactly as for a local gate. A bidirectional
 * qubit mapping tracks which logical qubit lives at which physical position at
 * all times.
 *
 * Pivot-qubit selection strategy (minimising swaps):
 *   When a global qubit must be brought local, we swap it with the highest-index
 *   local qubit that is not already targeted by the current gate. This keeps
 *   frequently-used lower-index local qubits in place and tends to produce fewer
 *   redundant swaps for circuits whose heavy gates act on low-index qubits.
 */
template <typename scalar_type>
class DistCSVStateVector : public BaseStateVector<scalar_type> {
public:
    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    // Scalar constructor: skip the 2^n CPU allocation — GPU sub-SVs are
    // initialised directly in init_computation_sv().  Any set_element() calls
    // that arrive before the GPU is ready are buffered in pending_elements_.
    //
    // @param n_gpus  Number of GPUs to use (must be a power of 2 and ≤ the
    //                number of available devices).  Pass 0 (default) to use
    //                the largest power-of-2 number of available GPUs.
    DistCSVStateVector(std::size_t n, scalar_type const value = 0,
                       bool do_init = false, int n_gpus = 0)
        : BaseStateVector<scalar_type>(n, value, /*do_init=*/do_init, /*no_alloc=*/true)
        , initial_scalar_(value)
        , from_scalar_(true)
        , n_requested_gpus_(n_gpus)
    {
        scalar_type zero_val{};
        initial_is_zero_ = (std::memcmp(&value, &zero_val, sizeof(scalar_type)) == 0);
        compute_distribution();
        if (do_init) init_sv();
    }

    explicit DistCSVStateVector(std::vector<scalar_type> const& values,
                                bool do_init = false, int n_gpus = 0)
        : BaseStateVector<scalar_type>(values, /*do_init=*/do_init)
        , initial_scalar_{}
        , from_scalar_(false)
        , initial_is_zero_(false)
        , n_requested_gpus_(n_gpus)
    {
        compute_distribution();
        if (do_init) init_sv();
    }

    DistCSVStateVector(std::initializer_list<scalar_type> const& values,
                       bool do_init = false, int n_gpus = 0)
        : BaseStateVector<scalar_type>(values, /*do_init=*/do_init)
        , initial_scalar_{}
        , from_scalar_(false)
        , initial_is_zero_(false)
        , n_requested_gpus_(n_gpus)
    {
        compute_distribution();
        if (do_init) init_sv();
    }

    ~DistCSVStateVector() {
#ifdef __NVCC__
        if (this->init_compute) {
            deinit_computation_sv();
        }
        for (int i = 0; i < n_sub_svs; i++) {
            if (handles[i] != nullptr) {
                cudaSetDevice(devices[i]);
                custatevecDestroy(handles[i]);
                handles[i] = nullptr;
            }
        }
#endif
    }

    // -----------------------------------------------------------------------
    // Accessors used by DistCSVQuantumGate
    // -----------------------------------------------------------------------

    int get_n_global_bits()  const { return n_global_bits; }
    int get_n_local_bits()   const { return n_local_bits;  }
    int get_n_sub_svs()      const { return n_sub_svs;     }

    std::vector<int>                    const& get_devices()        const { return devices;    }
    std::vector<custatevecHandle_t>          & get_handles()              { return handles;    }
    std::vector<scalar_type*>                & get_sub_sv_ptrs()          { return d_sub_svs;  }
    std::vector<int>                    const& get_logical_to_physical() const { return logical_to_physical; }

    /** True if physical_qubit >= n_local_bits (i.e. it selects sub-SVs). */
    bool is_global_qubit(int physical_qubit) const {
        return physical_qubit >= n_local_bits;
    }

    /** Physical slot currently occupied by logical_qubit. */
    int get_physical_qubit(int logical_qubit) const {
        return logical_to_physical[logical_qubit];
    }

    /**
     * @brief Set a single amplitude.
     *
     * Before the GPU is initialised, calls are buffered in pending_elements_
     * and applied in bulk during init_computation_sv().  After the GPU is
     * initialised, the correct sub-SV is updated directly, bypassing the
     * base-class path (which would NULL-deref state_vec_compute_values).
     * The CPU buffer is kept in sync if it happens to be allocated.
     */
    void set_element(std::size_t idx, scalar_type const value) {
        if (this->init_compute) {
#ifdef __NVCC__
            std::size_t sub_sv_size = static_cast<std::size_t>(1) << n_local_bits;
            int iSv = static_cast<int>(idx >> n_local_bits);
            std::size_t local_idx = idx & (sub_sv_size - 1);
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_CUDA_ERROR(cudaMemcpy(
                d_sub_svs[iSv] + local_idx, &value,
                sizeof(scalar_type), cudaMemcpyHostToDevice));
#endif
        } else {
            pending_elements_[idx] = value;
        }
        if (!this->state_vec_values.empty())
            this->state_vec_values[idx] = value;
    }

    // -----------------------------------------------------------------------
    // Multi-GPU index-bit swap
    // -----------------------------------------------------------------------

    /**
     * @brief Swap a local physical qubit with a global (pivot) physical qubit.
     *
     * Calls custatevecMultiDeviceSwapIndexBits to rearrange data across all
     * sub-SVs, then updates the bidirectional qubit mapping.
     *
     * @param local_phys   Physical index in [0, n_local_bits)  – currently local.
     * @param global_phys  Physical index in [n_local_bits, n_qubits) – currently global.
     */
    void swap_index_bits(int local_phys, int global_phys) {
#ifdef __NVCC__
        const int2 bit_swap = {local_phys, global_phys};
        HANDLE_ERROR(custatevecMultiDeviceSwapIndexBits(
            handles.data(),
            n_sub_svs,
            (void**)d_sub_svs.data(),
            CUDA_C_64F,
            n_global_bits,
            n_local_bits,
            &bit_swap,
            /*nIndexBitSwaps=*/1,
            /*maskBitString=*/nullptr,
            /*maskOrdering=*/nullptr,
            /*maskLen=*/0,
            device_network_type
        ));
#endif
        // Update bidirectional mapping
        int log_local  = physical_to_logical[local_phys];
        int log_global = physical_to_logical[global_phys];

        logical_to_physical[log_local]  = global_phys;
        logical_to_physical[log_global] = local_phys;
        physical_to_logical[local_phys]  = log_global;
        physical_to_logical[global_phys] = log_local;
    }

    // -----------------------------------------------------------------------
    // Computation lifecycle
    // -----------------------------------------------------------------------

    /**
     * @brief Allocate per-GPU device buffers and initialise sub-SV data.
     *
     * When constructed from a scalar value (the common case) the CPU buffer
     * is never allocated: zero-valued sub-SVs are initialised with cudaMemset
     * and non-zero uniform scalars via a sub-SV-sized temporary.  Any
     * set_element() calls buffered in pending_elements_ are then written
     * directly to the appropriate sub-SV.
     *
     * When constructed from an explicit vector/initializer_list the existing
     * CPU-to-GPU copy path is used.
     */
    virtual cudaError_t init_computation_sv() override {
        if (!this->do_init) {
            init_sv();
            this->do_init = true;
        }
        this->init_compute = true;
#ifdef __NVCC__
        std::size_t sub_sv_size = static_cast<std::size_t>(1) << n_local_bits;
        d_sub_svs.resize(n_sub_svs, nullptr);

        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_CUDA_ERROR(cudaMalloc(
                &d_sub_svs[iSv],
                sub_sv_size * sizeof(scalar_type)));

            if (from_scalar_) {
                if (initial_is_zero_) {
                    // Most common case (|0…0⟩ start): zero GPU memory directly,
                    // no CPU buffer needed at all.
                    HANDLE_CUDA_ERROR(cudaMemset(
                        d_sub_svs[iSv], 0,
                        sub_sv_size * sizeof(scalar_type)));
                } else {
                    // Non-zero uniform scalar: allocate only one sub-SV worth
                    // of CPU memory at a time rather than the full 2^n buffer.
                    std::vector<scalar_type> tmp(sub_sv_size, initial_scalar_);
                    HANDLE_CUDA_ERROR(cudaMemcpy(
                        d_sub_svs[iSv], tmp.data(),
                        sub_sv_size * sizeof(scalar_type),
                        cudaMemcpyHostToDevice));
                }
            } else {
                // Explicit values supplied by the caller — CPU buffer is populated.
                HANDLE_CUDA_ERROR(cudaMemcpy(
                    d_sub_svs[iSv],
                    this->state_vec_values.data() + iSv * sub_sv_size,
                    sub_sv_size * sizeof(scalar_type),
                    cudaMemcpyHostToDevice));
            }
        }

        // Flush any set_element() calls that arrived before GPU init.
        for (auto const& kv : pending_elements_) {
            int iSv = static_cast<int>(kv.first >> n_local_bits);
            std::size_t local_idx = kv.first & (sub_sv_size - 1);
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_CUDA_ERROR(cudaMemcpy(
                d_sub_svs[iSv] + local_idx, &kv.second,
                sizeof(scalar_type), cudaMemcpyHostToDevice));
        }
        pending_elements_.clear();

        return cudaSuccess;
#else
        return 0;
#endif
    }

    /**
     * @brief Copy sub-SV data back to the host CPU buffer (without freeing GPU memory).
     *
     * The CPU buffer is allocated lazily here if it was never needed before
     * (scalar constructor with no prior call to get_statevec_values()).
     *
     * Note: results are stored in physical qubit order. Use the qubit mapping to
     * interpret them in logical order.
     */
    virtual cudaError_t save_computation_sv() const override {
#ifdef __NVCC__
        std::size_t sub_sv_size = static_cast<std::size_t>(1) << n_local_bits;
        if (this->state_vec_values.empty())
            this->state_vec_values.resize(this->dim);
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_CUDA_ERROR(cudaMemcpy(
                this->state_vec_values.data() + iSv * sub_sv_size,
                d_sub_svs[iSv],
                sub_sv_size * sizeof(scalar_type),
                cudaMemcpyDeviceToHost));
        }
        return cudaSuccess;
#else
        return 0;
#endif
    }

    /**
     * @brief Gather sub-SVs back to host and free all GPU device buffers.
     */
    virtual cudaError_t deinit_computation_sv() override {
        this->init_compute = false;
        save_computation_sv();
#ifdef __NVCC__
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            if (d_sub_svs[iSv] != nullptr) {
                HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
                HANDLE_CUDA_ERROR(cudaFree(d_sub_svs[iSv]));
                d_sub_svs[iSv] = nullptr;
            }
        }
        return cudaSuccess;
#else
        return 0;
#endif
    }

    // -----------------------------------------------------------------------
    // Multi-GPU sampling
    // -----------------------------------------------------------------------

    /**
     * @brief Create one custatevecSampler per sub-SV and run preprocess.
     *
     * Follows the multi-GPU sampling protocol from the custatevec samples.
     */
    virtual custatevecStatus_t init_sampler(int max_n_shots, bool use_computation_sv = false) override {
        if (!this->do_init) {
            init_sv();
            this->do_init = true;
        }
#ifdef __NVCC__
        if (!use_computation_sv) {
            init_computation_sv();
        }
        samplers.assign(n_sub_svs, nullptr);
        extra_workspaces.assign(n_sub_svs, nullptr);
        extra_workspace_sizes.assign(n_sub_svs, 0);

        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_ERROR(custatevecSamplerCreate(
                handles[iSv],
                d_sub_svs[iSv],
                CUDA_C_64F,
                n_local_bits,
                &samplers[iSv],
                max_n_shots,
                &extra_workspace_sizes[iSv]));

            if (extra_workspace_sizes[iSv] > 0) {
                HANDLE_CUDA_ERROR(cudaMalloc(
                    &extra_workspaces[iSv],
                    extra_workspace_sizes[iSv]));
            }
            HANDLE_ERROR(custatevecSamplerPreprocess(
                handles[iSv],
                samplers[iSv],
                extra_workspaces[iSv],
                extra_workspace_sizes[iSv]));
        }
        return CUSTATEVEC_STATUS_SUCCESS;
#else
        return 0;
#endif
    }

    /**
     * @brief Sample from the distributed statevector.
     *
     * Follows the NVIDIA multi-GPU sampling protocol:
     *   1. Compute per-sub-SV squared norms.
     *   2. Build a cumulative norm array.
     *   3. Apply the sub-SV offset so each sampler knows its portion.
     *   4. Distribute sorted random numbers to sub-SVs by binary search.
     *   5. Sample local bit strings from each sub-SV.
     *   6. Reconstruct full logical-qubit bitstrings by combining local bits,
     *      sub-SV index (global bits) and the current qubit mapping.
     *
     * @param n_shots    Number of measurement shots.
     * @param randomize  If true, generate fresh random numbers; otherwise use
     *                   the buffer previously injected via set_random_buffer().
     */
    virtual custatevecStatus_t sample_sv(int n_shots, bool randomize = true) override {
        if (randomize) {
            this->rand_nums.resize(n_shots);
            srand(time(nullptr));
            for (int i = 0; i < n_shots; i++) {
                this->rand_nums[i] = static_cast<double>(rand()) / RAND_MAX;
            }
        }
        // The multi-GPU protocol requires sorted random numbers for the
        // binary-search shot distribution step.
        std::sort(this->rand_nums.begin(), this->rand_nums.end());

        this->sample_indices.resize(n_shots);

#ifdef __NVCC__
        // --- 1. Per-sub-SV squared norms ---
        std::vector<double> sub_norms(n_sub_svs, 0.0);
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_ERROR(custatevecSamplerGetSquaredNorm(
                handles[iSv], samplers[iSv], &sub_norms[iSv]));
        }
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
        }

        // --- 2. Cumulative distribution ---
        std::vector<double> cumulative(n_sub_svs + 1, 0.0);
        for (int i = 0; i < n_sub_svs; i++) {
            cumulative[i + 1] = cumulative[i] + sub_norms[i];
        }
        double norm = cumulative[n_sub_svs];

        // --- 3. Apply sub-SV offset to each sampler ---
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_ERROR(custatevecSamplerApplySubSVOffset(
                handles[iSv], samplers[iSv],
                iSv, n_sub_svs,
                cumulative[iSv], norm));
        }

        // --- 4. Distribute sorted random numbers to sub-SVs ---
        std::vector<int> shot_offsets(n_sub_svs + 1, 0);
        for (int iSv = 0; iSv < n_sub_svs - 1; iSv++) {
            auto pos = std::lower_bound(
                this->rand_nums.begin(), this->rand_nums.end(),
                cumulative[iSv + 1] / norm);
            shot_offsets[iSv + 1] = static_cast<int>(pos - this->rand_nums.begin());
        }
        shot_offsets[n_sub_svs] = n_shots;

        // Local bit ordering: bits 0..n_local_bits-1 within each sub-SV
        std::vector<int32_t> bit_ordering(n_local_bits);
        std::iota(bit_ordering.begin(), bit_ordering.end(), 0);

        // --- 5. Sample local bit strings per sub-SV ---
        std::vector<custatevecIndex_t> local_bit_strings(n_shots, 0);
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            int offset     = shot_offsets[iSv];
            int n_sub_shots = shot_offsets[iSv + 1] - offset;
            if (n_sub_shots <= 0) continue;

            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_ERROR(custatevecSamplerSample(
                handles[iSv],
                samplers[iSv],
                &local_bit_strings[offset],
                bit_ordering.data(),
                n_local_bits,
                &this->rand_nums[offset],
                n_sub_shots,
                CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER));

            // --- 6. Reconstruct logical-qubit bitstrings ---
            // Physical bitstring = (iSv encodes global bits) | local_bit_strings[s]
            // Then re-map physical → logical using the current qubit mapping.
            for (int s = offset; s < offset + n_sub_shots; s++) {
                custatevecIndex_t phys_bs =
                    local_bit_strings[s] |
                    (static_cast<custatevecIndex_t>(iSv) << n_local_bits);

                this->sample_indices[s] = physical_to_logical_bs(phys_bs);
            }
        }
        return CUSTATEVEC_STATUS_SUCCESS;
#else
        return 0;
#endif
    }

    /**
     * @brief Destroy per-GPU samplers and (optionally) free GPU computation buffers.
     */
    virtual custatevecStatus_t deinit_sampler(bool keep_compute = false) override {
#ifdef __NVCC__
        for (int iSv = 0; iSv < n_sub_svs; iSv++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[iSv]));
            HANDLE_CUDA_ERROR(cudaDeviceSynchronize());
            if (samplers[iSv] != nullptr) {
                HANDLE_ERROR(custatevecSamplerDestroy(samplers[iSv]));
                samplers[iSv] = nullptr;
            }
            if (extra_workspace_sizes[iSv] > 0 && extra_workspaces[iSv] != nullptr) {
                HANDLE_CUDA_ERROR(cudaFree(extra_workspaces[iSv]));
                extra_workspaces[iSv] = nullptr;
                extra_workspace_sizes[iSv] = 0;
            }
        }
        if (!keep_compute) {
            deinit_computation_sv();
        }
        return CUSTATEVEC_STATUS_SUCCESS;
#else
        return 0;
#endif
    }

protected:
    // -----------------------------------------------------------------------
    // Scalar-constructor state (used when from_scalar_ == true)
    // -----------------------------------------------------------------------
    scalar_type initial_scalar_{};  ///< Uniform value passed to (n, value) constructor
    bool        from_scalar_    = false; ///< True iff constructed from (n, value)
    bool        initial_is_zero_= false; ///< True iff initial_scalar_ is byte-wise zero

    /// Buffers set_element() calls that arrive before init_computation_sv().
    std::map<std::size_t, scalar_type> pending_elements_;

    // -----------------------------------------------------------------------
    // Distribution parameters
    // -----------------------------------------------------------------------
    int n_requested_gpus_ = 0; ///< User-requested GPU count (0 = auto-detect)
    int n_global_bits;      ///< Number of global index bits  = log2(n_sub_svs)
    int n_local_bits;       ///< Number of local  index bits  = n_qubits - n_global_bits
    int n_sub_svs;          ///< Number of sub-SVs            = 2^n_global_bits

    std::vector<int>                         devices;      ///< GPU device ID for sub-SV i
    std::vector<custatevecHandle_t>          handles;      ///< custatevec handle per GPU
    std::vector<scalar_type*>                d_sub_svs;    ///< Device pointers to sub-SVs

    // Qubit mapping (updated by swap_index_bits):
    //   Physical indices [0, n_local_bits)  are local  (within each sub-SV).
    //   Physical indices [n_local_bits, n_qubits) are global (sub-SV selector).
    std::vector<int> logical_to_physical;   ///< logical_to_physical[logical] = physical
    std::vector<int> physical_to_logical;   ///< physical_to_logical[physical] = logical

    // Per-GPU sampler state
    std::vector<custatevecSamplerDescriptor_t> samplers;
    std::vector<void*>   extra_workspaces;
    std::vector<size_t>  extra_workspace_sizes;

    /// Network topology for multi-GPU swaps. Switch is optimal for NVSwitch / single PCIe switch.
    custatevecDeviceNetworkType_t device_network_type =
        CUSTATEVEC_DEVICE_NETWORK_TYPE_SWITCH;

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /**
     * @brief Determine n_global_bits, n_local_bits and device assignments.
     *
     * If n_requested_gpus_ is 0 (default) we auto-select the largest
     * power-of-2 number of GPUs that is ≤ device_count and ≤ 2^n_qubits.
     * Otherwise n_requested_gpus_ is used directly after validation (must be
     * a power of 2 and ≤ the number of available devices).
     */
    void compute_distribution() {
        int device_count = 1;
#ifdef __NVCC__
        HANDLE_CUDA_ERROR(cudaGetDeviceCount(&device_count));
#endif
        if (n_requested_gpus_ != 0) {
            if ((n_requested_gpus_ & (n_requested_gpus_ - 1)) != 0)
                throw std::invalid_argument(
                    "DistCSVStateVector: n_gpus must be a power of 2, got " +
                    std::to_string(n_requested_gpus_));
            if (n_requested_gpus_ > device_count)
                throw std::invalid_argument(
                    "DistCSVStateVector: requested " +
                    std::to_string(n_requested_gpus_) + " GPUs but only " +
                    std::to_string(device_count) + " are available");
        }

        int upper_bound = (n_requested_gpus_ != 0) ? n_requested_gpus_ : device_count;
        n_sub_svs     = 1;
        n_global_bits = 0;
        while (n_sub_svs * 2 <= upper_bound &&
               n_sub_svs * 2 <= (1LL << static_cast<int>(this->n_qubits))) {
            n_sub_svs     *= 2;
            n_global_bits += 1;
        }
        n_local_bits = static_cast<int>(this->n_qubits) - n_global_bits;

        devices.resize(n_sub_svs);
        handles.resize(n_sub_svs, nullptr);
        for (int i = 0; i < n_sub_svs; i++)
            devices[i] = i;

        // Identity mapping: logical qubit i → physical position i
        // Lower positions [0, n_local_bits) are local; upper are global.
        logical_to_physical.resize(this->n_qubits);
        physical_to_logical.resize(this->n_qubits);
        std::iota(logical_to_physical.begin(), logical_to_physical.end(), 0);
        std::iota(physical_to_logical.begin(), physical_to_logical.end(), 0);
    }

    /**
     * @brief Create custatevec handles and enable P2P access between all GPUs.
     */
    virtual void init_sv() override {
#ifdef __NVCC__
        for (int i0 = 0; i0 < n_sub_svs; i0++) {
            HANDLE_CUDA_ERROR(cudaSetDevice(devices[i0]));
            for (int i1 = 0; i1 < n_sub_svs; i1++) {
                if (i0 == i1) continue;
                int can_peer = 0;
                HANDLE_CUDA_ERROR(cudaDeviceCanAccessPeer(&can_peer, devices[i0], devices[i1]));
                if (can_peer) {
                    // Ignore error if P2P already enabled between this pair
                    cudaDeviceEnablePeerAccess(devices[i1], 0);
                    cudaGetLastError(); // clear any "already enabled" error
                }
            }
            HANDLE_ERROR(custatevecCreate(&handles[i0]));
        }
#endif
    }

    /**
     * @brief Convert a physical-qubit bitstring to a logical-qubit bitstring
     *        using the current qubit mapping.
     */
    custatevecIndex_t physical_to_logical_bs(custatevecIndex_t physical_bs) const {
        custatevecIndex_t logical_bs = 0;
        for (int l = 0; l < static_cast<int>(this->n_qubits); l++) {
            int phys = logical_to_physical[l];
            int bit  = (physical_bs >> phys) & 1;
            logical_bs |= (static_cast<custatevecIndex_t>(bit) << l);
        }
        return logical_bs;
    }
};

#endif // FAST_SIMULATOR_DIST_CSV_STATEVECTOR_HDR
