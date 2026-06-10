#ifndef FAST_SIMULATOR_CTNSTATEVECTOR_HDR
#define FAST_SIMULATOR_CTNSTATEVECTOR_HDR

#include "statevector/base.hpp"

template <typename scalar_type>
class CTNStateVector : public BaseStateVector<scalar_type> {
    public:
        using BaseStateVector<scalar_type>::BaseStateVector;

        CTNStateVector(std::size_t n, scalar_type const value = 0, bool do_init = false) {
            this->n_qubits = n;
            this->dim = static_cast<std::size_t>(1) << n;
            this->do_deinit = true;
            this->sv_handle = nullptr;
            this->tn_handle = nullptr;
            this->tn_state = nullptr;
            this->do_init = do_init;
            this->state_vec_compute_values = nullptr;
            this->init_compute = false;
            // Sometimes, we only want to store the values of the Statevector, and not necessarily make a handle,
            // for instance in the multi-GPU case, because we don't know which GPU the handle will be associated with
            if (do_init)    init_sv();
        }

        /**
         * @brief Prepare SV for computation
         * We need to allocate memory on the GPU for the statevector to be used.
         * @returns cudaSuccess if completed successfully, otherwise (non zero) error code.
         */
        virtual cudaError_t init_computation_sv() {
            // If we didn't do the initialization earlier, do it, and mark as initialized
            if (!this->do_init) {
                init_sv();
                this->do_init = true;
            }

            this->init_compute = true;
            #ifdef __NVCC__
                if (bond_dims.size() != this->n_qubits) {
                    throw std::runtime_error("Bond dims not set!");
                }
                allocate_mps();
                create_quantum_state();

                // Reserve workspace off the bat.
                std::size_t free_size = 0;
                std::size_t total_size = 0;
                HANDLE_CUDA_ERROR(cudaMemGetInfo(&free_size, &total_size));
                free_size = free_size >> 2;
                compute_scratch_space_size = (free_size - (free_size % 4096));

                // Get some cache space too!
                cache_space_size =  compute_scratch_space_size;
                compute_scratch_space = nullptr;
                cache_space = nullptr;

                // Reserve scratch space for what you need
                HANDLE_CUDA_ERROR( cudaMalloc(&(compute_scratch_space), compute_scratch_space_size) );
                HANDLE_CUDA_ERROR( cudaMalloc(&(cache_space), cache_space_size) );

            return cudaSuccess;
            #else
                return 0;
            #endif // __NVCC__
        }

        /**
         * @brief Prepare the SV for sampling
         * Note that if we are in compute mode, then we do not do any GPU allocation. We simply use the buffer from before.
         * @param max_n_shots The number of shots we will potentially sample
         * @param use_computation_sv Simply use the computation SV in this case, do not reallocate anything
         * @returns CUSTATEVEC_STATUS_SUCCESS if successful, otherwise custatevec (non zero) error code
         */
        virtual custatevecStatus_t init_sampler(int max_n_shots, bool use_computation_sv = false) override {
            // If we didn't do the initialization earlier, do it, and mark as initialized
            if (!this->do_init) {
                init_sv();
                this->do_init = true;
            }

            this->extra_work_space = nullptr;
            this->extra_workspace_size_bytes = 0;
            random_seed = 13;
            int32_t num_hyper_samples = 8;

            #ifdef __NVCC__
                if (!use_computation_sv) {
                    init_computation_sv();
                }
                do_mps_computation();

                // Create sampler
                HANDLE_CUTN_ERROR(
                    cutensornetCreateSampler(
                        this->tn_handle,        // Handle to state vector
                        this->tn_state,         // State vector buffer
                        this->n_qubits,         // Number of Qubits
                        nullptr,                // Modes to sample from
                        &(this->tn_sampler)     // Sampler object
                    )
                );

                HANDLE_CUTN_ERROR(
                    cutensornetSamplerConfigure(
                        this->tn_handle,
                        this->tn_sampler,
                        CUTENSORNET_SAMPLER_CONFIG_NUM_HYPER_SAMPLES,
                        &num_hyper_samples,
                        sizeof(num_hyper_samples)
                    )
                );

                HANDLE_CUTN_ERROR(
                    cutensornetSamplerConfigure(
                        this->tn_handle,
                        this->tn_sampler,
                        CUTENSORNET_SAMPLER_CONFIG_DETERMINISTIC,
                        &random_seed,
                        sizeof(random_seed)
                    )
                );

                // Prepare the quantum circuit sampler
                HANDLE_CUTN_ERROR(
                    cutensornetSamplerPrepare(
                        this->tn_handle,
                        this->tn_sampler,
                        this->compute_scratch_space_size,
                        this->tn_workspace,
                        0x0
                    )
                );

                HANDLE_CUTN_ERROR(
                    cutensornetWorkspaceGetMemorySize(
                        this->tn_handle,
                        this->tn_workspace,
                        CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
                        CUTENSORNET_MEMSPACE_DEVICE,
                        CUTENSORNET_WORKSPACE_SCRATCH,
                        &(this->tn_workspace_size)
                    )
                );

                // Set workspace memory to the reserved space
                if (this->tn_workspace_size <= compute_scratch_space_size) {
                    HANDLE_CUTN_ERROR(
                        cutensornetWorkspaceSetMemory(
                            this->tn_handle,
                            this->tn_workspace,
                            CUTENSORNET_MEMSPACE_DEVICE,
                            CUTENSORNET_WORKSPACE_SCRATCH,
                            compute_scratch_space,
                            this->tn_workspace_size
                        )
                    );
                } else {
                    throw std::runtime_error("Could not find a large enough buffer for sampling workspace");
                }

                int64_t req_cache_size = 0;
                HANDLE_CUTN_ERROR(
                    cutensornetWorkspaceGetMemorySize(
                        this->tn_handle,
                        this->tn_workspace,
                        CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
                        CUTENSORNET_MEMSPACE_DEVICE,
                        CUTENSORNET_WORKSPACE_CACHE,
                        &req_cache_size
                    )
                );

                if (req_cache_size <= cache_space_size) {
                    if (req_cache_size > 0) {
                        HANDLE_CUTN_ERROR(
                            cutensornetWorkspaceSetMemory(
                                this->tn_handle,
                                this->tn_workspace,
                                CUTENSORNET_MEMSPACE_DEVICE,
                                CUTENSORNET_WORKSPACE_CACHE,
                                cache_space,
                                req_cache_size
                            )
                        );
                    }
                } else {
                    throw std::runtime_error("Could not find a large enough buffer for cache workspace");
                }
                return CUSTATEVEC_STATUS_SUCCESS;
            #else
                return 0;
            #endif // __NVCC__
        }

        /**
         * @brief Sample from the statevector
         * We can optionally provide our own random buffers to keep control, for example in unit tests.
         * Usually this functionality is disabled, and we do randomization everytime we do a sampling
         * @param n_shots Number of shots to sample the SV for
         * @param randomize True if we want to do randomization for this round of sampling
         */
        virtual custatevecStatus_t sample_sv(int n_shots, bool randomize = true) override {
            // Sample random numbers
            // if (randomize) {
            //     this->rand_nums.resize(n_shots);
            //     srand(time(nullptr));
            //     for (int i = 0; i < n_shots; i++) {
            //         this->rand_nums[i] = (static_cast<double>(rand()) / RAND_MAX);
            //     }
            // }

            // Sample bit strings
            this->sample_indices.resize(n_shots * this->n_qubits);

            #ifdef __NVCC__
                HANDLE_CUTN_ERROR(
                    cutensornetSamplerSample(
                        this->tn_handle,
                        this->tn_sampler,
                        n_shots,
                        this->tn_workspace,
                        (this->sample_indices).data(),
                        0
                    )
                );
                return CUSTATEVEC_STATUS_SUCCESS;
            #else
                return 0;
            #endif // __NVCC__
        }

        /**
         * @brief Teardown function for the sampler
         * @param keep_compute Whether or not we want to delete the computation SV. (Optionally we don't).
         *                     This provides support for mid-circuit measurements!
         * @returns CUSTATEVEC_STATUS_SUCCESS if successful, otherwise (non zero) error code
         */
        virtual custatevecStatus_t deinit_sampler(bool keep_compute = false) override {
            #ifdef __NVCC__
                HANDLE_CUTN_ERROR(cutensornetDestroySampler(this->tn_sampler));

                if (this->extra_workspace_size_bytes > 0 && this->extra_work_space != nullptr) {
                    HANDLE_CUDA_ERROR (cudaFree(this->extra_work_space));
                    this->extra_work_space = nullptr;
                    this->extra_workspace_size_bytes = 0;
                }
                HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(this->tn_workspace));

                if (this->init_compute && !(keep_compute)) {
                    deinit_computation_sv();
                }
                return CUSTATEVEC_STATUS_SUCCESS;
            #else
                return 0;
            #endif // __NVCC__
        }

        cudaError_t do_mps_computation() {
            #ifdef __NVCC__
                // Specify the final target MPS representation (use default fortran strides)
                HANDLE_CUTN_ERROR(
                    cutensornetStateFinalizeMPS(
                        this->tn_handle,                        // TN Handle
                        this->tn_state,                         // State Handle
                        CUTENSORNET_BOUNDARY_CONDITION_OPEN,    // Type of boundary condition
                        extent_ptrs.data(),                     // Extent sizes
                        nullptr                                 // Strides
                    )
                );

                // Set up the SVD method for truncation.
                // Changed from GESVDJ to GESVDP. GESVDJ (Jacobi) is iterative and was
                // non-deterministically failing for certain noise realizations of a noisy QFT circuit
                // modelled as an expanded noiseless circuit (unitary + inverse gate pairs per Kraus
                // operator). Each realization produces a different gate sequence, leading to irregular
                // MPS bond singular value spectra. With bond_dim=2 truncation, some realizations
                // produce near-degenerate singular values that GESVDJ fails to converge on, causing
                // ExaTN to abort() internally rather than returning an error code to cuTensorNet.
                // GESVDP (divide-and-conquer) is deterministic and robust for ill-conditioned matrices.
                cutensornetTensorSVDAlgo_t algo = CUTENSORNET_TENSOR_SVD_ALGO_GESVDP;
                HANDLE_CUTN_ERROR(
                    cutensornetStateConfigure(
                        this->tn_handle,
                        this->tn_state,
                        CUTENSORNET_STATE_CONFIG_MPS_SVD_ALGO,
                        &algo,
                        sizeof(algo)
                    )
                );

                // Create the workspace descriptor
                HANDLE_CUTN_ERROR(
                    cutensornetCreateWorkspaceDescriptor(
                        this->tn_handle,
                        &(this->tn_workspace)
                    )
                );

                HANDLE_CUTN_ERROR(
                    cutensornetStatePrepare(
                        this->tn_handle,
                        this->tn_state,
                        this->compute_scratch_space_size,
                        this->tn_workspace,
                        0x0
                    )
                );

                HANDLE_CUTN_ERROR(
                    cutensornetWorkspaceGetMemorySize(
                        this->tn_handle,
                        this->tn_workspace,
                        CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
                        CUTENSORNET_MEMSPACE_DEVICE,
                        CUTENSORNET_WORKSPACE_SCRATCH,
                        &(this->tn_workspace_size)
                    )
                );

                // Set workspace memory to the reserved space
                if (this->tn_workspace_size <= compute_scratch_space_size) {
                    if (this->tn_workspace_size > 0) {
                        HANDLE_CUTN_ERROR(
                            cutensornetWorkspaceSetMemory(
                                this->tn_handle,
                                this->tn_workspace,
                                CUTENSORNET_MEMSPACE_DEVICE,
                                CUTENSORNET_WORKSPACE_SCRATCH,
                                compute_scratch_space,
                                this->tn_workspace_size
                            )
                        );
                    }
                } else {
                    throw std::runtime_error("Cannot find buffer large enough for computation");
                }

                // Execute MPS computation in the workspace you just now set.
                HANDLE_CUTN_ERROR(
                    cutensornetStateCompute(
                        this->tn_handle,
                        this->tn_state,
                        this->tn_workspace,
                        extent_ptrs.data(),
                        nullptr,
                        mps_tensors.data(),
                        0
                    )
                );

                HANDLE_CUTN_ERROR(
                    cutensornetStateCaptureMPS(
                        this->tn_handle,
                        this->tn_state
                    )
                );
                return cudaSuccess;
            #else
                return 0;
            #endif // __NVCC__
        }


        /**
         * @brief Save the statevector computed on GPU. Do not delete the GPU buffer
         * @returns cudaSuccess if completed successfully, otherwise (non zero) error code.
         */
        virtual cudaError_t save_computation_sv() const {
            #ifdef __NVCC__
                return cudaSuccess;
            #else
                return 0;
            #endif // __NVCC__
        }

        /**
         * @brief SV is finished with computation.
         * We should deallocate the memory reserved on the GPU, and copy over the values of that buffer to CPU
         * @returns cudaSuccess if completed successfully, otherwise (non zero) error code.
         */
        virtual cudaError_t deinit_computation_sv() override {
            this->init_compute = false;
            HANDLE_CUDA_ERROR( save_computation_sv());
            #ifdef __NVCC__
                HANDLE_CUDA_ERROR( cudaFree(cache_space) );
                HANDLE_CUDA_ERROR( cudaFree(compute_scratch_space) );

                cache_space = nullptr;
                cache_space_size = 0;
                compute_scratch_space = nullptr;
                compute_scratch_space_size = 0;

                for (int i = 0; i < (int)mps_tensors.size(); i++) {
                    HANDLE_CUDA_ERROR( cudaFree(mps_tensors[i]) );
                    mps_tensors[i] = nullptr;
                }

                HANDLE_CUTN_ERROR(cutensornetDestroyState(this->tn_state));

                HANDLE_CUTN_ERROR(cutensornetDestroy(this->tn_handle));
                return cudaSuccess;
            #else
                return 0;
            #endif // __NVCC__
        }

        void set_bond_dims(std::vector<int64_t> const& dims) {
            bond_dims = dims;
        }

        std::vector<void*> get_compute_mps_tensors() const {
            return mps_tensors;
        }

    protected:
        std::vector<int64_t> bond_dims;                 // Pointers containing bond dimensions
        std::vector<void*> mps_tensors;                 // Pointers to tensors on GPU storing MPS tensors

        std::vector<int64_t> state_mode_extents;        // Extents of each dimension along number of qubits
        std::vector<std::vector<int64_t>> extents;      // Need to store the right shapes for cuTensorNet
        std::vector<int64_t*> extent_ptrs;              // Need to store pointers to the extents vector
        int64_t tn_workspace_size;                      // Size of workspace for computations
        cutensornetWorkspaceDescriptor_t tn_workspace;  // Pointer to TN Workspace.

        void* compute_scratch_space;                    // Pointer to scratch space
        std::size_t compute_scratch_space_size;         // Size of compute scratch space buffer

        void* cache_space;                              // Pointer to cache space
        std::size_t cache_space_size;                   // Size of cache buffer

        int32_t random_seed;                            // Random Seed for the sampler

        virtual void init_sv() override {
            HANDLE_CUTN_ERROR( cutensornetCreate(&(this->tn_handle)) );
        }

        void allocate_mps() {
            // Determine the MPS representation and allocate buffer for the MPS tensors
            // We multiply bytes for each cudaMalloc by 2 * fp64size since each value is a 64-bit floating point complex number
            extents.resize(this->n_qubits);
            extent_ptrs.resize(this->n_qubits, nullptr);
            mps_tensors.resize(this->n_qubits, nullptr);

            for (int32_t i = 0; i < this->n_qubits; i++) {
                if (i == 0) { // left boundary MPS tensor
                    // NOTE: left tensor (physical_dim, bond_dim)
                    extents[i] = {2, bond_dims[i] };
                    HANDLE_CUDA_ERROR(cudaMalloc(&(mps_tensors[i]), 2 * bond_dims[i] * 2 * sizeof(double)));
                }
                else if (i == this->n_qubits - 1) { // right boundary MPS tensor
                    // NOTE: right tensor (bond_dim, physical_dim)
                    extents[i] = {bond_dims[i], 2};
                    HANDLE_CUDA_ERROR(cudaMalloc(&(mps_tensors[i]), 2 * bond_dims[i] * 2 * sizeof(double)));
                }
                else { // middle MPS tensors
                    // NOTE: middle tensor (bond_dim, physical_dim, bond_dim)
                    extents[i] = {bond_dims[i-1], 2, bond_dims[i]};
                    HANDLE_CUDA_ERROR(cudaMalloc(&(mps_tensors[i]), 2 * bond_dims[i-1] * bond_dims[i] * 2 * sizeof(double)));
                }
                extent_ptrs[i] = extents[i].data();
            }
        }

        void create_quantum_state() {
            state_mode_extents.resize(this->n_qubits);
            for (std::size_t i = 0; i < this->n_qubits; i++) {
                state_mode_extents[i] = 2;
            }
            HANDLE_CUTN_ERROR(
                cutensornetCreateState(
                    this->tn_handle,                        // Pointer to TN Handle
                    CUTENSORNET_STATE_PURITY_PURE,          // Create a pure state
                    this->n_qubits,                         // Number of extents to supply
                    state_mode_extents.data(),              // Pointer to extent data
                    CUDA_C_64F,                             // Computation Datatype
                    &(this->tn_state)                       // Pointer to State
                )
            );
        }

};

#endif // FAST_SIMULATOR_CTNSTATEVECTOR_HDR
