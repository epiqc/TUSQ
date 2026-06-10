#ifndef FAST_SIMULATOR_BASE_STATEVECTOR_HDR
#define FAST_SIMULATOR_BASE_STATEVECTOR_HDR

#include <utility>
#include <vector>
#include <memory>
#include <initializer_list>
#include <iostream>
#include <numeric>
#include "helper.hpp"

/**
 * @brief Overload operator << for vector of sample indices to be able to print them all
 * @param os ostream to modify
 * @param sample_indices Const vector of sample indices. This is usually obtained after sampling
 * @returns the exact same object os as a reference to be able to pipe with other commands
 */
std::ostream& operator<< (std::ostream& os, std::vector<custatevecIndex_t> const& sample_indices) {
    os << "[";
    for (int i = 0; i < sample_indices.size(); i++) { // Loop through all sampled bit strings
        os << static_cast<long long> (sample_indices[i]);
        if (i < sample_indices.size() - 1) {
            os << ", ";
        }
    }
    os << "]";
    return os;
}

/**
 * @brief Wrapper class for all statevector operations
 * This class is responsible for handling the statevector. It is also responsible for allocating any memory on the GPU
 * From the state vector's perspective. It will automatically allocate memory to GPU if we are performing a computation
 * or if we are sampling using this state vector. We assume that this is a 2 level system, so the length of the 
 * state vector should be 2^num_qubits
 */
template <typename scalar_type>
class BaseStateVector{
    public:
        BaseStateVector(bool do_init_p) : do_init(do_init_p), sv_handle(nullptr), state_vec_compute_values(nullptr) {}

        /**
         * @brief Constructor to class using number of qubits.
         * @param n Number of qubits
         */
        BaseStateVector(std::size_t n, scalar_type const value = 0, bool do_init = false,
                        bool no_alloc = false)
            : n_qubits(n),
              dim(static_cast<std::size_t>(1) << n),
              state_vec_values(),
              do_deinit(true),
              sv_handle(nullptr),
              tn_handle(nullptr),
              tn_state(nullptr),
              do_init(do_init),
              state_vec_compute_values(nullptr) {

            init_compute = false;
            extra_work_space = nullptr;
            extra_workspace_size_bytes = 0;
            if (!no_alloc)
                state_vec_values.assign(dim, value);
            // Sometimes, we only want to store the values of the Statevector, and not necessarily make a handle,
            // for instance in the multi-GPU case, because we don't know which GPU the handle will be associated with
            if (do_init)    init_sv();
        }

        /**
         * @brief Set a specific element of the statevector
         * @param idx Index of the statevector to be adjusted, in row major
         * @param value Value to be set at index idx
         */
        void set_element(std::size_t idx, scalar_type const value) {
            if (idx >= state_vec_values.size()) {
                throw std::runtime_error("Out of bounds index");
            }
            state_vec_values[idx] = value;
            #ifdef __NVCC__
                // Copy this to the GPU if required
                if (init_compute) {
                    HANDLE_CUDA_ERROR( cudaMemcpy(state_vec_compute_values + idx, &value, sizeof(scalar_type), cudaMemcpyHostToDevice));
                }
            #endif 
        }

        /**
         * @brief Initialize the statevector using an initializer list of values
         * For example BaseStateVector<int> sv = {1,2,3,4};
         * @todo Make sure that the length of this vector is a power of 2
         * @param values Values to populate the underlying vector with
         * @param do_init Perform GPU initialization in the constructor
         */
        BaseStateVector(std::initializer_list<scalar_type> const& values = {}, bool do_init = false) : 
            dim(values.size()), 
            state_vec_values(values), 
            do_deinit(true), 
            sv_handle(nullptr),
            tn_handle(nullptr),
            tn_state(nullptr),
            do_init(do_init), 
            state_vec_compute_values(nullptr) {
            
            init_compute = false;
            n_qubits = 0;
            std::size_t rem = dim;
            while (rem != 0) {
                rem = rem >> 1;
                n_qubits += 1;
            }
            n_qubits -= 1;
            if (do_init)    init_sv();
        }

        /** 
         * @brief Same as above, except we can do it using a vector. More useful in more complex cases such as while writing unit 
         * tests to inject a buffer of random values into the statevector
         * @param values Values to populate the underlying vector with
         * @param do_init Perform GPU initialization in the constructor
         */
        explicit BaseStateVector(std::vector<scalar_type> const& values, bool do_init = false) : 
            dim(values.size()), 
            state_vec_values(values), 
            do_deinit(true), 
            sv_handle(nullptr),
            tn_handle(nullptr),
            tn_state(nullptr),
            do_init(do_init),
            state_vec_compute_values(nullptr) {

            init_compute = false;
            n_qubits = 0;
            std::size_t rem = dim;
            while (rem != 0) {
                rem = rem >> 1;
                n_qubits += 1;
            }
            n_qubits -= 1;
            if (do_init)    init_sv();
        }

        /**
         * @brief Copy constructor. Note here that a new handle is created.
         * Also note that we automatically assume that we are not in compute mode. 
         */
        BaseStateVector(BaseStateVector const& other) : n_qubits(other.n_qubits), 
            dim(other.dim), state_vec_values(other.state_vec_values), 
            state_vec_compute_values(nullptr), 
            sv_handle(nullptr),
            tn_handle(nullptr),
            tn_state(nullptr),
            init_compute(other.init_compute),
            rand_nums(other.rand_nums), 
            do_init(false),
            do_deinit(true) {

            if (do_init)     init_sv();

            init_compute = false;
        }

        /**
         * @brief Move constructor. Note here that we do not use a new handle. 
         * We also simply use the GPU buffer from the other statevector. The other statevector's GPU buffer is emptied out
         */
        BaseStateVector(BaseStateVector&& other) : n_qubits(std::move(other.n_qubits)), 
            dim(std::move(other.dim)), 
            state_vec_values(std::move(other.state_vec_values)), 
            rand_nums(std::move(other.rand_nums)), 
            do_deinit(true), 
            do_init(std::move(other.do_init)) {

            state_vec_compute_values = other.state_vec_compute_values;
            sv_handle = other.sv_handle;
            tn_handle = other.tn_handle;
            tn_state = other.tn_state,
            init_compute = other.init_compute;

            other.state_vec_compute_values = nullptr;
            other.init_compute = false;
            other.sv_handle = nullptr;
            other.tn_handle = nullptr;
            other.tn_state = nullptr;
            other.do_deinit = false;
        }

        /** 
         * @brief Copy assignment operator
         * 
         * We always need to initialize a new handle
         */
        BaseStateVector& operator= (BaseStateVector const& other) {
            init_compute = false;
            n_qubits = other.n_qubits;
            dim = other.dim;
            sv_handle = nullptr;
            tn_handle = nullptr;
            tn_state = nullptr;
            do_init = false;
            state_vec_values = other.state_vec_values;
            rand_nums = other.rand_nums;
            state_vec_compute_values = nullptr;
            if (do_init)    init_sv();
            return *this;
        }

        /**
         * @brief Move assignment operator. Again, we manually remove the other statevector from compute mode and 
         * get ready to call it's destructor
         */
        BaseStateVector& operator=(BaseStateVector&& other) {
            init_compute = other.init_compute;
            n_qubits = std::move(other.n_qubits);
            dim = std::move(other.dim);
            state_vec_values = std::move(other.state_vec_values);
            sv_handle = other.sv_handle;
            tn_handle = other.tn_handle;
            tn_state = other.tn_state;
            do_init = std::move(other.do_init);
            other.sv_handle = nullptr;
            other.tn_handle = nullptr;
            other.tn_state = nullptr;
            rand_nums = std::move(other.rand_nums);
            state_vec_compute_values = other.state_vec_compute_values;

            other.state_vec_compute_values = nullptr;
            other.init_compute = false;
            other.do_deinit = false;
            return *this;
        }



        void set_init(bool do_init_p) {
            do_init = do_init_p;
        }

        bool get_init() const {
            return do_init;
        }

        /** 
         * Return the GPU buffer if we have access to it, otherwise just return the underlying pointer to the CPU buffer
         * @returns the underlying pointer to the CPU buffer
         */
        scalar_type* get_sv_values() {
            if (init_compute) {
                return state_vec_compute_values;
            } else{
                return state_vec_values.data();
            }
        }

        /** 
         * @brief Get the SV Handle. 
         * This is a pointer under the hood!
         * @todo Maybe this should be private...
         * @returns Statevector handle
         */
        custatevecHandle_t const get_sv_handle() const { return sv_handle;}

        cutensornetHandle_t const get_tn_handle() const { return tn_handle;}

        cutensornetState_t const get_tn_state() const {return tn_state;}

        /**
         * @brief Prepare SV for computation
         * We need to allocate memory on the GPU for the statevector to be used. 
         * @returns cudaSuccess if completed successfully, otherwise (non zero) error code. 
         */
        virtual cudaError_t init_computation_sv() {
            // If we didn't do the initialization earlier, do it, and mark as initialized
            if (!do_init) {
                init_sv();
                do_init = true;
            }   

            init_compute = true;
            #ifdef __NVCC__
                HANDLE_CUDA_ERROR( cudaMalloc((void**) &state_vec_compute_values, state_vec_values.size() * sizeof(scalar_type)));
                HANDLE_CUDA_ERROR( cudaMemcpy(state_vec_compute_values, state_vec_values.data(), state_vec_values.size() * sizeof(scalar_type), cudaMemcpyHostToDevice));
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
                HANDLE_CUDA_ERROR (cudaMemcpy(state_vec_values.data(), state_vec_compute_values, state_vec_values.size() * sizeof(scalar_type), cudaMemcpyDeviceToHost));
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
        virtual cudaError_t deinit_computation_sv() {
            init_compute = false;
            HANDLE_CUDA_ERROR( save_computation_sv());
            #ifdef __NVCC__
                HANDLE_CUDA_ERROR (cudaFree(state_vec_compute_values));
                state_vec_compute_values = nullptr;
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
        virtual custatevecStatus_t init_sampler(int max_n_shots, bool use_computation_sv = false) {
            // If we didn't do the initialization earlier, do it, and mark as initialized
            if (!do_init) {
                init_sv();
                do_init = true;
            }   

            extra_work_space = nullptr;
            extra_workspace_size_bytes = 0;

            #ifdef __NVCC__
                if (!use_computation_sv) {
                    init_computation_sv();
                }

                // create sampler and check the size of external workspace
                HANDLE_ERROR( custatevecSamplerCreate(
                            sv_handle,                      // Handle to state vector 
                            state_vec_compute_values,       // State vector buffer
                            CUDA_C_64F,                     // Datatype of computation
                            n_qubits,                       // Number of Qubits
                            &sv_sampler,                    // Sampler object 
                            max_n_shots,                    // Max number of shots
                            &extra_workspace_size_bytes     // Ptr to workspace size as needed
                            ) );
                
                // allocate external workspace if necessary
                if (extra_workspace_size_bytes > 0)
                    HANDLE_CUDA_ERROR( cudaMalloc(&extra_work_space, extra_workspace_size_bytes) );
                
                // sample preprocess
                HANDLE_ERROR( custatevecSamplerPreprocess(
                            sv_handle,                  // Handle to state vector
                            sv_sampler,                 // Handle to state sampler object
                            extra_work_space,           // Pointer to extra workspace
                            extra_workspace_size_bytes  // Size of extra workspace in bytes
                            ) );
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
        virtual custatevecStatus_t sample_sv(int n_shots, bool randomize = true) {
            // Sample random numbers
            if (randomize) {
                rand_nums.resize(n_shots);
                srand(time(nullptr));
                for (int i = 0; i < n_shots; i++) {
                    rand_nums[i] = (static_cast<double>(rand()) / RAND_MAX);
                }
            }

            // Sample bit strings
            sample_indices.resize(n_shots);
            // Get bit ordering bits
            std::vector<int32_t> bit_ordering (n_qubits);
            for (int i = 0; i < n_qubits; i++) {
                bit_ordering[i] = i;
            }
            #ifdef __NVCC__
                HANDLE_ERROR( custatevecSamplerSample(
                            sv_handle,                                  // Handle to state vector   
                            sv_sampler,                                 // Handle to state sampler object
                            sample_indices.data(),                      // Ptr to indices of bitstrings  
                            bit_ordering.data(),                        // Bit ordering
                            n_qubits,                                   // Length of each bit string                      
                            rand_nums.data(),                           // Array of random numbers 
                            n_shots,                                    // Number of shots
                            CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER     // Output in a random order
                            ) );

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
        virtual custatevecStatus_t deinit_sampler(bool keep_compute = false) {
            #ifdef __NVCC__
                if (init_compute && !(keep_compute)) {
                    deinit_computation_sv();
                }
                HANDLE_ERROR(custatevecSamplerDestroy(sv_sampler));
                if (extra_workspace_size_bytes > 0 && extra_work_space != nullptr) {
                    HANDLE_CUDA_ERROR (cudaFree(extra_work_space));
                    extra_work_space = nullptr;
                    extra_workspace_size_bytes = 0;
                }
                return CUSTATEVEC_STATUS_SUCCESS;
            #else 
                return 0;
            #endif // __NVCC__
        }

        /**
         * @brief Get sample indices from SV
         * @returns Reference sample indices, const casted
         */
        std::vector<custatevecIndex_t> const& get_sample_indices() const {
            return sample_indices;
        }

        /**
         * @brief Get number of qubits
         * @returns number of qubits
         */
        std::size_t get_n_qubits() const {
            return n_qubits;
        }

        std::size_t get_sv_size_bytes() const {
            return dim * sizeof(scalar_type);
        }

        /**
         * @brief Return the values of the statevector on CPU
         * @returns the values of the statevector on CPU, const casted
         */
        std::vector<scalar_type> const& get_statevec_values() const {
            return state_vec_values;
        }

        /**
         * @brief Set the values of the statevector
         * @todo Check whether the new vector has the same length as the original one, raise exception if not. 
         */
        void set_statevec_values(std::vector<scalar_type> const& values) {
            state_vec_values = values;
        }

        /**
         * @brief Inject random numbers for sampling 
         */
        void set_random_buffer(std::vector<double> const& buf) {
            rand_nums = buf;
        }

        /**
         * @brief Overload for printing the statevector's sample indices
         */
        friend std::ostream& operator<< (std::ostream& os, BaseStateVector<scalar_type> const& sv) {
            return os << sv.sample_indices;
        }

        void reset(scalar_type value) {
            for (std::size_t i = 0; i < state_vec_values.size(); i++) {
                state_vec_values[i] = value;
            }
        }

    protected:
        std::size_t n_qubits;
        std::size_t dim;
        mutable std::vector<scalar_type> state_vec_values;
        scalar_type* state_vec_compute_values;

        custatevecHandle_t sv_handle;                       // Under the hood, this itself is a pointer
        custatevecSamplerDescriptor_t sv_sampler;           // Under the hood, this itself is also a pointer

        cutensornetHandle_t tn_handle;                      // Under the hood, this itself is a pointer
        cutensornetStateSampler_t tn_sampler;               // Under the hood, this itself is also a pointer

        cutensornetState_t tn_state;                        // Quantum State in tensor network. This is a pointer

        std::vector<custatevecIndex_t> sample_indices;
        std::vector<double> rand_nums;
        bool init_compute;                                  // Boolean to indicate whether we should initialize GPU handles 
        bool do_deinit;                                     // Boolean to indicate whether to free up GPU handles. Used in move CTOR
        bool do_init;                                       // Boolean to indicate when we should init GPU handles, used in CTOR
        void* extra_work_space;
        std::size_t extra_workspace_size_bytes;

        /**
         * @brief Internal function to set up statevector. 
         */
        virtual void init_sv() {
            #ifdef __NVCC__
                HANDLE_ERROR( custatevecCreate(&this->sv_handle) );
            #else 
                std::cerr << "FATAL: We don't support running the library without nvcc"
                std::terminate();
            #endif // __NVCC__    
        }};


#endif // FAST_SIMULATOR_BASE_STATEVECTOR_HDR