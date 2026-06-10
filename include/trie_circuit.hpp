#ifndef FAST_SIMULATOR_TREE_CIRCUIT_HDR
#define FAST_SIMULATOR_TREE_CIRCUIT_HDR

#include "circuit.hpp"
#include "trie.hpp"

#include <vector>
#include <memory>
#include <algorithm>
#include <mutex>
#include <thread>

#include <iostream>

/**
 * @brief Subclass of Circuit which will do a Trie traversal on the Trie of realizations
 * Treat every realization like a string of characters, thus, we have a dictionary of strings and values are 
 * their number of occurences. Make a prefix trie out of this, and now we do a trie traversal using backtracking.
 * We can use backtracking because all of our gates are unitary, so calculating inverses is not hard. 
 * In theory we can discard the unitary assumption, since inverting smaller matrices is also not hard, as long as 
 * the matrices themselves are invertible (we break down at non-invertible transformations)
 */
template <typename scalar_type>
class TrieCircuit : public QuantumCircuit<scalar_type> {
    public:
        using QuantumCircuit<scalar_type>::QuantumCircuit;
    private:
        Trie<uint8_t> sample_trie;

        struct CircuitTrieCallback {
            std::vector<std::unique_ptr<QuantumGate<scalar_type>>> const& gates;
            StateVector<scalar_type> sv;
            std::reference_wrapper<std::vector<custatevecIndex_t>> samples;
            int circuit_idx;
            bool randomize;
            bool do_init;
            mutable int gpu_id;

            // CPU-side stack for non-invertible gate backtracking.
            // Pinned (page-locked) memory for fast PCIe transfers.
            char* sv_stack;
            std::size_t stack_offset;     // current top of stack, in bytes
            std::size_t sv_size_bytes;    // bytes per statevector snapshot
            std::size_t stack_size_bytes; // total allocated stack size
            
            void init_sv_stack() {
                sv_size_bytes = sv.get_sv_size_bytes();
                stack_offset = 0;
                std::size_t n_non_invertible = 0;
                for (auto const& g : gates) {
                    if (!g->is_invertible()) n_non_invertible++;
                }
                stack_size_bytes = n_non_invertible * sv_size_bytes;
                sv_stack = nullptr;
                #ifdef __NVCC__
                if (stack_size_bytes > 0) {
                    HANDLE_CUDA_ERROR(cudaMallocHost((void**)&sv_stack, stack_size_bytes));
                }
                #endif
            }

            CircuitTrieCallback(std::vector<std::unique_ptr<QuantumGate<scalar_type>>>& gates,
                StateVector<scalar_type> const& v,
                std::vector<custatevecIndex_t>& samples_ref,
                bool randomize) :
                gates(gates),
                sv(false),
                circuit_idx(0),
                samples(samples_ref),
                randomize(randomize),
                do_init(true),
                gpu_id(0) {

                    sv = v;
                    init_sv_stack();
            }

            CircuitTrieCallback(std::vector<std::unique_ptr<QuantumGate<scalar_type>>>& gates,
                StateVector<scalar_type>&& v,
                std::vector<custatevecIndex_t>& samples_ref,
                bool randomize) :
                gates(gates),
                sv(std::move(v)),
                circuit_idx(0),
                samples(samples_ref),
                randomize(randomize),
                do_init(true),
                gpu_id(0) {
                    init_sv_stack();
            }

            ~CircuitTrieCallback() {
                if (!do_init) {
                    sv.deinit_computation_sv();
                }
                #ifdef __NVCC__
                if (sv_stack != nullptr) {
                    cudaFreeHost(sv_stack);
                }
                #endif
            }

            CircuitTrieCallback(CircuitTrieCallback const& other) : gates(other.gates),
                sv(false),
                circuit_idx(other.circuit_idx),
                samples(other.samples),
                randomize(other.randomize),
                do_init(true),
                gpu_id(other.gpu_id + 1),
                sv_size_bytes(other.sv_size_bytes),
                stack_size_bytes(other.stack_size_bytes),
                stack_offset(0),
                sv_stack(nullptr) {

                    other.sv.save_computation_sv();
                    other.gpu_id += 1;
                    sv = other.sv;
                    #ifdef __NVCC__
                    if (stack_size_bytes > 0) {
                        HANDLE_CUDA_ERROR(cudaMallocHost((void**)&sv_stack, stack_size_bytes));
                    }
                    #endif
            }

            CircuitTrieCallback(CircuitTrieCallback&& other) : gates(std::move(other.gates)),
                sv(std::move(other.sv)),
                samples(other.samples),
                circuit_idx(std::move(other.circuit_idx)),
                randomize(std::move(other.randomize)),
                do_init(std::move(other.do_init)),
                gpu_id(std::move(other.gpu_id)),
                sv_size_bytes(std::move(other.sv_size_bytes)),
                stack_size_bytes(std::move(other.stack_size_bytes)),
                stack_offset(std::move(other.stack_offset)),
                sv_stack(other.sv_stack) {
                    other.sv_stack = nullptr;
            }

            CircuitTrieCallback& operator= (CircuitTrieCallback const& other) {
                other.sv.save_computation_sv();
                gates = other.gates;
                sv = other.sv;
                samples = other.samples;
                circuit_idx = other.circuit_idx;
                randomize = other.randomize;
                other.gpu_id += 1;
                gpu_id = other.gpu_id;
                do_init = true;
                sv_size_bytes = other.sv_size_bytes;
                stack_size_bytes = other.stack_size_bytes;
                stack_offset = 0;
                #ifdef __NVCC__
                if (sv_stack != nullptr) cudaFreeHost(sv_stack);
                sv_stack = nullptr;
                if (stack_size_bytes > 0) {
                    HANDLE_CUDA_ERROR(cudaMallocHost((void**)&sv_stack, stack_size_bytes));
                }
                #endif
                return *this;
            }

            CircuitTrieCallback& operator= (CircuitTrieCallback&& other) {
                gates = std::move(other.gates);
                sv = std::move(other.sv);
                samples = other.samples;
                circuit_idx = std::move(other.circuit_idx);
                randomize = std::move(other.randomize);
                do_init = std::move(other.do_init);
                gpu_id = std::move(other.gpu_id);
                sv_size_bytes = std::move(other.sv_size_bytes);
                stack_size_bytes = std::move(other.stack_size_bytes);
                stack_offset = std::move(other.stack_offset);
                #ifdef __NVCC__
                if (sv_stack != nullptr) cudaFreeHost(sv_stack);
                #endif
                sv_stack = other.sv_stack;
                other.sv_stack = nullptr;
                return *this;
            }
            
            std::vector<custatevecIndex_t>& get_samples() {
                return samples.get();
            }

            virtual void insert_local_samples(std::vector<custatevecIndex_t> const& samples_shot) {
                // Insert *copies* of the samples of the shot into the final list.
                samples.get().insert(samples.get().end(), samples_shot.cbegin(), samples_shot.cend());
            }
            
            void operator() (uint8_t realization_sample, std::size_t frequency, bool going_down, bool is_leaf) {
                // Apply the actual gate for the point we are at in the circuit.
                // If going up, then we need to move back to reach the correct gate. 
                if (do_init) {
                    #ifdef __NVCC__
                        // HANDLE_CUDA_ERROR (cudaSetDevice(gpu_id));
                    #endif // __NVCC__
                    sv.init_computation_sv();
                    do_init = false;
                }

                if (!going_down) {
                    circuit_idx -= 1;
                }

                auto const& gate = *gates[circuit_idx];
                #ifdef __NVCC__
                if (!gate.is_invertible()) {
                    if (going_down) {
                        HANDLE_CUDA_ERROR(cudaMemcpy(
                            sv_stack + stack_offset,
                            sv.get_sv_values(),
                            sv_size_bytes,
                            cudaMemcpyDeviceToHost));
                        stack_offset += sv_size_bytes;
                        gate.apply_gate(sv, realization_sample, false);
                    } else {
                        stack_offset -= sv_size_bytes;
                        HANDLE_CUDA_ERROR(cudaMemcpy(
                            sv.get_sv_values(),
                            sv_stack + stack_offset,
                            sv_size_bytes,
                            cudaMemcpyHostToDevice));
                    }
                } else {
                    gate.apply_gate(sv, realization_sample, !going_down);
                }
                #else
                gate.apply_gate(sv, realization_sample, !going_down);
                #endif

                // We are going down, advance to the next circuit index.
                if (going_down) {
                    circuit_idx += 1;
                }

                if (circuit_idx > gates.size()) {
                    throw std::runtime_error("Circuit Index out of bounds!");
                }

                // We've reached the end of the circuit, sample from whatever statevector we have
                if (is_leaf && going_down) {
                    // Sample from statevector
                    assert(circuit_idx == gates.size());
                    sv.init_sampler(frequency, true);
                    sv.sample_sv(frequency, randomize);
                    sv.deinit_sampler(true);
                    insert_local_samples(sv.get_sample_indices());
                }
            }
        };

        struct ConcurrentCircuitTrieCallback : public CircuitTrieCallback {
            using CircuitTrieCallback::CircuitTrieCallback;
            std::reference_wrapper<std::mutex> samples_mutex;

            ConcurrentCircuitTrieCallback(std::vector<std::unique_ptr<QuantumGate<scalar_type>>>& gates,
                StateVector<scalar_type> const& v,
                std::vector<custatevecIndex_t>& samples_ref,
                bool randomize,
                std::mutex& mut
            ) : CircuitTrieCallback(gates,v,samples_ref,randomize), samples_mutex(mut) {}

            ConcurrentCircuitTrieCallback(std::vector<std::unique_ptr<QuantumGate<scalar_type>>>& gates,
                StateVector<scalar_type>&& v,
                std::vector<custatevecIndex_t>& samples_ref,
                bool randomize,
                std::mutex& mut
            ) : CircuitTrieCallback(gates,std::move(v),samples_ref,randomize), samples_mutex(mut) {}

            ConcurrentCircuitTrieCallback(ConcurrentCircuitTrieCallback const& other) : CircuitTrieCallback(other), samples_mutex(other.samples_mutex) {}

            ConcurrentCircuitTrieCallback(ConcurrentCircuitTrieCallback&& other) : CircuitTrieCallback(std::move(other)), samples_mutex(other.samples_mutex) {}

            ConcurrentCircuitTrieCallback& operator= (ConcurrentCircuitTrieCallback const& other) {
                CircuitTrieCallback::operator=(other);
                samples_mutex = other.samples_mutex;
                return *this;
            }

            ConcurrentCircuitTrieCallback& operator= (ConcurrentCircuitTrieCallback&& other) {
                CircuitTrieCallback::operator=(std::move(other));
                samples_mutex = other.samples_mutex;
                return *this;
            }

            void insert_local_samples(std::vector<custatevecIndex_t> const& samples_shot) override {
                std::lock_guard lck(samples_mutex.get());
                
                // Insert *copies* of the samples of the shot into the final list.
                this->samples.get().insert(this->samples.get().end(), samples_shot.cbegin(), samples_shot.cend());
            }
        };

        Trie<uint8_t> populate_trie_impl(std::map<std::vector<uint8_t>, int>::const_iterator itr_begin,
                                        std::map<std::vector<uint8_t>, int>::const_iterator itr_end) {
                
                Trie<uint8_t> t;
                for (auto itr = itr_begin; itr != itr_end; itr++) {
                    t.add_trie_word(itr->first, itr->second);
                }
                return t;
        } 

        void populate_trie_parallel(std::map<std::vector<uint8_t>, int> const& realizations, int n_threads = 64) {
            std::map<std::vector<uint8_t>, int>::const_iterator it = realizations.cbegin();
            std::vector<std::future<Trie<uint8_t>>> results_accum(n_threads - 1);
            // Calculate the task size and offload to worker tasks
            std::size_t task_size = realizations.size() / n_threads;
            std::map<std::vector<uint8_t>, int>::const_iterator itr_begin = realizations.begin();
            std::map<std::vector<uint8_t>, int>::const_iterator itr_end = std::next(itr_begin, task_size);
            for (std::size_t i = 0; i < n_threads - 1; i++) {
                std::cerr << std::distance(itr_end, realizations.cbegin());

                results_accum[i] = (
                    std::async(&TrieCircuit::populate_trie_impl, 
                                this, 
                                itr_begin,
                                itr_end
                        )
                );
                itr_begin = itr_end;
                itr_end = std::next(itr_begin, task_size);
            }
            sample_trie = populate_trie_impl(itr_begin,realizations.cend()); // Process the remainder in the current thread

            // Reduction step!
            for (std::size_t i = 0; i < results_accum.size(); i++) {
                Trie<uint8_t> temp_results = results_accum[i].get();                    
                sample_trie.merge_from(temp_results);
            }

        }

    public:

        std::size_t populate_trie(std::map<std::vector<uint8_t>, int> const& realizations, int const n_threads = 64) {
            sample_trie.clear();
            std::size_t count = 0;
            if (n_threads < 1 && n_threads < realizations.size()) {
                // We opt not to do this, since smart sampling reduces the number of realizations
                populate_trie_parallel(realizations, n_threads);
            } else {
                for (auto& p : realizations) {
                    std::vector<uint8_t> realization = p.first;
                    sample_trie.add_trie_word(realization, p.second);
                    count += 1;
                }
            }
            return count;
        }

        /**
         * @brief Applies the circuit multiple times and samples the output states.
         * @param v The state vector on which the circuit is applied.
         * @param n_shots Number of times to sample the circuit.
         * @param randomize Whether to randomize sampling (defaults to true).
         * @param circuit_realizations Optional predefined circuit realizations.
         * @return A vector of sampled state indices.
         */
        std::vector<custatevecIndex_t> circuit_pass_sample(StateVector<scalar_type>& v,
            int n_shots,
            bool randomize = true,
            std::optional<std::map<std::vector<uint8_t>, int>> circuit_realizations = std::nullopt,
            bool do_smart_sampling = false,
            int n_threads = 64) override {      

            std::map<std::vector<uint8_t>, int> realizations = this->circuit_preprocess(v, 
                                                                n_shots, 
                                                                randomize, 
                                                                circuit_realizations,
                                                                do_smart_sampling,
                                                                n_threads);

            std::size_t count = populate_trie(realizations, n_threads);
            std::vector<custatevecIndex_t> samples;

            if (!(this->parallelize)) {
                // We store an std::ref to get a lightweight-copy constructible object so that we can use it as the 
                // std::function
                CircuitTrieCallback callback_func{this->gates, std::move(v), std::ref(samples), randomize};
                Trie<uint8_t>::callback_func_t cb = std::ref(callback_func);
                sample_trie.trie_traverse(cb);
            } else {
                std::mutex m;
                ConcurrentCircuitTrieCallback callback_func{this->gates, std::move(v), std::ref(samples), randomize, m};
                Trie<uint8_t>::callback_func_t cb = std::move(callback_func);
                sample_trie.trie_traverse(cb, this->num_gpus);
            }

            return samples;
        }

        std::size_t get_gate_count_tree(int num_cpus_p = 1) {
            std::size_t count = 0;
            std::size_t current_depth = 0;

            Trie<uint8_t>::callback_func_t callback = [&, this](uint8_t c, std::size_t freq, bool going_down, bool is_leaf) mutable {

                if (going_down) {
                    if (this->gates[current_depth]->get_possibilities() == 1) {
                        // noiseless gate
                        count += 1;
                    } else {
                        count += static_cast<std::size_t> (c != 0);
                    }
                    current_depth += 1 ;
                } else {
                    current_depth -= 1;
                }
            };
            sample_trie.trie_traverse(callback);
            return count;
        }
};

template <typename T>
std::pair<StateVector<T>, TrieCircuit<T>> parse_qasm_file_trie(char const* const filepath, bool add_bitflip_noise = false, bool add_depolarizing_noise = false, float prob = 0.01f) {
    QASMParser q(filepath);
    std::unordered_map<std::string, int> qreg = q.get_qregs();
    if (qreg.size() != 1) {
        throw std::runtime_error("Unexpected Statevector size for given QASM file. We do not support such QASM files");
    }
    // We now have the statevector, the QREGs are a dict of {qreg_name, n_qubits}
    std::unordered_map<std::string, int>::const_iterator itr = qreg.cbegin();
    int n_qubits = itr->second;
    StateVector<T> sv (n_qubits, {0.0, 0.0});
    sv.set_element(0, {1.0,0.0});

    TrieCircuit<T> circ {true, 0.01f, 1000, true, 64};

    std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> gates = q.get_gate_applications();
    for (const auto& g : gates) {
        int n_target_qubits = std::get<2>(g).size();
        circ.add_gate(std::get<0>(g), std::get<2>(g), std::get<3>(g), std::get<4>(g));
        if (add_depolarizing_noise && n_target_qubits == 1) {
            circ.add_gate(GateName::DepolarizingNoise, std::get<2>(g), {}, {}, {prob}); 
        } else if (add_depolarizing_noise && n_target_qubits == 2) {
            circ.add_gate(GateName::DepolarizingNoise2Qubit, std::get<2>(g), {}, {}, {prob});
        }
    }

    if (add_bitflip_noise) {
        for (int i = 0; i < n_qubits; i++) {
            circ.add_gate(GateName::BitFlipNoise, {i}, {}, {}, {prob});
        }
    }

    return std::make_pair<StateVector<T>, TrieCircuit<T>> (std::move(sv), std::move(circ));
}

#endif // FAST_SIMULATOR_TREE_CIRCUIT_HDR