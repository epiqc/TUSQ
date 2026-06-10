#ifndef FAST_SIMULATOR_CIRCUIT_HDR
#define FAST_SIMULATOR_CIRCUIT_HDR

#include <iostream>
#include <memory>
#include <map>
#include <exception>
#include <random>
#include <limits>
#include <optional>
#include <string>
#include <future>
#include <functional>
#include <exception>
#include <cassert>

#include "qasm/qasm_parser.hpp"
#include "gate.hpp"
#include "statevec.hpp"
#include "noise_model.hpp"
#include "gate_commutation.hpp"
#include "tracking.hpp"

#ifdef __NVCC__
#include <cuda_runtime.h>
#endif // __NVCC__

/**
 * @brief Class representing a quantum circuit.
 * This class manages a collection of quantum gates and applies them to a state vector.
 * It allows adding gates with specific control and target qubits, as well as gate parameters.
 */
template <typename scalar_type>
class QuantumCircuit {
    public:
        /**
         * @brief Initializing the circuit.
         */
        QuantumCircuit(bool parallelize = false, double threshold_error = 0.0f, int smart_sampling_num_repr = -1, bool do_er_commutation = false, int num_cpus = 1) : gate_id_modulus(1), 
            parallelize(parallelize), 
            num_gpus(1), 
            smart_sampling_threshold_error(threshold_error), 
            smart_sampling_num_repr(smart_sampling_num_repr),
            do_er_commutation(do_er_commutation),
            num_cpus(num_cpus) {

            if (!parallelize) {
                num_gpus = 1;
            } else {
                #ifdef __NVCC__
                    HANDLE_CUDA_ERROR(cudaGetDeviceCount(&num_gpus));
                #else
                    std::cerr << "FATAL: We don't support running the library without nvcc"
                    std::terminate();
                #endif // __NVCC__
            }
        }

        QuantumCircuit(QuantumCircuit const& other) = delete;
        QuantumCircuit(QuantumCircuit && other) : gates(std::move(other.gates)), 
            gate_id_modulus(std::move(other.gate_id_modulus)), 
            parallelize(std::move(other.parallelize)), 
            num_gpus(std::move(other.num_gpus)),
            smart_sampling_threshold_error(std::move(other.smart_sampling_threshold_error)),
            smart_sampling_num_repr(std::move(smart_sampling_num_repr)),
            num_cpus(std::move(other.num_cpus)) {}

        QuantumCircuit& operator= (QuantumCircuit const& other) = delete;
        QuantumCircuit& operator= (QuantumCircuit&& other) {
            gates = std::move(other.gates);
            gate_id_modulus = std::move(other.gates);
            parallelize = std::move(other.parallelize);
            num_gpus = std::move(other.num_gpus);
            smart_sampling_threshold_error = std::move(other.smart_sampling_threshold_error);
            smart_sampling_num_repr = std::move(other.smart_sampling_num_repr);
            num_cpus = std::move(other.num_cpus);
            return *this;
        }
        
        /**
         * @brief Adds a gate to the quantum circuit.
         * @param g Gate type (e.g., X, Y, Z, H).
         * @param target_qubit_indices List of indices of target qubits.
         * @param control_qubit_indices List of indices of control qubits.
         * @param params Parameters for the gate (if applicable).
         * @param prob Probability distribution for noisy gates (default is {1.0}).
         */
        void add_gate(GateName g, 
            std::vector<int32_t> const& target_qubit_indices = {}, 
            std::vector<int32_t> const& control_qubit_indices = {}, 
            std::vector<double> const& params = {},
            std::vector<double> const& prob = {1.0f}) {
            if (g == GateName::I){
                gates.push_back(std::make_unique<IGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::X) {
                gates.push_back(std::make_unique<XGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::Y) {
                gates.push_back(std::make_unique<YGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::Z) {
                gates.push_back(std::make_unique<ZGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::H) {
                gates.push_back(std::make_unique<HGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::Rzz) {
                gates.push_back(std::make_unique<RzzGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::Sx) {
                gates.push_back(std::make_unique<SxGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::Cx) {
                gates.push_back(std::make_unique<CxGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::BitFlipNoise) {
                gates.push_back(std::make_unique<BitFlipNoise<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::DepolarizingNoise) {
                gates.push_back(std::make_unique<DepolarizingNoise<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::DepolarizingNoise2Qubit) {
                gates.push_back(std::make_unique<DepolarizingNoise2Qubit<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::CRz) {
                gates.push_back(std::make_unique<CRzGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else if (g == GateName::RandomGate) {
                gates.push_back(std::make_unique<RandomGate<scalar_type>> (control_qubit_indices, target_qubit_indices, params, prob));
            } else {
                throw std::runtime_error("Not implemented gate " + gate_name_to_string(g) + " yet \n");
            }
        }
        
        /**
         * @brief Applies all gates in the circuit to a given state vector.
         * @param v The state vector to which the circuit will be applied.
         */
        void circuit_pass(StateVector<scalar_type>& v) {
            v.init_computation_sv();
            for (std::size_t i = 0; i < gates.size(); i++) {
                if (!(gates[i]->is_identity())) {
                    gates[i]->apply_gate(v);
                }
            }
            v.deinit_computation_sv();
        }

        std::size_t get_gate_count(std::vector<uint8_t> const& realization) {
            std::size_t count = 0;
            for (int i = 0; i < realization.size(); i++) {
                if (gates[i]->get_possibilities() == 1) {
                    // noiseless gate
                    count += 1;
                } else {
                    count += static_cast<std::size_t>(realization[i] != 0);
                }
            }
            return count;
        }

        /**
         * @brief Function to supply smart sampling arguments
         * @param smart_sampling_num_repr Number of ERs that will be used in the Insignificant set for smart sampling
         * @param smart_sampling_threshold_error Significance threshold for an ER to get classified 
        */
        void add_smart_sampling_arguments(int smart_sampling_num_repr_p, double smart_sampling_threshold_error_p) {
            smart_sampling_num_repr = smart_sampling_num_repr_p;
            smart_sampling_threshold_error = smart_sampling_threshold_error_p;            
        }

        /**
         * @brief Wrapper function to preprocess the circuit using Tracking, Smart sampling and Commutation.
         * This is essentially orthogonal to the circuit pass itself. 
         * @param v The state vector on which the circuit is applied.
         * @param n_shots Number of times to sample the circuit.
         * @param randomize Whether to randomize sampling (defaults to true).
         * @param circuit_realizations Optional predefined circuit realizations.
         * @return The realizations of the circuit generated and simplified
         */
        std::map<std::vector<uint8_t>, int> circuit_preprocess(StateVector<scalar_type>& v, 
            int n_shots, 
            bool randomize = true, 
            std::optional<std::map<std::vector<uint8_t>, int>> circuit_realizations = std::nullopt,
            bool do_smart_sampling = false,
            int n_threads = 1) {

            std::map<std::vector<uint8_t>, int> realizations;
            int n_qubits = v.get_n_qubits();

            if (!circuit_realizations.has_value()) {  
                std::cerr << "Starting ER Tracking + Commutation\n";
                realizations = generate_circuit_realizations(n_qubits, n_shots, n_threads); 
                std::cerr << "Finished tracking + Commutation, number of realizations = " << realizations.size() << "\n";
                if (do_smart_sampling) {
                    realizations = apply_smart_sampling(realizations);
                }
                std::cerr << "Finished smart sampling, number of realizations = " << realizations.size() << "\n";
            } else {
                realizations = circuit_realizations.value();
            }
            return realizations;
        }

        /**
         * @brief Applies the circuit multiple times and samples the output states.
         * @param v The state vector on which the circuit is applied.
         * @param n_shots Number of times to sample the circuit.
         * @param randomize Whether to randomize sampling (defaults to true).
         * @param circuit_realizations Optional predefined circuit realizations.
         * @return A vector of sampled state indices.
         */
        virtual std::vector<custatevecIndex_t> circuit_pass_sample(StateVector<scalar_type>& v,
            int n_shots,
            bool randomize = true,
            std::optional<std::map<std::vector<uint8_t>, int>> circuit_realizations = std::nullopt,
            bool do_smart_sampling = false,
            int n_threads = 64) {            
            
            std::map<std::vector<uint8_t>, int> realizations = circuit_preprocess(v, 
                                                                    n_shots, 
                                                                    randomize, 
                                                                    circuit_realizations,
                                                                    do_smart_sampling,
                                                                    n_threads);
            std::vector<custatevecIndex_t> samples;

            if (parallelize) {
                int index = 0;
                std::vector<std::future<std::vector<custatevecIndex_t>>> task_results;
                for (std::map<std::vector<uint8_t>,int>::const_iterator iter = realizations.cbegin(); iter != realizations.cend(); iter++) {
                    // uint64_t realization = iter->first;
                    std::vector<uint8_t> const& realization = iter->first;
                    int shots_iter = iter->second;    
                    
                    task_results.push_back(
                        std::async(&QuantumCircuit::circuit_pass_sample_impl, this, std::cref(v), shots_iter, randomize, std::ref(realization), (index % num_gpus)) 
                    );

                    // We put num_gpus tasks into the queue, now let them execute
                    if (task_results.size() == num_gpus) {
                        for (std::size_t i = 0; i < task_results.size(); i++) {
                            // Block until finished
                            std::vector<custatevecIndex_t> samples_shot = task_results[i].get(); 
        
                            // Insert *copies* of the samples of the shot into the final list.
                            samples.insert(samples.end(), samples_shot.begin(), samples_shot.end());
                        }
                        task_results.clear();
                    }
                    index += 1;
                }

                // If there are any leftover tasks, then we block till they finish too!
                for (std::size_t i = 0; i < task_results.size(); i++) {
                    // Block until finished
                    std::vector<custatevecIndex_t> samples_shot = task_results[i].get(); 

                    // Insert *copies* of the samples of the shot into the final list.
                    samples.insert(samples.end(), samples_shot.begin(), samples_shot.end());
                }
                task_results.clear();
            } else {
                for (std::map<std::vector<uint8_t>,int>::const_iterator iter = realizations.cbegin(); iter != realizations.cend(); iter++) {
                    // uint64_t realization = iter->first;
                    std::vector<uint8_t> const& realization = iter->first;
                    int shots_iter = iter->second;    

                    std::vector<custatevecIndex_t> samples_shot = circuit_pass_sample_impl(v, shots_iter, randomize, realization, 0);  
    
                    // Insert *copies* of the samples of the shot into the final list.
                    samples.insert(samples.end(), samples_shot.begin(), samples_shot.end());
                }
            }
            return samples;
        }

        std::map<std::vector<uint8_t>, int> generate_circuit_realizations(int const n_qubits, int const n_shots, int const n_threads = 1) const {
            std::vector<std::future<std::map<std::vector<uint8_t>, int>>> results_accum;
            if (n_threads <= 1) {
                std::map<std::vector<uint8_t>, int> realizations = generate_circuit_realizations_impl(n_qubits, n_shots);

                if (do_er_commutation) {
                    CircuitCommuter<scalar_type> er_commuter(gates, realizations, n_qubits, n_threads);
                    std::map<std::vector<uint8_t>, int> final_realizations = er_commuter();
                    return final_realizations;
                } else {
                    return realizations;
                }
            } else {
                // Clamp threads so each gets at least 1 shot; prevents shots_per_thread==0
                // which would cause an infinite loop in the while below.
                int effective_threads = std::min(n_threads, n_shots);
                int shots_per_thread = n_shots / effective_threads;
                int shots_remaining = n_shots;
                int tid = 0;
                while (shots_remaining > 0) {
                    int shots_iter = shots_remaining > shots_per_thread ? shots_per_thread : shots_remaining;
                    results_accum.push_back(
                        std::async(&QuantumCircuit::generate_circuit_realizations_impl, this, n_qubits, shots_iter, tid)
                    );
                    shots_remaining -= shots_iter;
                    tid += 1;
                }
                std::map<std::vector<uint8_t>, int> final_results;
                for (std::size_t i = 0; i < results_accum.size(); i++) {
                    std::map<std::vector<uint8_t>, int> res = results_accum[i].get();
                    for (std::pair<std::vector<uint8_t>, int> const& p : res) {
                        if (final_results.find(p.first) == final_results.end()) {
                            final_results[p.first] = p.second;
                        } else {
                            final_results[p.first] += p.second;
                        }
                    }
                }
                if (do_er_commutation) {
                    CircuitCommuter<scalar_type> er_commuter(gates, final_results, n_qubits, n_threads);
                    std::map<std::vector<uint8_t>, int> final_realizations = er_commuter();
                    return final_realizations;
                } else {
                    return final_results;
                }
            }
        }

        std::map<std::vector<uint8_t>, int> apply_smart_sampling(std::map<std::vector<uint8_t>, int> const& realizations) {
            int max_counts = -1;
            std::random_device rd;
            std::mt19937 mt(rd());  
            for (std::pair<std::vector<uint8_t>, int> p : realizations) {
                max_counts = std::max(max_counts, p.second);
            }
            std::map<std::vector<uint8_t>, int> refined;
            std::vector<std::pair<std::vector<uint8_t>, int>> remainders;
            int rem_counts = 0;
            int max_rem = 0;
            int min_rem = 0;

            for (std::pair<std::vector<uint8_t>, int> p : realizations) {
                if (p.second > smart_sampling_threshold_error * max_counts) {
                    refined[std::move(p.first)] = p.second;
                } else {
                    remainders.push_back(std::make_pair<std::vector<uint8_t>, int>(std::move(p.first),std::move(p.second)));
                    rem_counts += p.second;
                    max_rem = std::max(max_rem, p.second);
                    min_rem = std::min(min_rem, p.second);
                }
            }

            // Sample smart_sampling_num_repr elements from the remainders a total of rem_counts times. 
            std::shuffle(remainders.begin(), remainders.end(), mt);
            int repr_counts = 0;
            smart_sampling_num_repr = std::min(remainders.size(), static_cast<std::size_t>(smart_sampling_num_repr));

            for (int i = 0; i < smart_sampling_num_repr; i++) {
                repr_counts += remainders[i].second;
            }


            // The number of shots is just scaled by the realizations that we *are* taking
            for (int i = 0; i < smart_sampling_num_repr; i++) {
                refined[std::move(remainders[i].first)] = remainders[i].second * (rem_counts / repr_counts);
            }

            return refined;
        }

        std::size_t get_num_gates() const {
            return gates.size();
        }

        void set_n_gpus(int n_gpus) {
            num_gpus = n_gpus;
        }

        int get_n_gpus() const {
            return num_gpus;
        }
        
        std::vector<std::unique_ptr<QuantumGate<scalar_type>>> const& get_gates() const {
            return gates;
        }

    protected:
        std::vector<std::unique_ptr<QuantumGate<scalar_type>>> gates;
        mutable std::size_t gate_id_modulus;
        bool parallelize;
        int num_gpus;
        int num_cpus;
        double smart_sampling_threshold_error;
        int smart_sampling_num_repr;
        bool do_er_commutation;

        mutable void* gate_workspace;
        mutable std::size_t gate_workspace_size;

        /**
         * @brief Computes the upper bound for the logarithm of a number.
         * @param num The number to compute the logarithm for.
         * @return The smallest integer greater than or equal to log2(num).
         */
        static inline std::size_t ilog_upper(std::size_t num) {
            std::size_t log = 0;
            while (num > 0) {
                log++;
                num = num >> 1;
            }
            return log;
        }

        /**
         * @brief Generates a set of circuit realizations based on random sampling.
         * @param n_shots Number of samples to generate.
         * @param mt Random number generator.
         * @return A map of realizations and their counts.
         */
        std::map<std::vector<uint8_t>, int> generate_circuit_realizations_impl(int const n_qubits, int const n_shots, int32_t tid = 0) const {
            std::random_device rd;
            std::mt19937 mt(rd() ^ tid);  
            std::uniform_int_distribution<int32_t> dist(0, std::numeric_limits<int32_t>::max());

            for (std::size_t i = 0; i < gates.size(); i++) {
                gate_id_modulus = std::max(gate_id_modulus, ilog_upper(gates[i]->get_possibilities()));
            }
            SampleTracker<std::vector<uint8_t>> er_tracker;

            for (int i = 0; i < n_shots; i++) {
                std::vector<uint8_t> realization_sample (gates.size(), 0);
                // We store the gate IDs in reverse order so that the evaluation is lexicographic
                for (std::size_t j = 0; j < gates.size(); j++) {
                    int32_t s = dist(mt);
                    realization_sample[j] = gates[j]->sample_gate_realization(s);
                }
                er_tracker(std::move(realization_sample));
            }
            std::map<std::vector<uint8_t>, int> const& realizations = er_tracker.get_occurences();
            return realizations;
        }

        /**
         * @brief Driver function for the circuit pass.
         * This function is the single thread version that is to be called
         * @param sv The state vector on which the circuit is applied, this will be copied
         * @param shots_iter Number of times to sample the circuit.
         * @param randomize Whether to randomize sampling (defaults to true).
         * @param realization Realization to sample from for this iteration
         * @param id ID (possible thread ID) of node to be sampled
         * @return A vector of sampled state indices.
         */
        virtual std::vector<custatevecIndex_t> circuit_pass_sample_impl(
            StateVector<scalar_type> const& sv,
            int shots_iter, 
            bool randomize, 
            std::vector<uint8_t> const& realization, 
            int id) {       
                #ifdef __NVCC__
                    if (parallelize)    HANDLE_CUDA_ERROR (cudaSetDevice(id));
                #endif // __NVCC__
                StateVector<scalar_type> v(sv);

                // Init for sampling + re-use the same buffer for computation
                v.init_computation_sv();
                // Prepare workspace for gate computations
                allocate_gate_buffers(v);

                for (std::size_t i = 0; i < gates.size(); i++) {
                    gates[i]->apply_gate(v, realization[i]);
                }

                // Free up workspace for gate computations

                // We don't need the computation SV anywhere, so just reuse it
                // v.save_computation_sv();
                v.init_sampler(shots_iter, true);
                v.sample_sv(shots_iter, randomize);
                v.deinit_sampler();
                // deallocate_gate_buffers();
                return v.get_sample_indices();  
        }

        /**
         * @brief Prepare a common workspace buffer for all gates in the circuit
         * @param sv Reference to const statevector for getting parameters
         */
        void allocate_gate_buffers(StateVector<scalar_type>& sv) const {
            std::size_t workspace_buffer_size = 0;
            for (std::size_t i = 0; i < gates.size(); i++) {
                workspace_buffer_size = std::max(workspace_buffer_size, gates[i]->get_workspace_size_bytes(sv,false));
                workspace_buffer_size = std::max(workspace_buffer_size, gates[i]->get_workspace_size_bytes(sv,true));
            }

            gate_workspace = nullptr;
            gate_workspace_size = workspace_buffer_size;
            // Now we have the max workspace size we would need. So we allocate the buffer everywhere now 
            #ifdef __NVCC__
                if(workspace_buffer_size > 0){
                    HANDLE_CUDA_ERROR( cudaMalloc(&gate_workspace, gate_workspace_size) );
                    for (std::size_t i = 0; i < gates.size(); i++) {
                        gates[i]->set_workspace(gate_workspace, gate_workspace_size);
                    }
                }    
            #endif // __NVCC__
        }

        /** 
         * @brief Deallocate common workspace
         */
        void deallocate_gate_buffers() const {
            if (gate_workspace && gate_workspace_size > 0) {
                HANDLE_CUDA_ERROR( cudaFree(gate_workspace) );
            }
        }
};

template <typename T>
std::pair<StateVector<T>, QuantumCircuit<T>> parse_qasm_file(char const* const filepath, bool add_bitflip_noise = false, bool add_depolarizing_noise = false, float prob = 0.01f) {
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

    QuantumCircuit<T> circ {true, 0.1f, 1000, true, 64};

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

    return std::make_pair<StateVector<T>, QuantumCircuit<T>> (std::move(sv), std::move(circ));
}

template <typename scalar_type>
void create_qaoa_circuit(QuantumCircuit<scalar_type>& c, int nqubits, int circuit_depth, std::vector<float> const& beta, std::vector<float> const& gamma, bool add_bitflip, bool add_depolarizing, float prob) {
    // We have d copies of the QAOA circuit
    int i;
    for(i = 0; i<nqubits; i++){
        c.add_gate(GateName::H, {i});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise, {i}, {}, {}, {prob});
        }
    }

    for (int d = 0; d < circuit_depth; d++) {
        for (i = 0; i < nqubits; i++) {
            // CX
            c.add_gate(GateName::Cx, {(i+1)%nqubits}, {i});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {i, (i+1)%nqubits}, {}, {}, {prob});
            }

            // RZ
            c.add_gate(GateName::Z, {(i+1)%nqubits}, {}, {2*gamma[d]});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise, {i}, {}, {}, {prob});
            }

            // CX
            c.add_gate(GateName::Cx, {(i+1)%nqubits}, {i});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {i, (i+1)%nqubits}, {}, {}, {prob});
            }
        }

        for (i = 0; i < nqubits; i++) { 
            c.add_gate(GateName::X, {i}, {},{2*beta[d]});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise, {i}, {}, {}, {prob});
            }
        }
    }

    if (add_bitflip) {
        for(i = 0; i<nqubits; i++){
            c.add_gate(GateName::BitFlipNoise, {i}, {}, {}, {1 - prob, prob});
        }
    }
}

template <typename scalar_type>
void apply_ccx_decomposed(
        QuantumCircuit<scalar_type>& c, 
        int control1, 
        int control2, 
        int target,
        bool add_bitflip, 
        bool add_depolarizing, 
        float prob) {

    c.add_gate(GateName::Y, {target}, {}, {M_PI/4});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {target}, {}, {}, {prob});
    }
    
    c.add_gate(GateName::Cx, {target}, {control2}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {target, control2}, {}, {}, {prob});
    }
    
    c.add_gate(GateName::Y, {target}, {}, {M_PI / 4});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {target}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {target}, {control1}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {target, control1}, {}, {}, {prob});
    }

    c.add_gate(GateName::Y, {target}, {}, {-M_PI / 4});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {target}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {target}, {control2}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {target, control2}, {}, {}, {prob});
    }

    c.add_gate(GateName::Y, {target}, {}, {-M_PI / 4});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {target}, {}, {}, {prob});
    }

}

template <typename scalar_type> 
void create_maj_gate(QuantumCircuit<scalar_type>& c, int a1, int a2, int a3, bool add_bitflip, bool add_depolarizing, float prob) {
    c.add_gate(GateName::Cx, {a2}, {a3}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {a2, a3}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {a1}, {a3}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {a1, a3}, {}, {}, {prob});
    }

    // Add the toffoli Gate
    apply_ccx_decomposed(c, a1, a2, a3, add_bitflip, add_depolarizing, prob);
}

template <typename scalar_type> 
void create_uma_gate(QuantumCircuit<scalar_type>& c, int a1, int a2, int a3, bool add_bitflip, bool add_depolarizing, float prob) {
    c.add_gate(GateName::X, {a2}, {}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {a2}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {a2}, {a1}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {a2, a1}, {}, {}, {prob});
    }

    // Add the toffoli Gate
    apply_ccx_decomposed(c, a1, a2, a3, add_bitflip, add_depolarizing, prob);

    c.add_gate(GateName::X, {a2}, {}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {a2}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {a1}, {a3}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {a1, a3}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {a2}, {a3}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {a2, a3}, {}, {}, {prob});
    }
}

template <typename scalar_type>
void create_cuccaro_adder_circuit_complete(QuantumCircuit<scalar_type>& c, int nqubits, bool add_bitflip, bool add_depolarizing, float prob, std::optional<std::vector<bool>> adder_str_opt = std::nullopt) {
    assert ((nqubits & 1) == 0);    //nqubits should be even
    assert (nqubits > 2);
    int n = nqubits/2 - 1;
    int n_data = 2*n;

    std::vector<bool> adder_str;    // Little endian


    // Store the indices of the a bitstring and the b bitstring because I don't want to have to maintain them
    // Just for simplicity
    // The usual RCA circuit stores the sum into b. So we are going to set b as 0,1,2,...,n-1 as our bitstrings. 
    // cout will be the next index, followed by a and then cin
    // Store b in indices 0,1,2,... n-1
    std::vector<int> b (n);
    for (int i = 0; i < n; i++) {
        b[i] = i;
    }
    int cout = n;                   // Carry output

    // Now store a in indices n+1,n+2,..., 2n=nqubits-2
    std::vector<int> a (n);
    for (int i = 0; i < n; i++) {
        a[i] = n + 1 + i;
    }

    int cin = nqubits - 1;          // Carry input in nqubits - 1    

    if (adder_str_opt.has_value()) {
        adder_str = std::move(adder_str_opt.value());
    } else {
        std::random_device rd;
        std::mt19937 rng(rd());
        std::uniform_int_distribution<int> dist(0, 1);
        adder_str.resize(n_data);
        for (int32_t i = 0; i < n_data; ++i) {
            adder_str[i] = static_cast<bool>(dist(rng));
        }
    }
    
    for (int i = 0; i < n; ++i) {
        // adder_str is the concatenation of the 2 bitstrings in little endian
        if (adder_str[i]) {
            c.add_gate(GateName::X, {i}, {}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise, {i}, {}, {}, {prob});
            }
        }

        if (adder_str[n+i]) {
            c.add_gate(GateName::X, {n + 1 + i}, {}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise, {n + 1 + i}, {}, {}, {prob});
            }
        }
    }

    create_maj_gate(c, cin, b[0], a[0], add_bitflip, add_depolarizing, prob);

    for (int i = 1; i < n; i++) {
        create_maj_gate(c, a[i-1], b[i], a[i], add_bitflip, add_depolarizing, prob);
    }

    c.add_gate(GateName::Cx, {cout}, {a[n-1]}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {cout, a[n-1]}, {}, {}, {prob});
    }

    for (int i = n - 1; i > 0; i--) {
        create_uma_gate(c, a[i-1], b[i], a[i], add_bitflip, add_depolarizing, prob);
    }
    
    create_uma_gate(c, cin, b[0], a[0], add_bitflip, add_depolarizing, prob);

    if (add_bitflip) {
        for (int i = 0; i < nqubits; i++) {
            c.add_gate(GateName::BitFlipNoise, {i}, {}, {}, {prob});
        }
    }
}


template <typename scalar_type>
void create_ghz_circuit(QuantumCircuit<scalar_type>& c, int nqubits, bool add_bitflip, bool add_depolarizing, float prob) {
    c.add_gate(GateName::H, {0});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {0}, {}, {}, {prob});
    }
    for (int i = 1; i < nqubits; i++) {
        c.add_gate(GateName::Cx, {i-1}, {i});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise2Qubit, {i-1,i}, {}, {}, {prob});
        }
    }

    if (add_bitflip) {
        for (int i = 0; i < nqubits; i++) {
            c.add_gate(GateName::BitFlipNoise, {i}, {}, {}, {1-prob, prob});
        }
    }
}

template <typename scalar_type> 
void create_bitcoder_circuit(QuantumCircuit<scalar_type>& c, int n_qubits, int n_rounds, bool add_bitflip, bool add_depolarizing, float prob) {
    int num_data_qubits = 2 * n_qubits - 1;
    
    for (int round = 0; round < n_rounds; ++round) {
        // 1. Controlled-X gates: data → ancilla (odd qubits)
        for (int i = 1; i < n_qubits-1; i += 2) {
            c.add_gate(GateName::Cx, {i}, {i - 1}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {i, i+1}, {}, {}, {prob});
            }
            c.add_gate(GateName::Cx, {i}, {i + 1}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {i, i+1}, {}, {}, {prob});
            }
            c.add_gate(GateName::BitFlipNoise, {i}, {}, {}, {1 - prob, prob});
        }
    }
}

template <typename scalar_type>
void create_phasecoder_circuit(QuantumCircuit<scalar_type>& c, int nqubits, int n_rounds, bool add_bitflip, bool add_depolarizing, float prob) {
    // Initialization: Hadamard on data qubits, we need 
    assert(nqubits & 1 == 1);
    int num_data_qubits = (nqubits - 1)/2;

    for (int i = 0; i < num_data_qubits; ++i) {
        c.add_gate(GateName::H, {2 * i}, {}, {});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise, {2*i}, {}, {}, {prob});
        }
    }

    for (int round = 0; round < n_rounds; ++round) {
        // H on all qubits
        for (int i = 0; i < nqubits; ++i) {
            c.add_gate(GateName::H, {i}, {}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise, {i}, {}, {}, {prob});
            }
        }

        // CZ on ancilla with neighbors
        for (int i = 1; i < nqubits-1; i += 2) {
            c.add_gate(GateName::Z, {i}, {i - 1}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {i, i-1}, {}, {}, {prob});
            }
        
            c.add_gate(GateName::Z, {i}, {i + 1}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {i, i+1}, {}, {}, {prob});
            }
        }

        // H on all qubits again
        for (int i = 0; i < nqubits; ++i) {
            c.add_gate(GateName::H, {i}, {}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise, {i}, {}, {}, {prob});
            }
        }

        // Sample measurement + reset (simulate mid-circuit measurement)
        /** @todo we need to sample here */
    }

    // Final X-basis measurement: apply H to data qubits
    for (int i = 0; i < num_data_qubits; ++i) {
        c.add_gate(GateName::H, {2 * i}, {}, {});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise, {2*i}, {}, {}, {prob});
        }
    }
}

template <typename scalar_type> 
void create_bv_circuit(QuantumCircuit<scalar_type>& c, int n_qubits, bool add_bitflip, bool add_depolarizing, float prob, std::optional<std::vector<bool>> secret_string_opt = std::nullopt) {
    int n_data = n_qubits - 1;
    int ancilla = n_qubits - 1;
    std::vector<bool> secret_string;

    if (secret_string_opt.has_value()) {
        secret_string = std::move(secret_string_opt.value());
    } else {
        std::random_device rd;
        std::mt19937 rng(rd());
        std::uniform_int_distribution<int> dist(0, 1);
        secret_string.resize(n_data);
        for (int32_t i = 0; i < n_data; ++i) {
            secret_string[i] = static_cast<bool>(dist(rng));
        }
    }
    assert(secret_string.size() == n_data);
    c.add_gate(GateName::X, {ancilla}, {}, {});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {ancilla}, {}, {}, {prob});
    }

    // Step 2: Apply H to all qubits 
    for (int32_t q = 0; q < n_qubits; ++q) {
        c.add_gate(GateName::H, {q}, {}, {});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise, {q}, {}, {}, {prob});
        }
    }

    // Step 3: Apply oracle — controlled-X from data qubits to ancilla if secret[i] == 1
    for (int32_t i = 0; i < n_data; ++i) {
        if (secret_string[i]) {
            c.add_gate(GateName::Cx, {ancilla}, {i}, {});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {ancilla, i}, {}, {}, {prob});
            }
        }
    }

    // Step 4: Apply H to data qubits again
    for (int32_t q = 0; q < n_qubits; ++q) {
        c.add_gate(GateName::H, {q}, {}, {});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise, {q}, {}, {}, {prob});
        }
        if (add_bitflip) {
            c.add_gate(GateName::BitFlipNoise, {q}, {}, {}, {prob});
        }
    }
}


#include <cmath>

// helper: Rz via H-Rx-H
template <typename scalar_type>
void rz_from_rx(QuantumCircuit<scalar_type>& c, int q, double theta, bool add_bitflip, bool add_depolarizing, float prob) {
    c.add_gate(GateName::H, {q});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {q}, {}, {}, {prob});
    }
    c.add_gate(GateName::X, {q}, {}, {theta});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {q}, {}, {}, {prob});
    }

    c.add_gate(GateName::H, {q});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise, {q}, {}, {}, {prob});
    }
}

// helper: controlled-Rz(theta) via CX + Rz (each Rz decomposed into H-Rx-H)
template <typename scalar_type>
void controlled_rz(QuantumCircuit<scalar_type>& c, int control, int target, double theta, bool add_bitflip, bool add_depolarizing, float prob) {
    // Rz(theta/2) on target
    rz_from_rx(c, target, theta / 2.0, add_bitflip, add_depolarizing, prob);

    // CX(control -> target)
    c.add_gate(GateName::Cx, {target}, {control});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {target, control}, {}, {}, {prob});
    }

    // Rz(-theta/2) on target
    rz_from_rx(c, target, -theta / 2.0, add_bitflip, add_depolarizing, prob);

    // CX(control -> target)
    c.add_gate(GateName::Cx, {target}, {control});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {target, control}, {}, {}, {prob});
    }

    // Rz(theta/2) on control
    rz_from_rx(c, control, theta / 2.0, add_bitflip, add_depolarizing, prob);
}

// helper: SWAP using 3 CX
template <typename scalar_type>
void swap_from_cx(QuantumCircuit<scalar_type>& c, int q1, int q2, bool add_depolarizing, bool add_bitflip, float prob) {
    c.add_gate(GateName::Cx, {q2}, {q1});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {q1, q2}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {q1}, {q2});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {q1, q2}, {}, {}, {prob});
    }

    c.add_gate(GateName::Cx, {q2}, {q1});
    if (add_depolarizing) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {q1, q2}, {}, {}, {prob});
    }

}

// Main QFT circuit
template <typename scalar_type>
void create_qft_circuit(QuantumCircuit<scalar_type>& c,
                        int nqubits,
                        bool add_bitflip,
                        bool add_depolarizing,
                        float prob) {
    for (int j = 0; j < nqubits; j++) {
        // Hadamard on qubit j
        c.add_gate(GateName::H, {j});
        if (add_depolarizing) {
            c.add_gate(GateName::DepolarizingNoise, {j}, {}, {}, {prob});
        }

        // Controlled rotations from qubits k>j onto j
        for (int k = j + 1; k < nqubits; k++) {
            double theta = M_PI / (1 << (k - j));
            c.add_gate(GateName::CRz, {j}, {k}, {theta});
            if (add_depolarizing) {
                c.add_gate(GateName::DepolarizingNoise2Qubit, {j, k}, {}, {}, {prob});
            }
        }
    }

    // Optional noise gates if your simulator supports them
    if (add_bitflip) {
        for (int q = 0; q < nqubits; q++) {
            c.add_gate(GateName::BitFlipNoise, {q}, {}, {}, {prob});
        }
    }
}

template <typename scalar_type> 
void create_random_circuit(QuantumCircuit<scalar_type>& c, int nqubits, int max_n_gates = 100) {

    std::random_device rd;  // non-deterministic seed
    std::mt19937 gen(rd()); // Mersenne Twister RNG

    std::uniform_int_distribution<int> gate_dist(1, max_n_gates);
    std::uniform_int_distribution<int> idx_dist(0, nqubits);

    int n_gates = gate_dist(gen);
    for (int i = 0; i < n_gates; i++) {
        int qubit_idx = idx_dist(gen);
        c.add_gate(GateName::RandomGate, {qubit_idx}, {}, {}, {0.7f});
    }
    return;
}

#endif // FAST_SIMULATOR_CIRCUIT_HDR