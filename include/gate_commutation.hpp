#ifndef FAST_SIMULATOR_GATE_COMMUTATION_HDR
#define FAST_SIMULATOR_GATE_COMMUTATION_HDR

#include "gate.hpp"
#include "helper.hpp"

#include <set>
#include <algorithm>
#include <deque>
#include <string>
#include <future>
#include <array>
#include <iomanip>
#include <functional>

enum class CommutationResult : uint8_t {
    NO_COMMUTATION           = 0,
    COMMUTATION              = 1,
    ADD_X_GATE_COMMUTATION   = 2,
    ADD_Y_GATE_COMMUTATION   = 3,
    ADD_Z_GATE_COMMUTATION   = 4,
    GATE_CANCELLATION        = 5
};

/**
 * @brief This is an equivalent representation of a circuit.
 * 
 * It includes a vector of deques. Each deque corresponds to a single qubit index.
 * Each deque has a series of elements, where each element is a packet with gate metadata - 
 * which includes Gate ID, qubits involved, whether it is a noisy gate and what is the type of noise. 
 * If a gate can be commuted forward, we can adjust it with a pop-push-push operation in O(1) time on the deque.
 * We only commute noisy gates. So, noisy gates will be commuted to the top of the deque as much as possible. 
 * A standard form of a circuit is one where no noisy gate can be commuted forward. 
 */
template <typename scalar_type>
struct CircuitInfo {
    static inline std::size_t constexpr hashsize = 2; 

    /**
     * @brief Metadata buffer for a gate. These are the elements that go on the deque. 
     * We overload a bunch of operators to support using a deque with it easily.
     */
    struct GateInfo{
        GateName real_gate;
        GateName sampled_gate_id;
        bool is_noisy;
        int32_t qubit1;
        int32_t qubit2;
    
        GateInfo() : real_gate(GateName::I), sampled_gate_id(GateName::I), is_noisy(false), qubit1(-1), qubit2(-1) {}
    
        GateInfo(GateInfo const& other) : real_gate(other.real_gate), sampled_gate_id(other.sampled_gate_id), is_noisy(other.is_noisy), qubit1(other.qubit1), qubit2(other.qubit2) {}
        GateInfo(GateInfo&& other) : real_gate(other.real_gate), sampled_gate_id(other.sampled_gate_id), is_noisy(other.is_noisy), qubit1(other.qubit1), qubit2(other.qubit2) {}
    
        GateInfo& operator= (GateInfo const& other) {
            real_gate = other.real_gate;
            sampled_gate_id = other.sampled_gate_id;
            is_noisy = other.is_noisy;
            qubit1 = other.qubit1;
            qubit2 = other.qubit2;
            return *this;
        }
    
        GateInfo& operator= (GateInfo&& other) {
            real_gate = other.real_gate;
            sampled_gate_id = other.sampled_gate_id;
            is_noisy = other.is_noisy;
            qubit1 = other.qubit1;
            qubit2 = other.qubit2;
            return *this;
        }
    
        GateInfo(std::unique_ptr<QuantumGate<scalar_type>> const& gate, uint8_t sample_idx_p) : sampled_gate_id(gate->get_gate_id()) {
    
            GateName id = gate->get_gate_id();
            is_noisy = false;
            qubit1 = -1;
            qubit2 = -1;
            real_gate = id;
            sampled_gate_id = id;
            std::vector<int32_t> const& target_qubits = gate->get_target_qubit_indices();
            std::vector<int32_t> const& control_qubits = gate->get_control_qubit_indices();
            qubit1 = target_qubits[0];
            if (target_qubits.size() > 1) {
                qubit2 = target_qubits[1];
            } else if (control_qubits.size() > 0) {
                qubit2 = control_qubits[0];
            }
    
            if (id == GateName::BitFlipNoise) {
                is_noisy = true;
                if (sample_idx_p == 1) {
                    sampled_gate_id = GateName::X;
                } else {
                    sampled_gate_id = GateName::I;
                }
            } else if (id == GateName::DepolarizingNoise) {
                is_noisy = true;
                if (sample_idx_p == 1) {
                    sampled_gate_id = GateName::X;
                } else if (sample_idx_p == 2) {
                    sampled_gate_id = GateName::Y;                        
                } else if (sample_idx_p == 3) {
                    sampled_gate_id = GateName::Z;                        
                } else {
                    sampled_gate_id = GateName::I;
                }
            }else if (id == GateName::DepolarizingNoise2Qubit) {
                throw std::runtime_error("Unhandled noisy gate!");
                sampled_gate_id = id;
            } else {
                sampled_gate_id = id;
            }
        }
    
        CommutationResult can_commute(GateInfo const& other) const {
            // If not a noisy gate, don't try any commutation
            // *this is the left hand side gate. Other will be the gate on the right hand side
            // We can also assume that the gates are acting on the same qubit
            if (!is_noisy) {
                return CommutationResult::NO_COMMUTATION;                    
            }
            
            // The gates can possibly cancel! This is a noisy gate, we never cancel noiseless gates.
            if (sampled_gate_id == other.sampled_gate_id) {
                return CommutationResult::GATE_CANCELLATION;
            }

            // Now we need to handle the control case
            // *this needs to be an X gate who's qubit1 matches with the **control** qubit of other
            bool control_case = (other.sampled_gate_id == GateName::Cx);

            // We have a noisy gate and control qubit of a noiseless gate on the same qubit
            if (control_case && other.qubit2 == qubit1) {
                // Left gate is control of Right Gate
                if (sampled_gate_id == GateName::X) {
                    return CommutationResult::ADD_X_GATE_COMMUTATION;
                } else if (sampled_gate_id == GateName::Y) {
                    return CommutationResult::NO_COMMUTATION;
                } else if (sampled_gate_id == GateName::Z) {
                    return CommutationResult::COMMUTATION;
                }
            // We have a noisy gate and target qubit of a noiseless gate on the same qubit in a controlled gate
            } else if (control_case && other.qubit1 == qubit1) {
                if (sampled_gate_id == GateName::X) {
                    return CommutationResult::COMMUTATION;
                } else if (sampled_gate_id == GateName::Y) {
                    return CommutationResult::NO_COMMUTATION;
                } else if (sampled_gate_id == GateName::Z) {
                    return CommutationResult::NO_COMMUTATION;
                }
            }
    
            return CommutationResult::NO_COMMUTATION;
        }
    
        bool operator== (GateInfo const& other) const {
            return (sampled_gate_id == other.sampled_gate_id) &&
                    (is_noisy == other.is_noisy) && 
                    (qubit1 == other.qubit1) && 
                    (qubit2 == other.qubit2);
        }

        bool operator< (GateInfo const& other) const {
            return std::tie(sampled_gate_id, is_noisy, qubit1, qubit2) < std::tie(other.sampled_gate_id, other.is_noisy, other.qubit1, other.qubit2);
        }

        std::array<uint8_t, hashsize> serialize() const {
            return {
                static_cast<uint8_t>(sampled_gate_id),
                static_cast<uint8_t>(qubit1)
            };
        }
    };

    std::reference_wrapper<std::vector<uint8_t> const> samples;
    std::string serialized;

    bool operator== (CircuitInfo const& other) const {
        return get_serialized_representation() == other.get_serialized_representation();
    }

    std::vector<uint8_t>const & get_samples() const {
        return samples;
    }
    
    void add_gate(GateInfo const& g, int qubit_idx, std::vector<std::deque<GateInfo>>& circ_info) {         
        if (circ_info[qubit_idx].empty()) {
            circ_info[qubit_idx].push_back(g);
        } else {
            GateInfo candidate = circ_info[qubit_idx].back();
            CommutationResult comm_result = candidate.can_commute(g);
            if (comm_result == CommutationResult::NO_COMMUTATION) {
                // Can't commute, just push
                circ_info[qubit_idx].push_back(g);    
            } else if (comm_result == CommutationResult::COMMUTATION) {
                // Commute the noisy gate ahead with no repercussions
                circ_info[qubit_idx].pop_back();
                circ_info[qubit_idx].push_back(g);
                circ_info[qubit_idx].push_back(candidate);
            } else if (comm_result == CommutationResult::ADD_X_GATE_COMMUTATION) {
                // candidate is the noisy gate right before the control qubit of g. 
                // We can move candidate ahead of the target qubit of g.
                // For a CX gate, we can move it behind and it'll commute with the X gate after that 
                circ_info[qubit_idx].pop_back();
                circ_info[qubit_idx].push_back(g);

                GateInfo new_x_gate(candidate);

                // We need to add *Another* X Gate but now in front of the target qubit as well. 
                new_x_gate.sampled_gate_id = GateName::X;
                new_x_gate.qubit1 = g.qubit1; 
                new_x_gate.qubit2 = -1;
                new_x_gate.is_noisy = true; 
                circ_info[g.qubit1].push_back(new_x_gate);
            } else if (comm_result == CommutationResult::GATE_CANCELLATION) {
                // Both the gates annihilate each other, just pop and push with some nascent values!
                circ_info[qubit_idx].pop_back();
            } else {
                circ_info[qubit_idx].push_back(g);
            }
        }
    }

    CircuitInfo (std::vector<std::unique_ptr<QuantumGate<scalar_type>>> const& gates, std::vector<uint8_t> const& samples, int const n_qubits) : samples(samples) {
        std::vector<std::deque<GateInfo>> circ_info (n_qubits);
        for (std::size_t i = 0; i < gates.size(); i++) {
            // We need to handle 2 qubit noise separately
            if (gates[i]->get_gate_id() == GateName::DepolarizingNoise2Qubit) {
                assert(gates[i]->get_target_qubit_indices().size() == 2);
                // Use target qubit index 0
                for (int j = 0; j < gates[i]->get_target_qubit_indices().size(); j++) {
                    GateInfo g;
                    g.real_gate = GateName::DepolarizingNoise2Qubit;
                    int sample_final = (j == 0) ? (samples[i]%4) : (samples[i]/4);
                    if (sample_final == 1) {
                        g.sampled_gate_id = GateName::X;
                    } else if (sample_final == 2) {
                        g.sampled_gate_id = GateName::Y;
                    } else if (sample_final == 3) {
                        g.sampled_gate_id = GateName::Z;
                    } else {
                        g.sampled_gate_id = GateName::I;
                    }

                    g.qubit1 = gates[i]->get_target_qubit_indices()[j];
                    g.qubit2 = -1;
                    g.is_noisy = true;
                    if (g.sampled_gate_id != GateName::I) {
                        add_gate(g, g.qubit1, circ_info);
                    }
                }
                
            } else {
                GateInfo g{gates[i], samples[i]};
                int qubit_idx = -1;
                
                // Observe that if is_noisy is true, then qubit2 is definitively false!
                // This powerful assumption will ensure that we never exceed recursive depth.
                // This if we add a noisy gate in front of a noiseless gate, for instance the control qubit of a Cx gate
                // then, we need to add a new X Gate. 
                // First push the control qubit gate if present, then target
                if (g.sampled_gate_id != GateName::I) {
                    if (g.qubit2 != -1)     add_gate(g, g.qubit2, circ_info);   
                    if (g.qubit1 != -1)     add_gate(g, g.qubit1, circ_info);
                }

            }
        }
        serialized = serialize(circ_info);
    }

    CircuitInfo (CircuitInfo const& other) : samples(other.samples), serialized(other.serialized) {}
    CircuitInfo (CircuitInfo && other) : samples(other.samples), serialized(std::move(other.serialized)) {}

    CircuitInfo& operator= (CircuitInfo const& other) {
        samples = other.samples;
        serialized = other.serialized;
        return *this;
    }

    CircuitInfo& operator= (CircuitInfo&& other) {
        samples = other.samples;
        serialized = std::move(other.serialized);
        return *this;
    }

    std::string serialize(std::vector<std::deque<GateInfo>> const& circ_info) const {
        int str_size = 0;
        for (std::size_t i = 0; i < circ_info.size(); i++) {
            str_size += circ_info[i].size() * hashsize * sizeof(uint8_t);
        }
        std::string output(str_size, 0);
        std::size_t offset_idx = 0;
        for (std::deque<GateInfo> const& d : circ_info) {
            for (typename std::deque<GateInfo>::const_iterator it = d.cbegin(); it != d.cend(); it++) {
                GateInfo const& elt = *it;

                // If we have an I gate, skip it in the hash
                if (elt.sampled_gate_id != GateName::I) {
                    std::array<uint8_t, hashsize> arr = elt.serialize();
                    for (uint8_t val : arr) {
                        output[offset_idx++] = static_cast<char>(val);
                    }
                }
            }
        }
        return output;
    }

    std::string get_serialized_representation() const {
        return serialized;
    }
};

template <typename scalar_type>
struct CircuitInfoHash {
    std::size_t operator()(CircuitInfo<scalar_type> const& c) const {
        std::size_t hash = std::hash<std::string>{}(c.get_serialized_representation());
        return hash;
    }
};

/**
 * @brief Class to handle ER Commutation. 
 * This class is essentially a handler to perform a 
 * commutation reduction operation on an input realization
 * This class is a functor that is to be called which causes the reductions
 * We use a map of CircuitInfos, two CircuitInfos are equivalent if one can be 
 * converted to another using gate commutation. 
 */
template <typename scalar_type>
class CircuitCommuter{
    public:
        using map_format_t = typename std::unordered_map<CircuitInfo<scalar_type>, int, CircuitInfoHash<scalar_type>>;

        /**
         * @brief Constructor for circuit commuter
         * This does the reduction of gates into a form fit for comparison of commutation
         */
        CircuitCommuter(std::vector<std::unique_ptr<QuantumGate<scalar_type>>> const& gates, 
                std::map<std::vector<uint8_t>, int> const& realizations, 
                int const n_qubits, 
                int const n_threads = 1
            ) {
                
            if (n_threads <= 1) {
                intermediate_realizations = populate_realizations_impl(
                                                gates, 
                                                realizations.cbegin(),
                                                realizations.cend(),
                                                n_qubits
                                            );

            } else {
                // Divide up the realizations into multiple smaller maps. The constructor of CircuitInfo is the expensive function
                // Store a vector of futures
                std::vector<std::future<map_format_t>> results_accum (n_threads);

                // Calculate the task size and offload to worker tasks
                std::size_t task_size = realizations.size() / n_threads;
                std::map<std::vector<uint8_t>, int>::const_iterator itr_begin = realizations.cbegin();
                std::map<std::vector<uint8_t>, int>::const_iterator itr_end = std::next(itr_begin, task_size);

                for (std::size_t i = 0; i < n_threads; i++) {
                    // Pass crefs as arguments since they are readonly and we don't want to copy

                    results_accum[i] = (
                        std::async(
                            &CircuitCommuter::populate_realizations_impl, 
                            this, 
                            std::cref(gates), 
                            itr_begin,
                            itr_end, 
                            n_qubits
                        )
                    );

                    itr_begin = itr_end;
                    itr_end = std::next(itr_begin, task_size);
                }

                // Process the remainder in the current thread
                if (itr_begin != realizations.cend()) {
                    intermediate_realizations = populate_realizations_impl(
                                gates, 
                                itr_begin,
                                realizations.cend(),
                                n_qubits
                            );
                }

                // Reduction step!
                for (std::size_t i = 0; i < n_threads; i++) {
                    map_format_t temp_results = results_accum[i].get();
                    
                    // Reserve space upfront if possible to avoid repeated rehashing/growing
                    // intermediate_realizations.reserve(intermediate_realizations.size() + temp_results.size());
                    for (auto const& p : temp_results) {
                        auto itr = intermediate_realizations.find(p.first);
                        if (itr == intermediate_realizations.end()) {
                            intermediate_realizations.insert({p.first, p.second});
                        } else {
                            itr->second += p.second;
                        }
                    }
                }
            }
        }

        /**
         * @brief Call operator. 
         * 
         */
        std::map<std::vector<uint8_t>, int> operator()() const {
            std::map<std::vector<uint8_t>, int> final_realizations;
            for (auto p : intermediate_realizations) {
                final_realizations[p.first.get_samples()] = p.second; 
            }
            return final_realizations;     
        }

    private:
        map_format_t intermediate_realizations;

        map_format_t populate_realizations_impl(std::vector<std::unique_ptr<QuantumGate<scalar_type>>> const& gates, 
                                                std::map<std::vector<uint8_t>, int>::const_iterator const itr_begin,
                                                std::map<std::vector<uint8_t>, int>::const_iterator const itr_end,
                                                int const n_qubits) {
            map_format_t reduced;
            for (std::map<std::vector<uint8_t>, int>::const_iterator itr = itr_begin; itr != itr_end; itr++) {

                CircuitInfo<scalar_type> c {gates, itr->first, n_qubits};
                
                typename map_format_t::iterator i = reduced.find(c);
                
                if (i == reduced.end()) {
                    reduced.insert({std::move(c), itr->second});
                } else {
                    i->second += itr->second;
                }

            }
            return reduced;
        }
};

#endif // FAST_SIMULATOR_GATE_COMMUTATION_HDR