#ifndef FAST_SIMULATOR_NOISE_MODEL_HDR
#define FAST_SIMULATOR_NOISE_MODEL_HDR

#include <utility>
#include <memory>
#include <vector>
#include <iostream>
#include <random> 

#include "gate.hpp"
#include "statevec.hpp"

/**
 * @brief Class representing a bit-flip noise model.
 * This class implements a qubit flip with a given probability.
 * The noise is applied conditionally based on a sampled realization.
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class BitFlipNoise : public QuantumGate<scalar_type>{
    public:
    /**
     * @brief Constructs a bit-flip noise gate.
     * @param control_qubit_indices Indices of control qubits.
     * @param target_qubit_indices Indices of target qubits.
     * @param params Parameters for noise.
     * @param prob Probability distribution for noise application.
     */
    BitFlipNoise(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params) {
		this->gate_id = static_cast<uint8_t>(GateName::BitFlipNoise);
		this->matrix = {{0., 0.}, {1.0, 0.}, {1.0, 0.0}, {0., 0.}};
        if (prob.size() == 1) { 
            double p = prob[0];
            this->probability = {1 - p, p};
        } else if (prob.size() == 2) {
            this->probability = prob;
        } else {
            throw std::runtime_error("Incorrect probabilities provided for depolarizing noise");
        }
	}

    /**
     * @brief Applies the bit-flip noise to a state vector.
     * If the sampled index is 0, no noise is applied.
     * @param vec The state vector.
     * @param sample Sample index for noise application (default: 0).
     * @return CUDA state vector application status.
     */
    custatevecStatus_t apply_gate(StateVector<scalar_type>& vec, int32_t sample = 0, bool apply_inverse = false) const override {
        // Sample idx 0 corresponds to the probability of no noise being applied 
        if (sample > 0) { 
            return this->apply_gate_impl(vec, apply_inverse);
        } else {
            return CUSTATEVEC_STATUS_SUCCESS;
        }
    }

    /**
     * @brief Initializes the bit-flip noise gate.
     * Sets the number of possible realizations based on the provided probability distribution.
     * @param vec The state vector (used to determine the number of noise realizations).
     */
    void init_gate(StateVector<scalar_type> const& vec) override {
        this->possibilities = this->probability.size();
        return;
    }

    // Function to return the gate matrix
    const std::vector<scalar_type>& get_matrix(int32_t sample_idx) const override {
        if (sample_idx > 0) {
            return this->matrix;
        } else {
            return i_matrix;
        }
    }

    private:
        static inline QuantumMatrix<scalar_type> const i_matrix = {{1., 0.}, {0.0, 0.}, {0.0, 0.0}, {1., 0.}};
};

/**
 * @brief Class representing a depolarizing noise model.
 * This class implements the depolarizing noise. This noise is applied as an I gate, X gate, Y gate or Z gate probabilistically
 * The probabilities are input from the user
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class DepolarizingNoise : public QuantumGate<scalar_type>{
    public:
    /**
     * @brief Constructs a bit-flip noise gate.
     * @param control_qubit_indices Indices of control qubits.
     * @param target_qubit_indices Indices of target qubits.
     * @param params Parameters for noise.
     * @param prob Probability distribution for noise application. If this is a singleton, then it is the probability of noise appearing.
     */
    DepolarizingNoise(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params),
            x_gate(control_qubit_indices, target_qubit_indices, params, prob),
            y_gate(control_qubit_indices, target_qubit_indices, params, prob),
            z_gate(control_qubit_indices, target_qubit_indices, params, prob) {
		
        this->gate_id = static_cast<uint8_t>(GateName::DepolarizingNoise);
		this->matrix = {{1.0, 0.}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.}};
        // We have the parameter p
        // The outcomes stored will be I,X,Y,Z
        if (prob.size() == 1) { 
            double p = prob[0];
            this->probability = {1 - p, p/3, p/3, p/3};
        } else if (prob.size() == 4) {
            this->probability = prob;
        } else {
            throw std::runtime_error("Incorrect probabilities provided for depolarizing noise");
        }
	}

    /**
     * @brief Applies the bit-flip noise to a state vector.
     * If the sampled index is 0, no noise is applied.
     * @param vec The state vector.
     * @param sample Sample index for noise application (default: 0).
     * @return CUDA state vector application status.
     */
    custatevecStatus_t apply_gate(StateVector<scalar_type>& vec, int32_t sample = 0, bool apply_inverse = false) const override {
        // Sample idx 0 corresponds to the probability of no noise being applied 
        // We could either apply the I gate, or not modify the statevector, saving on computation
        if (sample == 1) { 
            return x_gate.apply_gate(vec, apply_inverse);
        } else if (sample == 2) {
            return y_gate.apply_gate(vec, apply_inverse);
        } else if (sample == 3) {
            return z_gate.apply_gate(vec, apply_inverse);
        } else {
            return CUSTATEVEC_STATUS_SUCCESS;
        }
    }

    /**
     * @brief Initializes the depolarizing noise gate.
     * Sets the number of possible realizations based on the provided probability distribution.
     * @param vec The state vector (used to determine the number of noise realizations).
     */
    void init_gate(StateVector<scalar_type> const& vec) override {
        this->possibilities = this->probability.size();
        return;
    }

    // Function to return the gate matrix
    const std::vector<scalar_type>& get_matrix(int32_t sample_idx) const override {
        if (sample_idx == 1) {
            return x_gate.get_matrix();
        } else if (sample_idx == 2) {
            return y_gate.get_matrix();
        } else if (sample_idx == 3) {
            return z_gate.get_matrix();
        } else {
            return i_matrix;
        }
    }
    

    private:
        XGate<scalar_type> x_gate;
        YGate<scalar_type> y_gate;
        ZGate<scalar_type> z_gate;
        static inline QuantumMatrix<scalar_type> const i_matrix = {{1., 0.}, {0.0, 0.}, {0.0, 0.0}, {1., 0.}};

};


/**
 * @brief Class representing a 2-Qubit depolarizing noise model.
 * This class implements the 2-qubit depolarizing noise. This noise is applied as an I gate, X gate, Y gate or Z gate probabilistically
 * The noise is applied on both qubits, but can one of 16 samples. 
 * We need to sample from the joint distribution, so we make a separate class rather than dealing with them
 * independently (because we can't)
 * The probabilities are input from the user
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class DepolarizingNoise2Qubit : public QuantumGate<scalar_type>{
    public:
    /**
     * @brief Constructs a bit-flip noise gate.
     * @param control_qubit_indices Indices of control qubits.
     * @param target_qubit_indices Indices of target qubits.
     * @param params Parameters for noise.
     * @param prob Probability distribution for noise application.
     */
    DepolarizingNoise2Qubit(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params),
            x_gate0(control_qubit_indices, {target_qubit_indices[0]}, params, prob),
            y_gate0(control_qubit_indices, {target_qubit_indices[0]}, params, prob),
            z_gate0(control_qubit_indices, {target_qubit_indices[0]}, params, prob),
            x_gate1(control_qubit_indices, {target_qubit_indices[1]}, params, prob),
            y_gate1(control_qubit_indices, {target_qubit_indices[1]}, params, prob),
            z_gate1(control_qubit_indices, {target_qubit_indices[1]}, params, prob) {
		
        this->gate_id = static_cast<uint8_t>(GateName::DepolarizingNoise2Qubit);
		this->matrix = {{1.0, 0.}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.}};
        // We have the parameter p
        // The outcomes stored will be I,X,Y,Z
        if (prob.size() == 1) { 
            double p = prob[0];
            this->probability = {1 - p, p/15, p/15, p/15,
                                  p/15, p/15, p/15, p/15,
                                  p/15, p/15, p/15, p/15,
                                  p/15, p/15, p/15, p/15};
        } else if (prob.size() == 16) {
            this->probability = prob;
        } else {
            throw std::runtime_error("Incorrect probabilities provided for depolarizing noise");
        }
	}

    /**
     * @brief Applies the bit-flip noise to a state vector.
     * If the sampled index is 0, no noise is applied.
     * @param vec The state vector.
     * @param sample Sample index for noise application (default: 0).
     * @return CUDA state vector application status.
     */
    custatevecStatus_t apply_gate(StateVector<scalar_type>& vec, int32_t sample = 0, bool apply_inverse = false) const override {
        // Sample idx 0 corresponds to the probability of no noise being applied 
        // We could either apply the I gate, or not modify the statevector, saving on computation
        if (sample%4 == 1) { 
            return x_gate0.apply_gate(vec, apply_inverse);
        } else if (sample%4 == 2) {
            return y_gate0.apply_gate(vec, apply_inverse);
        } else if (sample%4 == 3) {
            return z_gate0.apply_gate(vec, apply_inverse);
        }

        if (sample/4 == 1) { 
            return x_gate1.apply_gate(vec, apply_inverse);
        } else if (sample/4 == 2) {
            return y_gate1.apply_gate(vec, apply_inverse);
        } else if (sample/4 == 3) {
            return z_gate1.apply_gate(vec, apply_inverse);
        }

        return CUSTATEVEC_STATUS_SUCCESS;
    }

    /**
     * @brief Initializes the depolarizing noise gate.
     * Sets the number of possible realizations based on the provided probability distribution.
     * @param vec The state vector (used to determine the number of noise realizations).
     */
    void init_gate(StateVector<scalar_type> const& vec) override {
        this->possibilities = this->probability.size();
        return;
    }
    private:
        XGate<scalar_type> x_gate0;
        YGate<scalar_type> y_gate0;
        ZGate<scalar_type> z_gate0;

        XGate<scalar_type> x_gate1;
        YGate<scalar_type> y_gate1;
        ZGate<scalar_type> z_gate1;
};

/**
 * @brief Random gate implementation, for debugging purposes.
 */
template <typename scalar_type = cuDoubleComplex>
class RandomGate : public QuantumGate<scalar_type> {
public: 
    RandomGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
		
        this->gate_id = static_cast<uint8_t>(GateName::RandomGate);
        std::random_device rd;  // Seed
        std::mt19937 gen(rd()); // Mersenne Twister RNG
        std::uniform_real_distribution<double> dist(0.0f, 1.0f);

        if constexpr (std::is_same_v<scalar_type, cuDoubleComplex>) {
            this->matrix = std::vector<scalar_type> (target_qubit_indices.size() * target_qubit_indices.size(), {dist(gen), dist(gen)});
        }

        if (prob.size() == 1) { 
            double p = prob[0];
            this->probability = {1 - p, p/15, p/15, p/15,
                                  p/15, p/15, p/15, p/15,
                                  p/15, p/15, p/15, p/15,
                                  p/15, p/15, p/15, p/15};
        } else if (prob.size() == 16) {
            this->probability = prob;
        } else {
            throw std::runtime_error("Incorrect probabilities provided for depolarizing noise");
        }
    }

    /**
     * @brief Initializes the Random gate.
     * Sets the number of possible realizations based on the provided probability distribution.
     * @param vec The state vector (used to determine the number of noise realizations).
     */
    void init_gate(StateVector<scalar_type> const& vec) override {
        this->possibilities = this->probability.size();
        return;
    }
};

#endif // FAST_SIMULATOR_NOISE_MODEL_HDR