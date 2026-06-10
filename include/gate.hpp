#ifndef FAST_SIMULATOR_GATE_HDR
#define FAST_SIMULATOR_GATE_HDR

#ifdef USE_CUSTATEVEC
    #include "gate/csvgate.hpp"
    template <typename T>
    using QuantumGate = CSVQuantumGate<T>;

#elif defined(USE_CUTENSORNET)
    #include "gate/ctngate.hpp"
    template <typename T>
    using QuantumGate = CTNQuantumGate<T>;

#elif defined(USE_DISTRIBUTED_CUSTATEVEC)
    #include "gate/dist_csvgate.hpp"
    template <typename T>
    using QuantumGate = DistCSVQuantumGate<T>;
#endif 
/**
 * @brief Imaginary constant for complex numbers.
 */
template <typename scalartype>
constexpr std::complex<scalartype> iota = std::complex<scalartype>(0.0, 1.0);

/**
 * @brief Pi divided by 4 constant.
 */
template <typename scalartype>
constexpr scalartype sc_pi_4 = static_cast<scalartype> (M_PI_4);

/**
 * @brief Inverse square root of 2.
 */
static constexpr double inv_sqrt_2 = (1 / M_SQRT2);


template <typename scalar_type>
void print_matrix(const QuantumGate<scalar_type>& matrix, int num_rows, int num_cols) {
    std::cout << "Quantum Matrix:\n";
    for (int i = 0; i < num_rows; ++i) {
        for (int j = 0; j < num_cols; ++j) {
            scalar_type val = matrix[i * num_cols + j];
            std::cout << "{ " << cuCreal(val) << ", " << cuCimag(val) << " } ";
        }
        std::cout << std::endl;
    }
}

/**
 * @brief Identity (I) gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class IGate : public QuantumGate<scalar_type> {
public: 
    IGate(std::vector<int32_t> const& control_qubit_indices = {}, 
        std::vector<int32_t> const& target_qubit_indices = {}, 
        std::vector<double> const& params = {},
        std::vector<double> const prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
        this->gate_id = static_cast<uint8_t>(GateName::I);
        this->set_matrix({{1., 0.}, {0.0, 0.}, {0.0, 0.0}, {1., 0.}});
    }
};

/**
 * @brief Pauli-X (NOT) gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class XGate : public QuantumGate<scalar_type> {
public: 
	XGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
        if (params.empty()) {
            this->gate_id = static_cast<uint8_t>(GateName::X);
            this->set_matrix({{0., 0.}, {1.0, 0.}, {1.0, 0.0}, {0., 0.}});
        } else {
            this->gate_id = static_cast<uint8_t>(GateName::X);
            double theta = params[0];
            scalar_type cos_half_theta = make_cuDoubleComplex(cos(theta / 2), 0);
            scalar_type i_sin_half_theta = make_cuDoubleComplex(0, -sin(theta / 2));
            this->set_matrix({
                cos_half_theta, i_sin_half_theta,
                i_sin_half_theta, cos_half_theta
            });
        }
	}
};

/**
* @brief Pauli-Y gate implementation.
*/
template <typename scalar_type = cuDoubleComplex>
class YGate : public QuantumGate<scalar_type> {
public:
	YGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
            if (params.empty()) {
                this->gate_id = static_cast<uint8_t>(GateName::Y);
                this->set_matrix({{0., 0.}, {0.0, -1.0}, {0.0, 1.0}, {0., 0.}});
        } else {
            this->gate_id = static_cast<uint8_t>(GateName::Y);
            double theta = params[0];
            scalar_type cos_half_theta = make_cuDoubleComplex(cos(theta / 2), 0);
            scalar_type sin_half_theta = make_cuDoubleComplex(sin(theta / 2), 0);
            scalar_type neg_sin_half_theta = make_cuDoubleComplex(-1*sin(theta / 2), 0);
            this->set_matrix({
                cos_half_theta, neg_sin_half_theta,
                sin_half_theta, cos_half_theta
            });
        }
	}
};

/**
 * @brief Pauli-Z gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class ZGate : public QuantumGate<scalar_type> {
public: 
	ZGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
            if (params.empty()) {
            this->gate_id = static_cast<uint8_t>(GateName::Z);
            this->set_matrix({{1., 0.}, {0.0, 0.}, {0.0, 0.0}, {-1., 0.}});
        } else {
            this->gate_id = static_cast<uint8_t>(GateName::Z);
            double theta = params[0];
            scalar_type exp_neg_half_theta = make_cuDoubleComplex(cos(-theta / 2), sin(-theta / 2));
            scalar_type exp_pos_half_theta = make_cuDoubleComplex(cos(theta / 2), sin(theta / 2));

            this->set_matrix({
                exp_neg_half_theta, make_cuDoubleComplex(0, 0),
                make_cuDoubleComplex(0, 0), exp_pos_half_theta
            }); 
        }
	}
};


/**
 * @brief RZZ gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class CxGate : public QuantumGate<scalar_type> {
public: 
    CxGate(std::vector<int32_t> const& control_qubit_indices = {}, 
       std::vector<int32_t> const& target_qubit_indices = {}, 
       std::vector<double> const& params = {},
       std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {

        this->gate_id = static_cast<uint8_t>(GateName::Cx);
        double theta = 0.0;
        if (target_qubit_indices.size() == 2) {
            assert(control_qubit_indices.size() == 0);
            this->control_qubit_indices.push_back(this->target_qubit_indices[1]);
            this->target_qubit_indices.erase(this->target_qubit_indices.begin() + 1);
        } else if (target_qubit_indices.size() == 1) {
            assert(control_qubit_indices.size() == 1);
        } else {
            throw std::runtime_error("Incorrect configuration provided!");
        }

        if (params.empty()) {
            // this->gate_id = static_cast<uint8_t>(GateName::X);
            this->set_matrix({{0., 0.}, {1.0, 0.}, {1.0, 0.0}, {0., 0.}});
        } else {
            // this->gate_id = static_cast<uint8_t>(GateName::X);
            double theta = params[0];
            scalar_type cos_half_theta = make_cuDoubleComplex(cos(theta / 2), 0);
            scalar_type i_sin_half_theta = make_cuDoubleComplex(0, -sin(theta / 2));

            this->set_matrix({
                cos_half_theta, i_sin_half_theta,
                i_sin_half_theta, cos_half_theta
            }); 
        }
    }
};

/**
 * @brief RZZ gate implementation.
 */
 template <typename scalar_type = cuDoubleComplex>
 class RzzGate : public QuantumGate<scalar_type> {
 public: 
     RzzGate(std::vector<int32_t> const& control_qubit_indices = {}, 
        std::vector<int32_t> const& target_qubit_indices = {}, 
        std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
            this->gate_id = static_cast<uint8_t>(GateName::Rzz);
            double theta = 0.0;
            if (!params.empty()) {
                theta = params[0];
            }
            scalar_type exp_neg_half_theta = make_cuDoubleComplex(cos(-theta / 2), sin(-theta / 2));
            scalar_type exp_pos_half_theta = make_cuDoubleComplex(cos(theta / 2), sin(theta / 2));

            this->set_matrix({
                exp_neg_half_theta, make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0),
                make_cuDoubleComplex(0, 0), exp_pos_half_theta, make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0),
                make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0), exp_pos_half_theta, make_cuDoubleComplex(0, 0),
                make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0), exp_neg_half_theta,
            }); 
     }
};

/**
 * @brief Controlled RZ Gate implementation
 */
template <typename scalar_type = cuDoubleComplex>
class CRzGate : public QuantumGate<scalar_type> {
public: 
	CRzGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
        
        if (target_qubit_indices.size() == 2) {
            assert(control_qubit_indices.size() == 0);
            this->control_qubit_indices.push_back(this->target_qubit_indices[1]);
            this->target_qubit_indices.erase(this->target_qubit_indices.begin() + 1);
        } else if (target_qubit_indices.size() == 1) {
            assert(control_qubit_indices.size() == 1);
        } else {
            throw std::runtime_error("Incorrect configuration provided!");
        }

        
        if (params.empty()) {
            this->gate_id = static_cast<uint8_t>(GateName::Z);
            this->set_matrix({{1., 0.}, {0.0, 0.}, {0.0, 0.0}, {-1., 0.}});
        } else {
            this->gate_id = static_cast<uint8_t>(GateName::Z);
            double theta = params[0];
            scalar_type exp_neg_half_theta = make_cuDoubleComplex(cos(-theta / 2), sin(-theta / 2));
            scalar_type exp_pos_half_theta = make_cuDoubleComplex(cos(theta / 2), sin(theta / 2));

            // Controlled Rz matrix (2x2)
            this->set_matrix({
                exp_neg_half_theta, make_cuDoubleComplex(0.0, 0.0),
                make_cuDoubleComplex(0.0, 0.0), exp_pos_half_theta
            });        
        }
	}
};

/**
 * @brief Hadamard (H) gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class HGate : public QuantumGate<scalar_type> {
public: 
	HGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
		this->gate_id = static_cast<uint8_t>(GateName::H);
		this->set_matrix({{inv_sqrt_2, 0.0}, {inv_sqrt_2, 0.0}, {inv_sqrt_2, 0.0}, {-inv_sqrt_2, 0.0}});
	}
};

/**
 * @brief SX (√X) gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class SxGate : public QuantumGate<scalar_type> {
public: 
	SxGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
		this->gate_id = static_cast<uint8_t>(GateName::Sx);
        const double inv_2 = 1.0 / 2.0;
        this->set_matrix({
            make_cuDoubleComplex(inv_2, inv_2), make_cuDoubleComplex(inv_2, -inv_2),
            make_cuDoubleComplex(inv_2, -inv_2), make_cuDoubleComplex(inv_2, inv_2)
        });
	}
};

/**
 * @brief Rk_phi gate implementation 
 */
template <typename scalar_type = cuDoubleComplex>
class RkGate : public QuantumGate<scalar_type> {
public:
    RkGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
		this->gate_id = static_cast<uint8_t>(GateName::Rk);
        assert(params.size() == 1);
        double pow_k = static_cast<double>(1 << static_cast<int>(params[0]));
        
        scalar_type exp_k = make_cuDoubleComplex(cos(2 * M_PI / (pow_k)), sin(2 * M_PI / (pow_k)));


        this->set_matrix({
            make_cuDoubleComplex(1.0f, 0.0f), make_cuDoubleComplex(0.0f, 0.0f),
            make_cuDoubleComplex(0.0f, 0.0f), exp_k
        });
	}
};

/**
 * @brief MZ gate implementation.
 */
template <typename scalar_type = cuDoubleComplex>
class MzGate : public QuantumGate<scalar_type> {
public: 
    MzGate(std::vector<int32_t> const& control_qubit_indices = {}, 
		std::vector<int32_t> const& target_qubit_indices = {}, 
		std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params, prob) {
		this->gate_id = static_cast<uint8_t>(GateName::Mz);
	}
};

#endif // FAST_SIMULATOR_GATE_HDR