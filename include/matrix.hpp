#ifndef FAST_SIMULATOR_MATRIX_HDR
#define FAST_SIMULATOR_MATRIX_HDR

#ifdef EIGEN_MATRIX_BACKEND
    // #include <Eigen/Dense>

    // template <typename scalartype>
    // using QuantumMatrix = Eigen::Matrix<scalartype, Eigen::Dynamic, Eigen::Dynamic>;
#else
    #include <vector>
    #include <complex>
    #include <cassert>

    template <typename scalartype>
    using QuantumMatrix = std::vector<scalartype>;

#endif //EIGEN_MATRIX_BACKEND

#endif // FAST_SIMULATOR_MATRIX_HDR