/*
 * Copyright (c) 2021-2023, NVIDIA CORPORATION & AFFILIATES.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef FAST_SIMULATOR_HELPER_HDR
#define FAST_SIMULATOR_HELPER_HDR
#include <cmath>
#include <complex>
#include <stdexcept>
#include <map>
#include <vector>

#ifdef __NVCC__

    #include <cuda_runtime_api.h>   // cudaMalloc, cudaMemcpy, etc.
    #include <cuComplex.h>          // cuDoubleComplex
    #include <custatevec.h>         // custatevecApplyMatrix
    #include <cuda_runtime.h>  // Or any other necessary includes
    #include <cutensornet.h>


    #define HANDLE_ERROR(x)                                                        \
    {   const auto err = x;                                                        \
        if (err != CUSTATEVEC_STATUS_SUCCESS ) {                                   \
            fprintf(stderr,"Error: %s:%s in file %s::%s, in line %d\n",            \
                custatevecGetErrorName(err),                                       \
                custatevecGetErrorString(err),                                     \
                __FILE__, __FUNCTION__, __LINE__);                                 \
            std::terminate();                                                      \
            }                                                                      \
    };
    

    #define HANDLE_CUDA_ERROR(x)                                                   \
    {   const auto err = x;                                                        \
        if (err != cudaSuccess ) {                                                 \
            fprintf(stderr,"Error: %s:%s in file %s::%s, in line %d\n",            \
                cudaGetErrorName(err),                                             \
                cudaGetErrorString(err),                                           \
                __FILE__, __FUNCTION__, __LINE__);                                 \
            std::terminate();                                                      \
            }                                                                      \
    };

    #define HANDLE_CUTN_ERROR(x) \
    {   const auto err = x;                                                        \
        if (err != CUTENSORNET_STATUS_SUCCESS) {                                   \
            fprintf(stderr,"Error: %s in file %s::%s, in line %d\n",               \
                cutensornetGetErrorString(err),                                    \
                __FILE__, __FUNCTION__, __LINE__);                                 \
            std::terminate();                                                      \
            }                                                                      \
    };

    bool almost_equal(cuDoubleComplex x, cuDoubleComplex y);
#else
    using custatevecIndex_t = int64_t;
    using custatevecHandle_t = void*;
    using cudaError_t = int;
    using custatevecStatus_t = int;
#endif // __NVCC__

bool almost_equal(double x, double y);

/**  
 * @brief Enumeration of supported CUDA-Q operations
 */
enum class GateName : uint8_t {
    I                       = 1,
    X                       = 2,
    Y                       = 3,
    Z                       = 4,
    H                       = 5,
    S                       = 6,
    Sdg                     = 7,
    Tdg                     = 8,
    T                       = 9,
    Cx                      = 10,
    Rzz                     = 11, 
    Sx                      = 12,
    Rk                      = 13,
    U1                      = 14,
    U2                      = 15,
    U3                      = 16,
    PhasedRx                = 17,
    BitFlipNoise            = 18,
    DepolarizingNoise       = 19,
    DepolarizingNoise2Qubit = 20,
    Mz                      = 21,
    CRz                     = 22,
    RandomGate              = 23,
    PaddingGate             = 24    // Add padding so we can get the number of gates in this class
};

// Function to convert GateName enum to a string
std::string gate_name_to_string(GateName gate);

// Overload the << operator for the enum class
std::ostream& operator<<(std::ostream& os, GateName gate);

/**
 * @brief Overload operator << to print a vector of uint8_t values as integers.
 * @param os Output stream to modify.
 * @param v Vector of uint8_t values.
 * @return The modified output stream.
 */
std::ostream& operator<< (std::ostream& os, std::vector<uint8_t> const &v);

#ifdef __NVCC__
    std::map<custatevecIndex_t, std::size_t> get_distribution(std::vector<custatevecIndex_t> const& dist);
    std::ostream& operator<< (std::ostream& os, std::map<custatevecIndex_t, std::size_t> const& distrib);
    void print_memory_footprint();
#endif //__NVCC__

#endif // FAST_SIMULATOR_HELPER_HDR
