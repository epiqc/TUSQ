#include "helper.hpp"
#include <map>
#include <vector>
#include <iostream>

static std::size_t constexpr BYTES_TO_MB = 1024 * 1024;

bool almost_equal(cuDoubleComplex x, cuDoubleComplex y) {
    const double eps = 1.0e-5;
    const cuDoubleComplex diff = cuCsub(x, y);
    return (cuCabs(diff) < eps);
}

bool almost_equal(double x, double y) {
    const double eps = 1.0e-5;
    const double diff = x - y;
    return (abs(diff) < eps);
}

// Function to convert GateName enum to a string
std::string gate_name_to_string(GateName gate) {
    static const std::map<GateName, std::string> gate_map = {
        {GateName::X, "X"},
        {GateName::Y, "Y"},
        {GateName::Z, "Z"},
        {GateName::H, "H"},
        {GateName::S, "Sx"},
        // {GateName::T, "T"},
        // {GateName::SWAP, "SWAP"},
        {GateName::I, "I"},
        {GateName::Cx, "Cx"},
        {GateName::BitFlipNoise, "BitFlipNoise"},
        {GateName::DepolarizingNoise, "DepolarizingNoise"},
        {GateName::DepolarizingNoise2Qubit, "DepolarizingNoise2Qubit"}
    };

    auto it = gate_map.find(gate);
    return (it != gate_map.end()) ? it->second : "INVALID_GATE";
}

// Overload the << operator for the enum class
std::ostream& operator<<(std::ostream& os, GateName gate) {
    os << gate_name_to_string(gate);
    return os;
}

/**
 * @brief Overload operator << to print a vector of uint8_t values as integers.
 * @param os Output stream to modify.
 * @param v Vector of uint8_t values.
 * @return The modified output stream.
 */
std::ostream& operator<< (std::ostream& os, std::vector<uint8_t> const &v) {
    os << "[";
    for (uint8_t const& val : v) {
        // We need to static cast to a different type, so that it doesn't print this as a char
        os << static_cast<uint32_t>(val) << " ";
    }
    os << "]";
    return os;
}

#ifdef __NVCC__
    std::map<custatevecIndex_t, std::size_t> get_distribution(std::vector<custatevecIndex_t> const& dist) {
        std::map<custatevecIndex_t, std::size_t> elts;
        for (std::size_t i = 0; i < dist.size(); i++) {
            if (elts.find(dist[i]) == elts.end()) {
                elts[dist[i]] = 1;
            } else {
                elts[dist[i]] += 1;
            }
        }
        return elts;
    }

    void print_memory_footprint() {
        size_t totalMem, freeMem;
        cudaMemGetInfo(&freeMem, &totalMem);
        std::size_t usedMem = totalMem - freeMem;
    
        std::cerr << "Total memory: " << static_cast<float>(totalMem)/(BYTES_TO_MB) << " MiB\n";
        std::cerr << "Used memory: " << static_cast<float>(usedMem)/(BYTES_TO_MB) << " MiB\n";
        std::cerr << "Free memory: " << static_cast<float>(freeMem)/(BYTES_TO_MB) << " MiB\n";
    }
#endif //__NVCC__
