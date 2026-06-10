#ifndef FAST_SIMULATOR_QASM_PARSER_HDR
#define FAST_SIMULATOR_QASM_PARSER_HDR

#include <fstream>
#include <string>
#include <map>
#include <variant>
#include <functional>
#include <string_view>
#include <cstdint>
#include <unordered_map>
#include <tuple>
#include "helper.hpp"

class QASMParser{
    public:
        QASMParser(char const* const filename);

        std::vector<std::string> const& get_instructions();
        std::unordered_map<std::string, int> const& get_qregs();
        std::unordered_map<std::string, int> const& get_cregs();
        std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> const& get_gate_applications();

    private:
        std::ifstream input_file;
        std::string input_file_name;
        std::unordered_map<std::string, std::variant<int, float, double>> variables;
        void parse_line(std::string const& line);    
        std::vector<std::string_view> tokenize_line(std::string_view& line, char sep = ' ');
        void parse_tokens(std::vector<std::string_view> const& tokens, std::string_view const& line_ref);
        constexpr static inline char const* const qasm_fmt_error_msg = "QASM File of Incorrect format, should adhere to OpenQASM2 specification"; 
        uint8_t openqasm_version;
        std::unordered_map<std::string, int> qregs; // Quantum registers
        std::unordered_map<std::string, int> cregs; // Classical registers
        std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> gate_applications; // Gate info - tuple stores gate name, register name, target qubit indices, control qubit indices, params
        std::vector<std::string> instructions; // Instructions
};

#endif // FAST_SIMULATOR_QASM_PARSER_HDR