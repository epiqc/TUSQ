cmake_minimum_required(VERSION 3.20)
project(fast_simulator_benchmarks LANGUAGES CXX CUDA)

# Set default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Add optimization flags for nvcc
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -G")

include_directories(../include)

add_executable(
  benchmark_circuits
  benchmark_circuits.cpp
  ../src/helper.cpp
)

target_compile_options(benchmark_circuits PUBLIC -std=c++17)

target_link_libraries(
  benchmark_circuits
  cudart 
  custatevec
  cutensornet
)

add_executable(
  benchmark_commutation
  benchmark_commutation.cpp
  ../src/helper.cpp
)

target_compile_options(benchmark_commutation PUBLIC -std=c++17)

target_link_libraries(
  benchmark_commutation
  cudart 
  custatevec
  cutensornet
)

add_executable(
  benchmark_fidelity
  benchmark_fidelity.cpp
  ../src/helper.cpp
)

target_compile_options(benchmark_fidelity PUBLIC -std=c++17)

target_link_libraries(
  benchmark_fidelity
  cudart 
  custatevec
  cutensornet
)

add_executable(
  benchmark_expectation
  benchmark_expectation.cpp
  ../src/helper.cpp
)

target_compile_options(benchmark_expectation PUBLIC -std=c++17)

target_link_libraries(
  benchmark_expectation
  cudart
  custatevec
  cutensornet
)

add_executable(
  benchmark_tensornet
  benchmark_tensornet.cpp
  ../src/helper.cpp
)

target_compile_options(benchmark_tensornet PUBLIC -std=c++17)

target_link_libraries(
  benchmark_tensornet
  cudart
  custatevec
  cutensornet
)

add_executable(
  benchmark_distributed
  benchmark_distributed.cpp
  ../src/helper.cpp
)

target_compile_options(benchmark_distributed PUBLIC -std=c++17)

target_link_libraries(
  benchmark_distributed
  cudart
  custatevec
  cutensornet
)

# benchmark_data_qasm.cpp does not exist in the repo (never committed), so this
# target is disabled until it's added back.
# add_executable(
#   benchmark_data_qasm
#   benchmark_data_qasm.cpp
#   ../src/helper.cpp
#   ../src/qasm/qasm_parser.cpp
# )
#
# target_compile_options(benchmark_data_qasm PUBLIC -std=c++17)
#
# target_link_libraries(
#   benchmark_data_qasm
#   cudart
#   custatevec
#   cutensornet
# )