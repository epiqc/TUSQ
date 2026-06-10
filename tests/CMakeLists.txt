cmake_minimum_required(VERSION 3.20)
project(fast_simulator_test LANGUAGES CXX CUDA)
set(CMAKE_CXX_COMPILER nvcc)

# Set default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Add optimization flags for nvcc
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -G")

include_directories(../include)

# Executable for Noiseless
add_executable(
  test_noiseless
  test_noiseless.cpp
  ../src/helper.cpp
  ../src/simulator_reference.cu 
  ../src/utils.cu
)

target_compile_options(test_noiseless PUBLIC -std=c++17)

target_link_libraries(
  test_noiseless
  cunit
  cudart 
  custatevec
  cutensornet
)

# Executable for Sampling Test
add_executable(
  test_sampling
  test_sampling.cpp
  ../src/helper.cpp
  ../src/simulator_reference.cu 
  ../src/utils.cu
)

target_compile_options(test_sampling PUBLIC -std=c++17)

target_link_libraries(
  test_sampling
  cunit
  cudart 
  custatevec
  cutensornet
)

# Executable for Noisy Test
add_executable(
  test_noisy
  test_noisy.cpp
  ../src/helper.cpp
  ../src/simulator_reference.cu 
  ../src/utils.cu
)

target_compile_options(test_noisy PUBLIC -std=c++17)

target_link_libraries(
  test_noisy
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_qasm_parser 
  test_qasm_parser.cpp 
  ../src/helper.cpp
  ../src/qasm/qasm_parser.cpp 
)

target_compile_options(test_qasm_parser PUBLIC -std=c++17)

target_link_libraries(
  test_qasm_parser
  cunit
)

add_executable(
  test_gates
  test_gates.cpp 
)

target_compile_options(test_gates PUBLIC -std=c++17)

target_link_libraries(
  test_gates
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_benchmarking
  test_benchmarking.cpp 
  ../src/helper.cpp
)

target_compile_options(test_benchmarking PUBLIC -std=c++17)

target_link_libraries(
  test_benchmarking
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_parallelism
  test_parallelism.cpp 
  ../src/helper.cpp
)

target_compile_options(test_parallelism PUBLIC -std=c++17)

target_link_libraries(
  test_parallelism
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_gate_commutation
  test_gate_commutation.cpp 
  ../src/helper.cpp
)

target_compile_options(test_gate_commutation PUBLIC -std=c++17)

target_link_libraries(
  test_gate_commutation
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_smart_sampling
  test_smart_sampling.cpp 
  ../src/helper.cpp
)

target_compile_options(test_smart_sampling PUBLIC -std=c++17)

target_link_libraries(
  test_smart_sampling
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_trie
  test_trie.cpp 
  ../src/helper.cpp
)

target_compile_options(test_trie PUBLIC -std=c++17)

target_link_libraries(
  test_trie
  cunit
)

add_executable(
  test_backtracking_circuit
  test_backtracking_circuit.cpp 
  ../src/helper.cpp
)

target_compile_options(test_backtracking_circuit PUBLIC -std=c++17)

target_link_libraries(
  test_backtracking_circuit
  cunit
  cudart 
  custatevec
  cutensornet
)

add_executable(
  test_statevector_fixtures
  test_statevector_fixtures.cpp
  ../src/helper.cpp
)

target_compile_options(test_statevector_fixtures PUBLIC -std=c++17)

target_compile_definitions(test_statevector_fixtures PRIVATE
  FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

target_link_libraries(
  test_statevector_fixtures
  cunit
  cudart
  custatevec
  cutensornet
)

add_custom_target(run_test_all
  # QASM Parser Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run QASM Parser tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_qasm_parser 
  COMMAND test_qasm_parser || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all noiseless tests!"  

  # Noiseless Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all noiseless tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_noiseless 
  COMMAND test_noiseless || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all noiseless tests!"  

  # Sampling Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all sampling tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_sampling
  COMMAND test_sampling || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all sampling tests!"

  # Noisy Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all noisy tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_noisy 
  COMMAND test_noisy || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all noisy tests!"

  # Gate Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all gate tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_gates 
  COMMAND test_gates || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all gate tests!"

  # Benchmarking Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all Benchmarking tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_benchmarking 
  COMMAND test_benchmarking || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Benchmarking tests!"  

  # Parallelism Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all Parallelism tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_parallelism 
  COMMAND test_parallelism || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Parallelism tests!"  

  # Gate Commutation Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all Gate Commutation tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_gate_commutation 
  COMMAND test_gate_commutation || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Gate Commutation tests!"

  # Smart Sampling Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all Smart Sampling  tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_smart_sampling 
  COMMAND test_smart_sampling || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Smart Sampling tests!"

  # Trie Tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all Trie  tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_trie 
  COMMAND test_trie || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Trie tests!"

  # Backtracking Circuit tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run all Backtracking Circuit tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_backtracking_circuit
  COMMAND test_backtracking_circuit || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Backtracking Circuit tests!"

  # Statevector Fixture tests
  COMMAND ${CMAKE_COMMAND} -E echo "Build and run Statevector Fixture tests..."
  COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_statevector_fixtures
  COMMAND test_statevector_fixtures || (echo "Test Failed" && exit 1)
  COMMAND ${CMAKE_COMMAND} -E echo "Ran all Statevector Fixture tests!"
)