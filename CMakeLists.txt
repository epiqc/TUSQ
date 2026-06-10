cmake_minimum_required(VERSION 3.20)

# Default to custatevec, can override at configure time
set(COMPUTATION_BACKEND "custatevec" CACHE STRING
    "Choose computation backend: custatevec, cutensornet, or distributed_custatevec")
if(NOT COMPUTATION_BACKEND STREQUAL "custatevec" AND
   NOT COMPUTATION_BACKEND STREQUAL "cutensornet" AND
   NOT COMPUTATION_BACKEND STREQUAL "distributed_custatevec")
    message(FATAL_ERROR
        "Invalid COMPUTATION_BACKEND: ${COMPUTATION_BACKEND}. "
        "Must be 'custatevec', 'cutensornet', or 'distributed_custatevec'")
endif()

# Decide which macro to define
if(COMPUTATION_BACKEND STREQUAL "custatevec")
    set(BACKEND_MACRO "USE_CUSTATEVEC")
elseif(COMPUTATION_BACKEND STREQUAL "cutensornet")
    set(BACKEND_MACRO "USE_CUTENSORNET")
elseif(COMPUTATION_BACKEND STREQUAL "distributed_custatevec")
    set(BACKEND_MACRO "USE_DISTRIBUTED_CUSTATEVEC")
endif()

# This applies to all targets in this CMake directory and subdirectories
add_compile_definitions(${BACKEND_MACRO})

set(CMAKE_CXX_COMPILER nvcc)
project(fast_simulator LANGUAGES CXX CUDA)

# Set default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Add optimization flags for nvcc
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -G")

set(SOURCES ${SOURCES} src/helper.cpp src/qasm/qasm_parser.cpp)

# Resolve CUQUANTUM_DIR: cmake -DCUQUANTUM_DIR=..., env var CUQUANTUM_DIR, or $SCRATCH/cuquantum fallback
if(NOT DEFINED CUQUANTUM_DIR)
    if(DEFINED ENV{CUQUANTUM_DIR})
        set(CUQUANTUM_DIR "$ENV{CUQUANTUM_DIR}" CACHE PATH "Path to cuQuantum installation")
    elseif(DEFINED ENV{SCRATCH})
        set(CUQUANTUM_DIR "$ENV{SCRATCH}/cuquantum" CACHE PATH "Path to cuQuantum installation")
    endif()
endif()

# Resolve CUNIT_DIR: cmake -DCUNIT_DIR=..., env var CUNIT_DIR, or $SCRATCH/cunit fallback
if(NOT DEFINED CUNIT_DIR)
    if(DEFINED ENV{CUNIT_DIR})
        set(CUNIT_DIR "$ENV{CUNIT_DIR}" CACHE PATH "Path to CUnit installation")
    elseif(DEFINED ENV{SCRATCH})
        set(CUNIT_DIR "$ENV{SCRATCH}/cunit" CACHE PATH "Path to CUnit installation")
    endif()
endif()

if(DEFINED CUQUANTUM_DIR AND IS_DIRECTORY "${CUQUANTUM_DIR}")
    set(CMAKE_SKIP_RPATH ON)
    include_directories(${CUQUANTUM_DIR}/include)
    link_directories(${CUQUANTUM_DIR}/lib)
else()
    message(WARNING "cuQuantum not found. Set via -DCUQUANTUM_DIR=<path> or env var CUQUANTUM_DIR.")
endif()

if(DEFINED CUNIT_DIR AND IS_DIRECTORY "${CUNIT_DIR}")
    include_directories(${CUNIT_DIR}/include)
    link_directories(${CUNIT_DIR}/lib)
else()
    message(WARNING "CUnit not found. Set via -DCUNIT_DIR=<path> or env var CUNIT_DIR.")
endif()

# Example circuit target
add_executable(example_circuit examples/example_circuit.cpp ${SOURCES})

target_compile_options(example_circuit PUBLIC -std=c++17)

target_include_directories(example_circuit PUBLIC include)

target_link_libraries(example_circuit cudart custatevec cutensornet)

# Example circuit from qasm file target
add_executable(example_qasm examples/example_qasm_circuit.cpp ${SOURCES})

target_compile_options(example_qasm PUBLIC -std=c++17)

target_include_directories(example_qasm PUBLIC include)

target_link_libraries(example_qasm cudart custatevec cutensornet)

add_executable(statevec_sim src/simulator.cu src/utils.cu src/simulator_reference.cu src/helper.cpp)

target_include_directories(statevec_sim PUBLIC include)

target_link_libraries(statevec_sim cudart custatevec cutensornet)


add_executable(example_tensornet examples/example_tensornet.cpp ${SOURCES})

target_compile_options(example_tensornet PUBLIC -std=c++17)

target_include_directories(example_tensornet PUBLIC include)

target_link_libraries(example_tensornet cudart custatevec cutensornet)

# Distributed multi-GPU cuStatevec example
add_executable(example_distributed_statevec examples/example_distributed_statevec.cpp ${SOURCES})

target_compile_options(example_distributed_statevec PUBLIC -std=c++17)

target_include_directories(example_distributed_statevec PUBLIC include)

target_link_libraries(example_distributed_statevec cudart custatevec cutensornet)


add_subdirectory(tests)

add_subdirectory(benchmarks)

# CLI tool: tusq <circuit.qasm> [OPTIONS]
add_executable(tusq src/tusq.cpp ${SOURCES})
target_compile_options(tusq PUBLIC -std=c++17)
target_include_directories(tusq PUBLIC include)
target_link_libraries(tusq cudart custatevec cutensornet)
install(TARGETS tusq DESTINATION ${CMAKE_INSTALL_BINDIR})

# Install headers so users can do: cmake --install build --prefix /usr/local
include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tusq)