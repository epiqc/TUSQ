#ifndef FAST_SIMULATOR_REFERENCE_HDR
#define FAST_SIMULATOR_REFERENCE_HDR
#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <stdio.h>            // printf
#include <stdlib.h> 
#include <ctime>
#include <exception>
#include <map>
#include <vector>
#include <cstdint>
#include "simulator_reference.h"

void sample_without_noise(cuDoubleComplex *qstate, int nQubits, int maxShots, custatevecIndex_t *bitStrings , custatevecHandle_t handle, double* randnums);

void printMatrix(cuDoubleComplex *h_sv, int nQubits);

void printBitstrings(custatevecIndex_t *bitStrings, int shots);

void express_state_vector_as_basis(int num_qubits, cuDoubleComplex* state_vector);

void add_single_qubit_xgate(cuDoubleComplex *qstate, int targeti, int nQubits, custatevecHandle_t handle);

void generate_bell_state(cuDoubleComplex *qstate, int nQubits, custatevecHandle_t handle);

int sample_realization(int sample, double* probability, int prob_size);

void add_measurement_noise_bell_state(int num_shots, int* counts, int counts_size, int n_qubits);

void add_measurment_noise(int num_shots, int* counts);

void sample_with_noise(cuDoubleComplex *qstate, int nQubits, int maxShots, custatevecIndex_t *bitStrings, custatevecHandle_t handle, double* randnums, std::map<std::vector<uint8_t>, int>& realizations);

void sample_without_noise(cuDoubleComplex *qstate, int nQubits, int maxShots, custatevecIndex_t *bitStrings , custatevecHandle_t handle, double* randnums);

#endif // FAST_SIMULATOR_REFERENCE_HDR
