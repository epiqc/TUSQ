#include "simulator_reference.h"
#include "utils.h"
#include <exception>
#include <stdexcept>
#include <cassert>

// Function to print the state vector
// This function takes a pointer to a state vector `h_sv` and the number of qubits `nQubits`
void printMatrix(cuDoubleComplex *h_sv, int nQubits) {
    int nSvSize = 1 << nQubits;
    printf("State vector:\n");
    for (int i = 0; i < nSvSize; i++) {
        printf("[%d] Real: %.2f, Imag: %.2f\n", i, cuCreal(h_sv[i]), cuCimag(h_sv[i]));
    }
}

// Function to print sampled bit strings
// This function takes an array of sampled bit strings (`bitStrings`) and the number of samples (`shots`).
void printBitstrings(custatevecIndex_t *bitStrings, int shots) {
    printf("Sampled bit strings: [");
    for (int i = 0; i < shots; i++) { // Loop through all sampled bit strings
        printf("%lld", (long long)bitStrings[i]); // Print each bit string as a decimal value
        if (i < shots - 1) {
            printf(", "); // Add a comma separator except after the last value
        }
    }
    printf("]\n");
}

// Function to express state vector as basis states (e.g., 00, 01, 10, 11)
void express_state_vector_as_basis(int num_qubits, cuDoubleComplex* state_vector) {
    int num_states = 1 << num_qubits;  // 2^num_qubits states
    printf("State Vector Representation:\n");
    
    for (int i = 0; i < num_states; i++) {
        if (fabs(cuCreal(state_vector[i])) > 1e-6 || fabs(cuCimag(state_vector[i])) > 1e-6) { // Ignore zero amplitudes
            printf("| ");
            for (int j = num_qubits - 1; j >= 0; j--) {
                printf("%d", (i >> j) & 1);
            }
            printf(" ⟩: (%.2f + %.2fi)\n", cuCreal(state_vector[i]), cuCimag(state_vector[i]));
        }
    }
}

void add_single_qubit_xgate(cuDoubleComplex *qstate, int targeti, int nQubits, custatevecHandle_t handle){
    const int nSvSize = (1 << nQubits);
    cuDoubleComplex xgate[] = {{0.0, 0.0}, {1.0, 0.0},
                                {1.0, 0.0}, {0.0, 0.0}}; 
    
    int nTargets = 1;
    int nControls = 0;
    const int adjoint = 0; 
    int *targets = (int *)malloc(sizeof(int) * nQubits);

    targets[0] = {targeti};

    cuDoubleComplex *d_sv;
    cudaMalloc((void**)&d_sv, nSvSize * sizeof(cuDoubleComplex));
    cudaMemcpy(d_sv, qstate, nSvSize*sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);

    void* extraWorkspace = nullptr;
    size_t extraWorkspaceSizeInBytes = 0;

    // applying h gate
    custatevecApplyMatrixGetWorkspaceSize(
        handle, CUDA_C_64F, nQubits, xgate, CUDA_C_64F,
        CUSTATEVEC_MATRIX_LAYOUT_ROW, adjoint, nTargets, nControls,
        CUSTATEVEC_COMPUTE_64F, &extraWorkspaceSizeInBytes);
    
    if(extraWorkspaceSizeInBytes > 0){
        cudaMalloc(&extraWorkspace, extraWorkspaceSizeInBytes);
    }

    custatevecApplyMatrix(
        handle, d_sv, CUDA_C_64F, nQubits, xgate, CUDA_C_64F,
        CUSTATEVEC_MATRIX_LAYOUT_ROW, adjoint, targets, nTargets, {}, 
        nullptr, 0, CUSTATEVEC_COMPUTE_64F, extraWorkspace,
        extraWorkspaceSizeInBytes);

    cudaMemcpy(qstate, d_sv, nSvSize*sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);

    // deallocation
    cudaFree(d_sv);
    if (extraWorkspaceSizeInBytes)
       cudaFree(extraWorkspace);
                            
}

// Function to generate a Bell state
// This function modifies a given quantum state `qstate` to represent a Bell state (|00> + |11>) / sqrt(2)
// for a 2-qubit system. It assumes `qstate` is already allocated and accessible on the device.
// Arguments:
// - qstate: Pointer to the quantum state vector on the device
// - nQubits: Number of qubits in the quantum system
// - handle: cuStateVec handle for managing operations
void generate_bell_state(cuDoubleComplex *qstate, int nQubits, custatevecHandle_t handle){
    const int nSvSize = (1 << nQubits);
    cuDoubleComplex hgate[] = {{0.707, 0}, {0.707, 0}, {0.707, 0}, {-0.707, 0}};
    cuDoubleComplex xgate[] = {{0.0, 0.0}, {1.0, 0.0},
                                {1.0, 0.0}, {0.0, 0.0}};
    
    int nTargets = 1;
    int nControls = 0;
    const int adjoint = 0; 
    int *targets = (int *)malloc(sizeof(int) * nQubits);

    targets[0] = {1};

    cuDoubleComplex *d_sv;
    cudaMalloc((void**)&d_sv, nSvSize * sizeof(cuDoubleComplex));
    cudaMemcpy(d_sv, qstate, nSvSize*sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);

    void* extraWorkspace = nullptr;
    size_t extraWorkspaceSizeInBytes = 0;

    // applying h gate
    custatevecApplyMatrixGetWorkspaceSize(
        handle, CUDA_C_64F, nQubits, hgate, CUDA_C_64F,
        CUSTATEVEC_MATRIX_LAYOUT_ROW, adjoint, nTargets, nControls,
        CUSTATEVEC_COMPUTE_64F, &extraWorkspaceSizeInBytes);

    if(extraWorkspaceSizeInBytes > 0){
        cudaMalloc(&extraWorkspace, extraWorkspaceSizeInBytes);
    }

    custatevecApplyMatrix(
        handle, d_sv, CUDA_C_64F, nQubits, hgate, CUDA_C_64F,
        CUSTATEVEC_MATRIX_LAYOUT_ROW, adjoint, targets, nTargets, {}, 
        nullptr, 0, CUSTATEVEC_COMPUTE_64F, extraWorkspace,
        extraWorkspaceSizeInBytes);

    cudaMemcpy(qstate, d_sv, nSvSize*sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    
    // applying cx gate
    nTargets = 1;
    nControls = 1;

    int *controls = (int *)malloc(sizeof(int) * nQubits);
    controls[0] = {1};
    targets[0] = {0};

    custatevecApplyMatrixGetWorkspaceSize(
        handle, CUDA_C_64F, nQubits, xgate, CUDA_C_64F,
        CUSTATEVEC_MATRIX_LAYOUT_ROW, adjoint, nTargets, nControls,
        CUSTATEVEC_COMPUTE_64F, &extraWorkspaceSizeInBytes);
    if(extraWorkspaceSizeInBytes > 0){
        cudaMalloc(&extraWorkspace, extraWorkspaceSizeInBytes);
    }

    custatevecApplyMatrix(
        handle, d_sv, CUDA_C_64F, nQubits, xgate, CUDA_C_64F,
        CUSTATEVEC_MATRIX_LAYOUT_ROW, adjoint, targets, nTargets, controls, 
        nullptr, nControls, CUSTATEVEC_COMPUTE_64F, extraWorkspace,
        extraWorkspaceSizeInBytes);

    cudaMemcpy(qstate, d_sv, nSvSize*sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);

    // deallocation
    cudaFree(d_sv);
    if (extraWorkspaceSizeInBytes)
       cudaFree(extraWorkspace);
}

int sample_realization(int sample, double* probability, int prob_size) {
    double cumulative_prob = 0.0f;
    for (int prob_idx = 0; prob_idx < prob_size; prob_idx++) {
        double p = probability[prob_idx];
        cumulative_prob += p;
        if (sample < cumulative_prob * static_cast<double>(RAND_MAX)) {
            return prob_idx;
        }
    }
    throw std::overflow_error("Probabilities do not add up to 1!");
}

/** Function to sample bitflip noise at the end of the quantum circuit */
void add_measurement_noise_bell_state(int num_shots, int* counts, int counts_size, int n_qubits) {
    double probs[] = {0.9, 0.1}; // Probability of getting I = 0.9, probability of getting X on a qubit = 0.1
    for (int i = 0; i < counts_size; i++) {
        counts[i] = 0;
    }
    for (int s = 0; s < num_shots; s++){
        int sample_idx = 0;
        for (int q = 0; q < n_qubits; q++) {
            sample_idx = (sample_idx) | (sample_realization(rand(), probs, sizeof(probs) / sizeof(probs[0])) << q*(n_qubits-1));
        }
        counts[sample_idx] += 1;
    }
    return;
}

void add_measurment_noise(int num_shots, int* counts){
    int n = 2;
    char *C = (char *)malloc(n * sizeof(char));
    double *prob = (double *)malloc(n * sizeof(double));
    
    // srand(time(NULL));
    C[0] = 'X'; C[1] = 'I';
    prob[0] = 0.1; prob[1] = 0.9;
    
    int size = num_shots; // Larger sample size for verification
    char *result1 = (char *)malloc(size * sizeof(char));
    char *result2 = (char *)malloc(size * sizeof(char));
    
    weighted_random_sample(C, prob, size, n, result1);
    weighted_random_sample(C, prob, size, n, result2);

    printf("Result1");
    print_distribution(result1, size);

    printf("Result2");
    print_distribution(result2, size);
    // verify_distribution(C, prob, result, size, n);
    // print_distribution(result, size);
    // int counts[4];
    count_pairs(result1, result2, size, counts);
    printf("Pair Counts:\n");
    printf("II (00): %d\n", counts[0]);
    printf("IX (01): %d\n", counts[1]);
    printf("XI (10): %d\n", counts[2]);
    printf("XX (11): %d\n", counts[3]);

    free(C);
    free(prob);
    free(result1);
    free(result2);
}


void sample_with_noise(cuDoubleComplex *qstate, int nQubits, int maxShots, custatevecIndex_t *bitStrings, custatevecHandle_t handle, double* randnums, std::map<std::vector<uint8_t>, int>& realizations){
    int num_possibilities = 1 << nQubits;
    int* counts = (int *)malloc(num_possibilities*sizeof(int));
    // add_measurment_noise(maxShots, counts);
    add_measurement_noise_bell_state(maxShots, counts, num_possibilities, nQubits);
    int total_samples = 0;
    for (int i = 0; i < num_possibilities; i++) {
        total_samples += counts[i];  // Calculate total number of samples
        if (counts[i] != 0) {
            // The gate ID modulus is 1 and we have 2 deterministic gates. We skip those and look at the other outcomes
            // We store the gate IDs in reverse order so that the evaluation is lexicographic
            // std::cout << "Generated {0,0," << static_cast<uint32_t>((i & 1) > 0) << "," << static_cast<uint32_t>((i & 2) > 0) << "} with counts " << counts[i] << " at index " << i << "\n";
            realizations[{0, 0, static_cast<uint8_t>(i & 1) > 0, static_cast<uint8_t>(i & 2) > 0}] = counts[i];
        }
    }

    // Allocate bitStrings to store all samples
    custatevecIndex_t *bitStringsAll = (custatevecIndex_t *)malloc(total_samples * sizeof(custatevecIndex_t));
    int offset = 0;  // Track the position in bitStringsAll

    for(int i = 0; i< num_possibilities; i++){
        if (counts[i] > 0) {
            custatevecIndex_t *bitStringsi = (custatevecIndex_t *)malloc(counts[i] * sizeof(custatevecIndex_t));
            if(i == 0){
                sample_without_noise(qstate, nQubits, counts[i], bitStringsi, handle, randnums);
            } else {
                cuDoubleComplex* temp_state = (cuDoubleComplex*) malloc(sizeof (cuDoubleComplex) * (1 << nQubits));
                assert (temp_state != nullptr);
                memcpy(temp_state, qstate, sizeof (cuDoubleComplex) * (1 << nQubits));    
                
                if (i == 1){
                    add_single_qubit_xgate(temp_state, 0, nQubits, handle);
                } else if (i == 2){
                    add_single_qubit_xgate(temp_state, 1, nQubits, handle);
                } else {
                    add_single_qubit_xgate(temp_state, 0, nQubits, handle);
                    add_single_qubit_xgate(temp_state, 1, nQubits, handle);
                }

                sample_without_noise(temp_state, nQubits, counts[i], bitStringsi, handle, randnums);
    
                cudaFree(temp_state);
            }
            // Copy sampled bitStrings into bitStringsAll
            memcpy(bitStringsAll + offset, bitStringsi, counts[i] * sizeof(custatevecIndex_t));
            offset += counts[i];
    
            // Free memory allocated for bitStringsi
            free(bitStringsi);    
        }
    }
    // Copy final results to `bitStrings`
    memcpy(bitStrings, bitStringsAll, total_samples * sizeof(custatevecIndex_t));

    // Free allocated memory
    free(bitStringsAll);
    free(counts);
}

// Function to sample from a quantum state without noise
// This function samples bit strings from a given initial quantum state vector
// without applying any noise to the system.
// Arguments:
// - qstate: Pointer to the initial state vector on the device
// - nQubits: Number of qubits in the quantum system
// - maxShots: Number of samples to generate
// - handle: cuStateVec handle for managing operations
void sample_without_noise(cuDoubleComplex *qstate, int nQubits, int maxShots, custatevecIndex_t *bitStrings , custatevecHandle_t handle, double* randnums){
    void* extraWorkspace = nullptr;
    int32_t bitOrdering[] = {0, 1};
    size_t extraWorkspaceSizeInBytes = 0;
    custatevecSamplerDescriptor_t sampler;

    cuDoubleComplex *s_sv;
    cudaMalloc((void **)&s_sv, (1 << nQubits) * sizeof(cuDoubleComplex));
    cudaMemcpy(s_sv, qstate, (1 << nQubits) * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);

    custatevecSamplerCreate(
        handle, s_sv, CUDA_C_64F, nQubits, &sampler, maxShots,
        &extraWorkspaceSizeInBytes);

    if(extraWorkspaceSizeInBytes > 0){
        cudaMalloc(&extraWorkspace, extraWorkspaceSizeInBytes);
    }

    custatevecSamplerPreprocess(
        handle, sampler, extraWorkspace, extraWorkspaceSizeInBytes);

    // sample bit strings
    custatevecSamplerSample(
        handle, sampler, bitStrings, bitOrdering, nQubits, randnums, maxShots,
        CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER);

    // deallocation
    custatevecSamplerDestroy(sampler);
    cudaFree(s_sv);
    if (extraWorkspaceSizeInBytes)
       cudaFree(extraWorkspace);
}