#include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>        // cuDoubleComplex
#include <custatevec.h>       // custatevecApplyMatrix
#include <stdio.h>            // printf
#include <stdlib.h> 
#include "simulator_reference.h"
#include <cassert>

int main(void){
    const int nIndexBits = 2;
    
    cuDoubleComplex initial_state[] = {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
                              {0.0, 0.0}};
    std::map<std::vector<uint8_t>, int> realizations; // Unusued parameter, only for compatibility
    custatevecHandle_t handle;
    custatevecCreate(&handle);

    // printMatrix(initial_state, nIndexBits);
    generate_bell_state(initial_state, nIndexBits, handle);
    
    int maxShots = 100;
    custatevecIndex_t *bitStrings = (custatevecIndex_t *)malloc(maxShots * sizeof(custatevecIndex_t));
    if (bitStrings == NULL) {
        fprintf(stderr, "Failed to allocate memory for bit strings\n");
        return;
    }

    double *randnums = (double *)malloc(maxShots * sizeof(double));
    if (randnums == NULL) {
        fprintf(stderr, "Failed to allocate memory for random numbers\n");
        return;
    }

    srand(time(NULL));
    for (int i = 0; i < maxShots; i++) {
        randnums[i] = (double)rand() / RAND_MAX;
    }

    sample_without_noise(initial_state, nIndexBits, maxShots, bitStrings, handle, randnums);
    printBitstrings(bitStrings, maxShots);

    sample_with_noise(initial_state, nIndexBits, maxShots, bitStrings, handle, randnums, realizations);
    printBitstrings(bitStrings, maxShots);

    // deallocation
    free(bitStrings);

    custatevecDestroy(handle);
    
    return EXIT_SUCCESS;
}