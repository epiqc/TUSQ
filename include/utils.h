// utils.h
#ifndef UTILS_H
#define UTILS_H

#include <cuda_runtime_api.h>   // cudaMalloc, cudaMemcpy, etc.
#include <cuComplex.h>          // cuDoubleComplex
#include <custatevec.h>         // custatevecApplyMatrix
#include <vector>
#include <string>

void weighted_random_sample(char *C, double *prob, int size, int n, char *result);
void verify_distribution(char *C, double *prob, char *result, int size, int n);
void print_distribution(char* result, int n);
void count_pairs(char* element1, char* element2, int size, int*counts);
void write_samples_to_file(std::vector<custatevecIndex_t> const& samples, std::string const& filename, int shots);
#endif // UTILS_H
