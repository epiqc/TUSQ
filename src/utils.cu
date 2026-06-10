// weighted_sampling.cpp
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <iostream>
#include <fstream>
#include <vector>

// Function to generate a weighted random sample
void weighted_random_sample(char *C, double *prob, int size, int n, char *result) {
    double *cumulative_prob = (double *)malloc(n * sizeof(double));
    cumulative_prob[0] = prob[0];
    
    for (int i = 1; i < n; i++) {
        cumulative_prob[i] = cumulative_prob[i - 1] + prob[i];
    }
    
    srand(time(NULL)+rand()+getpid());
    for (int i = 0; i < size; i++) {
        double r = (double)rand() / RAND_MAX;
        for (int j = 0; j < n; j++) {
            if (r < cumulative_prob[j]) {
                result[i] = C[j];
                break;
            }
        }
    }
    
    free(cumulative_prob);
}

// Function to verify if the results follow the probability distribution
void verify_distribution(char *C, double *prob, char *result, int size, int n) {
    int *counts = (int *)calloc(n, sizeof(int));
    
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < n; j++) {
            if (result[i] == C[j]) {
                counts[j]++;
                break;
            }
        }
    }
    
    printf("Observed Frequencies:\n");
    for (int i = 0; i < n; i++) {
        printf("%c: %.2f%% (Expected: %.2f%%)\n", C[i], (counts[i] / (double)size) * 100, prob[i] * 100);
    }
    
    free(counts);
}

// Function to print the sampled distribution
void print_distribution(char *result, int size) {
    printf("Sampled Results:\n");
    for (int i = 0; i < size; i++) {
        printf("%c ", result[i]);
    }
    printf("\n");
}

// Function to count occurrences of pairs and return as an array
void count_pairs(char *element1, char *element2, int size, int *counts) {
    memset(counts, 0, 4 * sizeof(int)); // Initialize counts to zero

    for (int i = 0; i < size; i++) {
        if (element1[i] == 'I' && element2[i] == 'I') counts[0]++; // II -> 0
        else if (element1[i] == 'I' && element2[i] == 'X') counts[1]++; // IX -> 01
        else if (element1[i] == 'X' && element2[i] == 'I') counts[2]++; // XI -> 10
        else if (element1[i] == 'X' && element2[i] == 'X') counts[3]++; // XX -> 11
    }
}

// Generalized function to count occurrences of n-element combinations
void count_combinations(char **elements, int num_elements, int size, int n, int *counts) {
    int total_combinations = 1 << n; // 2^n combinations
    memset(counts, 0, total_combinations * sizeof(int));
    
    for (int i = 0; i < size; i++) {
        int index = 0;
        for (int j = 0; j < n; j++) {
            if (elements[j][i] == 'X') {
                index |= (1 << (n - j - 1));
            }
        }
        counts[index]++;
    }
}

void write_samples_to_file(std::vector<custatevecIndex_t> const& samples, std::string const& filename, int shots) {
    std::ofstream outfile(filename);

    if (!outfile) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }

    for (int i = 0; i < shots; i++) { 
        outfile << samples[i] << "\n";  // Write each sample on a new line
    }

    outfile.close();
    std::cout << "Samples written to " << filename << " successfully.\n";
}