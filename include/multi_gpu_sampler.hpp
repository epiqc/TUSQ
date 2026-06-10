#include <cuda_runtime_api.h>
#include <cuComplex.h>
#include <custatevec.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>

class MultiGPUQuantumSampler {
public:
    MultiGPUQuantumSampler(
        int nQubits,
        int nSubSvs,
        int* deviceList,
        int maxShots
    ) : nQubits(nQubits),
        nSubSvs(nSubSvs),
        nMaxShots(maxShots),
        devices(deviceList, deviceList + nSubSvs)
    {
        int deviceCount;
        cudaError_t err = cudaGetDeviceCount(&deviceCount);
        if (err != cudaSuccess) {
            throw std::runtime_error("Failed to get CUDA device count: " + std::string(cudaGetErrorString(err)));
        }

        if (nSubSvs > deviceCount) {
            throw std::invalid_argument("nSubSvs exceeds available CUDA devices");
        }
    }

    void sample(
        cuDoubleComplex* qstate,
        custatevecIndex_t* bitStrings
    ) {
        int32_t bitStringLen = nQubits;
        int nLocalBits = nQubits - static_cast<int>(log2(nSubSvs));

        // Allocate cuStateVec resources
        std::vector<custatevecHandle_t> handles(nSubSvs);
        std::vector<custatevecSamplerDescriptor_t> samplers(nSubSvs, nullptr);
        std::vector<size_t> extraWorkspaceSizeInBytes(nSubSvs, 0);
        std::vector<void*> extraWorkspace(nSubSvs, nullptr);

        // Bit ordering
        std::vector<int32_t> bitOrdering(nQubits);
        for (int i = 0; i < nQubits; ++i) {
            bitOrdering[i] = i;
        }

        // Full state vector copied to GPU
        cuDoubleComplex* s_sv;
        cudaMalloc(&s_sv, (1ULL << nQubits) * sizeof(cuDoubleComplex));
        cudaMemcpy(s_sv, qstate, (1ULL << nQubits) * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice);

        // Divide state vector across GPUs
        std::vector<cuDoubleComplex*> d_sv(nSubSvs, nullptr);
        divideStateVector(s_sv, d_sv.data(), nQubits, nSubSvs);

        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            cudaSetDevice(devices[iSv]);
            custatevecCreate(&handles[iSv]);

            custatevecSamplerCreate(
                handles[iSv], d_sv[iSv], CUDA_C_64F, nLocalBits, &samplers[iSv], nMaxShots,
                &extraWorkspaceSizeInBytes[iSv]);

            if (extraWorkspaceSizeInBytes[iSv] > 0) {
                cudaMalloc(&extraWorkspace[iSv], extraWorkspaceSizeInBytes[iSv]);
            }

            custatevecSamplerPreprocess(
                handles[iSv], samplers[iSv], extraWorkspace[iSv], extraWorkspaceSizeInBytes[iSv]);
        }

        // Compute norms
        std::vector<double> subNorms(nSubSvs);
        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            cudaSetDevice(devices[iSv]);
            custatevecSamplerGetSquaredNorm(handles[iSv], samplers[iSv], &subNorms[iSv]);
        }

        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            cudaSetDevice(devices[iSv]);
            cudaDeviceSynchronize();
        }

        // Compute cumulative norm array
        std::vector<double> cumulativeArray(nSubSvs + 1, 0.0);
        for (int i = 0; i < nSubSvs; ++i) {
            cumulativeArray[i + 1] = cumulativeArray[i] + subNorms[i];
        }
        double norm = cumulativeArray[nSubSvs];

        // Apply offset mapping
        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            cudaSetDevice(devices[iSv]);
            custatevecSamplerApplySubSVOffset(
                handles[iSv], samplers[iSv], iSv, nSubSvs, cumulativeArray[iSv], norm);
        }

        // Generate random numbers
        std::vector<double> randnums(nMaxShots);
        srand(time(NULL));
        for (int i = 0; i < nMaxShots; ++i) {
            randnums[i] = static_cast<double>(rand()) / RAND_MAX;
        }

        // Distribute shots among GPUs
        std::vector<int> shotOffsets(nSubSvs + 1, 0);
        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            auto pos = std::lower_bound(randnums.begin(), randnums.end(),
                cumulativeArray[iSv + 1] / norm);

            if (iSv == nSubSvs - 1) {
                pos = randnums.end();
            }

            shotOffsets[iSv + 1] = pos - randnums.begin();
        }

        // Sampling
        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            int shotOffset = shotOffsets[iSv];
            int nSubShots = shotOffsets[iSv + 1] - shotOffsets[iSv];
            if (nSubShots > 0) {
                cudaSetDevice(devices[iSv]);
                custatevecSamplerSample(
                    handles[iSv], samplers[iSv], &bitStrings[shotOffset],
                    bitOrdering.data(), bitStringLen,
                    &randnums[shotOffset], nSubShots,
                    CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER);
            }
        }

        // Cleanup
        cudaFree(s_sv);
        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            cudaSetDevice(devices[iSv]);
            custatevecSamplerDestroy(samplers[iSv]);
        }
    }

private:
    void divideStateVector(cuDoubleComplex* s_sv, cuDoubleComplex** m_dSv, int nQubits, int nSubSvs) {
        size_t totalElements = 1ULL << nQubits;
        size_t elementsPerSubSv = totalElements / nSubSvs;
        size_t remainingElements = totalElements % nSubSvs;

        for (int iSv = 0; iSv < nSubSvs; ++iSv) {
            cudaSetDevice(devices[iSv]);
            size_t startIndex = iSv * elementsPerSubSv;
            size_t subSvLength = elementsPerSubSv + (iSv < remainingElements ? 1 : 0);

            cudaMalloc(&m_dSv[iSv], subSvLength * sizeof(cuDoubleComplex));
            cudaMemcpy(
                m_dSv[iSv],
                s_sv + startIndex,
                subSvLength * sizeof(cuDoubleComplex),
                cudaMemcpyHostToDevice);
        }
    }

    // Class member variables
    int nQubits;
    int nSubSvs;
    int nMaxShots;
    std::vector<int> devices;
    custatevecHandle_t* handles;
};
