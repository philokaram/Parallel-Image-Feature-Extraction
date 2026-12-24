#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#define FEATURES 7
#define THREADS 256

__constant__ double gray_coeff[3];

__global__ void extract_features_kernel(cudaTextureObject_t image_texture, int width, int height,double *partial_sums)
{
    __shared__ double sR[THREADS];
    __shared__ double sG[THREADS];
    __shared__ double sB[THREADS];
    __shared__ double sGray[THREADS];
    __shared__ double sGray2[THREADS];

    int tid = threadIdx.x;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = width * height;

    double R = 0.0;
    double G = 0.0;
    double B = 0.0;
    double gray = 0.0;

    if (idx < total)
    {
        int pixel = idx * 3;

        R = (double)tex1Dfetch<unsigned char>(image_texture, pixel);
        G = (double)tex1Dfetch<unsigned char>(image_texture, pixel + 1);
        B = (double)tex1Dfetch<unsigned char>(image_texture, pixel + 2);

        gray = gray_coeff[0] * R + gray_coeff[1] * G + gray_coeff[2] * B;
    }

    sR[tid] = R;
    sG[tid] = G;
    sB[tid] = B;
    sGray[tid] = gray;
    sGray2[tid] = gray * gray;

    __syncthreads();


    for (int stride = THREADS / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            sR[tid] += sR[tid + stride];
            sG[tid] += sG[tid + stride];
            sB[tid] += sB[tid + stride];
            sGray[tid] += sGray[tid + stride];
            sGray2[tid] += sGray2[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        int offset = blockIdx.x * 5;
        partial_sums[offset] = sR[0];
        partial_sums[offset + 1] = sG[0];
        partial_sums[offset + 2] = sB[0];
        partial_sums[offset + 3] = sGray[0];
        partial_sums[offset + 4] = sGray2[0];
    }
}

// ========================================
// CUDA FEATURE EXTRACTION
// TEXTURE + CONSTANT + SHARED + GLOBAL
// ========================================

int extract_features_cuda(unsigned char **image, int width, int height, double features[FEATURES])
{
    size_t total = 0;
    size_t image_size = 0;
    size_t partial_size = 0;

    unsigned char *h_image = NULL;
    double *h_partial = NULL;

    unsigned char *d_image = NULL;
    double *d_partial = NULL;

    cudaTextureObject_t image_texture = 0;

    cudaDeviceProp prop = {};
    int device = 0;

    int blocks = 0;

    double h_coeff[3] = {0.299, 0.587, 0.114};

    cudaResourceDesc resource_desc = {};
    cudaTextureDesc texture_desc = {};

    double sums[5] = {0, 0, 0, 0, 0};

    double pixels = 0;
    double variance = 0;

    total = (size_t)width * height;

    image_size = total * 3;

    // ====================================
    // FLATTEN IMAGE
    // ====================================

    h_image = (unsigned char *)malloc(image_size);

    for (int y = 0; y < height; y++)
    {
        memcpy(h_image + (size_t)y * width * 3, image[y],(size_t)width * 3 );
    }

    // ====================================
    // CUDA CONFIGURATION
    // ====================================

    blocks = (int)((total + THREADS - 1) / THREADS);

    partial_size = (size_t)blocks * 5 * sizeof(double);

    h_partial =(double *)malloc(partial_size);

    cudaGetDevice(&device);
    cudaGetDeviceProperties(&prop, device);

    if (image_size > prop.maxTexture1DLinear)
    {
        printf("Image exceeds maximum texture size!\n");
        return 0;
    }

    cudaMalloc((void **)&d_image, image_size);
    cudaMalloc((void **)&d_partial, partial_size);

    cudaMemcpy(d_image, h_image, image_size, cudaMemcpyHostToDevice);

    cudaMemcpyToSymbol(gray_coeff, h_coeff, 3 * sizeof(double));

    // ====================================
    // CREATE TEXTURE OBJECT
    // ====================================

    resource_desc.resType = cudaResourceTypeLinear;
    resource_desc.res.linear.devPtr = d_image;
    resource_desc.res.linear.desc = cudaCreateChannelDesc<unsigned char>();
    resource_desc.res.linear.sizeInBytes = image_size;
    texture_desc.readMode = cudaReadModeElementType;
    texture_desc.normalizedCoords = 0;
    texture_desc.filterMode = cudaFilterModePoint;
    texture_desc.addressMode[0] = cudaAddressModeClamp;

    cudaCreateTextureObject(&image_texture, &resource_desc, &texture_desc, NULL );

    // ====================================
    // LAUNCH CUDA KERNEL
    // ====================================

    extract_features_kernel<<<blocks, THREADS>>>(image_texture, width, height, d_partial);

    cudaDeviceSynchronize();

    // ====================================
    // COPY RESULTS TO CPU
    // ====================================

    cudaMemcpy(h_partial, d_partial, partial_size, cudaMemcpyDeviceToHost );

    // ====================================
    // CPU REDUCTION
    // ====================================

    for (int i = 0; i < blocks; i++)
    {
        for (int j = 0; j < 5; j++)
        {
            sums[j] += h_partial[i * 5 + j];
        }
    }

    // ====================================
    // CALCULATE FEATURES
    // ====================================

    pixels = (double)total;

    features[0] = width;
    features[1] = height;

    features[2] = sums[0] / pixels;
    features[3] = sums[1] / pixels;
    features[4] = sums[2] / pixels;

    features[5] = sums[3] / pixels;

    variance = sums[4] / pixels - features[5] * features[5];

    if (variance < 0)  variance = 0;

    features[6] = sqrt(variance);

    cudaDestroyTextureObject(image_texture);

    cudaFree(d_image);
    cudaFree(d_partial);

    free(h_image);
    free(h_partial);

    return 1;

}