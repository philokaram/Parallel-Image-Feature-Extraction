// nvcc -O2 -arch=sm_60 all.cu -o all  -lm
// ./all ../../images dataset.csv
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#include <cuda_runtime.h>

#define FEATURES 7
#define THREADS 256

__constant__ double gray_coeff[3];


// ========================================
// CHECK IMAGE EXTENSION
// ========================================

int is_image(const char *filename)
{
    int len = strlen(filename);

    if (len < 4) return 0;

    return strcasecmp(filename + len - 4, ".bmp") == 0;
}


// ========================================
// COUNT IMAGES IN FOLDER
// ========================================

int count_images(char *folder)
{
    DIR *dir = opendir(folder);

    struct dirent *entry;
    int count = 0;

    while ((entry = readdir(dir)) != NULL)
    {
        if (is_image(entry->d_name))
            count++;
    }

    closedir(dir);

    return count;
}


// ========================================
// LOAD ONE BMP IMAGE
// ========================================

int load_image(char *filename, unsigned char ***image, int *width, int *height)
{
    FILE *fp = fopen(filename, "rb");

    if (!fp)
        return 0;
   
    // Read the BMP header
    unsigned char header[54];

    if (fread(header, 1, 54, fp) != 54)
    {
        fclose(fp);
        return 0;
    }

    // Check BMP signature
    if (header[0] != 'B' || header[1] != 'M')
    {
        fclose(fp);
        return 0;
    }

    int32_t w, h;
    uint16_t bits;
    uint32_t offset, compression;

    memcpy(&w, &header[18], 4);
    memcpy(&h, &header[22], 4);
    memcpy(&bits, &header[28], 2);
    memcpy(&offset, &header[10], 4);
    memcpy(&compression, &header[30], 4);

    // Check image format
    if (bits != 24 || compression != 0 || w <= 0 || h == 0 || h == INT32_MIN)
    {
        fclose(fp);
        return 0;
    }

    int top_down = (h < 0);

    *width = w;
    *height = top_down ? -h : h;

    // Allocate image rows
    *image = (unsigned char **) malloc(*height * sizeof(unsigned char *));

    if (!*image)
    {
        fclose(fp);
        return 0;
    }

    for (int i = 0; i < *height; i++)
    {
        (*image)[i] = (unsigned char *) malloc((size_t)*width * 3);

        if (!(*image)[i])
        {
            for (int j = 0; j < i; j++)
                free((*image)[j]);

            free(*image);
            fclose(fp);
            return 0;
        }
    }

    int row_size = (*width * 3 + 3) & ~3;

    unsigned char *row = (unsigned char *) malloc(row_size);

    if (!row)
    {
        for (int i = 0; i < *height; i++)
            free((*image)[i]);

        free(*image);
        fclose(fp);
        return 0;
    }

    fseek(fp, offset, SEEK_SET);

    for (int y = 0; y < *height; y++)
    {
        if (fread(row, 1, row_size, fp) != row_size)
        {
            free(row);

            for (int i = 0; i < *height; i++)
                free((*image)[i]);

            free(*image);
            fclose(fp);
            return 0;
        }

        int actual_y = top_down ? y : (*height - 1 - y);

        for (int x = 0; x < *width; x++)
        {
            (*image)[actual_y][x * 3] = row[x * 3 + 2];
            (*image)[actual_y][x * 3 + 1] = row[x * 3 + 1];
            (*image)[actual_y][x * 3 + 2] = row[x * 3];
        }
    }

    free(row);
    fclose(fp);

    return 1;
}


// ========================================
// CUDA KERNEL
// TEXTURE + CONSTANT + SHARED + GLOBAL
// ========================================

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

    return 0;
}

// ==================
// Free image memory
// ==================

void free_image(unsigned char **image, int height)
{
    for (int i = 0; i < height; i++) 
        free(image[i]);

    free(image);
}


// ============================
// Save features in CSV file
// ============================

void save_csv(const char *filename, double *all_features, int count)
{
    FILE *fp = fopen(filename, "w");

    // CSV header
    fprintf(fp,"Width,Height,Mean_R,Mean_G,Mean_B,Mean_Gray,Std_Gray\n");

    for (int i = 0; i < count; i++)
    {
        for (int j = 0; j < FEATURES; j++)
        {
            fprintf(fp, "%.4f,", all_features[i * FEATURES + j]);
        }

        fprintf(fp, "\n");
    }

    fclose(fp);

    printf("\nFeatures saved successfully in %s\n", filename);
}



// ========================================
// MAIN
// ========================================

int main(int argc, char *argv[])
{
    if (argc < 2 || argc > 3)
    {
        printf("Usage: %s <folder_path> [output.csv]\n", argv[0]);
        return 1;
    }

    char *folder = argv[1];

    const char *csv_file = (argc == 3) ? argv[2] : "features.csv";


    // ====================================
    // STEP 1: READ IMAGES
    // ====================================

    printf("\nSTEP 1: Reading images...\n");

    int capacity = count_images(folder);

    if (capacity == 0)
    {
        printf("No BMP images found!\n");
        return 1;
    }

    // Allocate arrays
    unsigned char ***images = (unsigned char ***)calloc(capacity, sizeof(unsigned char **));

    int *widths = (int *)malloc(capacity * sizeof(int));

    int *heights = (int *)malloc(capacity * sizeof(int));

    DIR *dir = opendir(folder);

    struct dirent *entry;

    int image_count = 0;

    while ((entry = readdir(dir)) != NULL)
    {
        if (!is_image(entry->d_name))
            continue;

        size_t path_size = strlen(folder) + strlen(entry->d_name) + 2;

        char *path = (char *)malloc(path_size);

        snprintf(path, path_size, "%s/%s", folder, entry->d_name);

        int w, h;

        unsigned char **img = NULL;

        if (load_image(path, &img, &w, &h))
        {
            images[image_count] = img;

            widths[image_count] = w;

            heights[image_count] = h;

            image_count++;
        }

        free(path);
    }

    closedir(dir);


    printf( "\nTotal loaded images: %d\n", image_count );


    // ====================================
    // STEP 2: CUDA FEATURE EXTRACTION
    // ====================================

    printf("\nSTEP 2: Extracting features using CUDA...\n" );

    double *all_features = (double *)malloc((size_t)image_count * FEATURES * sizeof(double) );


     clock_t start = clock();

    for (int i = 0; i < image_count; i++)
    {
        extract_features_cuda(images[i], widths[i], heights[i], &all_features[i * FEATURES] );
    }

    clock_t end = clock();

   double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

    // ====================================
    // STEP 3: SAVE FEATURES TO CSV
    // ====================================

    printf("\nSTEP 3: Saving CSV...\n");

    save_csv(csv_file, all_features, image_count);


    // ====================================
    // FREE ALL MEMORY
    // ====================================

    for (int i = 0; i < image_count; i++)
    {
        free_image(images[i], heights[i]);
    }

    free(images);
    free(widths);
    free(heights);
    free(all_features);


    // ====================================
    // RESULTS
    // ====================================

    printf("\nCUDA extraction time: %.6f seconds\n", elapsed );

    return 0;
}