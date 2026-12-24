// nvcc -O2 -arch=sm_60 shared_memory.cu -o shared_memory  -lm
// ./shared_memory ../../images dataset.csv
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define FEATURES 7
#define THREADS 256


// ============
// CUDA KERNEL
// ============

__global__ void extract_features_kernel(unsigned char *image, int width, int height, double *partial_sums)
{
    // Shared memory for each block
    __shared__ double sR[THREADS];
    __shared__ double sG[THREADS];
    __shared__ double sB[THREADS];
    __shared__ double sGray[THREADS];
    __shared__ double sGray2[THREADS];

    int tid = threadIdx.x;

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    size_t total = (size_t)width * height;

    double R = 0.0;
    double G = 0.0;
    double B = 0.0;
    double gray = 0.0;

    // Each thread processes one pixel
    if (idx < total)
    {
        size_t pixel = idx * 3;

        R = image[pixel];
        G = image[pixel + 1];
        B = image[pixel + 2];

        gray = 0.299 * R + 0.587 * G + 0.114 * B;
    }

    // Store thread results in shared memory
    sR[tid] = R;
    sG[tid] = G;
    sB[tid] = B;
    sGray[tid] = gray;
    sGray2[tid] = gray * gray;

    __syncthreads();

    // Parallel reduction inside each block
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

    // One thread writes each block's partial sums
    if (tid == 0)
    {
        int offset = blockIdx.x * 5;

        partial_sums[offset]     = sR[0];
        partial_sums[offset + 1] = sG[0];
        partial_sums[offset + 2] = sB[0];
        partial_sums[offset + 3] = sGray[0];
        partial_sums[offset + 4] = sGray2[0];
    }
}

// ========================================
// CUDA HOST FUNCTION
// ========================================

int extract_features_cuda(unsigned char **image, int width, int height, double features[FEATURES])
{
    size_t total = (size_t)width * height;

    size_t image_size = total * 3 * sizeof(unsigned char);

    unsigned char *h_image = (unsigned char *)malloc(image_size);

    // Flatten image
    for (int y = 0; y < height; y++)
    {
        memcpy(h_image + (size_t)y * width * 3, image[y], (size_t)width * 3);
    }

    int blocks = (int)((total + THREADS - 1) / THREADS);

    // CPU memory for partial sums
    double *h_partial = (double *)malloc((size_t)blocks * 5 * sizeof(double));

    // GPU GLOBAL MEMORY
    unsigned char *d_image = NULL;
    double *d_partial = NULL;

    cudaMalloc((void **)&d_image, image_size);
    cudaMalloc( (void **)&d_partial, (size_t)blocks * 5 * sizeof(double));

    // Copy image to GPU
    cudaMemcpy(d_image,h_image,image_size,cudaMemcpyHostToDevice);

    // Launch CUDA kernel
    extract_features_kernel<<<blocks, THREADS>>>( d_image, width, height, d_partial );

    cudaDeviceSynchronize();
   
    // Copy block partial sums to CPU
    cudaMemcpy( h_partial, d_partial, (size_t)blocks * 5 * sizeof(double),cudaMemcpyDeviceToHost);

    // Combine partial sums on CPU
    double sums[5] = {0};

    for (int i = 0; i < blocks; i++)
    {
        for (int j = 0; j < 5; j++)
        {
            sums[j] += h_partial[i * 5 + j];
        }
    }

    // Calculate final features
    double pixels = (double)total;

    features[0] = width;
    features[1] = height;

    features[2] = sums[0] / pixels;
    features[3] = sums[1] / pixels;
    features[4] = sums[2] / pixels;

    features[5] = sums[3] / pixels;

    double variance = sums[4] / pixels - features[5] * features[5];

    if (variance < 0) variance = 0;

    features[6] = sqrt(variance);

    cudaFree(d_image);
    cudaFree(d_partial);

    free(h_image);
    free(h_partial);

    return 1;

}


// ======================
// check image extension
// ======================

int is_image(char *filename)
{
    int len = strlen(filename);

    if (len < 4) return 0;

    return strcasecmp(filename + len - 4, ".bmp") == 0;
}


// ========================
// count images in folder
// ========================

int count_images(char *folder)
{
    DIR *dir = opendir(folder);

    struct dirent *entry;
    int count = 0;

    while ((entry = readdir(dir)) != NULL)
    {
        if (is_image(entry->d_name)) count++;
    }

    closedir(dir);

    return count;
}


// ===================
// load one BMP image
// ===================

int load_image(char *filename, unsigned char ***image, int *width, int *height)
{
    FILE *fp = fopen(filename, "rb");
   
    // read the BMP header
    unsigned char header[54];

    if (fread(header, 1, 54, fp) != 54)
    {
        fclose(fp);
        return 0;
    }

    // check BMP signature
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

    // check image format
    if (bits != 24 || compression != 0 || w <= 0 || h == 0 || h == INT32_MIN)
    {
        fclose(fp);
        return 0;
    }

    int top_down = (h < 0);

    *width = w;
    *height = top_down ? -h : h;

    // allocate image rows
    *image =(unsigned char **) malloc(*height * sizeof(unsigned char *));

    for (int i = 0; i < *height; i++)
    {
        (*image)[i] = (unsigned char *)malloc((size_t)*width * 3);
    }

    int row_size = (*width * 3 + 3) & ~3;

    unsigned char *row =(unsigned char *) malloc(row_size);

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



// ==========
//    main
// ==========

int main(int argc, char *argv[])
{
    if (argc < 2 || argc > 3)
    {
        printf("Usage: %s <folder_path> [output.csv]\n", argv[0]);
        return 1;
    }

    char *folder = argv[1];

    const char *csv_file = (argc == 3) ? argv[2] : "features.csv";


    // =========================
    // step 1: read all images
    // =========================

    printf("\nSTEP 1: Reading images...\n");

    int capacity = count_images(folder);

    if (capacity == 0)
    {
        printf("No BMP images found!\n");
        return 1;
    }

    // array containing all images
    unsigned char ***images = (unsigned char ***) calloc(capacity, sizeof(unsigned char **));

    // store dimensions
    int *widths = (int *) malloc(capacity * sizeof(int));
    int *heights = (int *) malloc(capacity * sizeof(int));

    DIR *dir = opendir(folder);

    struct dirent *entry;

    char path[1024];

    int image_count = 0;

    while ((entry = readdir(dir)) != NULL)
    {
        if (!is_image(entry->d_name))
            continue;

        snprintf(path, sizeof(path), "%s/%s",folder, entry->d_name);

        int w, h;

        unsigned char **img = NULL;

        if (load_image(path, &img, &w, &h))
        {
            images[image_count] = img;

            widths[image_count] = w;
            heights[image_count] = h;

            image_count++;
        }
    }

    closedir(dir);

    printf("\nTotal loaded images: %d\n", image_count);


    // =========================
    // step 2: EXTRACT FEATURES
    // =========================

    printf("\nstep 2: Extracting features...\n");

    double *all_features = (double *) malloc((size_t)image_count * FEATURES * sizeof(double));


    clock_t start = clock();

    for (int i = 0; i < image_count; i++)
    {
        extract_features_cuda(images[i], widths[i], heights[i], &all_features[i * FEATURES]);
    }

    clock_t end = clock();

    // =============================
    // step 3: SAVE FEATURES TO CSV
    // =============================

    printf("\nstep 3: Saving CSV...\n");

    save_csv(csv_file, all_features, image_count);


    // =================
    // FREE ALL MEMORY
    // =================

    for (int i = 0; i < image_count; i++)
    {
        free_image(images[i], heights[i]);
    }

    free(images);
    free(widths);
    free(heights);
    free(all_features);


    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
    printf("The extraction time is %.6f seconds\n", elapsed);

    printf("\nProgram finished successfully!\n");

    return 0;
}
