//  gcc -fopenmp omp_version.c -o image_features -lm
//  export OMP_NUM_THREADS=4
//  ./image_features ./images dataset.csv

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define FEATURES 7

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
    *image = malloc(*height * sizeof(unsigned char *));

    for (int i = 0; i < *height; i++)
    {
        (*image)[i] = malloc((size_t)*width * 3);
    }

    int row_size = (*width * 3 + 3) & ~3;

    unsigned char *row = malloc(row_size);

    fseek(fp, offset, SEEK_SET);

    for (int y = 0; y < *height; y++)
    {
        fread(row, 1, row_size, fp);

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


// ============================================
// Feature extraction for one image
// ============================================

void extract_features(unsigned char **image, int width, int height, double features[FEATURES])
{
    double sumR = 0;
    double sumG = 0;
    double sumB = 0;

    double sumGray = 0;
    double sumGray2 = 0;

    long long total = (long long)width * height;

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            double R = image[y][x * 3];
            double G = image[y][x * 3 + 1];
            double B = image[y][x * 3 + 2];

            double gray = 0.299 * R + 0.587 * G + 0.114 * B;

            sumR += R;
            sumG += G;
            sumB += B;

            sumGray += gray;
            sumGray2 += gray * gray;
        }
    }

    features[0] = width;
    features[1] = height;

    features[2] = sumR / total;
    features[3] = sumG / total;
    features[4] = sumB / total;

    features[5] = sumGray / total;

    double variance = sumGray2 / total - features[5] * features[5];

    if (variance < 0) variance = 0;

    features[6] = sqrt(variance);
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

void save_csv(char *filename, double *all_features, int count)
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

    char *csv_file = (argc == 3) ? argv[2] : "features.csv";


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
    unsigned char ***images = calloc(capacity, sizeof(unsigned char **));

    // store dimensions
    int *widths = malloc(capacity * sizeof(int));
    int *heights = malloc(capacity * sizeof(int));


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

    double *all_features = malloc((size_t)image_count * FEATURES * sizeof(double));

    double start = omp_get_wtime();

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < image_count; i++)
    {
        extract_features(images[i], widths[i], heights[i], &all_features[i * FEATURES]);
    }

    double end = omp_get_wtime();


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


    double elapsed = end - start;
    printf("The extraction time is %.6f seconds\n", elapsed);

    printf("\nProgram finished successfully!\n");

    return 0;
}
