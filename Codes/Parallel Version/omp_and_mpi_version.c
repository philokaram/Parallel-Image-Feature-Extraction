//   mpicc mpi_version.c -o image_features_mpi -lm
//   mpirun -np 4 ./image_features_mpi ./images dataset.csv

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <omp.h>
#define FEATURES 7
#define MAX_FILENAME 1024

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


int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3)
    {
        if (rank == 0)
            printf("Usage: mpirun -np 4 ./image_features_mpi ./images dataset.csv\n");

        MPI_Finalize();
        return 1;
    }

    char *folder = argv[1];
    char *csv_file = argv[2];

    int image_count = 0;

    char *names_flat = NULL;

    double *all_features = NULL;

    // =========================================
    // STEP 1: MASTER READS IMAGE FILENAMES
    // =========================================

    if (rank == 0)
    {
        printf("\nSTEP 1: Reading image filenames...\n");

        int capacity = count_images(folder);

        names_flat = calloc((size_t)capacity, MAX_FILENAME );

        DIR *dir = NULL;

        dir = opendir(folder);

        struct dirent *entry;

        while ((entry = readdir(dir)) != NULL)
        {
            if (!is_image(entry->d_name))
                continue;

            if (strlen(entry->d_name) >= MAX_FILENAME)
            {
                break;
            }

            strcpy(names_flat + image_count * MAX_FILENAME,entry->d_name );

            image_count++;
        }

        closedir(dir);

        all_features = malloc((size_t)image_count * FEATURES * sizeof(double) );

        printf("Total images found: %d\n", image_count);
    }

    // =========================================
    // STEP 2: BROADCAST IMAGE INFORMATION
    // =========================================

    MPI_Bcast(&image_count, 1, MPI_INT, 0,MPI_COMM_WORLD );

    if (rank != 0)
    {
        names_flat = calloc((size_t)image_count, MAX_FILENAME);
    }

    MPI_Bcast(names_flat, image_count * MAX_FILENAME, MPI_CHAR, 0, MPI_COMM_WORLD );

    // =========================================
    // STEP 3: DISTRIBUTE WORKLOAD
    // =========================================

    int base = image_count / size;
    int remainder = image_count % size;

    int local_count = base + (rank < remainder ? 1 : 0);

    int start_index = rank * base + (rank < remainder ? rank : remainder);

    printf( "Process %d will process %d images\n", rank, local_count );

    // =========================================
    // STEP 4: EACH PROCESS LOADS ITS OWN IMAGES
    // =========================================

    unsigned char ***local_images = calloc( local_count > 0 ? local_count : 1, sizeof(unsigned char **));
    int *local_widths = malloc((local_count > 0 ? local_count : 1) * sizeof(int));
    int *local_heights = malloc((local_count > 0 ? local_count : 1) * sizeof(int));
    double *local_features = malloc((local_count > 0 ? local_count : 1)* FEATURES * sizeof(double) );


    char path[2048];

    for (int i = 0; i < local_count; i++)
    {
        int index = start_index + i;

        snprintf(path, sizeof(path), "%s/%s", folder, names_flat + index * MAX_FILENAME );

        load_image( path, &local_images[i], &local_widths[i], &local_heights[i]);
    }

    // =========================================
    // STEP 5: EXTRACT FEATURES IN PARALLEL
    // =========================================

    MPI_Barrier(MPI_COMM_WORLD);

    double start_time = MPI_Wtime();

     #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < local_count; i++)
    {
        extract_features( local_images[i], local_widths[i], local_heights[i], &local_features[i * FEATURES] );

    }

    double end_time = MPI_Wtime();

    double local_time = end_time - start_time;

    // =========================================
    // STEP 6: COLLECT FEATURES USING SEND/RECV
    // =========================================

    if (rank == 0)
    {
        // Copy process 0 features

        memcpy( all_features + start_index * FEATURES, local_features, local_count * FEATURES * sizeof(double) );

        // Receive features from other processes

        for (int p = 1; p < size; p++)
        {
            int count = base + (p < remainder ? 1 : 0);

            int offset = p * base + (p < remainder ? p : remainder);

            MPI_Recv( all_features + offset * FEATURES, count * FEATURES, MPI_DOUBLE, p, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE );
        }
    }
    else
    {
        MPI_Send(local_features, local_count * FEATURES, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD );
    }

    // =========================================
    // STEP 7: CALCULATE PARALLEL EXECUTION TIME
    // =========================================

    double max_time = 0.0;

    MPI_Reduce(&local_time, &max_time, 1,  MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD );

    // =========================================
    // STEP 8: SAVE FEATURES TO CSV
    // =========================================

    if (rank == 0)
    {
        printf("\nSTEP 8: Saving CSV...\n");

        save_csv( csv_file, all_features, image_count );

        printf("\n====================================\n");
        printf("Number of processes: %d\n", size);
        printf("Number of images: %d\n", image_count);
        printf( "Feature extraction time: %.6f seconds\n", max_time );
        printf("====================================\n");
    }

    // =========================================
    // STEP 9: FREE MEMORY
    // =========================================

    for (int i = 0; i < local_count; i++)
    {
        free_image( local_images[i], local_heights[i] );
    }

    free(local_images);
    free(local_widths);
    free(local_heights);
    free(local_features);

    if (rank == 0)
    {
        free(all_features);
    }

    free(names_flat);

    MPI_Finalize();

    return 0;
}
