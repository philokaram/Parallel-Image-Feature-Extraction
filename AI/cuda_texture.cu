/* cuda_texture.cu : CUDA, global + shared + constant + texture memory
 * Build : nvcc -O3 cuda_texture.cu -o cuda_texture
 * Timing scope: see README.md (image loading and CSV writing excluded)
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L          /* for opendir() and stat() */
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#define MAKE_DIR(p) _mkdir(p)
#else
#include <dirent.h>
#define MAKE_DIR(p) mkdir(p, 0755)
#endif

/* ------------------------------------------------------------- Data types */
typedef struct { uint8_t r, g, b, a; } Pixel;     /* same layout as uchar4 */
typedef struct { int width, height; Pixel *pixels; } Image;
typedef struct { uint64_t r, g, b, y, y2; } Sums; /* y = 1000 * Gray */
typedef struct {
    double width, height, meanR, meanG, meanB, meanGray, stdGray;
} Features;
typedef struct { char **items; int count, capacity; } FileList;

static void *xrealloc(void *old, size_t bytes)
{
    void *p = realloc(old, bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "Error: out of memory\n"); exit(EXIT_FAILURE); }
    return p;
}

/* Identical in all eight programs. */
static Features finalizeFeatures(int width, int height, const Sums *s)
{
    const double n = (double)width * height;
    const double meanY = s->y / n;
    double var = s->y2 / n - meanY * meanY;       /* population variance */
    Features f;
    if (var < 0.0) var = 0.0;
    f.width = width;
    f.height = height;
    f.meanR = s->r / n;
    f.meanG = s->g / n;
    f.meanB = s->b / n;
    f.meanGray = meanY / 1000.0;
    f.stdGray = sqrt(var) / 1000.0;
    return f;
}

/* ------------------------------------------------------------- BMP loading
   Supports uncompressed 8-bit (palette), 24-bit and 32-bit BMP files. */
static uint32_t le16(const unsigned char *p) { return p[0] | ((uint32_t)p[1] << 8); }
static uint32_t le32(const unsigned char *p) { return le16(p) | (le16(p + 2) << 16); }

static int decodeBMP(const unsigned char *f, size_t size, Image *img)
{
    uint32_t offset, headerSize, bpp, compression, colors = 0;
    int32_t w, rawH, h, x, y;
    size_t stride, palette = 0;

    if (size < 54 || f[0] != 'B' || f[1] != 'M') return 0;
    offset = le32(f + 10);
    headerSize = le32(f + 14);
    w = (int32_t)le32(f + 18);
    rawH = (int32_t)le32(f + 22);
    bpp = le16(f + 28);
    compression = le32(f + 30);
    if (headerSize < 40 || w <= 0 || rawH == 0 || rawH == INT32_MIN) return 0;

    h = rawH < 0 ? -rawH : rawH;                  /* negative = top-down */
    /* 2^28 pixels keeps the 64-bit sum of squares from overflowing. */
    if ((uint64_t)w * (uint64_t)h > (1u << 28)) return 0;
    if (bpp != 8 && bpp != 24 && bpp != 32) return 0;
    if (compression != 0) {
        /* BI_BITFIELDS only with the standard BGRA channel masks. */
        if (compression != 3 || bpp != 32 || size < 66) return 0;
        if (le32(f + 54) != 0x00FF0000u || le32(f + 58) != 0x0000FF00u ||
            le32(f + 62) != 0x000000FFu) return 0;
    }
    stride = ((size_t)w * bpp + 31) / 32 * 4;
    if (offset > size || stride * h > size - offset) return 0;
    if (bpp == 8) {
        palette = 14 + (size_t)headerSize;
        colors = le32(f + 46);
        if (colors == 0 || colors > 256) colors = 256;
        if (palette + colors * 4 > size) return 0;
    }

    img->width = w;
    img->height = h;
    img->pixels = (Pixel *)xrealloc(NULL, (size_t)w * h * sizeof(Pixel));
    for (y = 0; y < h; ++y) {
        const unsigned char *row = f + offset + stride * (rawH < 0 ? y : h - 1 - y);
        for (x = 0; x < w; ++x) {
            const unsigned char *bgr;
            Pixel *out = &img->pixels[(size_t)y * w + x];
            if (bpp == 8) {
                if (row[x] >= colors) { free(img->pixels); return 0; }
                bgr = f + palette + 4 * (size_t)row[x];
            } else {
                bgr = row + (size_t)x * (bpp / 8);
            }
            out->r = bgr[2];
            out->g = bgr[1];
            out->b = bgr[0];
            out->a = 0;
        }
    }
    return 1;
}

static int loadBMP(const char *path, Image *img)
{
    FILE *in = fopen(path, "rb");
    unsigned char *data;
    long len;
    int ok;
    if (!in) return 0;
    if (fseek(in, 0, SEEK_END) != 0 || (len = ftell(in)) < 54 ||
        fseek(in, 0, SEEK_SET) != 0) { fclose(in); return 0; }
    data = (unsigned char *)xrealloc(NULL, (size_t)len);
    ok = fread(data, 1, (size_t)len, in) == (size_t)len &&
         decodeBMP(data, (size_t)len, img);
    free(data);
    fclose(in);
    return ok;
}

/* ------------------------------------------------------------- File list */
static int isBMP(const char *name)
{
    const size_t n = strlen(name);
    const char *e;
    if (n < 4) return 0;
    e = name + n - 4;
    return e[0] == '.' && (e[1] | 32) == 'b' && (e[2] | 32) == 'm' && (e[3] | 32) == 'p';
}

static void addFile(FileList *list, const char *dir, const char *name)
{
    const size_t n = strlen(dir) + strlen(name) + 2;
    char *path = (char *)xrealloc(NULL, n);
    snprintf(path, n, "%s/%s", dir, name);
    if (list->count == list->capacity) {
        list->capacity = list->capacity * 2 + 64;
        list->items = (char **)xrealloc(list->items, list->capacity * sizeof(char *));
    }
    list->items[list->count++] = path;
}

static int compareNames(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/* Sorted list of *.bmp files, so every program uses the same order. */
static FileList listBMP(const char *dir)
{
    FileList list = { NULL, 0, 0 };
#ifdef _WIN32
    char pattern[MAX_PATH];
    WIN32_FIND_DATAA d;
    HANDLE h;
    snprintf(pattern, sizeof(pattern), "%s\\*", dir);
    h = FindFirstFileA(pattern, &d);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!(d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && isBMP(d.cFileName))
                addFile(&list, dir, d.cFileName);
        } while (FindNextFileA(h, &d));
        FindClose(h);
    }
#else
    DIR *d = opendir(dir);
    struct dirent *entry;
    if (!d) { perror(dir); return list; }
    while ((entry = readdir(d)) != NULL) {
        struct stat st;
        if (!isBMP(entry->d_name)) continue;
        addFile(&list, dir, entry->d_name);
        if (stat(list.items[list.count - 1], &st) != 0 || !S_ISREG(st.st_mode))
            free(list.items[--list.count]);
    }
    closedir(d);
#endif
    if (list.count > 1)
        qsort(list.items, list.count, sizeof(char *), compareNames);
    return list;
}

/* ------------------------------------------------------------- CSV output */
static int saveCSV(const char *path, const Features *rows, int count)
{
    FILE *out;
    int i, ok;
    size_t k;
    char *dir = (char *)xrealloc(NULL, strlen(path) + 1);

    /* Create missing parent directories. */
    strcpy(dir, path);
    for (k = 1; dir[k] != '\0'; ++k) {
        if (dir[k] == '/' || dir[k] == '\\') {
            const char sep = dir[k];
            dir[k] = '\0';
            (void)MAKE_DIR(dir);
            dir[k] = sep;
        }
    }
    free(dir);

    out = fopen(path, "w");
    if (!out) return 0;
    fprintf(out, "Width,Height,Mean_R,Mean_G,Mean_B,Mean_Grayscale,Grayscale_StdDev\n");
    for (i = 0; i < count; ++i)
        fprintf(out, "%.0f,%.0f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                rows[i].width, rows[i].height, rows[i].meanR, rows[i].meanG,
                rows[i].meanB, rows[i].meanGray, rows[i].stdGray);
    ok = !ferror(out);
    return fclose(out) == 0 && ok;
}

#include <chrono>    /* host timer; nvcc compiles .cu files with a C++ compiler */
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        const cudaError_t err_ = (call);                                     \
        if (err_ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err_));                               \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

#define BLOCK_SIZE 256                 /* identical in all CUDA programs */
#define MAX_BLOCKS 256

static int blockCount(size_t n)
{
    const size_t blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    return blocks < MAX_BLOCKS ? (int)blocks : MAX_BLOCKS;
}

static int loadImages(const char *dir, Image **images)
{
    FileList files = listBMP(dir);
    int i, count = 0;
    *images = (Image *)xrealloc(NULL, files.count * sizeof(Image));
    for (i = 0; i < files.count; ++i) {
        if (loadBMP(files.items[i], &(*images)[count])) ++count;
        else fprintf(stderr, "Warning: skipped unsupported or damaged file %s\n",
                     files.items[i]);
        free(files.items[i]);
    }
    free(files.items);
    return count;
}

/* Fixed grayscale weights (scaled by 1000) in constant memory. */
__constant__ unsigned int c_coeff[3];

/* ------------------------------------------------------------------ Kernel */
__global__ void featureKernel(cudaTextureObject_t tex, int width, size_t n,
                              unsigned long long* out)
{
    const size_t stride = (size_t)(blockDim.x) * gridDim.x;
    unsigned long long r = 0, g = 0, b = 0, y = 0, y2 = 0;

    /* Same grid-stride order as the buffer versions. (col, row) is advanced */
    /* incrementally to avoid a division and a modulo for every pixel. */
    size_t i = (size_t)(blockIdx.x) * blockDim.x + threadIdx.x;
    int col = (int)(i % width);
    int row = (int)(i / width);
    const int colStep = (int)(stride % width);
    const int rowStep = (int)(stride / width);

    for (; i < n; i += stride) {
        const uchar4 p = tex2D<uchar4>(tex, col + 0.5f, row + 0.5f);   /* texture fetch */
        const unsigned int gray = c_coeff[0] * p.x + c_coeff[1] * p.y + c_coeff[2] * p.z;
        r += p.x;
        g += p.y;
        b += p.z;
        y += gray;
        y2 += (unsigned long long)(gray) * gray;
    
        col += colStep;
        row += rowStep;
        if (col >= width) {
            col -= width;
            ++row;
        }
    }

    /* Tree reduction of the 256 partial results in shared memory. */
    __shared__ unsigned long long s[5][BLOCK_SIZE];
    const int t = threadIdx.x;
    s[0][t] = r;
    s[1][t] = g;
    s[2][t] = b;
    s[3][t] = y;
    s[4][t] = y2;
    __syncthreads();
    for (int half = BLOCK_SIZE / 2; half > 0; half /= 2) {
        if (t < half)
            for (int k = 0; k < 5; ++k) s[k][t] += s[k][t + half];
        __syncthreads();
    }
    /* Only 5 global atomics per block instead of 5 per thread. */
    if (t == 0)
        for (int k = 0; k < 5; ++k) atomicAdd(&out[k], s[k][0]);
}

int main(int argc, char **argv)
{
    Image *images = NULL;
    Features *results = NULL;
    int count, i;
    double seconds = 0.0;
    unsigned long long *dSums = NULL;          /* global memory */
    cudaEvent_t startEvent, stopEvent;
    int k;
    const unsigned int coeff[3] = { 299u, 587u, 114u };

    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_directory> <output_csv_path>\n", argv[0]);
        return EXIT_FAILURE;
    }
    printf("STEP 1: Reading images...\n\n");
    fflush(stdout);
    count = loadImages(argv[1], &images);
    if (count == 0) {
        fprintf(stderr, "Error: no BMP images could be loaded from %s\n", argv[1]);
        return EXIT_FAILURE;
    }
    printf("Total loaded images: %d\n\n", count);
    printf("STEP 2: Extracting features...\n\n");
    fflush(stdout);
    results = (Features *)xrealloc(NULL, count * sizeof(Features));

    CUDA_CHECK(cudaMalloc(&dSums, 5 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_coeff, coeff, sizeof(coeff)));
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    /* k = -1 is an untimed warm-up on the first image. */
    for (k = -1; k < count; ++k) {
        const int index = k < 0 ? 0 : k;
        const Image *img = &images[index];
        const size_t n = (size_t)img->width * img->height;
        unsigned long long h[5];
        float ms = 0.0f;
        Sums s;
        const cudaChannelFormatDesc format =
            cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
        const size_t rowBytes = (size_t)img->width * sizeof(uchar4);
        cudaArray_t array = NULL;
        cudaResourceDesc resource;
        cudaTextureDesc texDesc;
        cudaTextureObject_t tex = 0;

        /* ---- not timed: transfer to the device and reset the sums */
        /* Copy the image into a CUDA array and bind a texture object to it. */
        CUDA_CHECK(cudaMallocArray(&array, &format, img->width, img->height));
        CUDA_CHECK(cudaMemcpy2DToArray(array, 0, 0, img->pixels, rowBytes,
                                       rowBytes, img->height, cudaMemcpyHostToDevice));
        memset(&resource, 0, sizeof(resource));
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        memset(&texDesc, 0, sizeof(texDesc));
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.filterMode = cudaFilterModePoint;      /* no interpolation */
        texDesc.readMode = cudaReadModeElementType;    /* raw 8-bit values */
        texDesc.normalizedCoords = 0;
        CUDA_CHECK(cudaCreateTextureObject(&tex, &resource, &texDesc, NULL));
        CUDA_CHECK(cudaMemset(dSums, 0, 5 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaDeviceSynchronize());

        /* ---- timed: kernel execution */
        CUDA_CHECK(cudaEventRecord(startEvent));
        featureKernel<<<blockCount(n), BLOCK_SIZE>>>(tex, img->width, n, dSums);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stopEvent));
        CUDA_CHECK(cudaEventSynchronize(stopEvent));   /* wait for the GPU */
        CUDA_CHECK(cudaEventElapsedTime(&ms, startEvent, stopEvent));

        /* ---- not timed: read back five sums */
        CUDA_CHECK(cudaMemcpy(h, dSums, sizeof(h), cudaMemcpyDeviceToHost));

        /* ---- timed: final means and standard deviation */
        const auto t0 = std::chrono::steady_clock::now();
        s.r = h[0]; s.g = h[1]; s.b = h[2]; s.y = h[3]; s.y2 = h[4];
        results[index] = finalizeFeatures(img->width, img->height, &s);
        const auto t1 = std::chrono::steady_clock::now();

        if (k >= 0)
            seconds += ms / 1000.0 + std::chrono::duration<double>(t1 - t0).count();
        CUDA_CHECK(cudaDestroyTextureObject(tex));
        CUDA_CHECK(cudaFreeArray(array));
    }

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));
    CUDA_CHECK(cudaFree(dSums));

    printf("STEP 3: Saving CSV...\n\n");
    if (!saveCSV(argv[2], results, count)) {
        fprintf(stderr, "Error: cannot write %s\n", argv[2]);
        return EXIT_FAILURE;
    }
    printf("Features saved successfully in %s\n\n", argv[2]);
    printf("The extraction time is %.6f seconds\n\n", seconds);
    printf("Program finished successfully!\n");

    for (i = 0; i < count; ++i) free(images[i].pixels);
    free(images);
    free(results);
    return EXIT_SUCCESS;
}
