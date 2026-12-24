/* omp.c : OpenMP over images
 * Build : gcc -std=c11 -O3 -fopenmp omp.c -o omp -lm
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
#include <omp.h>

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

/* ------------------------------------------------------------- Extraction
   Gray = 0.299 R + 0.587 G + 0.114 B, as exact integers scaled by 1000. */
static Features extractFeatures(const Image *img)
{
    const size_t n = (size_t)img->width * img->height;
    Sums s = { 0, 0, 0, 0, 0 };
    size_t i;
    for (i = 0; i < n; ++i) {
        const Pixel p = img->pixels[i];
        const uint32_t y = 299u * p.r + 587u * p.g + 114u * p.b;
        s.r += p.r;
        s.g += p.g;
        s.b += p.b;
        s.y += y;
        s.y2 += (uint64_t)y * y;
    }
    return finalizeFeatures(img->width, img->height, &s);
}

int main(int argc, char **argv)
{
    Image *images = NULL;
    Features *results = NULL;
    int count, i;
    double seconds = 0.0;
    double start;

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

    /* Create the thread team once so that start-up is not timed. */
    #pragma omp parallel
    { }

    start = omp_get_wtime();
    /* dynamic: image sizes may differ. Each iteration writes its own slot. */
    #pragma omp parallel for schedule(dynamic, 1)
    for (i = 0; i < count; ++i)
        results[i] = extractFeatures(&images[i]);
    seconds = omp_get_wtime() - start;      /* after the implicit barrier */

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
