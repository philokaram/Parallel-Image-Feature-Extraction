# Image feature extraction: eight parallel programming models

Put `.bmp` files in `images/` (uncompressed 8, 24 or 32-bit). CSV rows follow the sorted file names.

## Build (Linux)
    gcc   -std=c11  sequential.c -o sequential -lm
    mpicc -std=c11  mpi.c -o mpi -lm
    gcc   -std=c11  -fopenmp omp.c -o omp -lm
    mpicc -std=c11  -fopenmp mpi_omp.c -o mpi_omp -lm
    nvcc   cuda_global.cu   -o cuda_global
    nvcc   cuda_shared.cu   -o cuda_shared
    nvcc   cuda_constant.cu -o cuda_constant
    nvcc   cuda_texture.cu  -o cuda_texture

The `.cu` files are written in C style, but `nvcc` always compiles them with a C++ compiler.
If it rejects your host compiler, add `-ccbin g++-12` (or another supported version).

## Run
    ./sequential ../images results/sequential.csv
    mpirun -np 4 ./mpi ../images results/mpi.csv
    OMP_NUM_THREADS=8 ./omp ../images results/omp.csv
    OMP_NUM_THREADS=4 mpirun -np 2 --bind-to none ./mpi_omp ../images results/mpi_omp.csv
    ./cuda_global ../images results/cuda_global.csv      # same for the other three

`--bind-to none` is an Open MPI option. Without it, each rank's threads may be pinned to one core.
On several nodes, every node must see the same input directory.

## Timing scope
| Program | Timed | Not timed |
|---|---|---|
| sequential, omp | per-pixel sums and final statistics | loading, CSV, thread creation |
| mpi, mpi_omp | the same, plus collecting results on rank 0; slowest rank reported | loading, CSV, name broadcast |
| cuda_* | kernel execution (CUDA events) and final statistics on the host | loading, host/device copies, array and texture setup, warm-up, CSV |

CUDA times therefore **exclude PCIe transfers**. They compare kernels, not end-to-end speed against the CPU. State this in your report.

## Fair comparison
- Gray is computed as `299R + 587G + 114B` in integers (the standard formula times 1000). All sums are exact,
  so the eight CSV files should be byte-identical: check with `cmp`.
- All CUDA programs use 256 threads per block, at most 256 blocks, and the same pixel order.

## What each CUDA version changes
| Program | Change |
|---|---|
| global | every thread adds its 5 partial sums to global memory with atomics |
| shared | partial sums are reduced in shared memory; 5 atomics per block |
| constant | grayscale weights are read from `__constant__` memory |
| texture | pixels are read from a CUDA array through a texture object |

## Expected results (verify by measurement)
- Shared memory should help mainly through fewer atomics. Each pixel is read once, so caching pixels there would gain nothing.
- Constant memory will probably make no measurable difference: the compiler can already embed literal weights in instructions.
- Texture memory may be equal or slower, since this is a sequential streaming read with extra coordinate arithmetic.
- OpenMP and MPI split work by whole images, so speed-up is limited when there are fewer images than workers.
- Use many or large images. `clock()` has coarse resolution and tiny datasets give noisy times.
- Run each program several times and report the median.
- All images are held in host memory while the program runs.
