# CUDA Image Feature Extractor --- Python Module

This folder contains the Python interface for the CUDA image-feature
extractor. The CUDA implementation remains in C++, while **PyBind11**
exposes it to Python as a function that accepts a NumPy RGB image and
returns seven features.

## 1. Current project layout

The project currently has this structure:

``` text
project/
└── code/
    ├── CUDA Feature Extractor (Python Module)/
    │   ├── Module Files/
    │   │   ├── bindings.cpp
    │   │   ├── cuda_features.cu
    │   │   └── setup.py
    │   ├── cudafeatures.cpython-310-x86_64-linux-gnu.so
    │   ├── dataset.py
    │   └── test.py
    ├── CUDA Version/
    │   ├── all.cu
    │   ├── constant_shared_memory.cu
    │   ├── global_memory.cu
    │   └── shared_memory.cu
    ├── Parallel Version/
    │   ├── mpi_version.c
    │   ├── omp_and_mpi_version.c
    │   └── omp_version.c
    └── Sequential Version/
        └── sequential.c
```


## 2. What each Python-module file does

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `Module Files/bindings.cpp`         PyBind11 wrapper that exposes the
                                      CUDA function to Python

  `Module Files/cuda_features.cu`     CUDA implementation of
                                      image-feature extraction

  `Module Files/setup.py`             Build script for the Python
                                      extension

  `cudafeatures....so`                Compiled Python extension generated
                                      by the build

  `test.py`                           Tests feature extraction on one
                                      image

  `dataset.py`                        Processes a folder of images and
                                      saves results with Pandas
  -----------------------------------------------------------------------


## 3. How the Python module works

The flow is:

``` text
BMP image
   |
   v
Pillow loads the image
   |
   v
NumPy RGB array: (height, width, 3), uint8
   |
   v
PyBind11 wrapper in bindings.cpp
   |
   v
CUDA function in cuda_features.cu
   |
   v
Seven feature values returned to Python
   |
   v
NumPy array / Pandas DataFrame / CSV
```

The Python interface expects an RGB NumPy array with shape
`(height, width, 3)` and data type `uint8`.

The seven output features are:

    Index Feature
  ------- ------------------------------
        0 Width
        1 Height
        2 Mean red
        3 Mean green
        4 Mean blue
        5 Mean grayscale
        6 Grayscale standard deviation

## 4. Install dependencies

Use the Python environment that will run the module:

``` bash
python3 -m pip install numpy pandas pillow pybind11
```

For Python 3.10 on Ubuntu/Debian, install the matching Python
development headers:

``` bash
sudo apt update
sudo apt install python3.10-dev
```

Check that the CUDA compiler is available:

``` bash
which nvcc
nvcc --version
```

If you use a Python version other than 3.10, install the
development-header package matching that version.

## 5. PyBind11 wrapper

The wrapper belongs in:

``` text
CUDA Feature Extractor (Python Module)/Module Files/bindings.cpp
```

Its job is to: 1. Receive a NumPy image from Python. 2. Check that it
has three RGB channels. 3. Prepare row pointers for the existing CUDA
function. 4. Call `extract_features_cuda()`. 5. Return the seven results
as a NumPy array.

The wrapper should declare the same CUDA function signature as the
implementation in `cuda_features.cu`.

Example wrapper:

``` cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <stdexcept>
#include <cstdlib>

namespace py = pybind11;

// CUDA function declaration
int extract_features_cuda(unsigned char **image, int width, int height, double features[7]);


// ===================================
// SINGLE IMAGE FEATURE EXTRACTION
// ===================================

py::array_t<double> extract_features_python(py::array_t<unsigned char,py::array::c_style | py::array::forcecast> image)
{
    auto buf = image.request();

    if (buf.ndim != 3 || buf.shape[2] != 3)
        throw std::runtime_error( "Image must have shape (height, width, 3)" );

    int height = buf.shape[0];
    int width = buf.shape[1];

    unsigned char *data = static_cast<unsigned char *>(buf.ptr);

    unsigned char **rows = (unsigned char **)malloc( height * sizeof(unsigned char *) );

    if (!rows)
        throw std::runtime_error("Memory allocation failed");

    for (int y = 0; y < height; y++)
    {
        rows[y] = data + (size_t)y * width * 3;
    }

    py::array_t<double> result(7);

    double *output = result.mutable_data();

    int success = extract_features_cuda( rows, width, height, output);

    free(rows);

    if (!success)
        throw std::runtime_error("CUDA feature extraction failed" );

    return result;
}


// ===================================
// PYTHON MODULE
// ===================================

PYBIND11_MODULE(cudafeatures, m)
{
    m.doc() = "CUDA Image Feature Extraction";

    m.def("extract_features", &extract_features_python,"Extract image features using CUDA");
}
```



## 6. Build configuration

The build script belongs in:

``` text
CUDA Feature Extractor (Python Module)/Module Files/setup.py
```

``` python
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

import os
import subprocess
import pybind11
import sysconfig


class CUDAExtension(Extension):
    def __init__(self, name, sources):
        super().__init__(name, sources=sources)


class BuildCUDA(build_ext):
    def build_extension(self, ext):
        ext_path = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(ext_path), exist_ok=True)

        nvcc = subprocess.check_output(
            ["which", "nvcc"], text=True
        ).strip()

        cuda_home = os.path.dirname(os.path.dirname(nvcc))
        python_include = sysconfig.get_path("include")

        cmd = [
            nvcc,
            "-O2",
            "-arch=sm_60",
            "-shared",
            "-Xcompiler", "-fPIC",
            "-std=c++17",
            "Module Files/bindings.cpp",
            "Module Files/cuda_features.cu",
            "-o", ext_path,
            "-I" + pybind11.get_include(),
            "-I" + python_include,
            "-I" + sysconfig.get_path("include"),
            "-I" + os.path.join(cuda_home, "include"),
            "-lm"
        ]

        print("Compiling CUDA Python module...")
        subprocess.check_call(cmd)


setup(
    name="cudafeatures",
    version="1.0",
    ext_modules=[
        CUDAExtension(
            "cudafeatures",
            [
                "Module Files/bindings.cpp",
                "Module Files/cuda_features.cu"
            ]
        )
    ],
    cmdclass={"build_ext": BuildCUDA}
)
```

**Architecture setting:** `-arch=sm_60` is the setting used in the
original build. Confirm your GPU's compute capability and change this
option if necessary.

If your existing `setup.py` already builds successfully with your
current layout, keep that working version rather than replacing it.

## 7. Compile the extension

Open a terminal in the Python-module directory:

``` bash
cd "project/code/CUDA Feature Extractor (Python Module)"
```

Build the extension:

``` bash
python3 setup.py build_ext --inplace
```

After a successful build, a file similar to this should be present in
the same directory:

``` text
cudafeatures.cpython-310-x86_64-linux-gnu.so
```

The exact filename depends on your Python version and platform.

## 8. Test the import

From the Python-module directory, run:

``` bash
python3 -c 'import cudafeatures; print("CUDA module loaded successfully!")'
```

If this prints the success message, Python can import the compiled
extension.

## 9. Test one image

Your `test.py` is in the Python-module directory, while the `images/`
directory is outside it in the current project layout.

Therefore, use the correct relative path in `test.py`. For example, if
`images/` is directly inside `project/`, the path from the Python-module
directory is:

``` python
image_path = "../../images/image1.bmp"
```

Example `test.py`:

``` python
import cudafeatures
import numpy as np
from PIL import Image

image_path = "../../images/image1.bmp"

image = Image.open(image_path).convert("RGB")
image = np.array(image, dtype=np.uint8)

print("Image shape:", image.shape)

features = cudafeatures.extract_features(image)

feature_names = [
    "Width",
    "Height",
    "Mean_R",
    "Mean_G",
    "Mean_B",
    "Mean_Gray",
    "Std_Gray"
]

print("\\nCUDA Features:")
for name, value in zip(feature_names, features):
    print(f"{name}: {value:.4f}")
```

Update `image_path` if your images directory is in a different location
or your image has a different filename.

Run:

``` bash
python3 test.py
```

## 10. Process a folder with Pandas


Example `dataset.py`:

``` python
import os
import pandas as pd
import numpy as np
from PIL import Image
import cudafeatures

IMAGE_FOLDER = "../../images"

columns = [
    "Filename",
    "Width",
    "Height",
    "Mean_R",
    "Mean_G",
    "Mean_B",
    "Mean_Gray",
    "Std_Gray"
]


def extract_folder(folder):
    results = []

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(".bmp"):
            continue

        path = os.path.join(folder, filename)

        try:
            image = Image.open(path).convert("RGB")
            image = np.asarray(image, dtype=np.uint8)

            features = cudafeatures.extract_features(image)

            results.append([filename, *features.tolist()])
            print("Processed:", filename)

        except Exception as error:
            print("Error:", filename, error)

    return pd.DataFrame(results, columns=columns)


if __name__ == "__main__":
    df = extract_folder(IMAGE_FOLDER)

    print("\\nExtracted Features:")
    print(df)

    df.to_csv("features.csv", index=False)
    print("\\nFeatures saved to features.csv")
```

Run:

``` bash
python3 dataset.py
```

The extracted feature table is saved as `features.csv` in the
Python-module directory.
