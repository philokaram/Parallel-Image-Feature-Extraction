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