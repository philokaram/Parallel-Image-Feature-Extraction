from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

import os
import subprocess
import sys
import pybind11
import sysconfig


class CUDAExtension(Extension):
    def __init__(self, name, sources):
        super().__init__(name, sources=sources)


class BuildCUDA(build_ext):

    def build_extension(self, ext):

        ext_path = self.get_ext_fullpath(ext.name)

        os.makedirs(os.path.dirname(ext_path), exist_ok=True)

        cuda_home = os.environ.get("CUDA_HOME")

        if cuda_home is None:
            nvcc_path = subprocess.check_output(["which", "nvcc"], text=True ).strip()
            cuda_home = os.path.dirname(os.path.dirname(nvcc_path) )

        nvcc = os.path.join(cuda_home, "bin", "nvcc")
        nvcc = os.path.join(cuda_home, "bin", "nvcc")

        cmd = [
            nvcc,
            "-O2",
            "-arch=sm_60",
            "-shared",
            "-Xcompiler", "-fPIC",
            "-std=c++17",
            *ext.sources,
            "-o", ext_path,
            "-I" + pybind11.get_include(),
            "-I" + pybind11.get_include(user=True),
            "-I" + sysconfig.get_path("include"),
            "-I" + os.path.join(cuda_home, "include"),
            "-lm"
        ]

        subprocess.check_call(cmd)


setup(
    name="cudafeatures",
    version="1.0",
    ext_modules=[
        CUDAExtension(
            "cudafeatures",
            ["bindings.cpp", "cuda_features.cu"]
        )
    ],
    cmdclass={
        "build_ext": BuildCUDA
    }
)