#pragma once
/// @file cuda_blas_ptx.hpp
/// @brief C++ accessor for generated CUDA GEMM PTX for Context::matmul.
#include "cuda_blas_ptx.h"

namespace datamunge::compute::detail {
/// @brief NUL-terminated PTX for loading as a CUDA module.
/// @see datamunge_compute_blas_ptx
inline constexpr const char* blas_ptx = datamunge_compute_blas_ptx;
} // namespace datamunge::compute::detail
