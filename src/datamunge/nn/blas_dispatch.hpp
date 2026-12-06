#pragma once

/// @file blas_dispatch.hpp
/// @brief C++ access to the selected C instruction-set kernels.

#include <cstdint>

#include "blas_dispatch.h"

namespace datamunge::nn::detail {

using BlasKernels = datamunge_nn_BlasKernels;

/// Elements in one fixed DOT reduction chunk, independent of the thread count.
inline constexpr std::int64_t kDotChunk = DATAMUNGE_NN_DOT_CHUNK;

/// Returns the kernel set selected by the C dispatcher.
inline const BlasKernels& blas_kernels() {
  return *datamunge_nn_blas_kernels();
}

} // namespace datamunge::nn::detail
