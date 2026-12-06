#pragma once
/// @file device_kernels_ptx.hpp
/// @brief C++ accessor for generated CUDA nn inference PTX.
#include "device_kernels_ptx.h"

namespace datamunge::nn::detail {
/// @brief NUL-terminated PTX for loading as a CUDA module.
/// @see datamunge_nn_inference_ptx
inline constexpr const char* inference_ptx = datamunge_nn_inference_ptx;
} // namespace datamunge::nn::detail
