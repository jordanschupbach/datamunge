#pragma once
/// @file chunked_attention_ptx.hpp
/// @brief C++ accessor for generated CUDA chunked attention PTX.
#include <datamunge/nn/detail/chunked_attention_ptx.h>

namespace datamunge::nn::detail {
/// @brief NUL-terminated PTX for loading as a CUDA module.
/// @see datamunge_nn_chunked_attention_ptx
inline constexpr const char* chunked_attention_ptx = datamunge_nn_chunked_attention_ptx;
} // namespace datamunge::nn::detail
