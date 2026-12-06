#pragma once

/// @file vector_math.hpp
/// @brief Typed C++ forwarding adapters for native vector kernels.

#include "vector_math.h"

#include <cstdint>
#include <type_traits>

namespace datamunge::nn::detail {

/// @brief Sum numeric values using the native widening and lane order.
template<typename T>
double sum_values(const T* values, std::int64_t count) {
  if constexpr (std::is_same_v<T, float>)
    return datamunge_nn_sum_f32(values, count);
  else
    return datamunge_nn_sum_f64(values, count);
}

/// @brief Find the maximum including NaN propagation.
template<typename T>
T max_values(const T* source, std::int64_t count) {
  if constexpr (std::is_same_v<T, float>)
    return datamunge_nn_max_f32(source, count);
  else
    return datamunge_nn_max_f64(source, count);
}

/// @brief Apply the exponential over contiguous storage.
template<typename T>
void exp_values(const T* source, T* dest, std::int64_t count) {
  if constexpr (std::is_same_v<T, float>)
    datamunge_nn_exp_f32(source, dest, count);
  else
    datamunge_nn_exp_f64(source, dest, count);
}

/// @brief Apply the hyperbolic tangent over contiguous storage.
template<typename T>
void tanh_values(const T* source, T* dest, std::int64_t count) {
  if constexpr (std::is_same_v<T, float>)
    datamunge_nn_tanh_f32(source, dest, count);
  else
    datamunge_nn_tanh_f64(source, dest, count);
}

/// @brief Apply the stable sigmoid over contiguous storage.
template<typename T>
void sigmoid_values(const T* source, T* dest, std::int64_t count) {
  if constexpr (std::is_same_v<T, float>)
    datamunge_nn_sigmoid_f32(source, dest, count);
  else
    datamunge_nn_sigmoid_f64(source, dest, count);
}

} // namespace datamunge::nn::detail
