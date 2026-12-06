#pragma once

/// @file random_impl.hpp
/// @brief Private bridge to the native state of the C++ NN random generator.

#include <datamunge/nn/random.hpp>

namespace datamunge::nn::detail {

/// @brief Borrow the generator's native state for synchronous sampling.
struct GeneratorAccess {
  /// @brief Return the state owned by the supplied generator.
  static datamunge_nn_Generator* get(Generator& generator) { return &generator.native_; }
};

} // namespace datamunge::nn::detail
