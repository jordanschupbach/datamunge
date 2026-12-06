/// @file
/// @brief Validation and projection for a reserved constant feature.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "datamunge/nn/ops.hpp"

namespace datamunge::nn {

/// @brief A tabular feature column reserved for a fixed numeric value.
/// @par Example
/// @code
/// const dm::nn::ConstantFeature schema(1); // Require zero in column one.
/// @endcode
class ConstantFeature {
 public:
  /// @brief Define a reserved feature.
  /// @param column Zero-based feature index.
  /// @param value Required finite value.
  /// @throws std::invalid_argument Negative column index or nonfinite value.
  /// @par Example
  /// @code
  /// const dm::nn::ConstantFeature schema(1, 0.5);
  /// @endcode
  explicit ConstantFeature(std::int64_t column, double value = 0.0);

  /// @brief Return the indices of rows satisfying this feature rule.
  /// @param x CPU floating-point feature matrix [rows,features].
  /// @return Increasing row indices, on the host.
  /// @throws std::invalid_argument Invalid feature matrix.
  /// @par Example
  /// @code
  /// const auto matrix = dm::nn::tensor({4., 0., 5., 1.}, {2, 2});
  /// const auto valid = dm::nn::ConstantFeature(1).valid_rows(matrix); // {0}.
  /// @endcode
  std::vector<std::int64_t> valid_rows(const Tensor& x) const;

  /// @brief Restore the reserved column without changing the input tensor.
  /// @param x Floating-point feature matrix [rows,features].
  /// @return A matrix with the reserved column fixed to the schema value.
  /// @throws std::invalid_argument Invalid feature matrix.
  /// @par Example
  /// @code
  /// const auto matrix = dm::nn::tensor({4., 0., 5., 1.}, {2, 2});
  /// const auto projected = dm::nn::ConstantFeature(1).project(matrix); // {{4, 0}, {5, 0}}.
  /// @endcode
  Tensor project(const Tensor& x) const;

 private:
  std::int64_t column_; ///< Reserved feature index.
  double       value_;  ///< Required value.
};

} // namespace datamunge::nn
