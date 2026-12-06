#pragma once
/// @file translated_grid_2d.hpp
/// @brief Deterministic translated rectangular grids for native spatial examples.
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/translated_grid_2d.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace datamunge::datasets {
/// @brief Replicate a two-dimensional rectangular grid about each supplied centre.
/// Rows are ordered by centre, grid row, then grid column. Coordinate formulas are
/// centre[0]+x_step*column+x_offset and centre[1]+y_step*row+y_offset, evaluated in
/// double. Negative/zero steps are allowed. This is a deterministic lattice, not a
/// Gaussian sample. Empty centres or a zero axis count return empty after validation.
/// Inputs are borrowed/unchanged; owned output uses O(k*rows*columns) work/storage,
/// with no RNG or shared state. Generated nonfinite coordinates throw.
/// @param centres Finite two-coordinate centres, possibly empty.
/// @param columns Number of columns per translated grid.
/// @param rows Number of rows per translated grid.
/// @param x_step Finite signed horizontal spacing.
/// @param y_step Finite signed vertical spacing.
/// @param x_offset Finite horizontal offset from each centre; default zero.
/// @param y_offset Finite vertical offset from each centre; default zero.
/// @return Owned two-coordinate rows in centre/row/column order.
/// @throws std::invalid_argument Centre width differs from two or any scalar is nonfinite.
/// @throws std::length_error Nonempty total point count overflows size_t.
/// @throws std::overflow_error A generated coordinate is nonfinite.
/// @par Example
/// @code
/// const auto p=dm::datasets::translated_grid_2d({{0,0}},2,2,1,2);
/// std::print("{}\n",p); // [[0, 0], [1, 0], [0, 2], [1, 2]]
/// @endcode
/// @see gaussian_blobs()
inline std::vector<std::vector<double>> translated_grid_2d(const std::vector<std::vector<double>>& centres,
    std::size_t columns,std::size_t rows,double x_step,double y_step,double x_offset=0,double y_offset=0) {
  std::vector<double> packed;
  const bool rectangular = std::all_of(centres.begin(), centres.end(),
                                      [](const auto& centre) { return centre.size() == 2; });
  if (rectangular) {
    packed.reserve(centres.size() * 2);
    for (const auto& centre : centres)
      packed.insert(packed.end(), centre.begin(), centre.end());
  }
  // A ragged input is reported through the same C validation as a wrong width.
  const auto input = datamunge_cmat_f64_of(packed.data(), centres.size(), rectangular ? 2 : 0);
  std::vector<std::vector<double>> out;
  const bool exceeds_capacity = columns && rows && centres.size() > out.max_size() / columns / rows;
  datamunge_mat_f64 points{};
  // Validate the coordinates and spacing first, even when the C++ result cannot fit.
  base::check(datamunge_datasets_translated_grid_2d(
      input, columns, exceeds_capacity ? 0 : rows, x_step, y_step, x_offset, y_offset, &points));
  const base::CBuffer<double> storage(points.data);
  if (exceeds_capacity)
    throw std::length_error("translated_grid_2d: point count overflow");
  out.reserve(points.rows);
  for (std::size_t i = 0; i < points.rows; ++i)
    out.emplace_back(points.data + 2 * i, points.data + 2 * i + 2);
  return out;
}
} // namespace datamunge::datasets
