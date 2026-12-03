/// @file summed_area_table.cpp
/// @brief C++ wrapper over the C integral-image recurrence (summed_area_table.h).
#include <cmath>
#include <datamunge/algorithms/summed_area_table.h>
#include <datamunge/algorithms/summed_area_table.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
SummedAreaTable::SummedAreaTable(
    const std::vector<std::vector<double>>& grid,
    const SummedAreaOptions&                options)
    : rows_(grid.size()), cols_(grid.empty() ? 0 : grid.front().size()) {
  // Row shapes (which the flat C layout cannot express) are checked here, in row order with
  // the finiteness check, exactly as before.
  for (const auto& row : grid) {
    if (row.size() != cols_)
      throw std::invalid_argument("summed-area ragged grid");
    for (double v : row)
      if (!std::isfinite(v))
        throw std::invalid_argument("summed-area finite grid");
  }
  std::vector<double> flat;
  flat.reserve(rows_ * cols_);
  for (const auto& row : grid) flat.insert(flat.end(), row.begin(), row.end());
  const datamunge_algorithms_SummedAreaOptions co{options.max_cells, options.max_records, options.capture};
  double*                                      prefix = nullptr;
  datamunge_algorithms_SummedAreaStep*         steps  = nullptr;
  std::size_t                                  count  = 0;
  base::check(datamunge_algorithms_summed_area_build(flat.data(), rows_, cols_, &co, &prefix, &steps, &count));
  base::CBuffer<double>                              owned_prefix(prefix);
  base::CBuffer<datamunge_algorithms_SummedAreaStep> owned_steps(steps);
  const auto                                         w = cols_ + 1;
  flat_.assign(prefix, prefix + (rows_ + 1) * w);
  s_.reserve(rows_ + 1);
  for (std::size_t r = 0; r <= rows_; ++r) s_.emplace_back(prefix + r * w, prefix + (r + 1) * w);
  steps_.reserve(count);
  for (std::size_t k = 0; k < count; ++k) {
    const auto& t = steps[k];
    steps_.push_back({t.row, t.col, t.input, t.above, t.left, t.diagonal, t.value});
  }
}
SummedAreaQuery
SummedAreaTable::query(std::size_t r0, std::size_t c0, std::size_t r1, std::size_t c1) const {
  datamunge_algorithms_SummedAreaQuery q{};
  base::check(datamunge_algorithms_summed_area_query(flat_.data(), rows_, cols_, r0, c0, r1, c1, &q));
  return {q.bottom_right, q.above, q.left, q.diagonal, q.value, q.lookups};
}
double SummedAreaTable::rect_sum(std::size_t r0, std::size_t c0, std::size_t r1, std::size_t c1)
    const {
  return query(r0, c0, r1, c1).value;
}
double SummedAreaTable::rect_mean(std::size_t r0, std::size_t c0, std::size_t r1, std::size_t c1)
    const {
  double out = 0;
  base::check(datamunge_algorithms_summed_area_rect_mean(flat_.data(), rows_, cols_, r0, c0, r1, c1, &out));
  return out;
}
std::size_t SummedAreaTable::rows() const noexcept {
  return rows_;
}
std::size_t SummedAreaTable::cols() const noexcept {
  return cols_;
}
const std::vector<std::vector<double>>& SummedAreaTable::prefix() const noexcept {
  return s_;
}
const std::vector<SummedAreaStep>& SummedAreaTable::steps() const noexcept {
  return steps_;
}
std::vector<std::vector<double>> summed_area_example_grid() {
  double data[36];
  datamunge_algorithms_summed_area_example_grid(data);
  std::vector<std::vector<double>> g;
  g.reserve(6);
  for (std::size_t r = 0; r < 6; ++r) g.emplace_back(data + r * 6, data + (r + 1) * 6);
  return g;
}
} // namespace datamunge::algorithms
