/// @file median_filter.cpp
/// @brief C++ wrapper over the C median filter (datamunge/algorithms/median_filter.h).

#include <datamunge/algorithms/median_filter.h>
#include <datamunge/algorithms/median_filter.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {
/// @brief Row-major copy of a rectangular image.
struct Flat {
  std::vector<int> data;        ///< Row-major values.
  std::size_t      rows{0};     ///< Rows.
  std::size_t      cols{0};     ///< Columns.
  bool             ragged{false}; ///< Whether rows differ in length.
};
/// @brief Flattens @p image, flagging ragged rows.
Flat flatten(const std::vector<std::vector<int>>& image) {
  Flat f;
  f.rows = image.size();
  f.cols = image.empty() ? 0 : image.front().size();
  for (const auto& row : image)
    if (row.size() != f.cols) {
      f.ragged = true;
      return f;
    }
  f.data.reserve(f.rows * f.cols);
  for (const auto& row : image)
    f.data.insert(f.data.end(), row.begin(), row.end());
  return f;
}
/// @brief Throws the ragged-shape error (after the C radius check for the filters).
[[noreturn]] void ragged_error() {
  throw std::invalid_argument("median-filter ragged image");
}
/// @brief Rebuilds a nested image.
std::vector<std::vector<int>> unflatten(const int* p, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<int>> out(rows);
  for (std::size_t r = 0; r < rows; ++r)
    out[r].assign(p + r * cols, p + (r + 1) * cols);
  return out;
}
/// @brief Copies a C analysis.
MedianFilterAnalysis from_c(const datamunge_algorithms_MedianFilterAnalysis& a) {
  MedianFilterAnalysis out;
  out.image = unflatten(a.image, a.rows, a.cols);
  out.work  = {a.work.pixels, a.work.samples, a.work.comparisons};
  return out;
}
/// @brief Converts a C summary.
MedianFilterImageSummary from_c(const datamunge_algorithms_MedianFilterImageSummary& s) {
  return {s.pixels, s.changed, s.extremes, s.mean_absolute_error, s.maximum_absolute_error};
}
/// @brief Flattens a filter input, reproducing the radius-then-shape validation order.
Flat filter_input(const std::vector<std::vector<int>>& image, int radius) {
  auto f = flatten(image);
  if (f.ragged) {
    if (radius < 0) {
      datamunge_algorithms_MedianFilterAnalysis a{};
      base::check(datamunge_algorithms_median_filter_analyze(nullptr, 0, 0, radius, &a));
    }
    ragged_error();
  }
  return f;
}
} // namespace
std::vector<std::vector<int>> median_filter(
    const std::vector<std::vector<int>>& image,
    int                                  radius) {
  return median_filter_analyze(image, radius).image;
}
MedianFilterAnalysis median_filter_analyze(const std::vector<std::vector<int>>& image, int radius) {
  const auto f = filter_input(image, radius);
  struct Owner {
    datamunge_algorithms_MedianFilterAnalysis a{};
    ~Owner() { datamunge_algorithms_MedianFilterAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_median_filter_analyze(f.data.data(), f.rows, f.cols, radius, &o.a));
  return from_c(o.a);
}
MedianFilterTrace
median_filter_trace(const std::vector<std::vector<int>>& image, int radius, std::size_t limit) {
  const auto f = filter_input(image, radius);
  struct Owner {
    datamunge_algorithms_MedianFilterTrace t{};
    ~Owner() { datamunge_algorithms_MedianFilterTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_median_filter_trace(f.data.data(), f.rows, f.cols, radius, limit, &o.t));
  MedianFilterTrace t;
  t.input    = unflatten(o.t.input, f.rows, f.cols);
  t.radius   = o.t.radius;
  t.analysis = from_c(o.t.analysis);
  t.samples.reserve(o.t.sample_count);
  for (std::size_t k = 0; k < o.t.sample_count; ++k) {
    const auto& s = o.t.samples[k];
    t.samples.push_back({s.output_row, s.output_col, s.source_row, s.source_col, s.value});
  }
  t.pixels.reserve(o.t.pixel_count);
  for (std::size_t k = 0; k < o.t.pixel_count; ++k) {
    const auto& p = o.t.pixels[k];
    t.pixels.push_back({p.row, p.col, p.first, p.count, p.median});
  }
  t.captured_entries = o.t.captured_entries;
  return t;
}
MedianFilterImageSummary median_filter_compare(
    const std::vector<std::vector<int>>& reference,
    const std::vector<std::vector<int>>& candidate) {
  const auto r = flatten(reference);
  if (r.ragged)
    ragged_error();
  const auto c = flatten(candidate);
  if (c.ragged)
    ragged_error();
  datamunge_algorithms_MedianFilterImageSummary s{};
  base::check(datamunge_algorithms_median_filter_compare(
      r.data.data(), r.rows, r.cols, c.data.data(), c.rows, c.cols, &s));
  return from_c(s);
}
MedianFilterDemo median_filter_demo() {
  struct Owner {
    datamunge_algorithms_MedianFilterDemo d{};
    ~Owner() { datamunge_algorithms_MedianFilterDemo_free(&d); }
  } o;
  base::check(datamunge_algorithms_median_filter_demo(&o.d));
  MedianFilterDemo out;
  out.clean            = unflatten(o.d.clean, 40, 40);
  out.noisy            = unflatten(o.d.noisy, 40, 40);
  out.filtered         = from_c(o.d.filtered);
  out.noisy_summary    = from_c(o.d.noisy_summary);
  out.filtered_summary = from_c(o.d.filtered_summary);
  out.corruptions      = o.d.corruptions;
  return out;
}
} // namespace datamunge::algorithms
