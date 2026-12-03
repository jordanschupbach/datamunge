/// @file ordered_dither.cpp
/// @brief C++ API over the C Bayer dither (datamunge/algorithms/ordered_dither.h).
#include <datamunge/algorithms/ordered_dither.h>
#include <datamunge/algorithms/ordered_dither.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief C++ copy of a C result.
OrderedDitherResult convert(const datamunge_algorithms_OrderedDitherResult& r) {
  OrderedDitherResult out;
  const auto& w = r.work;
  out.work = {w.rows, w.cols, w.pixels, w.white, w.black, w.input_sum, w.output_sum};
  out.output.assign(w.rows, std::vector<int>(w.cols));
  for (std::size_t i = 0; i < w.rows; ++i)
    for (std::size_t j = 0; j < w.cols; ++j) out.output[i][j] = r.output[i * w.cols + j];
  return out;
}
/// @brief Owner of a C result.
struct ResultOwner {
  datamunge_algorithms_OrderedDitherResult r{};
  ~ResultOwner() { datamunge_algorithms_OrderedDitherResult_free(&r); }
};
/// @brief Owner of a C trace.
struct TraceOwner {
  datamunge_algorithms_OrderedDitherTrace t{};
  ~TraceOwner() { datamunge_algorithms_OrderedDitherTrace_free(&t); }
};
} // namespace

int bayer4_rank(std::size_t row, std::size_t col) noexcept { return datamunge_algorithms_bayer4_rank(row, col); }

double bayer4_threshold(std::size_t row, std::size_t col) noexcept {
  return datamunge_algorithms_bayer4_threshold(row, col);
}

std::vector<std::vector<int>> ordered_dither(const std::vector<std::vector<double>>& image) {
  return ordered_dither_work(image).output;
}

OrderedDitherResult ordered_dither_work(const std::vector<std::vector<double>>& image) {
  const auto rows = graphics::detail::rows(image);
  ResultOwner o;
  base::check(datamunge_algorithms_ordered_dither_work(rows.data(), rows.size(), &o.r));
  return convert(o.r);
}

OrderedDitherTrace ordered_dither_trace(const std::vector<std::vector<double>>& image, std::size_t max_entries) {
  const auto rows = graphics::detail::rows(image);
  TraceOwner o;
  base::check(datamunge_algorithms_ordered_dither_trace(rows.data(), rows.size(), max_entries, &o.t));
  OrderedDitherTrace t;
  t.captured_entries = o.t.captured_entries;
  t.input = image;
  t.result = convert(o.t.result);
  t.steps.reserve(o.t.step_count);
  for (std::size_t k = 0; k < o.t.step_count; ++k) {
    const auto& s = o.t.steps[k];
    t.steps.push_back({s.row, s.col, s.rank, s.input, s.threshold, s.output});
  }
  return t;
}

graphics::RPlot ordered_dither_image_plot(const std::vector<std::vector<int>>& image, std::size_t max_pixels) {
  std::vector<datamunge_cvec_i32> rows;
  rows.reserve(image.size());
  for (const auto& r : image) rows.push_back(datamunge_cvec_i32{r.data(), r.size(), 1});
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_ordered_dither_image_plot(b.c(), rows.data(), rows.size(), max_pixels));
  }
  return p;
}
} // namespace datamunge::algorithms
