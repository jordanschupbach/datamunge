/// @file floyd_steinberg.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/floyd_steinberg.h).
#include <datamunge/algorithms/floyd_steinberg.h>
#include <datamunge/algorithms/floyd_steinberg.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

/// @brief Row pointers and widths of a nested image (no copy of the values).
template <class T>
struct Rows {
  std::vector<const T*>    data;
  std::vector<std::size_t> widths;
  explicit Rows(const std::vector<std::vector<T>>& image) {
    data.reserve(image.size());
    widths.reserve(image.size());
    for (const auto& row : image) {
      data.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};

template <class T>
std::vector<std::vector<T>> nested(const T* data, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<T>> out;
  out.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    if (cols) out.emplace_back(data + i * cols, data + (i + 1) * cols);
    else out.emplace_back();
  }
  return out;
}

FloydSteinbergNeighbor convert(const datamunge_algorithms_FloydSteinbergNeighbor& n) {
  return {n.direction, n.numerator, n.in_bounds, n.row, n.col};
}

FloydSteinbergWork convert(const datamunge_algorithms_FloydSteinbergWork& w) {
  FloydSteinbergWork out;
  out.rows             = w.rows;
  out.cols             = w.cols;
  out.pixels           = w.pixels;
  out.white            = w.white;
  out.black            = w.black;
  out.neighbor_slots   = w.neighbor_slots;
  out.updates          = w.updates;
  out.discarded_slots  = w.discarded_slots;
  out.input_sum        = w.input_sum;
  out.output_sum       = w.output_sum;
  out.boundary_loss    = w.boundary_loss;
  out.balance_residual = w.balance_residual;
  out.working_min      = w.working_min;
  out.working_max      = w.working_max;
  return out;
}

/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_FloydSteinbergTrace t{};
  ~TraceOwner() { datamunge_algorithms_FloydSteinbergTrace_free(&t); }
};
} // namespace

FloydSteinbergStencil floyd_steinberg_stencil(
    std::size_t rows,
    std::size_t cols,
    std::size_t row,
    std::size_t col) noexcept {
  const auto            c = datamunge_algorithms_floyd_steinberg_stencil(rows, cols, row, col);
  FloydSteinbergStencil s;
  s.count = c.count;
  for (std::size_t k = 0; k < c.count; ++k) s.candidates[k] = convert(c.candidates[k]);
  return s;
}

std::vector<std::vector<int>> floyd_steinberg_dither(std::vector<std::vector<double>> image) {
  return floyd_steinberg_work(image).output;
}

FloydSteinbergResult floyd_steinberg_work(const std::vector<std::vector<double>>& image) {
  const Rows<double>                      rows(image);
  int*                                    output = nullptr;
  datamunge_algorithms_FloydSteinbergWork w{};
  b::check(datamunge_algorithms_floyd_steinberg_work(rows.data.data(), rows.widths.data(), image.size(), &output, &w));
  b::CBuffer<int>      owned(output);
  FloydSteinbergResult r;
  r.work   = convert(w);
  r.output = nested<int>(output, w.rows, w.cols);
  return r;
}

FloydSteinbergTrace floyd_steinberg_trace(
    const std::vector<std::vector<double>>& image,
    std::size_t                             cap) {
  const Rows<double> rows(image);
  TraceOwner         o;
  b::check(datamunge_algorithms_floyd_steinberg_trace(rows.data.data(), rows.widths.data(), image.size(), cap, &o.t));
  const auto&         t = o.t;
  FloydSteinbergTrace out;
  out.work   = convert(t.work);
  out.input  = nested<double>(t.input, t.work.rows, t.work.cols);
  out.output = nested<int>(t.output, t.work.rows, t.work.cols);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto&        s = t.steps[i];
    FloydSteinbergStep step;
    step.row                 = s.row;
    step.col                 = s.col;
    step.value_before        = s.value_before;
    step.quantized           = s.quantized;
    step.error               = s.error;
    step.discarded_numerator = s.discarded_numerator;
    step.boundary_loss       = s.boundary_loss;
    step.update_begin        = s.update_begin;
    step.update_end          = s.update_end;
    out.steps.push_back(step);
  }
  out.updates.reserve(t.update_count);
  for (std::size_t i = 0; i < t.update_count; ++i) {
    const auto& u = t.updates[i];
    out.updates.push_back({u.direction, u.row, u.col, u.value_before, u.transfer, u.value_after});
  }
  return out;
}

std::vector<std::vector<int>> threshold_dither(const std::vector<std::vector<double>>& image) {
  const Rows<double> rows(image);
  int*               output = nullptr;
  b::check(datamunge_algorithms_threshold_dither(rows.data.data(), rows.widths.data(), image.size(), &output));
  b::CBuffer<int> owned(output);
  return nested<int>(output, image.size(), image.empty() ? 0 : image.front().size());
}

std::vector<std::vector<double>> dither_gradient(std::size_t rows, std::size_t cols, std::size_t cap) {
  double* out = nullptr;
  b::check(datamunge_algorithms_dither_gradient(rows, cols, cap, &out));
  b::CBuffer<double> owned(out);
  return nested<double>(out, rows, cols);
}

DitherRegionStats dither_region_stats(
    const std::vector<std::vector<double>>& input,
    const std::vector<std::vector<int>>&    output,
    std::size_t                             first,
    std::size_t                             last) {
  const Rows<double>                     in(input);
  const Rows<int>                        outr(output);
  datamunge_algorithms_DitherRegionStats s{};
  b::check(datamunge_algorithms_dither_region_stats(in.data.data(), in.widths.data(), input.size(), outr.data.data(),
                                                    outr.widths.data(), output.size(), first, last, &s));
  DitherRegionStats r;
  r.pixels         = s.pixels;
  r.white          = s.white;
  r.black          = s.black;
  r.input_mean     = s.input_mean;
  r.output_mean    = s.output_mean;
  r.white_fraction = s.white_fraction;
  r.mean_error     = s.mean_error;
  return r;
}
} // namespace datamunge::algorithms
