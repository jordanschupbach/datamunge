/// @file sobel.cpp
/// @brief C++ wrappers over the C checked Sobel producer (sobel.h).
#include <cmath>
#include <datamunge/algorithms/sobel.h>
#include <datamunge/algorithms/sobel.hpp>
#include <datamunge/base/bridge.hpp>
#include <limits>
#include <stdexcept>
/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
namespace {
/// @brief Flatten a row-major image, reproducing the validation order when rows are ragged.
/// @param image Borrowed image.
/// @param limit Zero or complete cell policy.
/// @return Flat copy.
std::vector<double> flatten(const std::vector<std::vector<double>>& image, std::size_t limit) {
  const auto rows = image.size(), cols = rows ? image.front().size() : 0;
  for (std::size_t k = 0; k < rows; ++k)
    if (image[k].size() != cols) {
      if (cols && rows > std::numeric_limits<std::size_t>::max() / cols)
        throw std::length_error("sobel: cells capacity");
      if (limit && rows * cols > limit)
        throw std::length_error("sobel: cells policy");
      for (std::size_t i = 0; i < k; ++i)
        for (double v : image[i])
          if (!std::isfinite(v))
            throw std::invalid_argument("sobel: finite intensity");
      throw std::invalid_argument("sobel: rectangular image");
    }
  std::vector<double> flat;
  flat.reserve(rows * cols);
  for (const auto& row : image)
    flat.insert(flat.end(), row.begin(), row.end());
  return flat;
}
/// @brief Rebuild rows from a flat row-major array.
std::vector<std::vector<double>> grid(const double* p, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<double>> out;
  out.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i)
    out.emplace_back(p + i * cols, p + (i + 1) * cols);
  return out;
}
/// @brief Run the C producer and convert the owned result.
SobelRun run(const std::vector<std::vector<double>>& image, const SobelOptions& o, bool capture) {
  const auto rows = image.size(), cols = rows ? image.front().size() : 0;
  const auto flat = flatten(image, o.max_pixels);
  datamunge_algorithms_SobelRun c{};
  base::check(datamunge_algorithms_sobel_run(flat.data(), rows, cols, {o.max_pixels, o.max_history_values},
                                             capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SobelRun* r;
    ~Free() { datamunge_algorithms_SobelRun_free(r); }
  } guard{&c};
  SobelRun r;
  r.result.gx         = grid(c.gx, rows, cols);
  r.result.gy         = grid(c.gy, rows, cols);
  r.result.magnitude  = grid(c.magnitude, rows, cols);
  r.interior_pixels   = c.interior_pixels;
  r.sample_visits     = c.sample_visits;
  r.maximum_magnitude = c.maximum_magnitude;
  r.history.reserve(c.history_size);
  for (std::size_t k = 0; k < c.history_size; ++k) {
    const auto& h = c.history[k];
    SobelPixel  p;
    p.row    = h.row;
    p.column = h.column;
    for (std::size_t i = 0; i < 9; ++i) {
      p.horizontal_terms[i] = h.horizontal_terms[i];
      p.vertical_terms[i]   = h.vertical_terms[i];
    }
    p.gx        = h.gx;
    p.gy        = h.gy;
    p.magnitude = h.magnitude;
    r.history.push_back(p);
  }
  return r;
}
} // namespace
SobelRun sobel_run(const std::vector<std::vector<double>>& image, const SobelOptions& o) {
  return run(image, o, false);
}
SobelRun sobel_trace(const std::vector<std::vector<double>>& image, const SobelOptions& o) {
  return run(image, o, true);
}
SobelResult sobel(const std::vector<std::vector<double>>& image) {
  return sobel_run(image).result;
}
std::vector<std::vector<double>> sobel_square_example() {
  double values[1024];
  datamunge_algorithms_sobel_square_example(values);
  return grid(values, 32, 32);
}
SobelEdges sobel_edges(const SobelResult& r, double fraction) {
  const auto rows = r.magnitude.size(), cols = rows ? r.magnitude.front().size() : 0;
  const auto flat = flatten(r.magnitude, 1000000);
  datamunge_algorithms_SobelEdges c{};
  base::check(datamunge_algorithms_sobel_edges(flat.data(), rows, cols, fraction, &c));
  struct Free {
    datamunge_algorithms_SobelEdges* e;
    ~Free() { datamunge_algorithms_SobelEdges_free(e); }
  } guard{&c};
  SobelEdges out;
  out.threshold = c.threshold;
  out.maximum   = c.maximum;
  out.pixels.reserve(c.pixels_size);
  for (std::size_t k = 0; k < c.pixels_size; ++k)
    out.pixels.push_back({c.pixels[2 * k], c.pixels[2 * k + 1]});
  return out;
}
} // namespace datamunge::algorithms
