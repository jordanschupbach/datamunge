/// @file xiaolin_wu_line.cpp
/// @brief C++ API over the C Wu line (datamunge/algorithms/xiaolin_wu_line.h).
#include <datamunge/algorithms/xiaolin_wu_line.h>
#include <datamunge/algorithms/xiaolin_wu_line.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace datamunge::algorithms {
static_assert(sizeof(WuPixel) == sizeof(datamunge_algorithms_WuPixel) && std::is_standard_layout_v<WuPixel>);
static_assert(offsetof(WuPixel, x) == offsetof(datamunge_algorithms_WuPixel, x));
static_assert(offsetof(WuPixel, y) == offsetof(datamunge_algorithms_WuPixel, y));
static_assert(offsetof(WuPixel, brightness) == offsetof(datamunge_algorithms_WuPixel, brightness));
static_assert(static_cast<int>(WuEndpointPolicy::FullColumns) == DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS);
static_assert(static_cast<int>(WuEndpointPolicy::ClippedColumns) == DATAMUNGE_ALGORITHMS_WU_CLIPPED_COLUMNS);

namespace {
/// @brief C pixels of a C++ pixel list (layout-identical, checked above).
const datamunge_algorithms_WuPixel* c(const std::vector<WuPixel>& v) noexcept {
  return reinterpret_cast<const datamunge_algorithms_WuPixel*>(v.data());
}
/// @brief Takes a library-allocated pixel array.
std::vector<WuPixel> take(datamunge_algorithms_WuPixel* p, std::size_t n) {
  base::CBuffer<datamunge_algorithms_WuPixel> owned(p);
  const auto* first = reinterpret_cast<const WuPixel*>(p);
  return n ? std::vector<WuPixel>(first, first + n) : std::vector<WuPixel>{};
}
/// @brief Reads and scales one numeric coordinate column.
std::vector<double> scaled_column(const dstruct::DataFrame& data, const std::string& name, int extent) {
  if (!data.has_column(name)) throw std::invalid_argument("Wu: missing coordinate column");
  const auto& column = data.get_column(name);
  std::vector<double> values;
  values.reserve(data.nrows());
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    values.push_back(column.at(i));
    if (!std::isfinite(values.back())) break; // C reports it before a later null cell is read
  }
  base::check(datamunge_algorithms_wu_scale_coordinates(values.data(), values.size(), extent));
  return values;
}
} // namespace

std::vector<WuPixel> xiaolin_wu_line(double x0, double y0, double x1, double y1) {
  return xiaolin_wu_line(x0, y0, x1, y1, WuEndpointPolicy::FullColumns);
}

std::vector<WuPixel> xiaolin_wu_line(double x0, double y0, double x1, double y1, WuEndpointPolicy endpoints) {
  datamunge_algorithms_WuPixel* p = nullptr;
  std::size_t n = 0;
  base::check(datamunge_algorithms_xiaolin_wu_line(x0, y0, x1, y1, static_cast<int>(endpoints), &p, &n));
  return take(p, n);
}

std::vector<WuPixel> wu_polyline(const dstruct::DataFrame& data, const std::string& x_column,
                                 const std::string& y_column, int width, int height, WuEndpointPolicy endpoints) {
  base::check(datamunge_algorithms_wu_check_viewport(static_cast<int>(endpoints), width, height));
  const auto x = scaled_column(data, x_column, width), y = scaled_column(data, y_column, height);
  datamunge_algorithms_WuPixel* p = nullptr;
  std::size_t n = 0;
  base::check(
      datamunge_algorithms_wu_polyline_scaled(x.data(), y.data(), x.size(), static_cast<int>(endpoints), &p, &n));
  return take(p, n);
}

dstruct::DataFrame wu_pixel_table(const std::vector<WuPixel>& pixels) {
  datamunge_algorithms_WuPixelTable t{};
  base::check(datamunge_algorithms_wu_pixel_table(c(pixels), pixels.size(), &t));
  struct Owner {
    datamunge_algorithms_WuPixelTable* p;
    ~Owner() { datamunge_algorithms_WuPixelTable_free(p); }
  } owner{&t};
  auto col = [&](const double* v) { return t.rows ? std::vector<double>(v, v + t.rows) : std::vector<double>{}; };
  dstruct::DataFrame result;
  result.add_column("x", col(t.x));
  result.add_column("y", col(t.y));
  result.add_column("weight", col(t.weight));
  return result;
}

graphics::RPlot wu_pixel_plot(const std::vector<WuPixel>& pixels) {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_algorithms_wu_pixel_plot(b.c(), c(pixels), pixels.size()));
  }
  return plot;
}
} // namespace datamunge::algorithms
