/// @file painters_algorithm.cpp
/// @brief C++ API over the C painter's algorithm (datamunge/algorithms/painters_algorithm.h).
#include <datamunge/algorithms/painters_algorithm.h>
#include <datamunge/algorithms/painters_algorithm.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
static_assert(sizeof(DepthRect) == sizeof(datamunge_algorithms_DepthRect));
/// @brief Converts C++ rectangles to C rectangles.
/// @param rects The rectangles.
/// @return The C copies.
std::vector<datamunge_algorithms_DepthRect> crects(const std::vector<DepthRect>& rects) {
  std::vector<datamunge_algorithms_DepthRect> c;
  c.reserve(rects.size());
  for (const auto& r : rects) c.push_back({r.x0, r.y0, r.x1, r.y1, r.depth, r.color});
  return c;
}
/// @brief Converts and releases a C trace.
/// @param t The C trace (freed here).
/// @return The C++ trace.
PainterTrace take(datamunge_algorithms_PainterTrace& t) {
  struct Owner {
    datamunge_algorithms_PainterTrace* p;
    ~Owner() { datamunge_algorithms_PainterTrace_free(p); }
  } owner{&t};
  PainterTrace r;
  r.order.assign(t.order, t.order + t.order_size);
  r.raster.reserve(static_cast<std::size_t>(t.height));
  for (int y = 0; y < t.height; ++y) {
    const int* row = t.raster + static_cast<std::size_t>(y) * static_cast<std::size_t>(t.width);
    r.raster.emplace_back(row, row + t.width);
  }
  r.writes.reserve(t.write_count);
  for (std::size_t i = 0; i < t.write_count; ++i) {
    const auto& w = t.writes[i];
    r.writes.push_back({w.object, w.x, w.y, w.before, w.after});
  }
  return r;
}
} // namespace
std::vector<int> painter_order(const std::vector<double>& depths) {
  std::vector<int> order(depths.size());
  base::check(datamunge_algorithms_painter_order(depths.data(), depths.size(), order.data()));
  return order;
}
std::vector<std::vector<int>> painter_render(const std::vector<DepthRect>& r, int w, int h) {
  const auto c = crects(r);
  datamunge_algorithms_PainterTrace t{};
  base::check(datamunge_algorithms_painter_render(c.data(), c.size(), w, h, &t));
  return take(t).raster;
}
PainterTrace painter_trace(const std::vector<DepthRect>& r, int w, int h, std::size_t cap) {
  const auto c = crects(r);
  datamunge_algorithms_PainterTrace t{};
  base::check(datamunge_algorithms_painter_trace(c.data(), c.size(), w, h, cap, &t));
  return take(t);
}
} // namespace datamunge::algorithms
