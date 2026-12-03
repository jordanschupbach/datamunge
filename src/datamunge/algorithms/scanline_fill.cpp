/// @file scanline_fill.cpp
/// @brief Scanline polygon fill (wrapper over datamunge/algorithms/scanline_fill.h).
#include <datamunge/algorithms/scanline_fill.hpp>

#include <datamunge/algorithms/scanline_fill.h>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical checked native algorithm producers and owned outputs.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C rasterizer and convert its result.
/// @param p Borrowed polygon.
/// @param o Bounds and policies.
/// @param capture Retain rows.
/// @return Owned pixels/work/history.
ScanlineRun raster(const std::vector<Point2D>& p, const ScanlineOptions& o, bool capture) {
  std::vector<datamunge_algorithms_Point2D> cp;
  cp.reserve(p.size());
  for (const auto& v : p) cp.push_back({v.x, v.y});
  const datamunge_algorithms_ScanlineOptions co{o.min_x,         o.max_x,          o.min_y,
                                                o.max_y,         o.max_vertices,   o.max_scanlines,
                                                o.max_edge_tests, o.max_pixels,     o.max_trace_entries};
  datamunge_algorithms_ScanlineRun c{};
  base::check(datamunge_algorithms_scanline_fill_run(cp.data(), cp.size(), &co, capture ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_ScanlineRun* q;
    ~Guard() { datamunge_algorithms_ScanlineRun_free(q); }
  } guard{&c};
  ScanlineRun out;
  out.pixels.reserve(c.pixel_count);
  for (std::size_t i = 0; i < c.pixel_count; ++i) out.pixels.push_back({c.pixels[i].x, c.pixels[i].y});
  out.scanlines     = c.scanlines;
  out.edge_tests    = c.edge_tests;
  out.intersections = c.intersections;
  out.rows.reserve(c.row_count);
  for (std::size_t i = 0; i < c.row_count; ++i) {
    const auto& r = c.rows[i];
    ScanlineRow row;
    row.y      = r.y;
    row.center = r.center;
    row.crossings.assign(r.crossings, r.crossings + r.crossing_count);
    row.paired.reserve(r.paired_count);
    for (std::size_t k = 0; k < r.paired_count; ++k) row.paired.push_back({r.paired[k].first, r.paired[k].last});
    row.merged.reserve(r.merged_count);
    for (std::size_t k = 0; k < r.merged_count; ++k) row.merged.push_back({r.merged[k].first, r.merged[k].last});
    out.rows.push_back(std::move(row));
  }
  return out;
}
} // namespace
ScanlineRun scanline_fill_run(const std::vector<Point2D>& p, const ScanlineOptions& o) {
  return raster(p, o, false);
}
ScanlineRun scanline_fill_trace(const std::vector<Point2D>& p, const ScanlineOptions& o) {
  return raster(p, o, true);
}
std::vector<Pixel> scanline_fill(const std::vector<Point2D>& p) {
  return scanline_fill_run(p).pixels;
}
} // namespace datamunge::algorithms
