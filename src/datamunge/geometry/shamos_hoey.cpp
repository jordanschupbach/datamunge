/// @file shamos_hoey.cpp
/// @brief Shamos-Hoey sweep (wrapper over datamunge/geometry/shamos_hoey.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/shamos_hoey.h>
#include <datamunge/geometry/shamos_hoey.hpp>
namespace datamunge::geometry {
namespace {
static_assert(sizeof(std::pair<Point2D, Point2D>) == 2 * sizeof(datamunge_geometry_Point2D));
/// @brief Runs the C sweep and converts the result.
ShamosRun sweep(const std::vector<std::pair<Point2D, Point2D>>& input, const ShamosOptions& options, bool trace) {
  const datamunge_geometry_ShamosOptions o{options.max_segments, options.max_pair_tests, options.max_height_tests,
                                           options.max_trace_entries};
  datamunge_geometry_ShamosRun c{};
  base::check(datamunge_geometry_shamos_hoey_run(reinterpret_cast<const datamunge_geometry_Point2D*>(input.data()),
                                                 input.size(), &o, trace, &c));
  base::Handle<datamunge_geometry_ShamosRun, datamunge_geometry_ShamosRun_free> owned(&c);
  ShamosRun r;
  r.found            = c.found;
  r.first            = c.first;
  r.second           = c.second;
  r.events_processed = c.events_processed;
  r.pair_tests       = c.pair_tests;
  r.height_tests     = c.height_tests;
  r.rotations        = c.rotations;
  r.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    r.events.push_back({e.x, static_cast<ShamosEventKind>(e.kind), e.segment, e.active_after, e.tree_height_after});
  }
  r.heights.reserve(c.height_count);
  for (std::size_t i = 0; i < c.height_count; ++i)
    r.heights.push_back({c.heights[i].segment, c.heights[i].other, c.heights[i].sign});
  r.pairs.reserve(c.pair_count);
  for (std::size_t i = 0; i < c.pair_count; ++i)
    r.pairs.push_back({c.pairs[i].first, c.pairs[i].second, c.pairs[i].intersects});
  return r;
}
} // namespace
ShamosRun shamos_hoey_run(
    const std::vector<std::pair<Point2D, Point2D>>& input,
    const ShamosOptions&                            options) {
  return sweep(input, options, false);
}
ShamosRun shamos_hoey_trace(
    const std::vector<std::pair<Point2D, Point2D>>& input,
    const ShamosOptions&                            options) {
  return sweep(input, options, true);
}
bool any_segments_intersect(const std::vector<std::pair<Point2D, Point2D>>& input) {
  return shamos_hoey_run(input).found;
}
std::vector<std::pair<Point2D, Point2D>>
shamos_horizontal_segments(std::size_t count, double gap, double length, std::size_t cap) {
  datamunge_geometry_Point2D* p = nullptr;
  base::check(datamunge_geometry_shamos_horizontal_segments(count, gap, length, cap, &p));
  const base::CBuffer<datamunge_geometry_Point2D> owned(p);
  std::vector<std::pair<Point2D, Point2D>>        out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) out.push_back({{p[2 * i].x, p[2 * i].y}, {p[2 * i + 1].x, p[2 * i + 1].y}});
  return out;
}
} // namespace datamunge::geometry
