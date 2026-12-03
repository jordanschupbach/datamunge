/// @file cone_algorithm.cpp
/// @brief Cone surface detection (wrapper over datamunge/geometry/cone_algorithm.h).
#include <datamunge/geometry/cone_algorithm.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/cone_algorithm.h>

namespace datamunge::geometry {
namespace {
/// @brief Copy a C++ cloud into C records.
std::vector<datamunge_geometry_Point2D> cloud(const std::vector<Point2D>& v) {
  std::vector<datamunge_geometry_Point2D> c;
  c.reserve(v.size());
  for (const auto& p : v) c.push_back({p.x, p.y});
  return c;
}
/// @brief Convert a C analysis.
ConeSurfaceAnalysis convert(const datamunge_geometry_ConeSurfaceAnalysis& c) {
  ConeSurfaceAnalysis a;
  a.surface.assign(c.surface, c.surface + c.point_count);
  a.points.reserve(c.point_count);
  for (std::size_t i = 0; i < c.point_count; ++i) {
    const auto&      s = c.points[i];
    ConePointSummary p;
    p.index        = s.index;
    p.point        = {s.point.x, s.point.y};
    p.neighbors    = s.neighbors;
    p.coincident   = s.coincident;
    p.largest_gap  = s.largest_gap;
    p.gap_start    = s.gap_start;
    p.gap_from     = s.gap_from;
    p.gap_to       = s.gap_to;
    p.insufficient = s.insufficient;
    p.surface      = s.surface;
    a.points.push_back(p);
  }
  const auto& w = c.work;
  a.work        = {w.validated_points, w.pair_visits,       w.coincident_visits, w.distance_evaluations,
                   w.angle_evaluations, w.sort_calls, w.gap_tests};
  return a;
}
} // namespace

std::vector<char> cone_surface_points(const std::vector<Point2D>& pts, double radius, double gap_threshold) {
  const auto c    = cloud(pts);
  char*      mask = nullptr;
  base::check(datamunge_geometry_cone_surface_points(c.data(), c.size(), radius, gap_threshold, &mask));
  base::CBuffer<char> owned(mask);
  return std::vector<char>(mask, mask + pts.size());
}

ConeSurfaceAnalysis cone_surface_analyze(const std::vector<Point2D>& pts, double radius, long double gap_threshold,
                                         ConeSurfaceLimits limits) {
  const auto                                 c = cloud(pts);
  const datamunge_geometry_ConeSurfaceLimits l{limits.max_pair_visits, limits.max_directions};
  datamunge_geometry_ConeSurfaceAnalysis     a{};
  base::check(datamunge_geometry_cone_surface_analyze(c.data(), c.size(), radius, gap_threshold, &l, &a));
  struct Guard {
    datamunge_geometry_ConeSurfaceAnalysis* p;
    ~Guard() { datamunge_geometry_ConeSurfaceAnalysis_free(p); }
  } guard{&a};
  return convert(a);
}

ConeSurfaceTrace cone_surface_trace(const std::vector<Point2D>& pts, double radius, long double gap_threshold,
                                    ConeSurfaceLimits limits) {
  const auto                                 c = cloud(pts);
  const datamunge_geometry_ConeSurfaceLimits l{limits.max_pair_visits, limits.max_directions};
  datamunge_geometry_ConeSurfaceTrace        t{};
  base::check(datamunge_geometry_cone_surface_trace(c.data(), c.size(), radius, gap_threshold, &l, &t));
  struct Guard {
    datamunge_geometry_ConeSurfaceTrace* p;
    ~Guard() { datamunge_geometry_ConeSurfaceTrace_free(p); }
  } guard{&t};
  ConeSurfaceTrace out;
  out.analysis = convert(t.analysis);
  const std::size_t n = t.analysis.point_count;
  out.directions.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = t.direction_offsets[i]; k < t.direction_offsets[i + 1]; ++k) {
      const auto& d = t.directions[k];
      out.directions[i].push_back({d.index, {d.point.x, d.point.y}, d.distance, d.angle});
    }
  return out;
}

std::vector<Point2D> sample_disk_candidates(std::size_t trials, double radius, std::uint32_t seed,
                                            std::size_t max_trials) {
  datamunge_geometry_Point2D* p = nullptr;
  std::size_t                 n = 0;
  base::check(datamunge_geometry_sample_disk_candidates(trials, radius, seed, max_trials, &p, &n));
  base::CBuffer<datamunge_geometry_Point2D> owned(p);
  std::vector<Point2D>                      out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}

RadialFlagSummary radial_flag_summary(const std::vector<Point2D>& pts, const std::vector<char>& flags,
                                      double inner_radius, double outer_radius, Point2D center) {
  const auto                           c = cloud(pts);
  datamunge_geometry_RadialFlagSummary r{};
  base::check(datamunge_geometry_radial_flag_summary(c.data(), c.size(), flags.data(), flags.size(), inner_radius,
                                                     outer_radius, {center.x, center.y}, &r));
  RadialFlagSummary out;
  out.point_count        = r.point_count;
  out.flagged_points     = r.flagged_points;
  out.inner_points       = r.inner_points;
  out.inner_flagged      = r.inner_flagged;
  out.outer_points       = r.outer_points;
  out.outer_flagged      = r.outer_flagged;
  out.has_flagged        = r.has_flagged;
  out.min_flagged_radius = r.min_flagged_radius;
  out.max_flagged_radius = r.max_flagged_radius;
  return out;
}
} // namespace datamunge::geometry
