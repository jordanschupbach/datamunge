/// @file ramer_douglas_peucker.cpp
/// @brief C++ API over the C RDP producer (datamunge/algorithms/ramer_douglas_peucker.h).
#include <datamunge/algorithms/ramer_douglas_peucker.h>
#include <datamunge/algorithms/ramer_douglas_peucker.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical polyline simplification implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C producer on interleaved coordinates and converts its result.
/// @param points Ordered vertices.
/// @param epsilon Tolerance.
/// @param o Execution policies.
/// @param capture Retain actual split decisions.
/// @return Owned retained vertices and actual selected work.
RDPResult
solve(const std::vector<RDPPoint>& points, double epsilon, const RDPOptions& o, bool capture) {
  std::vector<double> xy;
  xy.reserve(2 * points.size());
  for (const auto& p : points) {
    xy.push_back(p.first);
    xy.push_back(p.second);
  }
  const datamunge_algorithms_RDPOptions c{o.max_points, o.max_distance_tests, o.max_trace_entries};
  datamunge_algorithms_RDPResult        r{};
  base::check(datamunge_algorithms_ramer_douglas_peucker_run(xy.data(), points.size(), epsilon, &c, capture, &r));
  struct Owner {
    datamunge_algorithms_RDPResult* p;
    ~Owner() { datamunge_algorithms_RDPResult_free(p); }
  } owner{&r};
  RDPResult out;
  out.points.reserve(r.count);
  for (std::size_t i = 0; i < r.count; ++i)
    out.points.emplace_back(r.points[2 * i], r.points[2 * i + 1]);
  out.indices.assign(r.indices, r.indices + r.count);
  out.steps.reserve(r.step_count);
  for (std::size_t i = 0; i < r.step_count; ++i) {
    const auto& s = r.steps[i];
    out.steps.push_back({s.lo, s.hi, s.farthest, s.distance, s.split});
  }
  out.distance_tests    = r.distance_tests;
  out.max_segment_error = r.max_segment_error;
  return out;
}
} // namespace
double rdp_segment_distance(const RDPPoint& p, const RDPPoint& a, const RDPPoint& b) {
  double d = 0;
  base::check(
      datamunge_algorithms_rdp_segment_distance(p.first, p.second, a.first, a.second, b.first, b.second, &d));
  return d;
}
RDPResult ramer_douglas_peucker_run(const std::vector<RDPPoint>& p, double e, const RDPOptions& o) {
  return solve(p, e, o, false);
}
RDPResult
ramer_douglas_peucker_trace(const std::vector<RDPPoint>& p, double e, const RDPOptions& o) {
  return solve(p, e, o, true);
}
std::vector<RDPPoint> ramer_douglas_peucker(const std::vector<RDPPoint>& p, double e) {
  return ramer_douglas_peucker_run(p, e).points;
}
std::vector<RDPPoint> rdp_waveform(std::size_t count, double step, std::size_t max_points) {
  double* xy = nullptr;
  base::check(datamunge_algorithms_rdp_waveform(count, step, max_points, &xy));
  struct Owner {
    double* p;
    ~Owner() { datamunge_free(p); }
  } owner{xy};
  std::vector<RDPPoint> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    out.emplace_back(xy[2 * i], xy[2 * i + 1]);
  return out;
}
} // namespace datamunge::algorithms
