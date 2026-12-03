/// @file icp.cpp
/// @brief Planar ICP (wrapper over datamunge/geometry/icp.h).
#include <datamunge/geometry/icp.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/icp.h>

namespace datamunge::geometry {
namespace {
/// @brief Copy a C++ cloud into C records.
std::vector<datamunge_geometry_Point2D> cloud(const std::vector<Point2D>& v) {
  std::vector<datamunge_geometry_Point2D> c;
  c.reserve(v.size());
  for (const auto& p : v) c.push_back({p.x, p.y});
  return c;
}
/// @brief Convert C points.
std::vector<Point2D> points(const datamunge_geometry_Point2D* p, std::size_t n) {
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
/// @brief Convert a C pose.
IcpResult pose(const datamunge_geometry_IcpResult& r) {
  return {r.angle, {r.translation.x, r.translation.y}, r.iterations, r.rmse};
}
/// @brief Convert a C run.
IcpRun convert(const datamunge_geometry_IcpRun& c) {
  IcpRun r;
  r.result  = pose(c.result);
  r.aligned = points(c.aligned, c.aligned_count);
  r.stop    = static_cast<IcpStop>(c.stop);
  r.work    = {c.work.distance_evaluations, c.work.point_updates, c.work.diagnostic_distance_evaluations};
  return r;
}
} // namespace
IcpResult icp(
    const std::vector<Point2D>& source,
    const std::vector<Point2D>& target,
    int                         max_iters,
    double                      tol) {
  const auto s = cloud(source), t = cloud(target);
  const datamunge_geometry_IcpOptions o{0, 0};
  datamunge_geometry_IcpRun c{};
  base::check(datamunge_geometry_icp_run(s.data(), s.size(), t.data(), t.size(), max_iters, tol, &o, &c));
  datamunge_geometry_IcpRun_free(&c);
  return pose(c.result);
}
IcpRun icp_run(
    const std::vector<Point2D>& source,
    const std::vector<Point2D>& target,
    int                         max_iters,
    double                      tol,
    IcpOptions                  options) {
  const auto s = cloud(source), t = cloud(target);
  const datamunge_geometry_IcpOptions o{options.max_points, options.max_history_entries};
  datamunge_geometry_IcpRun c{};
  base::check(datamunge_geometry_icp_run(s.data(), s.size(), t.data(), t.size(), max_iters, tol, &o, &c));
  struct Guard {
    datamunge_geometry_IcpRun* p;
    ~Guard() { datamunge_geometry_IcpRun_free(p); }
  } guard{&c};
  return convert(c);
}
IcpTrace icp_trace(
    const std::vector<Point2D>& source,
    const std::vector<Point2D>& target,
    int                         max_iters,
    double                      tol,
    IcpOptions                  options) {
  const auto s = cloud(source), t = cloud(target);
  const datamunge_geometry_IcpOptions o{options.max_points, options.max_history_entries};
  datamunge_geometry_IcpTrace c{};
  base::check(datamunge_geometry_icp_trace(s.data(), s.size(), t.data(), t.size(), max_iters, tol, &o, &c));
  struct Guard {
    datamunge_geometry_IcpTrace* p;
    ~Guard() { datamunge_geometry_IcpTrace_free(p); }
  } guard{&c};
  IcpTrace out;
  out.source = source;
  out.target = target;
  out.run    = convert(c.run);
  out.steps.reserve(c.step_count);
  const std::size_t n = c.point_count;
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& cs = c.steps[i];
    IcpStep step;
    step.before = points(cs.before, n);
    step.target_indices.assign(cs.target_indices, cs.target_indices + n);
    step.after                   = points(cs.after, n);
    step.pre_rmse                = cs.pre_rmse;
    step.post_fixed_rmse         = cs.post_fixed_rmse;
    step.post_nearest_rmse       = cs.post_nearest_rmse;
    step.incremental_angle       = cs.incremental_angle;
    step.incremental_translation = {cs.incremental_translation.x, cs.incremental_translation.y};
    step.pose                    = pose(cs.pose);
    out.steps.push_back(std::move(step));
  }
  return out;
}
} // namespace datamunge::geometry
