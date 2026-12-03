/// @file laplacian_smoothing.cpp
/// @brief Laplacian smoothing (wrapper over datamunge/geometry/laplacian_smoothing.h).
#include <datamunge/geometry/laplacian_smoothing.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/laplacian_smoothing.h>

#include <algorithm>

namespace datamunge::geometry {
namespace {
/// @brief Borrowed C views of the C++ inputs.
struct Views {
  std::vector<datamunge_geometry_Point2D> points; ///< Copied points.
  std::vector<const int*>                 rows;   ///< Neighbour row pointers.
  std::vector<std::size_t>                sizes;  ///< Neighbour row lengths.
  /// @brief Build views of @p vertices and @p neighbors.
  Views(const std::vector<Point2D>& vertices, const std::vector<std::vector<int>>& neighbors) {
    points.reserve(vertices.size());
    for (const auto& p : vertices) points.push_back({p.x, p.y});
    rows.reserve(neighbors.size());
    sizes.reserve(neighbors.size());
    for (const auto& r : neighbors) {
      rows.push_back(r.data());
      sizes.push_back(r.size());
    }
  }
};
/// @brief Convert C points.
std::vector<Point2D> points(const datamunge_geometry_Point2D* p, std::size_t n) {
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
  return out;
}
/// @brief Convert C counters.
LaplacianWork work(const datamunge_geometry_LaplacianWork& w) {
  return {w.sweeps, w.updated_vertices, w.pinned_skips, w.isolated_skips, w.neighbor_reads, w.energy_edges};
}
/// @brief Run the C analysis.
LaplacianAnalysis analyze(const std::vector<Point2D>& vertices, const std::vector<std::vector<int>>& neighbors,
                          const std::vector<char>& fixed, double lambda, int iterations) {
  const Views v(vertices, neighbors);
  datamunge_geometry_LaplacianAnalysis c{};
  base::check(datamunge_geometry_laplacian_smooth_analyze(v.points.data(), v.points.size(), v.rows.data(),
                                                          v.sizes.data(), v.rows.size(), fixed.data(), fixed.size(),
                                                          lambda, iterations, &c));
  struct Guard {
    datamunge_geometry_LaplacianAnalysis* p;
    ~Guard() { datamunge_geometry_LaplacianAnalysis_free(p); }
  } guard{&c};
  LaplacianAnalysis out;
  out.vertices = points(c.vertices, c.vertex_count);
  out.work     = work(c.work);
  return out;
}
} // namespace
std::vector<Point2D> laplacian_smooth(
    const std::vector<Point2D>&          vertices,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<char>&             fixed,
    double                               lambda,
    int                                  iterations) {
  return analyze(vertices, neighbors, fixed, lambda, iterations).vertices;
}
double dirichlet_energy(
    const std::vector<Point2D>&          vertices,
    const std::vector<std::vector<int>>& neighbors) {
  const Views v(vertices, neighbors);
  double out = 0;
  base::check(datamunge_geometry_dirichlet_energy(v.points.data(), v.points.size(), v.rows.data(), v.sizes.data(),
                                                  v.rows.size(), &out));
  return out;
}
LaplacianAnalysis laplacian_smooth_analyze(
    const std::vector<Point2D>&          vertices,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<char>&             fixed,
    double                               lambda,
    int                                  iterations) {
  return analyze(vertices, neighbors, fixed, lambda, iterations);
}
LaplacianTrace laplacian_smooth_trace(
    const std::vector<Point2D>&          vertices,
    const std::vector<std::vector<int>>& neighbors,
    const std::vector<char>&             fixed,
    double                               lambda,
    int                                  iterations,
    std::size_t                          max_entries) {
  const Views v(vertices, neighbors);
  datamunge_geometry_LaplacianTrace c{};
  base::check(datamunge_geometry_laplacian_smooth_trace(v.points.data(), v.points.size(), v.rows.data(),
                                                        v.sizes.data(), v.rows.size(), fixed.data(), fixed.size(),
                                                        lambda, iterations, max_entries, &c));
  struct Guard {
    datamunge_geometry_LaplacianTrace* p;
    ~Guard() { datamunge_geometry_LaplacianTrace_free(p); }
  } guard{&c};
  const std::size_t n = c.vertex_count;
  LaplacianTrace out;
  out.neighbors = neighbors;
  out.fixed.assign(n, 0);
  std::copy(fixed.begin(), fixed.end(), out.fixed.begin());
  out.lambda           = lambda;
  out.captured_entries = c.captured_entries;
  out.states.reserve(c.state_count);
  for (std::size_t s = 0; s < c.state_count; ++s) out.states.push_back(points(c.states + s * n, n));
  out.energies.assign(c.energies, c.energies + c.state_count);
  out.updates.reserve(c.update_count);
  for (std::size_t i = 0; i < c.update_count; ++i) {
    const auto& u = c.updates[i];
    out.updates.push_back({u.iteration,
                           u.vertex,
                           u.neighbor_count,
                           {u.before.x, u.before.y},
                           {u.centroid.x, u.centroid.y},
                           {u.after.x, u.after.y},
                           u.widened_centroid,
                           u.widened_update});
  }
  out.result = points(c.result, n);
  out.work   = work(c.work);
  return out;
}
} // namespace datamunge::geometry
