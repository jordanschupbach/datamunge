/// @file spectral_layout.cpp
/// @brief Spectral graph layout (wrapper over datamunge/algorithms/spectral_layout.h).
#include <datamunge/algorithms/spectral_layout.hpp>

#include <datamunge/algorithms/spectral_layout.h>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
namespace {
/// @brief Copy C++ edge pairs into C records.
std::vector<datamunge_algorithms_SpectralEdge> cedges(const std::vector<std::pair<std::size_t, std::size_t>>& e) {
  std::vector<datamunge_algorithms_SpectralEdge> out;
  out.reserve(e.size());
  for (const auto& [u, v] : e) out.push_back({u, v});
  return out;
}
/// @brief Run the C producer and convert its result.
SpectralLayoutRun run(std::size_t n, const std::vector<std::pair<std::size_t, std::size_t>>& edges,
                      const SpectralLayoutOptions& o, bool capture) {
  const auto ce = cedges(edges);
  const datamunge_algorithms_SpectralLayoutOptions co{o.tolerance, o.max_vertices, o.max_rotations, o.max_scan_visits,
                                                      o.max_history_values};
  datamunge_algorithms_SpectralLayoutRun c{};
  base::check(datamunge_algorithms_spectral_layout_run(n, ce.data(), ce.size(), &co, capture ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_SpectralLayoutRun* p;
    ~Guard() { datamunge_algorithms_SpectralLayoutRun_free(p); }
  } guard{&c};
  SpectralLayoutRun r;
  const std::size_t m = c.vertex_count;
  r.positions.reserve(m);
  for (std::size_t i = 0; i < m; ++i) r.positions.push_back({c.positions[i].x, c.positions[i].y});
  r.laplacian.reserve(m);
  r.eigenvectors.reserve(m);
  for (std::size_t i = 0; i < m; ++i) {
    r.laplacian.emplace_back(c.laplacian + i * m, c.laplacian + (i + 1) * m);
    r.eigenvectors.emplace_back(c.eigenvectors + i * m, c.eigenvectors + (i + 1) * m);
  }
  if (m) r.eigenvalues.assign(c.eigenvalues, c.eigenvalues + m);
  r.converged              = c.converged;
  r.remaining_off_diagonal = c.remaining_off_diagonal;
  r.rotations              = c.rotations;
  r.scan_visits            = c.scan_visits;
  r.history.reserve(c.history_count);
  for (std::size_t i = 0; i < c.history_count; ++i) {
    const auto& h = c.history[i];
    r.history.push_back({h.first, h.second, h.largest, h.angle, std::vector<double>(h.diagonal, h.diagonal + m)});
  }
  return r;
}
} // namespace
SpectralLayoutRun spectral_layout_run(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    const SpectralLayoutOptions&                            o) {
  return run(n, e, o, false);
}
SpectralLayoutRun spectral_layout_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    const SpectralLayoutOptions&                            o) {
  return run(n, e, o, true);
}
std::vector<Point2D> spectral_layout(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e) {
  const auto ce = cedges(e);
  datamunge_algorithms_Point2D* c = nullptr;
  base::check(datamunge_algorithms_spectral_layout(n, ce.data(), ce.size(), &c));
  base::CBuffer<datamunge_algorithms_Point2D> owned(c);
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({c[i].x, c[i].y});
  return out;
}
std::vector<std::pair<std::size_t, std::size_t>> spectral_path_edges(std::size_t n) {
  datamunge_algorithms_SpectralEdge* c = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_spectral_path_edges(n, &c, &count));
  base::CBuffer<datamunge_algorithms_SpectralEdge> owned(c);
  std::vector<std::pair<std::size_t, std::size_t>> e;
  e.reserve(count);
  for (std::size_t i = 0; i < count; ++i) e.emplace_back(c[i].first, c[i].second);
  return e;
}
} // namespace datamunge::algorithms
