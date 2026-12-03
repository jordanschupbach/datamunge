/// @file force_directed_layout.cpp
/// @brief C++ wrapper over the C force-directed layout kernel (force_directed_layout.h).
#include <datamunge/algorithms/force_directed_layout.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Edge = std::pair<std::size_t, std::size_t>;
static_assert(sizeof(ForceDirectedFrame) == 88 && sizeof(Point2D) == 16 && sizeof(Edge) == 16,
              "C capacity limits (force_directed_layout.c) assume these C++ element sizes");
/// @brief Copies C++ edge pairs into C edges.
std::vector<datamunge_algorithms_ForceDirectedEdge> to_c(const std::vector<Edge>& edges) {
  std::vector<datamunge_algorithms_ForceDirectedEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v] : edges) ce.push_back({u, v});
  return ce;
}
/// @brief Copies C points (shared layout); empty for a null array.
std::vector<Point2D> points(const datamunge_algorithms_Point2D* p, std::size_t n) {
  if (!p) return {};
  std::vector<Point2D> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = {p[i].x, p[i].y};
  return out;
}
/// @brief Converts C work metadata.
ForceDirectedWork convert(const datamunge_algorithms_ForceDirectedWork& w) {
  ForceDirectedWork r;
  r.vertices = w.vertices;
  r.edge_records = w.edge_records;
  r.nonloop_edges = w.nonloop_edges;
  r.iterations_requested = w.iterations_requested;
  r.completed_iterations = w.completed_iterations;
  r.pair_visits = w.pair_visits;
  r.edge_visits = w.edge_visits;
  r.attraction_visits = w.attraction_visits;
  r.vertex_moves = w.vertex_moves;
  r.uniform_values = w.uniform_values;
  r.seeded = w.seeded;
  r.seed = w.seed;
  r.k = w.k;
  r.normalized = w.normalized;
  r.mean = {w.mean.x, w.mean.y};
  r.scale = w.scale;
  return r;
}
/// @brief Runs the C kernel and converts its owned result.
ForceDirectedTrace run(std::size_t n, const std::vector<Edge>& edges, std::size_t iterations, std::uint64_t seed,
                       const std::vector<Point2D>* initial, bool capture, std::size_t cap) {
  const auto ce = to_c(edges);
  std::vector<datamunge_algorithms_Point2D> ci;
  if (initial) {
    ci.reserve(initial->size());
    for (const auto& p : *initial) ci.push_back({p.x, p.y});
  }
  // A supplied empty layout must still read as "supplied" (non-null) to the C kernel.
  static const datamunge_algorithms_Point2D none{};
  const datamunge_algorithms_Point2D* start = initial ? (ci.empty() ? &none : ci.data()) : nullptr;
  datamunge_algorithms_ForceDirectedTrace c{};
  base::check(datamunge_algorithms_force_directed_layout_run(n, start, ce.data(), ce.size(),
                                                             iterations, seed, capture ? 1 : 0, cap, &c));
  struct Guard {
    datamunge_algorithms_ForceDirectedTrace* p;
    ~Guard() { datamunge_algorithms_ForceDirectedTrace_free(p); }
  } guard{&c};
  ForceDirectedTrace t;
  if (capture) {
    t.edges = edges;
    t.initial = points(c.initial, c.vertex_count);
    t.raw_final = points(c.raw_final, c.vertex_count);
    t.frames.reserve(c.frame_count);
    for (std::size_t i = 0; i < c.frame_count; ++i) {
      const auto& f = c.frames[i];
      ForceDirectedFrame frame;
      frame.iteration = f.iteration;
      frame.temperature = f.temperature;
      frame.positions = points(f.positions, c.vertex_count);
      frame.repulsion = points(f.repulsion, c.vertex_count);
      frame.displacement = points(f.displacement, c.vertex_count);
      t.frames.push_back(std::move(frame));
    }
  }
  t.positions = points(c.positions, c.vertex_count);
  t.work = convert(c.work);
  return t;
}
} // namespace
std::size_t force_directed_layout_trace_entries(std::size_t n, std::size_t e, std::size_t t) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_force_directed_layout_trace_entries(n, e, t, &out));
  return out;
}
std::vector<Point2D> force_directed_layout(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             t,
    std::uint64_t                                           seed) {
  return run(n, e, t, seed, nullptr, false, 0).positions;
}
std::vector<Point2D> force_directed_layout_from(
    const std::vector<Point2D>&                             p,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             t) {
  return run(p.size(), e, t, 0, &p, false, 0).positions;
}
ForceDirectedOutcome force_directed_layout_work(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             t,
    std::uint64_t                                           seed) {
  auto r = run(n, e, t, seed, nullptr, false, 0);
  return {std::move(r.positions), r.work};
}
ForceDirectedOutcome force_directed_layout_work_from(
    const std::vector<Point2D>&                             p,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             t) {
  auto r = run(p.size(), e, t, 0, &p, false, 0);
  return {std::move(r.positions), r.work};
}
ForceDirectedTrace force_directed_layout_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             t,
    std::uint64_t                                           seed,
    std::size_t                                             cap) {
  return run(n, e, t, seed, nullptr, true, cap);
}
ForceDirectedTrace force_directed_layout_trace_from(
    const std::vector<Point2D>&                             p,
    const std::vector<std::pair<std::size_t, std::size_t>>& e,
    std::size_t                                             t,
    std::size_t                                             cap) {
  return run(p.size(), e, t, 0, &p, true, cap);
}
ForceDirectedMetrics force_directed_layout_metrics(
    const std::vector<Point2D>&                             p,
    const std::vector<std::pair<std::size_t, std::size_t>>& e) {
  std::vector<datamunge_algorithms_Point2D> cp;
  cp.reserve(p.size());
  for (const auto& v : p) cp.push_back({v.x, v.y});
  const auto ce = to_c(e);
  datamunge_algorithms_ForceDirectedMetrics c{};
  base::check(datamunge_algorithms_force_directed_layout_metrics(cp.data(), cp.size(), ce.data(), ce.size(), &c));
  ForceDirectedMetrics m;
  m.vertices = c.vertices;
  m.edge_records = c.edge_records;
  m.active_edges = c.active_edges;
  m.pair_visits = c.pair_visits;
  m.clamped_pairs = c.clamped_pairs;
  m.centroid_x = c.centroid_x;
  m.centroid_y = c.centroid_y;
  m.max_radius = c.max_radius;
  m.min_pair_distance = c.min_pair_distance;
  m.mean_edge_length = c.mean_edge_length;
  m.repulsion_potential = c.repulsion_potential;
  m.attraction_potential = c.attraction_potential;
  m.potential = c.potential;
  return m;
}
std::vector<std::pair<std::size_t, std::size_t>> force_directed_layout_example_edges() {
  datamunge_algorithms_ForceDirectedEdge* c = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_force_directed_layout_example_edges(&c, &count));
  base::CBuffer<datamunge_algorithms_ForceDirectedEdge> hold(c);
  std::vector<std::pair<std::size_t, std::size_t>> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) out.emplace_back(c[i].u, c[i].v);
  return out;
}
} // namespace datamunge::algorithms
