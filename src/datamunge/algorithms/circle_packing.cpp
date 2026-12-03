/// @file circle_packing.cpp
/// @brief C++ wrapper over the C circle-packing layout (circle_packing.h).
#include <datamunge/algorithms/circle_packing.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C++ edge pairs into C edges.
std::vector<datamunge_algorithms_CirclePackingEdge> to_c(const std::vector<std::pair<std::size_t,std::size_t>>& edges) {
  std::vector<datamunge_algorithms_CirclePackingEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v] : edges) ce.push_back({u, v});
  return ce;
}
/// @brief Converts C options.
datamunge_algorithms_CirclePackingOptions to_c(const CirclePackingOptions& o) {
  return {o.iterations, o.step_size, o.max_pair_visits, o.snapshot_stride, o.max_snapshots};
}
/// @brief Copies C circles (shared layout).
std::vector<Circle2D> circles(const datamunge_algorithms_Circle2D* p, std::size_t n) {
  std::vector<Circle2D> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = {{p[i].center.x, p[i].center.y}, p[i].radius};
  return out;
}
/// @brief Converts C metrics.
CirclePackingMetrics convert(const datamunge_algorithms_CirclePackingMetrics& m) {
  return {m.circle_count, m.unique_edges, m.pair_visits, m.overlapping_pairs, m.edge_contacts, m.nonedge_contacts,
          m.zero_radii, m.min_gap, m.max_edge_error, m.edge_stress, m.overlap_penalty};
}
} // namespace
CirclePackingMetrics circle_packing_metrics(const std::vector<Circle2D>& circles,const std::vector<std::pair<std::size_t,std::size_t>>& edges,double tolerance) {
  std::vector<datamunge_algorithms_Circle2D> cc;
  cc.reserve(circles.size());
  for (const auto& c : circles) cc.push_back({{c.center.x, c.center.y}, c.radius});
  const auto ce = to_c(edges);
  datamunge_algorithms_CirclePackingMetrics m{};
  base::check(datamunge_algorithms_circle_packing_metrics(cc.data(), cc.size(), ce.data(), ce.size(), tolerance, &m));
  return convert(m);
}
std::vector<Circle2D> circle_packing_layout(std::size_t vertex_count,const std::vector<std::pair<std::size_t,std::size_t>>& edges,std::size_t iterations) {
  CirclePackingOptions options;options.iterations=iterations;return circle_packing_layout_with_options(vertex_count,edges,options);
}
std::vector<Circle2D> circle_packing_layout_with_options(std::size_t vertex_count,const std::vector<std::pair<std::size_t,std::size_t>>& edges,CirclePackingOptions options) {
  const auto ce = to_c(edges);
  datamunge_algorithms_Circle2D* c = nullptr;
  base::check(datamunge_algorithms_circle_packing_layout(vertex_count, ce.data(), ce.size(), to_c(options), &c));
  base::CBuffer<datamunge_algorithms_Circle2D> hold(c);
  return circles(c, vertex_count);
}
CirclePackingTrace circle_packing_trace(std::size_t vertex_count,const std::vector<std::pair<std::size_t,std::size_t>>& edges,CirclePackingOptions options) {
  const auto ce = to_c(edges);
  datamunge_algorithms_CirclePackingTrace c{};
  base::check(datamunge_algorithms_circle_packing_trace(vertex_count, ce.data(), ce.size(), to_c(options), &c));
  struct Guard {
    datamunge_algorithms_CirclePackingTrace* p;
    ~Guard() { datamunge_algorithms_CirclePackingTrace_free(p); }
  } guard{&c};
  CirclePackingTrace t;
  t.options = options;
  t.circles = circles(c.circles, c.circle_count);
  t.frames.reserve(c.frame_count);
  for (std::size_t i = 0; i < c.frame_count; ++i) {
    const auto& f = c.frames[i];
    t.frames.push_back({f.iteration, circles(f.circles, f.circle_count), f.edge_stress, f.nonedge_penalty, f.energy,
                        f.max_displacement});
  }
  t.normalization_center = {c.normalization_center.x, c.normalization_center.y};
  t.normalization_scale = c.normalization_scale;
  t.output_metrics = convert(c.output_metrics);
  const auto& w = c.work;
  t.work = {w.validated_edges,   w.unique_edges, w.ignored_self_loops, w.collapsed_duplicates,
            w.completed_iterations, w.pair_visits, w.position_updates, w.frame_pair_visits, w.output_pair_visits};
  return t;
}
} // namespace datamunge::algorithms
