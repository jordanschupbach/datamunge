/// @file chu_liu_edmonds.cpp
/// @brief C++ wrapper over the C Chu-Liu/Edmonds kernel (chu_liu_edmonds.h).
#include <datamunge/algorithms/chu_liu_edmonds.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
static_assert(sizeof(BranchingArc) == sizeof(datamunge_algorithms_BranchingArc),
              "BranchingArc layout must match the C record (reserve limit uses its size)");
static_assert(sizeof(WeightedEdge) == sizeof(datamunge_algorithms_WeightedEdge),
              "edge layout must match the C record (rooted-cycle capacity uses its size)");
static_assert(kNoBranchingEdge == DATAMUNGE_ALGORITHMS_NO_BRANCHING_EDGE);
/// @brief Copies a C size_t array into a vector.
std::vector<std::size_t> sizes(const std::size_t* p, std::size_t n) {
  return n ? std::vector<std::size_t>(p, p + n) : std::vector<std::size_t>{};
}
/// @brief Runs the C kernel and converts its owned result.
BranchingTrace run(std::size_t n, const std::vector<WeightedEdge>& edges, std::size_t root, BranchingOptions options,
                   bool record) {
  std::vector<datamunge_algorithms_WeightedEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
  datamunge_algorithms_BranchingTrace c{};
  base::check(datamunge_algorithms_chu_liu_edmonds_trace(n, ce.data(), ce.size(), root,
                                                         {options.max_phases, options.max_edge_visits},
                                                         record ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_BranchingTrace* p;
    ~Guard() { datamunge_algorithms_BranchingTrace_free(p); }
  } guard{&c};
  BranchingTrace out;
  out.tree.result = {c.tree.result.total_weight, c.tree.result.exists};
  out.tree.parent = sizes(c.tree.parent, c.tree.size);
  out.tree.incoming_edges = sizes(c.tree.incoming_edges, c.tree.size);
  out.reduced_total = c.reduced_total;
  const auto& w = c.work;
  out.work = {w.validated_edges,     w.phases,            w.incoming_edge_visits, w.reweight_edge_visits,
              w.predecessor_steps,   w.cycles_contracted, w.expansion_replacements, w.saved_vertex_entries};
  out.phases.reserve(c.phase_count);
  for (std::size_t k = 0; k < c.phase_count; ++k) {
    const auto& p = c.phases[k];
    BranchingPhase phase;
    phase.vertex_count = p.vertex_count;
    phase.root = p.root;
    phase.edges.reserve(p.edge_count);
    for (std::size_t i = 0; i < p.edge_count; ++i)
      phase.edges.push_back({p.edges[i].from, p.edges[i].to, p.edges[i].weight, p.edges[i].original_index});
    phase.original_to_vertex = sizes(p.original_to_vertex, p.original_count);
    phase.incoming_edges = sizes(p.incoming_edges, p.vertex_count);
    phase.incoming_weights.assign(p.incoming_weights, p.incoming_weights + p.vertex_count);
    phase.missing_vertices = sizes(p.missing_vertices, p.missing_count);
    phase.cycles.reserve(p.cycle_count);
    for (std::size_t i = 0; i < p.cycle_count; ++i) phase.cycles.push_back(sizes(p.cycles[i].vertices, p.cycles[i].size));
    phase.component = sizes(p.component, p.component_count);
    phase.added_cost = p.added_cost;
    phase.cumulative_cost = p.cumulative_cost;
    out.phases.push_back(std::move(phase));
  }
  return out;
}
} // namespace
DirectedBranchingResult chu_liu_edmonds(std::size_t vertex_count,const std::vector<WeightedEdge>& directed_edges,std::size_t root) {
  return run(vertex_count, directed_edges, root, {}, false).tree.result;
}
DirectedArborescence chu_liu_edmonds_tree(std::size_t vertex_count,const std::vector<WeightedEdge>& directed_edges,std::size_t root,BranchingOptions options) {
  return run(vertex_count, directed_edges, root, options, false).tree;
}
BranchingTrace chu_liu_edmonds_trace(std::size_t vertex_count,const std::vector<WeightedEdge>& directed_edges,std::size_t root,BranchingOptions options) {
  return run(vertex_count, directed_edges, root, options, true);
}
std::vector<WeightedEdge> rooted_cycle_edges(std::size_t cycle_vertices,double cycle_cost,double entry_cost) {
  datamunge_algorithms_WeightedEdge* c = nullptr;
  base::check(datamunge_algorithms_rooted_cycle_edges(cycle_vertices, cycle_cost, entry_cost, &c));
  base::CBuffer<datamunge_algorithms_WeightedEdge> hold(c);
  std::vector<WeightedEdge> edges;
  edges.reserve(2 * cycle_vertices);
  for (std::size_t i = 0; i < 2 * cycle_vertices; ++i) edges.emplace_back(c[i].u, c[i].v, c[i].weight);
  return edges;
}
} // namespace datamunge::algorithms
