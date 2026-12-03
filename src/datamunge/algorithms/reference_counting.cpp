/// @file reference_counting.cpp
/// @brief C++ wrappers over the C reference-count simulation (reference_counting.h).
#include <datamunge/algorithms/reference_counting.h>
#include <datamunge/algorithms/reference_counting.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed C view of an object graph (rows point into the C++ graph).
struct View {
  std::vector<datamunge_algorithms_ObjectGraphRow> rows; ///< Row views.
  datamunge_algorithms_ObjectGraph graph{};              ///< Graph view.
  /// @brief Builds the view.  @param g The graph.
  explicit View(const ObjectGraph& g) {
    rows.reserve(g.refs.size());
    for (const auto& row : g.refs)
      rows.push_back({row.data(), row.size()});
    graph = {g.num_objects, rows.data(), rows.size(), g.roots.data(), g.roots.size(), g.sizes.data(), g.sizes.size()};
  }
};
RefCountRun solve(const ObjectGraph& graph, const RefCountOptions& o, bool capture) {
  const View v(graph);
  const datamunge_algorithms_RefCountOptions co{o.max_objects, o.max_operations, o.max_trace_entries};
  datamunge_algorithms_RefCountRun c{};
  base::check(datamunge_algorithms_reference_counting_run(&v.graph, &co, capture, &c));
  base::Handle<datamunge_algorithms_RefCountRun, datamunge_algorithms_RefCountRun_free> owned(&c);
  const std::size_t n = c.result.object_count;
  RefCountRun out;
  out.result.refcount.assign(c.result.refcount, c.result.refcount + n);
  out.result.freed.assign(c.result.freed, c.result.freed + n);
  out.result.leaked.assign(c.result.leaked, c.result.leaked + c.result.leaked_count);
  out.final_counts.assign(c.final_counts, c.final_counts + n);
  out.freed_order.assign(c.freed_order, c.freed_order + c.freed_count);
  out.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    out.events.push_back({static_cast<RefCountEventKind>(e.kind), e.source, e.target, e.before, e.after, e.pending});
  }
  out.increments = c.increments;
  out.decrements = c.decrements;
  out.operations = c.operations;
  return out;
}
} // namespace
RefCountRun reference_counting_run(const ObjectGraph& g, const RefCountOptions& o) {
  return solve(g, o, false);
}
RefCountRun reference_counting_trace(const ObjectGraph& g, const RefCountOptions& o) {
  return solve(g, o, true);
}
RefCountResult reference_counting_collect(const ObjectGraph& g) {
  return reference_counting_run(g).result;
}
ObjectGraph reference_count_chain(std::size_t n, bool rooted, std::size_t max_objects) {
  datamunge_algorithms_RefCountChain c{};
  base::check(datamunge_algorithms_reference_count_chain(n, rooted, max_objects, &c));
  base::Handle<datamunge_algorithms_RefCountChain, datamunge_algorithms_RefCountChain_free> owned(&c);
  ObjectGraph graph;
  graph.num_objects = c.graph.num_objects;
  graph.refs.reserve(c.graph.row_count);
  for (std::size_t i = 0; i < c.graph.row_count; ++i)
    graph.refs.emplace_back(c.graph.refs[i].ids, c.graph.refs[i].ids + c.graph.refs[i].count);
  graph.roots.assign(c.graph.roots, c.graph.roots + c.graph.root_count);
  return graph;
}
} // namespace datamunge::algorithms
