/// @file object_liveness.cpp
/// @brief C++ wrappers over the C object liveness traversal (object_liveness.h).
#include <datamunge/algorithms/object_liveness.h>
#include <datamunge/algorithms/object_liveness.hpp>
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
ObjectLivenessAnalysis convert(const datamunge_algorithms_ObjectLivenessAnalysis& c) {
  ObjectLivenessAnalysis a;
  a.marked.assign(c.marked, c.marked + c.marked_size);
  const auto& w = c.work;
  a.work = {{w.validation.rows, w.validation.references, w.validation.roots, w.validation.sizes},
            w.initialized, w.roots, w.pops, w.references, w.marks, w.pushes, w.maximum_stack};
  return a;
}
} // namespace
ObjectLivenessAnalysis object_liveness_analyze(const ObjectGraph& graph) {
  const View v(graph);
  datamunge_algorithms_ObjectLivenessAnalysis c{};
  base::check(datamunge_algorithms_object_liveness_analyze(&v.graph, &c));
  base::Handle<datamunge_algorithms_ObjectLivenessAnalysis, datamunge_algorithms_ObjectLivenessAnalysis_free> owned(&c);
  return convert(c);
}
ObjectLivenessTrace object_liveness_trace(const ObjectGraph& graph, std::size_t max_entries) {
  const View v(graph);
  datamunge_algorithms_ObjectLivenessTrace c{};
  base::check(datamunge_algorithms_object_liveness_trace(&v.graph, max_entries, &c));
  base::Handle<datamunge_algorithms_ObjectLivenessTrace, datamunge_algorithms_ObjectLivenessTrace_free> owned(&c);
  ObjectLivenessTrace t;
  t.graph = graph;
  t.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    t.events.push_back({static_cast<ObjectMarkEventKind>(e.kind), e.object, e.parent, e.slot, e.already_marked,
                        e.pushed, e.stack_before, e.stack_after});
  }
  t.analysis         = convert(c.analysis);
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<char> reachable_from_roots(const ObjectGraph& graph) {
  const View v(graph);
  char* marked = nullptr;
  base::check(datamunge_algorithms_reachable_from_roots(&v.graph, &marked));
  base::CBuffer<char> owned(marked);
  return std::vector<char>(marked, marked + graph.num_objects);
}
} // namespace datamunge::algorithms
