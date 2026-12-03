/// @file mark_sweep.cpp
/// @brief C++ wrappers over the C mark-sweep classification (mark_sweep.h).
#include <datamunge/algorithms/mark_sweep.h>
#include <datamunge/algorithms/mark_sweep.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed C view of an object graph (rows point into the C++ graph).
struct View {
  std::vector<datamunge_algorithms_ObjectGraphRow> rows; ///< Row views.
  datamunge_algorithms_ObjectGraph                 graph{}; ///< Graph view.
  /// @brief Builds the view.  @param g The graph.
  explicit View(const ObjectGraph& g) {
    rows.reserve(g.refs.size());
    for (const auto& row : g.refs)
      rows.push_back({row.data(), row.size()});
    graph = {g.num_objects, rows.data(), rows.size(), g.roots.data(), g.roots.size(), g.sizes.data(), g.sizes.size()};
  }
};
/// @brief Converts marking work.
ObjectLivenessWork convert(const datamunge_algorithms_ObjectLivenessWork& w) {
  return {{w.validation.rows, w.validation.references, w.validation.roots, w.validation.sizes},
          w.initialized, w.roots, w.pops, w.references, w.marks, w.pushes, w.maximum_stack};
}
/// @brief Converts an analysis.
MarkSweepAnalysis convert(const datamunge_algorithms_MarkSweepAnalysis& c) {
  MarkSweepAnalysis a;
  a.result.marked.assign(c.marked, c.marked + c.marked_size);
  a.result.live.assign(c.live, c.live + c.live_count);
  a.result.freed.assign(c.freed, c.freed + c.freed_count);
  a.work.marking   = convert(c.work.marking);
  a.work.scanned   = c.work.scanned;
  a.work.live      = c.work.live;
  a.work.reclaimed = c.work.reclaimed;
  return a;
}
} // namespace
MarkSweepAnalysis mark_sweep_analyze(const ObjectGraph& graph) {
  const View                             v(graph);
  datamunge_algorithms_MarkSweepAnalysis c{};
  base::check(datamunge_algorithms_mark_sweep_analyze(&v.graph, &c));
  base::Handle<datamunge_algorithms_MarkSweepAnalysis, datamunge_algorithms_MarkSweepAnalysis_free> owned(&c);
  return convert(c);
}
MarkSweepResult mark_sweep(const ObjectGraph& graph) {
  return mark_sweep_analyze(graph).result;
}
MarkSweepTrace mark_sweep_trace(const ObjectGraph& graph, std::size_t max_entries) {
  const View                          v(graph);
  datamunge_algorithms_MarkSweepTrace c{};
  base::check(datamunge_algorithms_mark_sweep_trace(&v.graph, max_entries, &c));
  base::Handle<datamunge_algorithms_MarkSweepTrace, datamunge_algorithms_MarkSweepTrace_free> owned(&c);
  MarkSweepTrace t;
  t.marking.graph = graph;
  t.marking.events.reserve(c.marking.event_count);
  for (std::size_t i = 0; i < c.marking.event_count; ++i) {
    const auto& e = c.marking.events[i];
    t.marking.events.push_back({static_cast<ObjectMarkEventKind>(e.kind), e.object, e.parent, e.slot,
                                e.already_marked, e.pushed, e.stack_before, e.stack_after});
  }
  t.marking.analysis.marked.assign(c.marking.analysis.marked, c.marking.analysis.marked + c.marking.analysis.marked_size);
  t.marking.analysis.work      = convert(c.marking.analysis.work);
  t.marking.captured_entries   = c.marking.captured_entries;
  t.sweep.reserve(c.sweep_count);
  for (std::size_t i = 0; i < c.sweep_count; ++i) {
    const auto& s = c.sweep[i];
    t.sweep.push_back({s.object, s.live, s.live_before, s.freed_before, s.live_after, s.freed_after});
  }
  t.analysis         = convert(c.analysis);
  t.captured_entries = c.captured_entries;
  return t;
}
ObjectGraph mark_sweep_demo_graph() {
  datamunge_algorithms_ObjectGraph g{};
  datamunge_algorithms_mark_sweep_demo_graph(&g);
  ObjectGraph out;
  out.num_objects = g.num_objects;
  for (std::size_t r = 0; r < g.row_count; ++r)
    out.refs.emplace_back(g.refs[r].ids, g.refs[r].ids + g.refs[r].count);
  out.roots.assign(g.roots, g.roots + g.root_count);
  out.sizes.assign(g.sizes, g.sizes + g.size_count);
  return out;
}
} // namespace datamunge::algorithms
