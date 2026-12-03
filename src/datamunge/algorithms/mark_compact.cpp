/// @file mark_compact.cpp
/// @brief C++ wrappers over the C stable mark-compact model (mark_compact.h).
#include <datamunge/algorithms/mark_compact.h>
#include <datamunge/algorithms/mark_compact.hpp>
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
MarkCompactAnalysis convert(const datamunge_algorithms_MarkCompactAnalysis& c) {
  MarkCompactAnalysis a;
  a.result.marked.assign(c.marked, c.marked + c.marked_size);
  a.result.new_address.assign(c.new_address, c.new_address + c.marked_size);
  a.result.order.assign(c.order, c.order + c.order_count);
  a.result.updated_refs.reserve(c.order_count);
  for (std::size_t k = 0; k < c.order_count; ++k)
    a.result.updated_refs.emplace_back(c.refs + c.ref_offsets[k], c.refs + c.ref_offsets[k + 1]);
  a.relocated_roots.assign(c.relocated_roots, c.relocated_roots + c.root_count);
  a.work.marking    = convert(c.work.marking);
  a.work.scanned    = c.work.scanned;
  a.work.forwarded  = c.work.forwarded;
  a.work.references = c.work.references;
  a.work.rewritten  = c.work.rewritten;
  a.work.roots      = c.work.roots;
  return a;
}
} // namespace
MarkCompactAnalysis mark_compact_analyze(const ObjectGraph& graph) {
  const View                               v(graph);
  datamunge_algorithms_MarkCompactAnalysis c{};
  base::check(datamunge_algorithms_mark_compact_analyze(&v.graph, &c));
  base::Handle<datamunge_algorithms_MarkCompactAnalysis, datamunge_algorithms_MarkCompactAnalysis_free> owned(&c);
  return convert(c);
}
MarkCompactResult mark_compact(const ObjectGraph& graph) {
  return mark_compact_analyze(graph).result;
}
MarkCompactTrace mark_compact_trace(const ObjectGraph& graph, std::size_t max_entries) {
  const View                            v(graph);
  datamunge_algorithms_MarkCompactTrace c{};
  base::check(datamunge_algorithms_mark_compact_trace(&v.graph, max_entries, &c));
  base::Handle<datamunge_algorithms_MarkCompactTrace, datamunge_algorithms_MarkCompactTrace_free> owned(&c);
  MarkCompactTrace t;
  t.marking.graph = graph;
  t.marking.events.reserve(c.marking.event_count);
  for (std::size_t i = 0; i < c.marking.event_count; ++i) {
    const auto& e = c.marking.events[i];
    t.marking.events.push_back({static_cast<ObjectMarkEventKind>(e.kind), e.object, e.parent, e.slot,
                                e.already_marked, e.pushed, e.stack_before, e.stack_after});
  }
  t.marking.analysis.marked.assign(c.marking.analysis.marked, c.marking.analysis.marked + c.marking.analysis.marked_size);
  t.marking.analysis.work    = convert(c.marking.analysis.work);
  t.marking.captured_entries = c.marking.captured_entries;
  t.forwarding.reserve(c.forwarding_count);
  for (std::size_t i = 0; i < c.forwarding_count; ++i) {
    const auto& f = c.forwarding[i];
    t.forwarding.push_back({f.object, f.live, f.next_before, f.assigned, f.next_after});
  }
  t.references.reserve(c.reference_count);
  for (std::size_t i = 0; i < c.reference_count; ++i) {
    const auto& r = c.references[i];
    t.references.push_back({r.owner_old, r.owner_new, r.field, r.target_old, r.target_new});
  }
  t.roots.reserve(c.root_count);
  for (std::size_t i = 0; i < c.root_count; ++i)
    t.roots.push_back({c.roots[i].slot, c.roots[i].old_id, c.roots[i].new_slot});
  t.analysis         = convert(c.analysis);
  t.captured_entries = c.captured_entries;
  return t;
}
ObjectGraph mark_compact_demo_graph() {
  datamunge_algorithms_ObjectGraph g{};
  datamunge_algorithms_mark_compact_demo_graph(&g);
  ObjectGraph out;
  out.num_objects = g.num_objects;
  for (std::size_t r = 0; r < g.row_count; ++r)
    out.refs.emplace_back(g.refs[r].ids, g.refs[r].ids + g.refs[r].count);
  out.roots.assign(g.roots, g.roots + g.root_count);
  out.sizes.assign(g.sizes, g.sizes + g.size_count);
  return out;
}
} // namespace datamunge::algorithms
