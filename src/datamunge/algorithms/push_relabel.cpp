/// @file push_relabel.cpp
/// @brief C++ wrappers over the C FIFO preflow producer (push_relabel.h).
#include <datamunge/algorithms/push_relabel.h>
#include <datamunge/algorithms/push_relabel.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C producer and converts its output.
PushRelabelTrace produce(
    std::size_t                      n,
    const std::vector<CapacityEdge>& edges,
    std::size_t                      source,
    std::size_t                      sink,
    PushRelabelOptions               options,
    bool                             capture) {
  std::vector<datamunge_algorithms_FlowEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v, c] : edges)
    ce.push_back({u, v, c});
  const datamunge_algorithms_PushRelabelOptions co{options.max_operations, options.max_trace_entries};
  datamunge_algorithms_PushRelabelTrace         c{};
  base::check(datamunge_algorithms_push_relabel_run(n, ce.data(), ce.size(), source, sink, &co, capture, &c));
  base::Handle<datamunge_algorithms_PushRelabelTrace, datamunge_algorithms_PushRelabelTrace_free> owned(&c);
  PushRelabelTrace out;
  auto&            r = out.run;
  r.result.max_flow  = c.result.max_flow;
  r.result.edge_flow.assign(c.result.edge_flow, c.result.edge_flow + c.result.edge_count);
  r.result.min_cut_source_side.assign(
      c.result.min_cut_source_side, c.result.min_cut_source_side + c.result.min_cut_size);
  r.work = {c.work.arc_inspections, c.work.pushes, c.work.relabels, c.work.queue_pops, c.work.operations};
  r.heights.assign(c.heights, c.heights + c.vertex_count);
  r.excess.assign(c.excess, c.excess + c.vertex_count);
  if (capture) {
    out.network = {n, edges, source, sink};
    out.initial_heights.assign(c.initial_heights, c.initial_heights + c.vertex_count);
    out.initial_excess.assign(c.initial_excess, c.initial_excess + c.vertex_count);
    out.events.reserve(c.event_count);
    for (std::size_t i = 0; i < c.event_count; ++i) {
      const auto& e = c.events[i];
      out.events.push_back(
          {static_cast<PreflowEventKind>(e.kind), e.preflow, e.from, e.to, e.input, e.forward, e.height_before,
           e.height_after, e.target_height, e.amount, e.residual_before, e.residual_after, e.reverse_before,
           e.reverse_after, e.from_excess_before, e.from_excess_after, e.to_excess_before, e.to_excess_after});
    }
  }
  out.captured_entries = c.captured_entries;
  return out;
}
} // namespace
MaxFlowResult push_relabel_max_flow(
    std::size_t                      vertex_count,
    const std::vector<CapacityEdge>& edges,
    std::size_t                      source,
    std::size_t                      sink) {
  return produce(vertex_count, edges, source, sink, {}, false).run.result;
}
PushRelabelRun push_relabel_run(
    std::size_t                      vertex_count,
    const std::vector<CapacityEdge>& edges,
    std::size_t                      source,
    std::size_t                      sink,
    PushRelabelOptions               options) {
  return produce(vertex_count, edges, source, sink, options, false).run;
}
PushRelabelTrace push_relabel_trace(
    std::size_t                      vertex_count,
    const std::vector<CapacityEdge>& edges,
    std::size_t                      source,
    std::size_t                      sink,
    PushRelabelOptions               options) {
  return produce(vertex_count, edges, source, sink, options, true);
}
} // namespace datamunge::algorithms
