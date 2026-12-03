/// @file hits.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/hits.h).
#include <datamunge/algorithms/hits.h>
#include <datamunge/algorithms/hits.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
std::vector<std::size_t> flat(const std::vector<HitsEdge>& edges) {
  std::vector<std::size_t> out;
  out.reserve(2 * edges.size());
  for (const auto& [u, v] : edges) out.push_back(u), out.push_back(v);
  return out;
}
std::vector<double> slice(const double* p, std::size_t n) { return n ? std::vector<double>(p, p + n) : std::vector<double>(); }
HitsRun take(const datamunge_algorithms_HitsRun& c) {
  HitsRun r;
  r.result.hubs              = slice(c.hubs, c.n);
  r.result.authorities       = slice(c.authorities, c.n);
  r.result.iterations        = c.iterations;
  r.stop                     = static_cast<HitsStop>(c.stop);
  r.work.authority_edges     = c.work.authority_edges;
  r.work.hub_edges           = c.work.hub_edges;
  r.work.norm_values         = c.work.norm_values;
  r.work.divisions           = c.work.divisions;
  r.work.change_vertices     = c.work.change_vertices;
  r.last_change              = c.last_change;
  r.has_step                 = c.has_step != 0;
  return r;
}
} // namespace
HITSResult
hits(std::size_t n, const std::vector<HitsEdge>& edges, double tolerance, std::size_t limit) {
  return hits_run(n, edges, tolerance, limit, {0, 0, 0}).result;
}
HitsRun hits_run(
    std::size_t                  n,
    const std::vector<HitsEdge>& edges,
    double                       tolerance,
    std::size_t                  limit,
    HitsOptions                  options) {
  const auto e = flat(edges);
  datamunge_algorithms_HitsRun c{};
  base::check(datamunge_algorithms_hits_run(n, e.data(), edges.size(), tolerance, limit,
                                            {options.max_vertices, options.max_edges, options.max_trace_entries}, &c));
  base::Handle<datamunge_algorithms_HitsRun, datamunge_algorithms_HitsRun_free> owned(&c);
  return take(c);
}
HitsTrace hits_trace(
    std::size_t                  n,
    const std::vector<HitsEdge>& edges,
    double                       tolerance,
    std::size_t                  limit,
    HitsOptions                  options) {
  const auto e = flat(edges);
  datamunge_algorithms_HitsTrace c{};
  base::check(datamunge_algorithms_hits_trace(n, e.data(), edges.size(), tolerance, limit,
                                              {options.max_vertices, options.max_edges, options.max_trace_entries},
                                              &c));
  base::Handle<datamunge_algorithms_HitsTrace, datamunge_algorithms_HitsTrace_free> owned(&c);
  HitsTrace trace;
  trace.run                 = take(c.run);
  trace.initial_hubs        = slice(c.initial_hubs, n);
  trace.initial_authorities = slice(c.initial_authorities, n);
  trace.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const double* v = n ? c.step_values + 4 * n * k : nullptr;
    HitsStep      s;
    s.iteration       = c.steps[k].iteration;
    s.raw_authorities = slice(v, n);
    s.authorities     = slice(v ? v + n : nullptr, n);
    s.raw_hubs        = slice(v ? v + 2 * n : nullptr, n);
    s.hubs            = slice(v ? v + 3 * n : nullptr, n);
    s.authority_norm  = c.steps[k].authority_norm;
    s.hub_norm        = c.steps[k].hub_norm;
    s.change          = c.steps[k].change;
    trace.steps.push_back(std::move(s));
  }
  trace.captured_entries = c.captured_entries;
  return trace;
}
} // namespace datamunge::algorithms
