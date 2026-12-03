/// @file nonblocking_switch.cpp
/// @brief C++ wrappers over the C two-colour router (datamunge/algorithms/nonblocking_switch.h).
#include <datamunge/algorithms/nonblocking_switch.h>
#include <datamunge/algorithms/nonblocking_switch.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Calls = std::vector<std::pair<std::size_t, std::size_t>>;
/// @brief C copies of the calls.
std::vector<datamunge_algorithms_SwitchCall> c_calls(const Calls& c) {
  std::vector<datamunge_algorithms_SwitchCall> out;
  out.reserve(c.size());
  for (auto [u, v] : c)
    out.push_back({u, v});
  return out;
}
/// @brief C++ options to C.
datamunge_algorithms_SwitchRouteOptions c_options(const SwitchRouteOptions& o) {
  return {o.max_groups, o.max_calls, o.max_trace_entries};
}
/// @brief Routes plus counts to the C++ struct.
SwitchRouteAnalysis convert(std::vector<std::size_t> routes, const datamunge_algorithms_SwitchRouteWork& w) {
  SwitchRouteAnalysis a;
  a.routes          = std::move(routes);
  a.components      = w.components;
  a.queue_pops      = w.queue_pops;
  a.incidence_reads = w.incidence_reads;
  a.assignments     = w.assignments;
  return a;
}
/// @brief C pairs to C++ pairs.
Calls cpp_calls(const datamunge_algorithms_SwitchCall* c, std::size_t n) {
  Calls out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.emplace_back(c[i].input, c[i].output);
  return out;
}
} // namespace
std::vector<std::size_t> nonblocking_switch_routes(std::size_t i, std::size_t o, const Calls& c) {
  return nonblocking_switch_analyze(i, o, c, {0, 0, 0}).routes;
}
SwitchRouteAnalysis
nonblocking_switch_analyze(std::size_t i, std::size_t o, const Calls& c, SwitchRouteOptions options) {
  const auto                           cc = c_calls(c);
  std::vector<std::size_t>             routes(c.size());
  datamunge_algorithms_SwitchRouteWork w{};
  base::check(datamunge_algorithms_nonblocking_switch_analyze(i, o, cc.data(), cc.size(), c_options(options),
                                                              routes.data(), &w));
  return convert(std::move(routes), w);
}
SwitchRouteTrace
nonblocking_switch_trace(std::size_t i, std::size_t o, const Calls& c, SwitchRouteOptions options) {
  const auto                            cc = c_calls(c);
  std::vector<std::size_t>              routes(c.size());
  datamunge_algorithms_SwitchRouteWork  w{};
  datamunge_algorithms_SwitchRouteTrace ct{};
  base::check(datamunge_algorithms_nonblocking_switch_trace(i, o, cc.data(), cc.size(), c_options(options),
                                                            routes.data(), &w, &ct));
  struct Owner {
    datamunge_algorithms_SwitchRouteTrace* p;
    ~Owner() { datamunge_algorithms_SwitchRouteTrace_free(p); }
  } owner{&ct};
  SwitchRouteTrace t;
  t.input_groups  = i;
  t.output_groups = o;
  t.connections   = c;
  t.analysis      = convert(std::move(routes), w);
  t.assignments.reserve(ct.assignment_count);
  for (std::size_t k = 0; k < ct.assignment_count; ++k) {
    const auto& a = ct.assignments[k];
    t.assignments.push_back({a.call, a.middle, a.component, a.parent, a.via_input, a.component_start});
  }
  t.scans.reserve(ct.scan_count);
  for (std::size_t k = 0; k < ct.scan_count; ++k) {
    const auto& s = ct.scans[k];
    t.scans.push_back({s.from, s.candidate, s.via_input, s.color_before, s.assigned});
  }
  t.captured_entries = ct.captured_entries;
  return t;
}
bool nonblocking_switch_feasible(
    std::size_t                     ni,
    std::size_t                     no,
    const Calls&                    c,
    const std::vector<std::size_t>& r) {
  const auto cc = c_calls(c);
  bool       ok = false;
  base::check(
      datamunge_algorithms_nonblocking_switch_feasible(ni, no, cc.data(), cc.size(), r.data(), r.size(), &ok));
  return ok;
}
std::vector<std::pair<std::size_t, std::size_t>> nonblocking_switch_demo_calls() {
  datamunge_algorithms_SwitchCall c[4];
  datamunge_algorithms_nonblocking_switch_demo_calls(c);
  return cpp_calls(c, 4);
}
std::vector<std::pair<std::size_t, std::size_t>> nonblocking_switch_cycle_calls(std::size_t n) {
  base::check(datamunge_algorithms_nonblocking_switch_cycle_calls(n > 1000000 ? n : 0, nullptr));
  std::vector<datamunge_algorithms_SwitchCall> c(2 * n);
  base::check(datamunge_algorithms_nonblocking_switch_cycle_calls(n, c.data()));
  return cpp_calls(c.data(), c.size());
}
} // namespace datamunge::algorithms
