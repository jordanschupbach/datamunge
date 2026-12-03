/// @file jaro_winkler.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/jaro_winkler.h).
#include <datamunge/algorithms/jaro_winkler.h>
#include <datamunge/algorithms/jaro_winkler.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
JaroWinklerRun take(const datamunge_algorithms_JaroWinklerRun& c) {
  JaroWinklerRun r;
  r.jaro                      = c.jaro;
  r.winkler                   = c.winkler;
  r.window                    = c.window;
  r.matches                   = c.matches;
  r.order_mismatches          = c.order_mismatches;
  r.prefix                    = c.prefix;
  r.work.candidate_slots      = c.work.candidate_slots;
  r.work.candidate_byte_tests = c.work.candidate_byte_tests;
  r.work.order_byte_tests     = c.work.order_byte_tests;
  r.work.prefix_byte_tests    = c.work.prefix_byte_tests;
  return r;
}
} // namespace
double jaro_similarity(const std::string& a, const std::string& b) {
  double out = 0;
  base::check(datamunge_algorithms_jaro_similarity(base::text(a), base::text(b), &out));
  return out;
}
double jaro_winkler_similarity(const std::string& a, const std::string& b, double prefix_scale) {
  double out = 0;
  base::check(datamunge_algorithms_jaro_winkler_similarity(base::text(a), base::text(b), prefix_scale, &out));
  return out;
}
JaroWinklerRun jaro_winkler_run(
    const std::string& a,
    const std::string& b,
    double             prefix_scale,
    JaroWinklerOptions options) {
  datamunge_algorithms_JaroWinklerRun c{};
  base::check(datamunge_algorithms_jaro_winkler_run(base::text(a), base::text(b), prefix_scale,
                                                    {options.max_total_bytes, options.max_events}, &c));
  return take(c);
}
JaroWinklerTrace jaro_winkler_trace(
    const std::string& a,
    const std::string& b,
    double             prefix_scale,
    JaroWinklerOptions options) {
  datamunge_algorithms_JaroWinklerTrace c{};
  base::check(datamunge_algorithms_jaro_winkler_trace(base::text(a), base::text(b), prefix_scale,
                                                      {options.max_total_bytes, options.max_events}, &c));
  base::Handle<datamunge_algorithms_JaroWinklerTrace, datamunge_algorithms_JaroWinklerTrace_free> owned(&c);
  JaroWinklerTrace t;
  t.run    = take(c.run);
  t.first  = std::string(c.first, c.first_size);
  t.second = std::string(c.second, c.second_size);
  t.events.reserve(c.event_count);
  for (std::size_t k = 0; k < c.event_count; ++k) {
    const auto& e = c.events[k];
    t.events.push_back({static_cast<JaroWinklerPhase>(e.phase), e.first_index, e.second_index, e.occupied != 0,
                        e.compared != 0, e.first_byte, e.second_byte, e.equal != 0});
  }
  return t;
}
} // namespace datamunge::algorithms
