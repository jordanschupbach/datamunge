/// @file cristian.cpp
/// @brief C++ API over the C Cristian synchronization analyses (datamunge/algorithms/cristian.h).
#include <datamunge/algorithms/cristian.h>
#include <datamunge/algorithms/cristian.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts a C++ probe.
/// @param p The probe.
/// @return The C probe.
datamunge_algorithms_CristianProbe to_c(const CristianProbe& p) {
  return {p.server_time,p.round_trip_time,p.min_one_way_latency,p.server_processing};
}
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
CristianAnalysis from_c(const datamunge_algorithms_CristianAnalysis& a) {
  CristianAnalysis r;
  r.probe={a.probe.server_time,a.probe.round_trip_time,a.probe.min_one_way_latency,a.probe.server_processing};
  r.network_round_trip=a.network_round_trip;r.lower_delay=a.lower_delay;r.estimate_delay=a.estimate_delay;
  r.upper_delay=a.upper_delay;r.error_bound=a.error_bound;r.lower_time=a.lower_time;r.estimate=a.estimate;
  r.upper_time=a.upper_time;
  return r;
}
} // namespace
CristianAnalysis cristian_analyze(const CristianProbe& probe) {
  const auto p=to_c(probe);
  datamunge_algorithms_CristianAnalysis a{};
  base::check(datamunge_algorithms_cristian_analyze(&p,&a));
  return from_c(a);
}
CristianExchange cristian_exchange(double server_time,double outbound_delay,double server_processing,double return_delay,double min_one_way_latency) {
  datamunge_algorithms_CristianExchange e{};
  base::check(datamunge_algorithms_cristian_exchange(server_time,outbound_delay,server_processing,return_delay,
      min_one_way_latency,&e));
  CristianExchange r;
  r.outbound_delay=e.outbound_delay;r.return_delay=e.return_delay;r.analysis=from_c(e.analysis);
  r.receipt_time=e.receipt_time;r.model_error=e.model_error;
  return r;
}
CristianSelection cristian_select(const std::vector<CristianProbe>& probes,std::size_t max_probes) {
  std::vector<datamunge_algorithms_CristianProbe> c;c.reserve(probes.size());
  for(const auto& p:probes) c.push_back(to_c(p));
  datamunge_algorithms_CristianSelection s{};
  base::check(datamunge_algorithms_cristian_select(c.data(),c.size(),max_probes,&s));
  struct Owner {datamunge_algorithms_CristianSelection* p;~Owner(){datamunge_algorithms_CristianSelection_free(p);}} owner{&s};
  CristianSelection r;r.has_probe=s.has_probe;r.index=s.index;r.probes.reserve(s.probe_count);
  for(std::size_t i=0;i<s.probe_count;++i) r.probes.push_back(from_c(s.probes[i]));
  return r;
}
} // namespace datamunge::algorithms
