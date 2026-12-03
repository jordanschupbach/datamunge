/// @file nagle.cpp
/// @brief C++ wrappers over the C sender producer (datamunge/algorithms/nagle.h).
#include <datamunge/algorithms/nagle.h>
#include <datamunge/algorithms/nagle.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C copies of the events.
std::vector<datamunge_algorithms_NagleEvent> c_events(const std::vector<NagleEvent>& events) {
  std::vector<datamunge_algorithms_NagleEvent> c;
  c.reserve(events.size());
  for (auto e : events)
    c.push_back({static_cast<int>(e.type), e.bytes});
  return c;
}
/// @brief Converts a C analysis (not released here).
NagleAnalysis convert(const datamunge_algorithms_NagleAnalysis& c) {
  NagleAnalysis a;
  if (c.packet_count)
    a.packets.assign(c.packets, c.packets + c.packet_count);
  a.written         = c.written;
  a.sent            = c.sent;
  a.buffered        = c.buffered;
  a.unacked         = c.unacked;
  a.acknowledged    = c.acknowledged;
  a.full_packets    = c.full_packets;
  a.partial_packets = c.partial_packets;
  return a;
}
} // namespace
std::vector<int> nagle_simulate(const std::vector<NagleEvent>& events, int mss) {
  return nagle_analyze(events, mss, true).packets;
}
std::vector<int> no_nagle_simulate(const std::vector<NagleEvent>& events, int mss) {
  return nagle_analyze(events, mss, false).packets;
}
NagleAnalysis nagle_analyze(const std::vector<NagleEvent>& events, int mss, bool enabled) {
  const auto                         e = c_events(events);
  datamunge_algorithms_NagleAnalysis c{};
  base::check(datamunge_algorithms_nagle_analyze(e.data(), e.size(), mss, enabled, &c));
  struct Owner {
    datamunge_algorithms_NagleAnalysis* p;
    ~Owner() { datamunge_algorithms_NagleAnalysis_free(p); }
  } owner{&c};
  return convert(c);
}
NagleTrace
nagle_trace(const std::vector<NagleEvent>& events, int mss, bool enabled, std::size_t cap) {
  const auto                      e = c_events(events);
  datamunge_algorithms_NagleTrace c{};
  base::check(datamunge_algorithms_nagle_trace(e.data(), e.size(), mss, enabled, cap, &c));
  struct Owner {
    datamunge_algorithms_NagleTrace* p;
    ~Owner() { datamunge_algorithms_NagleTrace_free(p); }
  } owner{&c};
  NagleTrace t;
  t.mss     = mss;
  t.enabled = enabled;
  t.events  = events;
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back(
        {s.buffer_before, s.unacked_before, s.buffer_after, s.unacked_after, s.ack_applied, s.first_packet, s.packet_count});
  }
  t.emissions.reserve(c.result.packet_count);
  for (std::size_t i = 0; i < c.result.packet_count; ++i)
    t.emissions.push_back({c.emissions[i].event, c.emissions[i].bytes, c.emissions[i].reason});
  t.result           = convert(c.result);
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<NagleEvent> nagle_demo_events(bool drain) {
  datamunge_algorithms_NagleEvent c[9];
  const auto                      n = datamunge_algorithms_nagle_demo_events(drain, c);
  std::vector<NagleEvent>         e;
  e.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    e.push_back({static_cast<NagleEvent::Type>(c[i].type), c[i].bytes});
  return e;
}
std::uint64_t nagle_header_bytes(const NagleAnalysis& a, std::uint64_t bytes) {
  std::uint64_t v = 0;
  base::check(datamunge_algorithms_nagle_header_bytes(a.packets.size(), bytes, &v));
  return v;
}
} // namespace datamunge::algorithms
