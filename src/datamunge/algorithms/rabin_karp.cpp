/// @file rabin_karp.cpp
/// @brief C++ API over the C rolling-hash matcher (datamunge/algorithms/rabin_karp.h).
#include <datamunge/algorithms/rabin_karp.h>
#include <datamunge/algorithms/rabin_karp.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical byte matching implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C matcher and converts its result.
/// @param text Text bytes.
/// @param pattern Pattern bytes.
/// @param o Hash and execution policies.
/// @param capture Whether to retain actual windows.
/// @return Exact matches and actual selected work.
RabinKarpResult solve(
    const std::string&      text,
    const std::string&      pattern,
    const RabinKarpOptions& o,
    bool                    capture) {
  const datamunge_algorithms_RabinKarpOptions c{o.modulus, o.base, o.max_operations, o.max_trace_entries};
  datamunge_algorithms_RabinKarpResult        r{};
  base::check(datamunge_algorithms_rabin_karp(text.data(), text.size(), pattern.data(), pattern.size(), &c,
                                              capture, &r));
  struct Owner {
    datamunge_algorithms_RabinKarpResult* p;
    ~Owner() { datamunge_algorithms_RabinKarpResult_free(p); }
  } owner{&r};
  RabinKarpResult out;
  out.matches.assign(r.matches, r.matches + r.match_count);
  out.windows.reserve(r.window_count);
  for (std::size_t i = 0; i < r.window_count; ++i) {
    const auto& w = r.windows[i];
    out.windows.push_back({w.start, w.hash, w.candidate, w.matched, w.compared_bytes});
  }
  out.pattern_hash    = r.pattern_hash;
  out.high            = r.high;
  out.visited_windows = r.visited_windows;
  out.hash_updates    = r.hash_updates;
  out.compared_bytes  = r.compared_bytes;
  out.operations      = r.operations;
  return out;
}
} // namespace
RabinKarpResult
rabin_karp_run(const std::string& t, const std::string& p, const RabinKarpOptions& o) {
  return solve(t, p, o, false);
}
RabinKarpResult
rabin_karp_trace(const std::string& t, const std::string& p, const RabinKarpOptions& o) {
  return solve(t, p, o, true);
}
std::vector<std::size_t> rabin_karp_search(const std::string& t, const std::string& p) {
  RabinKarpOptions o;
  o.max_operations    = 0;
  o.max_trace_entries = 0;
  return rabin_karp_run(t, p, o).matches;
}
} // namespace datamunge::algorithms
