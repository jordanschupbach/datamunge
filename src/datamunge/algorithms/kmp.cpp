/// @file kmp.cpp
/// @brief C++ API over the C KMP kernels (datamunge/algorithms/kmp.h).
#include <datamunge/algorithms/kmp.h>
#include <datamunge/algorithms/kmp.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts C work counters.
/// @param w The C counters.
/// @return The C++ counters.
KMPWork convert(const datamunge_algorithms_KMPWork& w) {
  return {w.prefix_comparisons, w.text_comparisons, w.prefix_fallbacks, w.text_fallbacks, w.match_resets};
}
} // namespace
std::vector<std::size_t> kmp_prefix_function(const std::string& pattern) {
  std::vector<std::size_t> pi(pattern.size());
  base::check(datamunge_algorithms_kmp_prefix_function(base::text(pattern), pi.data()));
  return pi;
}
std::vector<std::size_t> kmp_search(const std::string& text, const std::string& pattern) {
  std::size_t* m = nullptr;
  std::size_t  n = 0;
  base::check(datamunge_algorithms_kmp_search(base::text(text), base::text(pattern), &m, &n));
  base::CBuffer<std::size_t> owned(m);
  return std::vector<std::size_t>(m, m + n);
}
KMPSearchAnalysis kmp_search_analyze(const std::string& text, const std::string& pattern) {
  datamunge_algorithms_KMPSearchAnalysis a{};
  base::check(datamunge_algorithms_kmp_search_analyze(base::text(text), base::text(pattern), &a));
  KMPSearchAnalysis out;
  out.matches.assign(a.matches, a.matches + a.match_count);
  out.work = convert(a.work);
  datamunge_algorithms_KMPSearchAnalysis_free(&a);
  return out;
}
KMPSearchTrace
kmp_search_trace(const std::string& text, const std::string& pattern, std::size_t max_entries) {
  datamunge_algorithms_KMPSearchTrace t{};
  base::check(datamunge_algorithms_kmp_search_trace(base::text(text), base::text(pattern), max_entries, &t));
  struct Owner {
    datamunge_algorithms_KMPSearchTrace* p;
    ~Owner() { datamunge_algorithms_KMPSearchTrace_free(p); }
  } owner{&t};
  KMPSearchTrace out;
  out.text    = text;
  out.pattern = pattern;
  out.prefix.assign(t.prefix, t.prefix + t.prefix_size);
  out.matches.assign(t.matches, t.matches + t.match_count);
  out.work = convert(t.work);
  out.comparisons.reserve(t.comparison_count);
  for (std::size_t i = 0; i < t.comparison_count; ++i) {
    const auto& c = t.comparisons[i];
    out.comparisons.push_back({static_cast<KMPPhase>(c.phase), static_cast<KMPSite>(c.site), c.index, c.border,
                               c.source_byte, c.pattern_byte, c.equal});
  }
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
