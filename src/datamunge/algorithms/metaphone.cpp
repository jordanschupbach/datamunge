/// @file metaphone.cpp
/// @brief C++ wrapper over the C Metaphone producer (datamunge/algorithms/metaphone.h).

#include <datamunge/algorithms/metaphone.h>
#include <datamunge/algorithms/metaphone.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies a C analysis.
MetaphoneAnalysis from_c(const datamunge_algorithms_MetaphoneAnalysis& a) {
  MetaphoneAnalysis out;
  out.normalized.assign(a.normalized ? a.normalized : "", a.normalized_size);
  out.key.assign(a.key ? a.key : "", a.key_size);
  out.onset_removed = a.onset_removed;
  out.iterations    = a.iterations;
  out.consumed      = a.consumed;
  out.emitted       = a.emitted;
  return out;
}
} // namespace
std::string metaphone(const std::string& name) {
  return metaphone_analyze(name).key;
}
MetaphoneAnalysis metaphone_analyze(const std::string& name) {
  struct Owner {
    datamunge_algorithms_MetaphoneAnalysis a{};
    ~Owner() { datamunge_algorithms_MetaphoneAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_metaphone_analyze(name.data(), name.size(), &o.a));
  return from_c(o.a);
}
MetaphoneTrace metaphone_trace(const std::string& name, std::size_t limit) {
  struct Owner {
    datamunge_algorithms_MetaphoneTrace t{};
    ~Owner() { datamunge_algorithms_MetaphoneTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_metaphone_trace(name.data(), name.size(), limit, &o.t));
  MetaphoneTrace out;
  out.input.assign(o.t.input, o.t.input_size);
  out.analysis = from_c(o.t.analysis);
  out.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    out.steps.push_back({s.begin, s.end, s.current, s.next, s.next2, s.has_next, s.has_next2, s.rule,
                         std::string(s.emitted, s.emitted_size), s.output_before, s.output_after});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
std::vector<std::string> metaphone_demo_words() {
  std::size_t n = 0;
  const auto* w = datamunge_algorithms_metaphone_demo_words(&n);
  return std::vector<std::string>(w, w + n);
}
} // namespace datamunge::algorithms
