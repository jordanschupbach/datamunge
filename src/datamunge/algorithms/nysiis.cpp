/// @file nysiis.cpp
/// @brief C++ ownership adapters for the C NYSIIS byte-rule producer.
#include <datamunge/algorithms/nysiis.h>
#include <datamunge/algorithms/nysiis.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {

/// @brief Copy a native length-delimited string, including any embedded zero bytes.
std::string copy(datamunge_text bytes) {
  return bytes.size ? std::string(bytes.data, bytes.size) : std::string{};
}

/// @brief Copy the encoded key and its actual producer counters.
NysiisAnalysis analysis(const datamunge_algorithms_NysiisRun& run) {
  return {copy(run.key), run.input_bytes, run.interior_tokens, run.suppressed_tokens};
}

/// @brief Retain an actual C rewrite observation as an owned C++ record.
datamunge_status record(void* userdata, const datamunge_algorithms_NysiisStep* step) noexcept {
  return base::guard([&] {
    auto& trace = *static_cast<NysiisTrace*>(userdata);
    trace.steps.push_back({copy(step->stage), copy(step->rule), step->begin, step->end, copy(step->before),
                           copy(step->after), copy(step->token), step->appended});
  });
}

} // namespace

std::string nysiis(const std::string& s) { return nysiis_analyze(s).key; }

NysiisAnalysis nysiis_analyze(const std::string& s) {
  datamunge_algorithms_NysiisRun run{};
  base::check(datamunge_algorithms_nysiis(base::text(s), &run));
  const base::Handle<datamunge_algorithms_NysiisRun, datamunge_algorithms_NysiisRun_free> owner(&run);
  return analysis(run);
}

NysiisTrace nysiis_trace(const std::string& s, std::size_t cap) {
  NysiisTrace trace;
  datamunge_algorithms_NysiisRun run{};
  base::check(datamunge_algorithms_nysiis_trace(base::text(s), cap, record, &trace, &run));
  const base::Handle<datamunge_algorithms_NysiisRun, datamunge_algorithms_NysiisRun_free> owner(&run);
  trace.input = s;
  trace.uppercase = copy(run.uppercase);
  trace.rewritten = copy(run.rewritten);
  trace.analysis = analysis(run);
  trace.captured_entries = run.captured_entries;
  return trace;
}

NysiisComparison nysiis_compare_names(const std::vector<std::string>& names, std::size_t cap) {
  if (cap && names.size() > cap) throw std::length_error("NYSIIS cohort: row cap");
  std::vector<datamunge_text> views;
  views.reserve(names.size());
  for (const auto& name : names) views.push_back(base::text(name));
  datamunge_algorithms_NysiisComparison comparison{};
  base::check(datamunge_algorithms_nysiis_compare_names(views.data(), views.size(), cap, &comparison));
  const base::Handle<datamunge_algorithms_NysiisComparison, datamunge_algorithms_NysiisComparison_free> owner(
      &comparison);
  NysiisComparison result;
  result.names = names;
  result.soundex_keys.reserve(comparison.count);
  result.nysiis_keys.reserve(comparison.count);
  for (std::size_t i = 0; i < comparison.count; ++i) {
    result.soundex_keys.push_back(copy(comparison.soundex_keys[i]));
    result.nysiis_keys.push_back(copy(comparison.nysiis_keys[i]));
  }
  result.distinct_soundex = comparison.distinct_soundex;
  result.distinct_nysiis = comparison.distinct_nysiis;
  result.equal_soundex_pairs = comparison.equal_soundex_pairs;
  result.equal_nysiis_pairs = comparison.equal_nysiis_pairs;
  return result;
}

std::vector<std::string> nysiis_demo_names() {
  std::size_t count = 0;
  const auto* names = datamunge_algorithms_nysiis_demo_names(&count);
  return {names, names + count};
}

std::vector<std::string> nysiis_demo_examples() {
  std::size_t count = 0;
  const auto* names = datamunge_algorithms_nysiis_demo_examples(&count);
  return {names, names + count};
}
} // namespace datamunge::algorithms
