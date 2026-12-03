/// @file interpolation_search.cpp
/// @brief C++ wrapper over the C interpolation search (interpolation_search.h).
#include <datamunge/algorithms/interpolation_search.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C run.
InterpolationSearchRun convert(const datamunge_algorithms_InterpolationSearchRun& r) {
  InterpolationSearchRun out;
  out.result = {r.result.found, r.result.index, r.result.probes};
  out.work   = {r.work.endpoint_guards, r.work.flat_tests, r.work.key_comparisons};
  return out;
}
/// @brief Converts C++ options.
datamunge_algorithms_InterpolationSearchOptions convert(InterpolationSearchOptions o) {
  return {o.max_elements, o.max_probes};
}
} // namespace
SearchResult interpolation_search(const std::vector<int>& a, int key) {
  return interpolation_search_run(a, key, {0, 0}).result;
}
InterpolationSearchRun
interpolation_search_run(const std::vector<int>& a, int key, InterpolationSearchOptions options) {
  datamunge_algorithms_InterpolationSearchRun r{};
  base::check(datamunge_algorithms_interpolation_search_run(a.data(), a.size(), key, convert(options), &r));
  return convert(r);
}
InterpolationSearchTrace
interpolation_search_trace(const std::vector<int>& a, int key, InterpolationSearchOptions options) {
  datamunge_algorithms_InterpolationSearchTrace t{};
  base::check(datamunge_algorithms_interpolation_search_trace(a.data(), a.size(), key, convert(options), &t));
  base::CBuffer<datamunge_algorithms_InterpolationSearchProbe> hold(t.probes);
  InterpolationSearchTrace out;
  out.run = convert(t.run);
  out.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i) {
    const auto& p = t.probes[i];
    out.probes.push_back(
        {p.lo, p.hi, p.position, p.low_value, p.high_value, p.value, p.numerator, p.denominator, p.offset, p.flat});
  }
  return out;
}
} // namespace datamunge::algorithms
