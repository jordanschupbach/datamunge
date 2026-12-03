/// @file lanczos_resampling.cpp
/// @brief C++ API over the C Lanczos resampling kernels (datamunge/algorithms/lanczos_resampling.h).
#include <datamunge/algorithms/lanczos_resampling.h>
#include <datamunge/algorithms/lanczos_resampling.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
LanczosResampleAnalysis convert(const datamunge_algorithms_LanczosResampleAnalysis& a) {
  LanczosResampleAnalysis out;
  out.position           = a.position;
  out.effective_position = a.effective_position;
  out.lobes              = a.lobes;
  out.normalized         = a.normalized;
  out.raw_sum            = a.raw_sum;
  out.weight_sum         = a.weight_sum;
  out.value              = a.value;
  out.work               = {a.work.taps, a.work.clamped_taps, a.work.negative_weights};
  return out;
}
} // namespace
double lanczos_kernel_weight(double distance, int lobes) {
  double out = 0;
  base::check(datamunge_algorithms_lanczos_kernel_weight(distance, lobes, &out));
  return out;
}
double lanczos_resample_at(const std::vector<double>& samples, double p, int a) {
  return lanczos_resample_analyze(samples, p, a, false).value;
}
std::vector<double>
lanczos_resample(const std::vector<double>& samples, const std::vector<double>& positions, int a) {
  std::vector<double> out(positions.size());
  base::check(datamunge_algorithms_lanczos_resample(
      samples.data(), samples.size(), positions.data(), positions.size(), a, out.data()));
  return out;
}
LanczosResampleAnalysis
lanczos_resample_analyze(const std::vector<double>& samples, double p, int a, bool normalize) {
  datamunge_algorithms_LanczosResampleAnalysis r{};
  base::check(datamunge_algorithms_lanczos_resample_analyze(samples.data(), samples.size(), p, a, normalize, &r));
  return convert(r);
}
LanczosResampleTrace lanczos_resample_trace(
    const std::vector<double>& samples,
    double                     p,
    int                        a,
    bool                       normalize,
    std::size_t                max_entries) {
  datamunge_algorithms_LanczosResampleTrace t{};
  base::check(datamunge_algorithms_lanczos_resample_trace(
      samples.data(), samples.size(), p, a, normalize, max_entries, &t));
  struct Owner {
    datamunge_algorithms_LanczosResampleTrace* p;
    ~Owner() { datamunge_algorithms_LanczosResampleTrace_free(p); }
  } owner{&t};
  LanczosResampleTrace out;
  out.samples  = samples;
  out.analysis = convert(t.analysis);
  out.taps.reserve(t.tap_count);
  for (std::size_t i = 0; i < t.tap_count; ++i) {
    const auto& k = t.taps[i];
    out.taps.push_back(
        {k.virtual_index, k.sample_index, k.sample, k.weight, k.weighted_value, k.sum_before, k.sum_after,
         k.weight_sum_after});
  }
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
