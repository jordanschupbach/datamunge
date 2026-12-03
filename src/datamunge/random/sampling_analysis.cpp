/// @file sampling_analysis.cpp
/// @brief Actual native distribution calls over a counted SplitMix64 adapter.
#include <datamunge/random/sampling_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/analysis.h>

#include <algorithm>
#include <limits>
/// @brief Canonical sampling implementation.
namespace datamunge::random {

namespace {

SamplingResult solve(std::uint64_t seed, std::size_t count, const SamplingParameters& p, const SamplingOptions& o,
                     bool capture) {
  const datamunge_random_SamplingParameters parameters{p.integer_lower,    p.integer_upper,
                                                       p.probability,      p.normal_mean,
                                                       p.normal_deviation, p.exponential_rate,
                                                       p.uniform_lower,    p.uniform_upper};
  datamunge_random_SamplingSummary summary{};
  // A zero-tuple run validates the parameters and the tuple policy before allocating.
  if (count && (!o.max_samples || count <= o.max_samples))
    base::check(datamunge_random_sample_distributions(seed, 0, &parameters, o.max_samples, 0, 0, nullptr, nullptr,
                                                      nullptr, &summary));
  std::vector<datamunge_random_SamplingTuple> tuples(o.max_samples && count > o.max_samples ? 0 : count);
  std::uint64_t* words = nullptr;
  std::size_t nwords = 0;
  base::check(datamunge_random_sample_distributions(seed, count, &parameters, o.max_samples, o.max_raw_draws,
                                                    o.max_trace_entries, tuples.data(), capture ? &words : nullptr,
                                                    &nwords, &summary));
  SamplingResult r;
  r.samples.reserve(count);
  for (const auto& t : tuples) {
    SamplingTuple row;
    row.integer     = t.integer;
    row.bernoulli   = t.bernoulli != 0;
    row.normal      = t.normal;
    row.exponential = t.exponential;
    std::copy(std::begin(t.raw_offsets), std::end(t.raw_offsets), row.raw_offsets.begin());
    r.samples.push_back(row);
  }
  if (words) r.raw_words.assign(words, words + nwords);
  datamunge_free(words);
  r.raw_draws         = summary.raw_draws;
  r.successes         = summary.successes;
  r.minimum           = summary.minimum;
  r.maximum           = summary.maximum;
  r.bernoulli_mean    = summary.bernoulli_mean;
  r.normal_mean       = summary.normal_mean;
  r.exponential_mean  = summary.exponential_mean;
  r.final_uniform     = summary.final_uniform;
  r.uniform_raw_begin = summary.uniform_raw_begin;
  return r;
}

} // namespace

SamplingResult sample_distributions_run(std::uint64_t seed, std::size_t n, const SamplingParameters& p,
                                        const SamplingOptions& o) {
  return solve(seed, n, p, o, false);
}

SamplingResult sample_distributions_trace(std::uint64_t seed, std::size_t n, const SamplingParameters& p,
                                          const SamplingOptions& o) {
  return solve(seed, n, p, o, true);
}
} // namespace datamunge::random
