/// @file permutation_test.cpp
/// @brief C++ API over the C permutation test (datamunge/stats/permutation_test.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/permutation_test.h>
#include <datamunge/stats/permutation_test.hpp>

namespace datamunge::stats {
namespace {

/// @brief Callback state: the C++ statistic and reusable argument vectors.
struct StatisticContext {
  const TwoSampleStatistic* statistic; ///< The caller's statistic.
  std::vector<double>       a;         ///< First-group argument buffer.
  std::vector<double>       b;         ///< Second-group argument buffer.
};

/// @brief C trampoline calling the C++ statistic (exceptions are carried by base::guard).
datamunge_status trampoline(const double* a, std::size_t na, const double* b, std::size_t nb, void* user,
                            double* out) {
  return base::guard([&] {
    auto* ctx = static_cast<StatisticContext*>(user);
    ctx->a.assign(a, a + na);
    ctx->b.assign(b, b + nb);
    *out = (*ctx->statistic)(ctx->a, ctx->b);
  });
}

/// @brief Converts C++ options.
datamunge_stats_PermutationTestOptions to_c(const PermutationTestOptions& o) {
  return {o.num_permutations, static_cast<datamunge_stats_Alternative>(o.alternative), o.seed};
}

/// @brief Converts a C result (not released here).
PermutationTestResult result_of(const datamunge_stats_PermutationTestResult& c) {
  PermutationTestResult r;
  r.observed         = c.observed;
  r.p_value          = c.p_value;
  r.null_mean        = c.null_mean;
  r.null_sd          = c.null_sd;
  r.num_permutations = c.num_permutations;
  r.null_distribution.assign(c.null_distribution, c.null_distribution + c.num_permutations);
  return r;
}

} // namespace

PermutationTestResult permutation_test_two_sample(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const TwoSampleStatistic&  s,
    PermutationTestOptions     o) {
  StatisticContext ctx{&s, {}, {}};
  const auto       co = to_c(o);
  datamunge_stats_PermutationTestResult c{};
  base::check(datamunge_stats_permutation_test_two_sample(x.data(), x.size(), y.data(), y.size(),
                                                          s ? &trampoline : nullptr, &ctx, &co, &c));
  struct Guard {
    datamunge_stats_PermutationTestResult* p;
    ~Guard() { datamunge_stats_PermutationTestResult_free(p); }
  } guard{&c};
  return result_of(c);
}

PermutationTrace permutation_test_trace(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const TwoSampleStatistic&  s,
    PermutationTestOptions     o,
    std::size_t                cap) {
  StatisticContext ctx{&s, {}, {}};
  const auto       co = to_c(o);
  datamunge_stats_PermutationTrace c{};
  base::check(datamunge_stats_permutation_test_trace(x.data(), x.size(), y.data(), y.size(),
                                                     s ? &trampoline : nullptr, &ctx, &co, cap, &c));
  struct Guard {
    datamunge_stats_PermutationTrace* p;
    ~Guard() { datamunge_stats_PermutationTrace_free(p); }
  } guard{&c};
  PermutationTrace t;
  t.result = result_of(c.result);
  t.draws.reserve(c.draw_count);
  for (std::size_t d = 0; d < c.draw_count; ++d)
    t.draws.push_back({std::vector<std::size_t>(c.first_groups + d * c.group_size,
                                                c.first_groups + (d + 1) * c.group_size),
                       c.statistics[d],
                       c.extreme[d]});
  return t;
}
} // namespace datamunge::stats
