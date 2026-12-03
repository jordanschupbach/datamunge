/// @file v_statistic.cpp
/// @brief C++ API over the C implementation (datamunge/stats/v_statistic.h).
#include <datamunge/stats/v_statistic.h>
#include <datamunge/stats/v_statistic.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {
/// @brief Calls a borrowed SymmetricKernel from C.
/// @param args Tuple.
/// @param m Arity.
/// @param out Receives the kernel value.
/// @param user The SymmetricKernel.
/// @return The callback status.
datamunge_status kernel_trampoline(const double* args, std::size_t m, double* out, void* user) {
  return base::guard([&] { *out = (*static_cast<const SymmetricKernel*>(user))(std::vector<double>(args, args + m)); });
}
} // namespace
VStatistic::VStatistic(std::size_t degree, VStatisticOptions options)
    : degree_(degree), options_(options) {
  datamunge_stats_VStatistic c{};
  base::check(datamunge_stats_VStatistic_init(&c, degree, {options.max_terms, options.seed}));
}
VStatisticResult VStatistic::run(const std::vector<double>& sample, const SymmetricKernel& kernel)
    const {
  return evaluate(sample, kernel, 0).result;
}
VStatisticTrace VStatistic::trace(
    const std::vector<double>& sample,
    const SymmetricKernel&     kernel,
    std::size_t                max_records) const {
  return evaluate(sample, kernel, max_records);
}
VStatisticTrace VStatistic::evaluate(
    const std::vector<double>& sample,
    const SymmetricKernel&     kernel,
    std::size_t                max_records) const {
  const datamunge_stats_VStatistic c{degree_, {options_.max_terms, options_.seed}};
  struct Owner {
    datamunge_stats_VStatisticTrace t{};
    ~Owner() { datamunge_stats_VStatisticTrace_free(&t); }
  } owner;
  base::check(datamunge_stats_VStatistic_trace(
      &c, sample.data(), sample.size(), kernel ? kernel_trampoline : nullptr,
      const_cast<void*>(static_cast<const void*>(&kernel)), max_records, &owner.t));
  const auto&     t = owner.t;
  const auto      m = t.result.degree;
  VStatisticTrace out;
  out.result.estimate  = t.result.estimate;
  out.result.degree    = t.result.degree;
  out.result.num_terms = t.result.num_terms;
  out.result.exact     = t.result.exact;
  out.terms.reserve(t.term_count);
  for (std::size_t k = 0; k < t.term_count; ++k)
    out.terms.push_back(
        {std::vector<std::size_t>(t.indices + k * m, t.indices + (k + 1) * m),
         std::vector<double>(t.arguments + k * m, t.arguments + (k + 1) * m),
         t.values[k]});
  return out;
}
double empirical_variance_kernel(const std::vector<double>& tuple) {
  double out = 0;
  base::check(datamunge_stats_empirical_variance_kernel(tuple.data(), tuple.size(), &out, nullptr));
  return out;
}
std::vector<double> v_statistic_example_sample(std::size_t n, std::uint64_t seed) {
  if (n > 1000000) {
    base::check(datamunge_stats_v_statistic_example_sample(n, seed, nullptr));
  }
  std::vector<double> out(n);
  base::check(datamunge_stats_v_statistic_example_sample(n, seed, out.data()));
  return out;
}
} // namespace datamunge::stats
