/// @file u_statistic.cpp
/// @brief C++ API over the C implementation (datamunge/stats/u_statistic.h).

#include <datamunge/stats/u_statistic.h>
#include <datamunge/stats/u_statistic.hpp>

#include <datamunge/base/bridge.hpp>

#include <string>

namespace datamunge::stats {

namespace {

/// @brief Calls a borrowed SymmetricKernel from C (an empty one throws std::bad_function_call).
/// @param args Tuple.
/// @param m Degree.
/// @param out Receives the kernel value.
/// @param user The SymmetricKernel.
/// @return The callback status.
datamunge_status kernel_trampoline(const double* args, std::size_t m, double* out, void* user) {
  return base::guard([&] { *out = (*static_cast<const SymmetricKernel*>(user))(std::vector<double>(args, args + m)); });
}

/// @brief The borrowed kernel as C userdata.
/// @param kernel The kernel.
/// @return Its address.
void* user_of(const SymmetricKernel& kernel) { return const_cast<void*>(static_cast<const void*>(&kernel)); }

/// @brief Owns a C analysis.
struct AnalysisOwner {
  datamunge_stats_UStatisticAnalysis a{}; ///< The analysis.
  ~AnalysisOwner() { datamunge_stats_UStatisticAnalysis_free(&a); }
};

} // namespace

UStatistic::UStatistic(std::size_t degree, UStatisticOptions options) : degree_(degree), options_(options) {
  datamunge_stats_UStatistic c{};
  base::check(datamunge_stats_UStatistic_init(&c, degree, {options.max_terms, options.seed}));
}

UStatisticResult UStatistic::run(const std::vector<double>& sample, const SymmetricKernel& kernel) const {
  return evaluate(sample, kernel, nullptr).result;
}

UStatisticAnalysis UStatistic::analyze(const std::vector<double>& sample, const SymmetricKernel& kernel) const {
  return evaluate(sample, kernel, nullptr);
}

dstruct::DataFrame UStatistic::term_details(const std::vector<double>& sample, const SymmetricKernel& kernel) const {
  dstruct::DataFrame terms;
  (void)evaluate(sample, kernel, &terms);
  return terms;
}

UStatisticAnalysis UStatistic::evaluate(const std::vector<double>& sample, const SymmetricKernel& kernel,
                                        dstruct::DataFrame* terms) const {
  const datamunge_stats_UStatistic c{degree_, {options_.max_terms, options_.seed}};
  AnalysisOwner owner;
  base::check(datamunge_stats_UStatistic_analyze(&c, sample.data(), sample.size(), kernel_trampoline,
                                                 user_of(kernel), terms != nullptr, &owner.a));
  const auto& a = owner.a;
  const std::size_t n = a.n, m = a.result.degree;
  UStatisticAnalysis out;
  out.result = {a.result.estimate, a.result.zeta1,  a.result.variance, a.result.standard_error,
                a.result.degree,   a.result.num_terms, a.result.complete};
  out.kernel_variance = a.kernel_variance;
  out.monte_carlo_variance = a.monte_carlo_variance;
  out.jackknife_variance = a.jackknife_variance;
  std::vector<double> row(n);
  for (std::size_t i = 0; i < n; ++i) row[i] = static_cast<double>(i);
  out.projections.add_column("row", row);
  out.projections.add_column("value", sample);
  out.projections.add_column("inclusions", std::vector<double>(a.inclusions, a.inclusions + n));
  out.projections.add_column("conditional_mean", std::vector<double>(a.conditional_mean, a.conditional_mean + n));
  out.projections.add_column("leave_one_out", std::vector<double>(a.leave_one_out, a.leave_one_out + n));
  out.projections.add_column("pseudo_value", std::vector<double>(a.pseudo_value, a.pseudo_value + n));
  if (terms) {
    const std::size_t t = a.term_count;
    std::vector<double> term(t), kernel_values(a.term_kernel, a.term_kernel + t);
    for (std::size_t k = 0; k < t; ++k) term[k] = static_cast<double>(k + 1);
    terms->add_column("term", term);
    std::vector<double> column(t);
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < t; ++k) column[k] = a.term_indices[k * m + j];
      terms->add_column("i" + std::to_string(j + 1), column);
    }
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < t; ++k) column[k] = a.term_values[k * m + j];
      terms->add_column("x" + std::to_string(j + 1), column);
    }
    terms->add_column("kernel", kernel_values);
  }
  return out;
}

dstruct::DataFrame UStatisticAnalysis::summary() const {
  const auto& inclusions = projections.numeric_column("inclusions").values();
  const datamunge_stats_UStatisticResult r{result.estimate, result.zeta1,     result.variance, result.standard_error,
                                           result.degree,   result.num_terms, result.complete};
  double values[10];
  datamunge_stats_u_statistic_summary(&r, inclusions.data(), inclusions.size(), kernel_variance,
                                      monte_carlo_variance, jackknife_variance, values);
  static const char* const names[10] = {"n",        "degree",        "terms",        "complete",
                                        "covered_rows", "estimate",  "projection_se", "jackknife_se",
                                        "conditional_mc_se", "kernel_variance"};
  dstruct::DataFrame table;
  for (int k = 0; k < 10; ++k) table.add_column(names[k], std::vector<double>{values[k]});
  return table;
}

dstruct::DataFrame UStatistic::incomplete_path(const std::vector<double>& sample, const SymmetricKernel& kernel,
                                               const std::vector<std::size_t>& budgets,
                                               std::size_t repetitions) const {
  const datamunge_stats_UStatistic c{degree_, {options_.max_terms, options_.seed}};
  const std::size_t nb = budgets.size();
  std::vector<double> values(8 * nb);
  base::check(datamunge_stats_UStatistic_incomplete_path(&c, sample.data(), sample.size(), kernel_trampoline,
                                                         user_of(kernel), budgets.data(), nb, repetitions,
                                                         values.data()));
  static const char* const names[8] = {"terms",         "repetitions",      "complete_estimate",
                                       "mean_estimate", "bias_to_complete", "rmse_to_complete",
                                       "expected_rmse", "mean_estimated_mc_variance"};
  dstruct::DataFrame table;
  for (std::size_t k = 0; k < 8; ++k)
    table.add_column(names[k], std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(k * nb),
                                                   values.begin() + static_cast<std::ptrdiff_t>((k + 1) * nb)));
  return table;
}

UStatisticLaw UStatistic::two_point_law(std::size_t n, double low, double high, double p,
                                        const SymmetricKernel& kernel) const {
  const datamunge_stats_UStatistic c{degree_, {options_.max_terms, options_.seed}};
  struct Owner {
    datamunge_stats_UStatisticLaw law{};
    ~Owner() { datamunge_stats_UStatisticLaw_free(&law); }
  } owner;
  base::check(datamunge_stats_UStatistic_two_point_law(&c, n, low, high, p, kernel_trampoline, user_of(kernel),
                                                       &owner.law));
  const auto& l = owner.law;
  UStatisticLaw law;
  law.sample_size = l.sample_size;
  law.target = l.target;
  law.mean = l.mean;
  law.variance = l.variance;
  law.first_order_variance = l.first_order_variance;
  law.distribution.add_column("high_count", std::vector<double>(l.high_count, l.high_count + l.rows));
  law.distribution.add_column("probability", std::vector<double>(l.probability, l.probability + l.rows));
  law.distribution.add_column("estimate", std::vector<double>(l.estimate, l.estimate + l.rows));
  return law;
}

} // namespace datamunge::stats
