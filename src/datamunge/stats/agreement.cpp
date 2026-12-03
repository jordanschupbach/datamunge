/// @file agreement.cpp
/// @brief C++ wrappers over the C API in agreement.h.

#include <datamunge/stats/agreement.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/agreement.hpp>

namespace datamunge::stats {

/// @brief Conversions between the C and C++ records.
namespace {

/// @brief Row pointers and lengths of a nested count table.
struct Rows {
  std::vector<const std::size_t*> pointers; ///< Row data.
  std::vector<std::size_t>        sizes;    ///< Row lengths.
  /// @brief Views @p table.
  explicit Rows(const std::vector<std::vector<std::size_t>>& table) {
    pointers.reserve(table.size());
    sizes.reserve(table.size());
    for (const auto& row : table) {
      pointers.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
};

/// @brief The C++ kappa record.
KappaAgreement convert(const datamunge_stats_KappaAgreement& c) {
  return {c.kappa, c.observed_agreement, c.expected_agreement};
}

/// @brief The C++ pair.
std::pair<double, double> convert(const datamunge_stats_AgreementInterval& c) { return {c.first, c.second}; }

} // namespace

KappaAgreement cohen_kappa(const std::vector<std::vector<std::size_t>>& table, KappaWeights weights) {
  const Rows                     rows(table);
  datamunge_stats_KappaAgreement c{};
  base::check(datamunge_stats_cohen_kappa(rows.pointers.data(), rows.sizes.data(), table.size(),
                                          static_cast<datamunge_stats_KappaWeights>(weights), &c));
  return convert(c);
}

KappaAgreement fleiss_kappa(const std::vector<std::vector<std::size_t>>& ratings) {
  const Rows                     rows(ratings);
  datamunge_stats_KappaAgreement c{};
  base::check(datamunge_stats_fleiss_kappa(rows.pointers.data(), rows.sizes.data(), ratings.size(), &c));
  return convert(c);
}

BlandAltmanAgreement bland_altman(const std::vector<double>& first, const std::vector<double>& second,
                                  double population_coverage, double confidence_level) {
  datamunge_stats_BlandAltmanAgreement c{};
  base::check(datamunge_stats_bland_altman(first.data(), first.size(), second.data(), second.size(),
                                           population_coverage, confidence_level, &c));
  return {c.bias,
          c.difference_sd,
          convert(c.limits),
          convert(c.bias_interval),
          convert(c.lower_interval),
          convert(c.upper_interval)};
}

LinConcordance lin_concordance(const std::vector<double>& first, const std::vector<double>& second,
                               double confidence_level) {
  datamunge_stats_LinConcordance c{};
  base::check(datamunge_stats_lin_concordance(first.data(), first.size(), second.data(), second.size(),
                                              confidence_level, &c));
  return {c.concordance, c.standard_error, convert(c.interval)};
}

} // namespace datamunge::stats
