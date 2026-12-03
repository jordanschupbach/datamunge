/// @file anova_measures.cpp
/// @brief ANOVA measure wrappers over the C implementation (anova_measures.h).

#include <datamunge/stats/anova_measures.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/anova_measures.hpp>

namespace datamunge::stats {

AnovaEffectSizes anova_effect_sizes(double term_ss, double residual_ss, double total_ss,
                                   double term_df, double residual_df) {
  datamunge_stats_AnovaEffectSizes r{};
  base::check(datamunge_stats_anova_effect_sizes(term_ss, residual_ss, total_ss, term_df, residual_df, &r));
  return {r.eta_squared, r.partial_eta_squared, r.omega_squared, r.partial_omega_squared};
}

IntraclassCorrelation intraclass_correlation(const linalg::DenseMatrix<double>& ratings, IccModel model,
                                             IccDefinition definition, IccUnit unit) {
  datamunge_stats_IntraclassCorrelation r{};
  base::check(datamunge_stats_intraclass_correlation(
      datamunge_cmat_f64_of(ratings.data().data(), ratings.rows(), ratings.cols()),
      static_cast<datamunge_stats_IccModel>(model), static_cast<datamunge_stats_IccDefinition>(definition),
      static_cast<datamunge_stats_IccUnit>(unit), &r));
  return {r.estimate, model, definition, unit, r.targets, r.raters};
}

} // namespace datamunge::stats
