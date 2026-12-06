/// @file survival.cpp
/// @brief C++ wrappers over the C API in survival.h.
#include <datamunge/stats/survival.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survival.h>

#include "../plot/detail/builder.hpp"
#include "detail/cox_fit_view.hpp"

#include <cstddef>
#include <vector>

namespace datamunge::stats {

static_assert(sizeof(SurvivalObservation) == sizeof(datamunge_stats_SurvivalObservation));
static_assert(offsetof(SurvivalObservation, time) == offsetof(datamunge_stats_SurvivalObservation, time));
static_assert(offsetof(SurvivalObservation, event) == offsetof(datamunge_stats_SurvivalObservation, event));
static_assert(sizeof(KaplanMeierPoint) == sizeof(datamunge_stats_KaplanMeierPoint));
static_assert(offsetof(KaplanMeierPoint, time) == offsetof(datamunge_stats_KaplanMeierPoint, time));
static_assert(offsetof(KaplanMeierPoint, at_risk) == offsetof(datamunge_stats_KaplanMeierPoint, at_risk));
static_assert(offsetof(KaplanMeierPoint, events) == offsetof(datamunge_stats_KaplanMeierPoint, events));
static_assert(offsetof(KaplanMeierPoint, censored) == offsetof(datamunge_stats_KaplanMeierPoint, censored));
static_assert(offsetof(KaplanMeierPoint, survival) == offsetof(datamunge_stats_KaplanMeierPoint, survival));
static_assert(offsetof(KaplanMeierPoint, standard_error) == offsetof(datamunge_stats_KaplanMeierPoint, standard_error));
static_assert(static_cast<int>(CoxTies::efron) == DATAMUNGE_STATS_COX_TIES_EFRON);
static_assert(static_cast<int>(CoxTies::breslow) == DATAMUNGE_STATS_COX_TIES_BRESLOW);

/// @brief Views of C++ records as C records.
namespace {

/// @brief C view of follow-up records (layout-identical).
const datamunge_stats_SurvivalObservation* c(const std::vector<SurvivalObservation>& v) noexcept {
  return reinterpret_cast<const datamunge_stats_SurvivalObservation*>(v.data());
}

} // namespace

KaplanMeierEstimate kaplan_meier(const std::vector<SurvivalObservation>& observations) {
  datamunge_stats_KaplanMeierEstimate e{};
  base::check(datamunge_stats_kaplan_meier(c(observations), observations.size(), &e));
  KaplanMeierEstimate result;
  try {
    const auto* first = reinterpret_cast<const KaplanMeierPoint*>(e.points);
    result.points.assign(first, first + e.n_points);
    if (e.has_median) result.median_time = e.median_time;
  } catch (...) {
    datamunge_stats_KaplanMeierEstimate_clear(&e);
    throw;
  }
  datamunge_stats_KaplanMeierEstimate_clear(&e);
  return result;
}

graphics::RPlot kaplan_meier_plot(const std::vector<KaplanMeierEstimate>& estimates,
                                  const std::vector<std::string>& labels) {
  std::vector<datamunge_stats_KaplanMeierEstimate> curves;
  curves.reserve(estimates.size());
  for (const auto& e : estimates) {
    datamunge_stats_KaplanMeierEstimate v{};
    // The C plot only reads the points.
    v.points = const_cast<datamunge_stats_KaplanMeierPoint*>(
        reinterpret_cast<const datamunge_stats_KaplanMeierPoint*>(e.points.data()));
    v.n_points = e.points.size();
    curves.push_back(v);
  }
  const graphics::detail::TextArray l(labels);
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_kaplan_meier_plot(b.c(), curves.data(), curves.size(), l.data(), l.size()));
  return result;
}

std::vector<double> prentice_wilcoxon_scores(const std::vector<SurvivalObservation>& observations) {
  std::vector<double> scores(observations.size());
  base::check(datamunge_stats_prentice_wilcoxon_scores(c(observations), observations.size(), scores.data()));
  return scores;
}

HypothesisTestResult prentice_wilcoxon_test(const std::vector<SurvivalObservation>& x,
                                           const std::vector<SurvivalObservation>& y,
                                           Alternative alternative) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(datamunge_stats_prentice_wilcoxon_test(c(x), x.size(), c(y), y.size(),
                                                     static_cast<datamunge_stats_Alternative>(alternative), &r));
  HypothesisTestResult out;
  try {
    out.statistic      = r.statistic;
    out.parameter1     = r.parameter1;
    out.parameter2     = r.parameter2;
    out.p_value        = r.p_value;
    out.estimate1      = r.estimate1;
    out.estimate2      = r.estimate2;
    out.conf_int_lower = r.conf_int_lower;
    out.conf_int_upper = r.conf_int_upper;
    out.has_conf_int   = r.has_conf_int != 0;
    out.alternative    = static_cast<Alternative>(r.alternative);
    out.method         = r.method ? r.method : "";
  } catch (...) {
    datamunge_stats_HypothesisTestResult_clear(&r);
    throw;
  }
  datamunge_stats_HypothesisTestResult_clear(&r);
  return out;
}

CoxPHFit cox_ph(const std::vector<SurvivalObservation>& observations,
                const std::vector<std::vector<double>>& covariates, CoxTies ties) {
  std::vector<datamunge_cvec_f64> rows;
  rows.reserve(covariates.size());
  for (const auto& r : covariates) rows.push_back(datamunge_cvec_f64{r.data(), r.size(), 1});
  datamunge_stats_CoxPHFit f{};
  base::check(datamunge_stats_cox_ph(c(observations), observations.size(), rows.data(), rows.size(),
                                     static_cast<datamunge_stats_CoxTies>(ties), &f));
  CoxPHFit fit;
  try {
    fit.ties = static_cast<CoxTies>(f.ties);
    fit.coefficients.assign(f.coefficients, f.coefficients + f.p);
    fit.standard_errors.assign(f.standard_errors, f.standard_errors + f.p);
    fit.reference.assign(f.reference, f.reference + f.p);
    fit.event_times.assign(f.event_times, f.event_times + f.n_event_times);
    fit.log_baseline_cumulative_hazard.assign(f.log_baseline_cumulative_hazard,
                                              f.log_baseline_cumulative_hazard + f.n_event_times);
    fit.log_likelihood = f.log_likelihood;
    fit.null_log_likelihood = f.null_log_likelihood;
    fit.iterations = f.iterations;
  } catch (...) {
    datamunge_stats_CoxPHFit_clear(&f);
    throw;
  }
  datamunge_stats_CoxPHFit_clear(&f);
  return fit;
}

datamunge_stats_CoxPHFit detail::cox_ph_fit_view(const CoxPHFit& fit) noexcept {
  datamunge_stats_CoxPHFit f{};
  // A read-only view of this fit (the C function does not write through these pointers).
  f.ties = static_cast<datamunge_stats_CoxTies>(fit.ties);
  f.p = fit.coefficients.size();
  f.coefficients = const_cast<double*>(fit.coefficients.data());
  f.standard_errors = const_cast<double*>(fit.standard_errors.data());
  f.reference = const_cast<double*>(fit.reference.data());
  f.n_event_times = fit.event_times.size();
  f.event_times = const_cast<double*>(fit.event_times.data());
  f.log_baseline_cumulative_hazard = const_cast<double*>(fit.log_baseline_cumulative_hazard.data());
  return f;
}

double CoxPHFit::predict_survival(double time, const std::vector<double>& covariates) const {
  const auto f = detail::cox_ph_fit_view(*this);
  double out = 0;
  base::check(datamunge_stats_CoxPHFit_predict_survival(&f, time, covariates.data(), covariates.size(), &out));
  return out;
}

} // namespace datamunge::stats
