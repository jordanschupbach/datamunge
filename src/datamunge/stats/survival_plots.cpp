/// @file survival_plots.cpp
/// @brief Survival, cumulative-hazard, Cox diagnostic, competing-risk, multistate, AFT, RMST and
/// Turnbull figures.

#include <datamunge/stats/survival_plots.h>
#include <datamunge/stats/survival_plots.hpp>

#include "model_plot_helpers.hpp"
#include "detail/cox_fit_view.hpp"
#include "../plot/detail/diagram.hpp"

#include <optional>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

/// @brief Native views and panel adapters for the survival plot wrappers.
namespace {

/// @brief Owns C++ panels and lends one builder at a time to the C figure.
struct IncidencePanels {
  std::vector<RPlot> plots; ///< Finished plots and the panel currently being filled.
  std::optional<graphics::detail::Builder> builder; ///< Temporary adapter for the active panel.

  /// @brief Supplies an empty plot at the next index, translating allocation exceptions.
  static datamunge_status append(void* context, std::size_t, datamunge_plot_PlotBuilder* out) noexcept {
    auto& panels = *static_cast<IncidencePanels*>(context);
    return base::guard([&] {
      panels.builder.reset();
      panels.plots.push_back(RPlot::create());
      panels.builder.emplace(panels.plots.back());
      *out = *panels.builder->c();
    });
  }
};

/// @brief Borrows contiguous plot coordinates from a C++ vector.
datamunge_cvec_f64 native_values(const std::vector<double>& values) {
  return datamunge_cvec_f64_of(values.data(), values.size());
}

/// @brief Borrows one column of a contiguous row-major plot matrix.
datamunge_cvec_f64 native_column(const DenseMatrix<double>& matrix, std::size_t col) {
  const auto* values = matrix.rows() ? matrix.data().data() + col : nullptr;
  return {values, matrix.rows(), static_cast<std::ptrdiff_t>(matrix.cols())};
}

/// @brief Keeps the native profile views alive while a model's curves are drawn.
struct AdjustedProfiles {
  std::vector<datamunge_cvec_f64> rows;  ///< Borrowed covariate rows.
  graphics::detail::TextArray labels;  ///< Borrowed display labels.
  datamunge_stats_SurvivalProfiles view; ///< Native profile and label view.

  /// @brief Borrows C++ profiles and labels.
  AdjustedProfiles(const std::vector<std::vector<double>>& values, const std::vector<std::string>& names)
      : rows(graphics::detail::rows(values)), labels(names),
        view{rows.data(), rows.size(), labels.data(), labels.size()} {}
};

/// @brief Returns the AFT prediction inputs borrowed from a C++ fit.
datamunge_stats_AftFit native_aft_fit(const AftFit& fit) {
  datamunge_stats_AftFit view{};
  view.distribution = static_cast<datamunge_stats_AftDistribution>(fit.distribution);
  view.coefficient_count = fit.coefficients.size();
  view.coefficients = const_cast<double*>(fit.coefficients.data());
  view.scale = fit.scale;
  return view;
}

} // namespace

/// @brief Converts C++ follow-up records into native observations for the plots.
static std::vector<datamunge_stats_SurvivalObservation> native_observations(
    const std::vector<SurvivalObservation>& observations) {
  std::vector<datamunge_stats_SurvivalObservation> native;
  native.reserve(observations.size());
  for (const auto& observation : observations) native.push_back({observation.time, observation.event});
  return native;
}

RPlot plot_survival_curves(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                           const std::vector<std::string>& labels, const SurvivalCurveOptions& options) {
  const auto native = native_observations(observations);
  const graphics::detail::TextArray text(labels);
  const datamunge_stats_SurvivalPlotSample sample{native.data(), native.size(), groups.data(), groups.size(),
                                                 text.data(), text.size()};
  const datamunge_stats_SurvivalCurveOptions view{options.confidence,
      datamunge_cvec_f64_of(options.risk_times.data(), options.risk_times.size()), options.medians, options.log_rank};
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_plot_survival_curves(builder.c(), &sample, &view));
  }
  return plot;
}

RLayout plot_cumulative_hazard(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                               const std::vector<std::string>& labels, double confidence) {
  const auto native = native_observations(observations);
  const graphics::detail::TextArray text(labels);
  const datamunge_stats_SurvivalPlotSample sample{native.data(), native.size(), groups.data(), groups.size(),
                                                 text.data(), text.size()};
  auto hazard = RPlot::create(), loglog = RPlot::create();
  {
    graphics::detail::Builder hazard_builder(hazard), loglog_builder(loglog);
    base::check(datamunge_stats_plot_cumulative_hazard(hazard_builder.c(), loglog_builder.c(), &sample, confidence));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(hazard).add(loglog).size(1250, 480).fit_panels();
  return layout;
}

RPlot plot_hazard_ratios(const std::vector<double>& coefficients, const std::vector<double>& standard_errors,
                         const std::vector<std::string>& names, double level) {
  const graphics::detail::TextArray labels(names);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_hazard_ratios(builder.c(), native_values(coefficients),
      native_values(standard_errors), labels.data(), labels.size(), level));
  return plot;
}

RLayout plot_schoenfeld(const ProportionalHazardsTest& test, const CoxCountingFit& fit,
                        const std::vector<std::string>& names) {
  const std::size_t p = fit.coefficients.size();
  if (names.size() != p || test.scaled_schoenfeld.cols() != p || test.terms.size() != p ||
      test.transformed_times.size() != test.scaled_schoenfeld.rows())
    throw std::invalid_argument("plot_schoenfeld: test, fit and names do not match");
  const std::size_t cols = grid_cols(p), rows = (p + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < p; ++j) {
    auto panel = RPlot::create();
    graphics::detail::Builder builder(panel);
    const auto& term = test.terms[j];
    base::check(datamunge_stats_plot_schoenfeld_panel(builder.c(), native_values(test.transformed_times),
        native_column(test.scaled_schoenfeld, j), fit.coefficients[j], term.statistic, term.p_value,
        {names[j].data(), names[j].size()}));
    layout.add(panel);
  }
  layout.size(560 * cols, 440 * rows).fit_panels();
  return layout;
}

RLayout plot_cox_residuals(const std::vector<CountingRecord>& records, const DenseMatrix<double>& covariates,
                           const CoxCountingFit& fit, const std::vector<std::string>& names,
                           const CoxCountingOptions& options) {
  const std::size_t p = fit.coefficients.size();
  if (names.size() != p) throw std::invalid_argument("plot_cox_residuals: one name per covariate");
  const auto residuals = cox_residuals(records, covariates, fit, options);
  const std::size_t panels = p + 1, cols = grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < p; ++j) {
    auto panel = RPlot::create();
    graphics::detail::Builder builder(panel);
    base::check(datamunge_stats_plot_cox_martingale(builder.c(), native_column(covariates, j),
        native_values(residuals.martingale), {names[j].data(), names[j].size()}));
    layout.add(panel);
  }
  auto deviance = RPlot::create();
  graphics::detail::Builder builder(deviance);
  base::check(datamunge_stats_plot_cox_deviance(builder.c(), native_values(residuals.deviance)));
  layout.add(deviance).size(560 * cols, 440 * rows).fit_panels();
  return layout;
}

RPlot plot_adjusted_survival(const CoxCountingFit& fit, const std::vector<std::vector<double>>& profiles,
                             const std::vector<std::string>& labels, double horizon, int stratum) {
  const detail::CoxCountingFitView native(fit);
  const AdjustedProfiles input(profiles, labels);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_adjusted_cox_counting(builder.c(), &native.fit, &input.view, horizon, stratum));
  return plot;
}

RPlot plot_adjusted_survival(const CoxPHFit& fit, const std::vector<std::vector<double>>& profiles,
                             const std::vector<std::string>& labels, double horizon) {
  const auto native = detail::cox_ph_fit_view(fit);
  const AdjustedProfiles input(profiles, labels);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_adjusted_cox_ph(builder.c(), &native, &input.view, horizon));
  return plot;
}

RPlot plot_adjusted_survival(const AftFit& fit, const std::vector<std::vector<double>>& profiles,
                             const std::vector<std::string>& labels, double horizon) {
  const auto native = native_aft_fit(fit);
  const AdjustedProfiles input(profiles, labels);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_adjusted_aft(builder.c(), &native, &input.view, horizon));
  return plot;
}

RLayout plot_cumulative_incidence(const std::vector<CompetingRiskObservation>& observations,
                                  const std::vector<int>& groups, const std::vector<std::string>& causes,
                                  const std::vector<std::string>& labels, bool stacked) {
  std::vector<datamunge_stats_CompetingRiskObservation> rows;
  rows.reserve(observations.size());
  for (const auto& observation : observations) rows.push_back({observation.time, observation.cause});
  const graphics::detail::TextArray cause_names(causes), group_names(labels);
  IncidencePanels panels;
  datamunge_plot_SmallMultipleGrid grid;
  base::check(datamunge_stats_plot_cumulative_incidence(rows.data(), rows.size(), groups.data(), groups.size(),
      cause_names.data(), cause_names.size(), group_names.data(), group_names.size(), stacked,
      IncidencePanels::append, &panels, &grid));
  auto layout = RLayout::create(grid.rows, grid.columns);
  for (const auto& panel : panels.plots) layout.add(panel);
  layout.size(grid.width, grid.height).fit_panels();
  return layout;
}

graphics::Diagram plot_multistate_diagram(const std::vector<MultiStateRecord>& records,
                                          const std::vector<std::string>& states,
                                          const std::vector<graphics::DiagramPoint>& positions) {
  std::vector<datamunge_stats_MultiStateRecord> rows;
  rows.reserve(records.size());
  for (const auto& record : records) rows.push_back({record.start, record.stop, record.from, record.to, record.id});
  const graphics::detail::TextArray names(states);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_stats_plot_multistate_diagram(rows.data(), rows.size(), names.data(), names.size(),
      graphics::c_points(positions), positions.size(), &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

RPlot plot_state_occupation(const AalenJohansenEstimate& estimate, const std::vector<std::string>& states) {
  if (states.size() != estimate.states) throw std::invalid_argument("plot_state_occupation: one name per state");
  const graphics::detail::TextArray names(states);
  const auto& p = estimate.probabilities;
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_state_occupation(builder.c(), native_values(estimate.times),
      native_values(estimate.initial), datamunge_cmat_f64_of(p.data().data(), p.rows(), p.cols()),
      names.data(), names.size()));
  return plot;
}

RLayout plot_aft_check(const AftFit& fit, const std::vector<CensoredTime>& times, const DenseMatrix<double>& covariates) {
  const auto native = native_aft_fit(fit);
  std::vector<datamunge_stats_CensoredTime> bounds;
  bounds.reserve(times.size());
  for (const auto& time : times) bounds.push_back({time.lower, time.upper});
  const auto values = datamunge_cmat_f64_of(covariates.data().data(), covariates.rows(), covariates.cols());
  auto survival = RPlot::create(), probability = RPlot::create();
  graphics::detail::Builder survival_builder(survival), probability_builder(probability);
  base::check(datamunge_stats_plot_aft_check(survival_builder.c(), probability_builder.c(), &native, bounds.data(),
      bounds.size(), values));
  auto layout = RLayout::create(1, 2);
  layout.add(survival).add(probability).size(1200, 500).fit_panels();
  return layout;
}

RPlot plot_rmst(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                const std::vector<std::string>& labels, double tau, double confidence) {
  const auto native = native_observations(observations);
  const graphics::detail::TextArray text(labels);
  const datamunge_stats_SurvivalPlotSample sample{native.data(), native.size(), groups.data(), groups.size(),
                                                 text.data(), text.size()};
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_rmst(builder.c(), &sample, tau, confidence));
  return plot;
}

RPlot plot_turnbull(const TurnbullEstimate& estimate) {
  std::vector<datamunge_stats_TurnbullInterval> intervals;
  intervals.reserve(estimate.intervals.size());
  for (const auto& interval : estimate.intervals)
    intervals.push_back({interval.lower, interval.upper, interval.lower_closed, interval.mass});
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_turnbull(builder.c(), intervals.data(), intervals.size()));
  return plot;
}

RLayout plot_time_dependent_roc(const std::vector<SurvivalObservation>& observations, const std::vector<double>& marker,
                                const std::vector<double>& horizons, std::vector<double> times) {
  const auto native = native_observations(observations);
  auto roc = RPlot::create(), curve = RPlot::create();
  graphics::detail::Builder roc_builder(roc), curve_builder(curve);
  base::check(datamunge_stats_plot_time_dependent_roc(roc_builder.c(), curve_builder.c(), native.data(), native.size(),
      native_values(marker), native_values(horizons), native_values(times)));
  auto layout = RLayout::create(1, 2);
  layout.add(roc).add(curve).size(1150, 500).fit_panels();
  return layout;
}

RPlot plot_survival_calibration(const std::vector<SurvivalObservation>& observations, const std::vector<double>& predicted,
                                double horizon, std::size_t groups) {
  const auto native = native_observations(observations);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_survival_calibration(builder.c(), native.data(), native.size(),
      native_values(predicted), horizon, groups));
  return plot;
}

RPlot plot_prediction_error(const std::vector<SurvivalObservation>& observations,
                            const std::vector<DenseMatrix<double>>& survival, const std::vector<std::string>& names,
                            const std::vector<double>& times) {
  const auto native = native_observations(observations);
  std::vector<datamunge_cmat_f64> models;
  models.reserve(survival.size());
  for (const auto& matrix : survival)
    models.push_back(datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols()));
  const graphics::detail::TextArray labels(names);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_prediction_error(builder.c(), native.data(), native.size(), models.data(),
      models.size(), labels.data(), labels.size(), native_values(times)));
  return plot;
}

RLayout plot_recurrent_events(const std::vector<CountingRecord>& records, const std::vector<int>& ids,
                              const std::vector<int>& groups, const std::vector<std::string>& labels,
                              std::size_t max_subjects) {
  std::vector<datamunge_stats_CountingRecord> rows;
  rows.reserve(records.size());
  for (const auto& record : records) rows.push_back({record.start, record.stop, record.event});
  const graphics::detail::TextArray names(labels);
  auto chart = RPlot::create(), mcf = RPlot::create();
  graphics::detail::Builder chart_builder(chart), mcf_builder(mcf);
  base::check(datamunge_stats_plot_recurrent_events(chart_builder.c(), mcf_builder.c(), rows.data(), rows.size(),
      ids.data(), ids.size(), groups.data(), groups.size(), names.data(), names.size(), max_subjects));
  auto layout = RLayout::create(1, 2);
  layout.add(chart).add(mcf).size(1250, 520).fit_panels();
  return layout;
}

} // namespace datamunge::stats
