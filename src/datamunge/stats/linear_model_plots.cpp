/// @file linear_model_plots.cpp
/// @brief Figures for linear models, robust, quantile, nonlinear and isotonic fits, and designed experiments.
///
/// Native kernels build diagnostic panels and compute model readouts. This file adapts
/// C++ model and DataFrame values and assembles multi-panel layouts.

#include <datamunge/stats/linear_model_plots.h>
#include <datamunge/stats/linear_model_plots.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/stats/formula.hpp>
#include <datamunge/stats/marginal_means.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <ranges>
#include <stdexcept>

namespace datamunge::stats {
/// @brief Adapters between native statistical panels and C++ models.
namespace {

using namespace plot_detail;

static_assert(sizeof(IsotonicBlock) == sizeof(datamunge_stats_IsotonicBlock) &&
                  offsetof(IsotonicBlock, first_x) == offsetof(datamunge_stats_IsotonicBlock, first_x) &&
                  offsetof(IsotonicBlock, last_x) == offsetof(datamunge_stats_IsotonicBlock, last_x) &&
                  offsetof(IsotonicBlock, level) == offsetof(datamunge_stats_IsotonicBlock, level) &&
                  offsetof(IsotonicBlock, observations) == offsetof(datamunge_stats_IsotonicBlock, observations),
              "IsotonicBlock is passed to C by pointer");
static_assert(static_cast<int>(DesignModel::first_order) == DATAMUNGE_STATS_DESIGN_FIRST_ORDER &&
              static_cast<int>(DesignModel::interaction) == DATAMUNGE_STATS_DESIGN_INTERACTION &&
              static_cast<int>(DesignModel::second_order) == DATAMUNGE_STATS_DESIGN_SECOND_ORDER);

/// @brief Builds into a fresh plot through @p draw.
template <class F>
RPlot build_plot(F&& draw) {
  auto p = RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(draw(b.c()));
  }
  return p;
}

/// @brief Read-only row-major view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Averages a linear model over a reference grid, one pointwise interval per setting.
std::vector<MarginalEstimate> grid_means(const LM& fit, const dstruct::DataFrame& data, const DesignInfo& info,
                                         const std::vector<Setting>& settings, double level) {
  auto [grid, groups] = reference_grid(data, info, settings);
  MarginalMeansOptions opt;
  opt.groups = std::move(groups);
  opt.confidence_level = level;
  opt.simultaneous = false;
  return fit.estimated_marginal_means(grid, opt).means.estimates;
}

} // namespace

// ---------------------------------------------------------------- coefficients

CoefficientSet coefficient_set(const LM& fit, std::string model, double level, bool intercept) {
  const auto& names = fit.coefficient_names();
  const auto p = names.size();
  const graphics::detail::TextArray native_names(names);
  std::vector<std::size_t> kept(p);
  std::vector<double> lower(p), upper(p);
  std::size_t count = 0;
  base::check(datamunge_stats_coefficient_set(fit.coefficients().data(), fit.standard_errors().data(),
      native_names.data(), p, fit.degrees_of_freedom(), level, intercept, kept.data(), lower.data(), upper.data(), &count));
  CoefficientSet out{std::move(model), {}};
  out.terms.reserve(count);
  for (std::size_t k = 0; k < count; ++k) {
    const auto j = kept[k];
    out.terms.push_back({names[j], fit.coefficients()[j], lower[j], upper[j]});
  }
  return out;
}

RPlot plot_coefficients(const std::vector<CoefficientSet>& models) {
  std::vector<std::vector<datamunge_stats_CoefficientEstimateView>> terms(models.size());
  std::vector<datamunge_stats_CoefficientSetView> sets(models.size());
  for (std::size_t m = 0; m < models.size(); ++m) {
    for (const auto& t : models[m].terms) terms[m].push_back({base::text(t.term), t.estimate, t.lower, t.upper});
    sets[m] = {base::text(models[m].model), terms[m].data(), terms[m].size()};
  }
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_coefficients(b, sets.data(), sets.size());
  });
}

// ---------------------------------------------------------------- design-based diagnostics

ModelDesign model_design(const LM& fit, const dstruct::DataFrame& data) {
  base::check(datamunge_stats_model_design_check(!fit.weights().empty(), 0, 0, 0, 0));
  const auto& info = fit.design();
  const auto d = info.build_matrix(data, true);
  base::check(datamunge_stats_model_design_check(0, d.X.rows(), d.X.cols(),
      fit.coefficients().size(), fit.residuals().size()));
  ModelDesign out;
  out.names = info.coefficient_names;
  out.response = d.y;
  for (std::size_t i = 0; i < d.X.rows(); ++i) {
    std::vector<double> r(d.X.cols());
    for (std::size_t j = 0; j < d.X.cols(); ++j) r[j] = d.X(i, j);
    out.rows.push_back(std::move(r));
  }
  return out;
}

std::vector<AddedVariable> added_variables(const LM& fit, const dstruct::DataFrame& data) {
  const auto d = model_design(fit, data);
  const auto n = d.rows.size(), p = d.names.size();
  const auto rows = graphics::detail::rows(d.rows);
  const graphics::detail::TextArray names(d.names);
  if (n && p > std::vector<double>{}.max_size() / n) throw std::length_error("added_variables: design dimensions");
  std::vector<double> x_residual(n * p), y_residual(n * p), slope(p);
  std::vector<std::size_t> terms(p);
  std::size_t count = 0;
  base::check(datamunge_stats_added_variables(rows.data(), n, p, names.data(), d.response.data(),
      terms.data(), x_residual.data(), y_residual.data(), slope.data(), &count));
  std::vector<AddedVariable> out;
  out.reserve(count);
  for (std::size_t j = 0; j < count; ++j)
    out.push_back({d.names[terms[j]], {x_residual.data() + j * n, x_residual.data() + (j + 1) * n},
        {y_residual.data() + j * n, y_residual.data() + (j + 1) * n}, slope[j]});
  return out;
}

RLayout plot_added_variables(const LM& fit, const dstruct::DataFrame& data) {
  const auto av = added_variables(fit, data);
  const std::size_t cols = grid_cols(av.size()), rows = (av.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  const auto response = base::text(fit.design().response_name);
  for (const auto& a : av)
    layout.add(build_plot([&](datamunge_plot_PlotBuilder* b) {
      return datamunge_stats_plot_added_variable(b, a.x_residual.data(), a.y_residual.data(), a.x_residual.size(),
          a.slope, base::text(a.term), response);
    }));
  layout.title("Added-variable plots").size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

std::vector<PartialResiduals> partial_residuals(const LM& fit, const dstruct::DataFrame& data) {
  const auto& info = fit.design();
  const auto d = model_design(fit, data);
  const auto n = d.rows.size();
  const std::size_t offset = info.has_intercept ? 1 : 0;
  std::vector<std::size_t> columns;
  for (std::size_t j = 0; j < info.columns.size(); ++j)
    if (info.columns[j].kind == ResolvedColumnKind::Numeric) columns.push_back(j + offset);
  const auto rows = graphics::detail::rows(d.rows);
  if (n && columns.size() > std::vector<double>{}.max_size() / n)
    throw std::length_error("partial_residuals: design dimensions");
  std::vector<double> x(n * columns.size()), partial(x.size());
  base::check(datamunge_stats_partial_residuals(rows.data(), n, columns.data(), columns.size(),
      fit.coefficients().data(), fit.residuals().data(), x.data(), partial.data()));
  std::vector<PartialResiduals> out;
  out.reserve(columns.size());
  for (std::size_t j = 0; j < columns.size(); ++j)
    out.push_back({d.names[columns[j]], {x.data() + j * n, x.data() + (j + 1) * n},
        {partial.data() + j * n, partial.data() + (j + 1) * n}, fit.coefficients()[columns[j]]});
  return out;
}

RLayout plot_component_residuals(const LM& fit, const dstruct::DataFrame& data) {
  const auto pr = partial_residuals(fit, data);
  const std::size_t cols = grid_cols(pr.size()), rows = (pr.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& r : pr)
    layout.add(build_plot([&](datamunge_plot_PlotBuilder* b) {
      return datamunge_stats_plot_component_residual(b, r.x.data(), r.partial.data(), r.x.size(), r.slope,
          base::text(r.term));
    }));
  layout.title("Component-plus-residual plots").size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

InfluenceMeasures influence_measures(const LM& fit, const dstruct::DataFrame& data, std::vector<std::string> labels) {
  const auto d = model_design(fit, data);
  const std::size_t n = d.rows.size(), p = d.names.size();
  const auto rows = graphics::detail::rows(d.rows);
  datamunge_stats_InfluenceMeasures c{};
  base::check(datamunge_stats_influence_measures(rows.data(), n, p, fit.residuals().data(), labels.size(), &c));
  const base::Handle<datamunge_stats_InfluenceMeasures, datamunge_stats_InfluenceMeasures_clear> guard(&c);
  if (labels.empty())
    for (std::size_t i = 0; i < n; ++i) labels.push_back(std::to_string(i + 1));
  InfluenceMeasures m;
  m.names = d.names, m.labels = std::move(labels);
  m.leverage.assign(c.leverage, c.leverage + n);
  m.studentized.assign(c.studentized, c.studentized + n);
  m.cooks.assign(c.cooks, c.cooks + n);
  m.dffits.assign(c.dffits, c.dffits + n);
  m.dfbetas.reserve(n);
  for (std::size_t i = 0; i < n; ++i) m.dfbetas.emplace_back(c.dfbetas + i * p, c.dfbetas + (i + 1) * p);
  return m;
}

RLayout plot_influence_index(const InfluenceMeasures& m) {
  const auto n = m.leverage.size(), p = m.names.size();
  if (n && (m.cooks.size() != n || m.studentized.size() != n || m.dffits.size() != n))
    throw std::invalid_argument("RPlot::segments: x0, y0, x1, y1 must have the same size");
  std::vector<double> dfbetas;
  if (p) {
    if (m.dfbetas.size() < n ||
        std::ranges::any_of(m.dfbetas | std::views::take(n), [&](const auto& row) { return row.size() < p; }))
      throw std::invalid_argument("plot_influence_index: one DFBETAS value per case and coefficient");
    if (n && p > dfbetas.max_size() / n) throw std::length_error("plot_influence_index: design dimensions");
    dfbetas.reserve(n * p);
    for (std::size_t i = 0; i < n; ++i) dfbetas.insert(dfbetas.end(), m.dfbetas[i].begin(), m.dfbetas[i].begin() + p);
  }
  const graphics::detail::TextArray names(m.names), labels(m.labels);
  const datamunge_stats_InfluenceView native{m.leverage.data(), m.studentized.data(), m.cooks.data(), m.dffits.data(),
      dfbetas.data(), n, p, names.data(), labels.data(), labels.size()};
  auto layout = RLayout::create(2, 3);
  for (std::size_t panel = 0; panel < 6; ++panel)
    layout.add(build_plot([&](datamunge_plot_PlotBuilder* b) {
      return datamunge_stats_plot_influence_index_panel(b, &native, panel);
    }));
  layout.title("Influence index plots").size(1350, 760).fit_panels();
  return layout;
}

RPlot plot_influence_bubble(const InfluenceMeasures& m) {
  const std::size_t n = m.leverage.size();
  if (n && (m.studentized.size() < n || m.cooks.size() < n))
    throw std::invalid_argument("plot_influence_bubble: one value per case in every measure");
  const graphics::detail::TextArray labels(m.labels);
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_influence_bubble(b, m.leverage.data(), m.studentized.data(), m.cooks.data(), n,
                                                 m.names.size(), labels.data(), labels.size());
  });
}

// ---------------------------------------------------------------- effects and means

EffectCurve effect(const LM& fit, const dstruct::DataFrame& data, const std::string& column, double level,
                   std::size_t points) {
  const auto& info = fit.design();
  const auto preds = predictor_columns(info);
  if (std::ranges::find(preds, column) == preds.end())
    throw std::invalid_argument("effect: '" + column + "' is not a predictor of the model");
  EffectCurve e;
  e.term = column, e.response = info.response_name;
  std::vector<Setting> settings;
  if (const auto it = info.categorical_levels.find(column); it != info.categorical_levels.end()) {
    e.categorical = true, e.levels = it->second;
    for (std::size_t k = 0; k < e.levels.size(); ++k) settings.push_back({{column, e.levels[k]}}), e.x.push_back(k);
  } else {
    const auto v = present_values(data, column);
    e.x.resize(std::max<std::size_t>(points, 2));
    base::check(datamunge_stats_value_grid("effect", base::text(column), v.data(), v.size(), points, e.x.data()));
    for (double v : e.x) settings.push_back({{column, v}});
  }
  for (const auto& m : grid_means(fit, data, info, settings, level))
    e.estimate.push_back(m.estimate), e.lower.push_back(m.lower), e.upper.push_back(m.upper);
  return e;
}

RPlot plot_effect(const EffectCurve& e) {
  const graphics::detail::TextArray levels(e.levels);
  const datamunge_stats_EffectCurveView v{base::text(e.term), e.categorical ? 1 : 0, e.x.data(), e.x.size(),
                                          levels.data(), levels.size(), e.estimate.data(), e.estimate.size(),
                                          e.lower.data(), e.lower.size(), e.upper.data(), e.upper.size(),
                                          base::text(e.response)};
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_effect(b, &v); });
}

RLayout plot_effects(const LM& fit, const dstruct::DataFrame& data, double level) {
  const auto preds = predictor_columns(fit.design());
  if (preds.empty()) throw std::invalid_argument("plot_effects: the model has no predictor");
  const std::size_t cols = grid_cols(preds.size()), rows = (preds.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& c : preds) layout.add(plot_effect(effect(fit, data, c, level)));
  layout.title("Effect plots").size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

RPlot plot_interaction(const LM& fit, const dstruct::DataFrame& data, const std::string& x, const std::string& trace,
                       double level) {
  const auto& info = fit.design();
  const auto preds = predictor_columns(info);
  const auto tl = info.categorical_levels.find(trace);
  if (tl == info.categorical_levels.end()) throw std::invalid_argument("plot_interaction: trace must be a factor of the model");
  if (std::ranges::find(preds, x) == preds.end()) throw std::invalid_argument("plot_interaction: x is not a predictor");
  const auto xl = info.categorical_levels.find(x);
  const bool cat = xl != info.categorical_levels.end();
  std::vector<double> xs;
  if (cat) {
    for (std::size_t k = 0; k < xl->second.size(); ++k) xs.push_back(static_cast<double>(k));
  } else {
    const auto v = present_values(data, x);
    xs.resize(40);
    base::check(datamunge_stats_value_grid("plot_interaction", base::text(x), v.data(), v.size(), xs.size(), xs.data()));
  }
  std::vector<Setting> settings;
  for (const auto& lv : tl->second)
    for (std::size_t k = 0; k < xs.size(); ++k) settings.push_back({{trace, lv}, {x, cat ? Cell(xl->second[k]) : Cell(xs[k])}});
  const auto means = grid_means(fit, data, info, settings, level);
  std::vector<double> estimate, lower, upper;
  estimate.reserve(means.size());
  lower.reserve(means.size());
  upper.reserve(means.size());
  for (const auto& m : means) {
    estimate.push_back(m.estimate);
    lower.push_back(m.lower);
    upper.push_back(m.upper);
  }
  const graphics::detail::TextArray trace_levels(tl->second);
  const std::vector<std::string> empty_levels;
  const graphics::detail::TextArray x_levels(cat ? xl->second : empty_levels);
  const datamunge_stats_InteractionView native{base::text(x), base::text(trace), base::text(info.response_name),
      cat, xs.data(), xs.size(), x_levels.data(), x_levels.size(), trace_levels.data(), trace_levels.size(),
      estimate.data(), lower.data(), upper.data()};
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_interaction(b, &native); });
}

MarginalMeansComparison marginal_means_comparison(const LM& fit, const dstruct::DataFrame& data,
                                                  const std::string& factor, double level) {
  const auto& info = fit.design();
  const auto it = info.categorical_levels.find(factor);
  if (it == info.categorical_levels.end() || it->second.size() < 2)
    throw std::invalid_argument("marginal_means_comparison: '" + factor + "' is not a factor with two or more levels");
  MarginalMeansComparison c;
  c.factor = factor, c.levels = it->second, c.level = level;
  const std::size_t k = c.levels.size();
  std::vector<Setting> settings;
  for (const auto& lv : c.levels) settings.push_back({{factor, lv}});
  if (k > std::vector<double>{}.max_size() / k) throw std::length_error("marginal_means_comparison: too many levels");
  const auto pairs = k * (k - 1) / 2;
  if (pairs > std::vector<double>{}.max_size() / k) throw std::length_error("marginal_means_comparison: too many levels");
  linalg::DenseMatrix<double> cm(pairs, k);
  base::check(datamunge_stats_marginal_means_contrasts(datamunge_mat_f64_of(cm.data().data(), pairs, k)));
  auto [grid, groups] = reference_grid(data, info, settings);
  MarginalMeansOptions opt;
  opt.groups = std::move(groups), opt.contrasts = cm, opt.confidence_level = level, opt.simultaneous = false;
  const auto res = fit.estimated_marginal_means(grid, opt);
  for (const auto& m : res.means.estimates)
    c.estimate.push_back(m.estimate), c.lower.push_back(m.lower), c.upper.push_back(m.upper);
  std::vector<double> contrast_estimate, contrast_se, p_values(k * k);
  contrast_estimate.reserve(pairs);
  contrast_se.reserve(pairs);
  for (const auto& e : res.contrasts.estimates) {
    contrast_estimate.push_back(e.estimate);
    contrast_se.push_back(e.standard_error);
  }
  c.arrow.resize(k);
  base::check(datamunge_stats_marginal_means_arrows(k, contrast_estimate.data(), contrast_se.data(),
      static_cast<double>(fit.degrees_of_freedom()), level, p_values.data(), c.arrow.data()));
  c.p_values.reserve(k);
  for (std::size_t i = 0; i < k; ++i) c.p_values.emplace_back(p_values.data() + i * k, p_values.data() + (i + 1) * k);
  return c;
}

RPlot plot_marginal_means(const MarginalMeansComparison& c) {
  const std::size_t k = c.levels.size();
  if (k && (c.estimate.size() < k || c.lower.size() < k || c.upper.size() < k || c.arrow.size() < k ||
            c.p_values.size() < k || std::ranges::any_of(c.p_values, [&](const auto& r) { return r.size() < k; })))
    throw std::invalid_argument("plot_marginal_means: one value per level");
  std::vector<double> p_values;
  p_values.reserve(k * k);
  for (std::size_t i = 0; i < k; ++i) p_values.insert(p_values.end(), c.p_values[i].begin(), c.p_values[i].begin() + k);
  const graphics::detail::TextArray levels(c.levels);
  const datamunge_stats_MarginalMeansView v{base::text(c.factor), levels.data(), k, c.estimate.data(), c.lower.data(),
                                            c.upper.data(), c.arrow.data(), p_values.data(), c.level};
  return build_plot([&](datamunge_plot_PlotBuilder* b) { return datamunge_stats_plot_marginal_means(b, &v); });
}

// ---------------------------------------------------------------- transformations and residual structure

BoxCoxProfile box_cox_profile(const LM& fit, const dstruct::DataFrame& data, double low, double high,
                              std::size_t points, double level) {
  base::check(datamunge_stats_box_cox_check_grid(low, high, points));
  const auto d = model_design(fit, data);
  const auto rows = graphics::detail::rows(d.rows);
  datamunge_stats_BoxCoxProfile c{};
  base::check(datamunge_stats_box_cox_profile(rows.data(), rows.size(), d.response.data(), low, high, points, level, &c));
  const base::Handle<datamunge_stats_BoxCoxProfile, datamunge_stats_BoxCoxProfile_clear> guard(&c);
  BoxCoxProfile b;
  b.lambda.assign(c.lambda, c.lambda + c.count);
  b.log_likelihood.assign(c.log_likelihood, c.log_likelihood + c.count);
  b.estimate = c.estimate, b.lower = c.lower, b.upper = c.upper, b.cutoff = c.cutoff;
  return b;
}

RPlot plot_box_cox(const BoxCoxProfile& b) {
  return build_plot([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_box_cox(p, b.lambda.data(), b.lambda.size(), b.log_likelihood.data(),
                                        b.log_likelihood.size(), b.estimate, b.lower, b.upper, b.cutoff);
  });
}

SpreadLevel spread_level(const LM& fit) {
  const auto& f = fit.fitted_values();
  const auto& r = fit.studentized_residuals();
  datamunge_stats_SpreadLevel c{};
  base::check(datamunge_stats_spread_level(f.data(), r.data(), f.size(), &c));
  const base::Handle<datamunge_stats_SpreadLevel, datamunge_stats_SpreadLevel_clear> guard(&c);
  SpreadLevel s{};
  s.log_fitted.assign(c.log_fitted, c.log_fitted + c.count);
  s.log_abs_residual.assign(c.log_abs_residual, c.log_abs_residual + c.count);
  s.intercept = c.intercept, s.slope = c.slope, s.power = c.power;
  return s;
}

RPlot plot_spread_level(const SpreadLevel& s) {
  return build_plot([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_spread_level(p, s.log_fitted.data(), s.log_fitted.size(), s.log_abs_residual.data(),
                                             s.log_abs_residual.size(), s.intercept, s.slope, s.power);
  });
}

RPlot plot_residual_acf(const std::vector<double>& residuals, std::size_t max_lag, double durbin_watson_p) {
  return build_plot([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_residual_acf(p, residuals.data(), residuals.size(), max_lag, durbin_watson_p);
  });
}

// ---------------------------------------------------------------- robust regression

RobustDiagnostics robust_diagnostics(const RobustRegressionResult& fit, const linalg::DenseMatrix<double>& predictors) {
  datamunge_stats_RobustDiagnostics native{};
  const base::Handle<datamunge_stats_RobustDiagnostics, datamunge_stats_RobustDiagnostics_clear> owner(&native);
  base::check(datamunge_stats_robust_diagnostics(fit.residuals.data(), fit.residuals.size(), fit.weights.data(),
      fit.weights.size(), fit.scale, cview(predictors), &native));
  RobustDiagnostics out;
  out.weights.assign(native.weights, native.weights + native.n_weights);
  out.standardized_residuals.assign(native.standardized_residuals, native.standardized_residuals + native.n);
  out.robust_distances.assign(native.robust_distances, native.robust_distances + native.n);
  out.outliers.assign(native.outliers, native.outliers + native.n_outliers);
  out.leverage_points.assign(native.leverage_points, native.leverage_points + native.n_leverage_points);
  out.residual_cutoff = native.residual_cutoff;
  out.distance_cutoff = native.distance_cutoff;
  return out;
}

RLayout plot_robust_diagnostics(const RobustDiagnostics& d, const std::vector<std::string>& labels) {
  const auto n = d.weights.size();
  if (n && (d.standardized_residuals.size() != n || d.robust_distances.size() != n))
    throw std::invalid_argument("plot_robust_diagnostics: one value per case in every measure");
  const graphics::detail::TextArray native_labels(labels);
  auto weights = build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_robust_weights(b, d.weights.data(), n, native_labels.data(), native_labels.size());
  });
  auto residuals = build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_robust_residuals(b, d.standardized_residuals.data(), d.robust_distances.data(), n,
        d.residual_cutoff, d.distance_cutoff, native_labels.data(), native_labels.size());
  });
  auto layout = RLayout::create(1, 2);
  layout.add(weights).add(residuals).title("Robust regression diagnostics").size(1200, 450).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- quantile regression

RLayout plot_quantile_process(const QuantileProcess& q, const LM* ols) {
  if (q.quantiles.empty() || q.names.empty()) throw std::invalid_argument("plot_quantile_process: empty process");
  const auto p = q.names.size(), n = q.quantiles.size();
  const auto dimensions_ok = [&](const auto& rows) {
    return rows.size() >= n && std::ranges::all_of(rows | std::views::take(n),
        [&](const auto& row) { return row.size() >= p; });
  };
  if (!dimensions_ok(q.coefficients) || !dimensions_ok(q.lower) || !dimensions_ok(q.upper))
    throw std::invalid_argument("plot_quantile_process: one estimate and interval per coefficient and level");
  const std::size_t cols = grid_cols(p), rows = (p + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  std::vector<double> estimate(n), lower(n), upper(n);
  for (std::size_t j = 0; j < p; ++j) {
    for (std::size_t k = 0; k < n; ++k) {
      estimate[k] = q.coefficients[k][j];
      lower[k] = q.lower[k][j];
      upper[k] = q.upper[k][j];
    }
    std::array<double, 3> interval{};
    const double* ols_line = nullptr;
    if (ols) {
      const auto& names = ols->coefficient_names();
      if (const auto it = std::ranges::find(names, q.names[j]); it != names.end()) {
        const auto c = static_cast<std::size_t>(it - names.begin());
        const auto ci = ols->confidence_intervals(q.level);
        interval = {ols->coefficients()[c], ci[c].lower, ci[c].upper};
        ols_line = interval.data();
      }
    }
    layout.add(build_plot([&](datamunge_plot_PlotBuilder* b) {
      return datamunge_stats_plot_quantile_process_panel(b, q.quantiles.data(), n, estimate.data(),
          lower.data(), upper.data(), base::text(q.names[j]), ols_line);
    }));
  }
  layout.title(ols ? "Quantile regression process (red: least squares)" : "Quantile regression process")
      .size(420 * cols, 360 * rows).fit_panels();
  return layout;
}

RPlot plot_quantile_fan(const dstruct::DataFrame& data, const std::string& response, const std::string& predictor,
                        const std::vector<double>& quantiles) {
  if (quantiles.empty()) throw std::invalid_argument("plot_quantile_fan: no quantile levels");
  const auto f = response + " ~ " + predictor;
  const auto xa = data.get_column(predictor).values(), ya = data.get_column(response).values();
  std::vector<double> x, y;
  for (std::size_t i = 0; i < xa.size(); ++i)
    if (!data.is_null(predictor, i) && !data.is_null(response, i) && std::isfinite(xa[i]) && std::isfinite(ya[i]))
      x.push_back(xa[i]), y.push_back(ya[i]);
  if (x.size() < 2) throw std::invalid_argument("plot_quantile_fan: fewer than two complete rows");
  std::vector<double> intercepts, slopes;
  intercepts.reserve(quantiles.size());
  slopes.reserve(quantiles.size());
  for (const double quantile : quantiles) {
    QuantileRegressionOptions options;
    options.quantile = quantile;
    const QuantileRegression qr(data, f, options);
    intercepts.push_back(qr.coefficients()[0]);
    slopes.push_back(qr.coefficients()[1]);
  }
  const LM ls(data, f);
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_quantile_fan(b, x.data(), y.data(), x.size(), quantiles.data(), quantiles.size(),
        intercepts.data(), slopes.data(), ls.coefficients()[0], ls.coefficients()[1],
        base::text(response), base::text(predictor));
  });
}

// ---------------------------------------------------------------- segmented, nonlinear, isotonic

RPlot plot_segmented(const std::vector<double>& x, const std::vector<double>& y, const SegmentedRegressionResult& fit) {
  std::vector<double> lower, upper;
  lower.reserve(fit.intervals.size());
  upper.reserve(fit.intervals.size());
  for (const auto& interval : fit.intervals) {
    lower.push_back(interval.lower.value);
    upper.push_back(interval.upper.value);
  }
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_segmented(b, x.data(), x.size(), y.data(), y.size(), fit.origin, fit.value_at_origin,
        fit.breakpoints.data(), fit.breakpoints.size(), fit.slopes.data(), fit.slopes.size(),
        lower.data(), upper.data(), lower.size());
  });
}

namespace {
/// @brief Borrows the user-provided model and supplies its C-compatible call.
struct CurveCall {
  const CurveModel& model; ///< User function for the fitted curve.
  std::vector<double> theta; ///< Reused buffer for one call's parameters.

  /// @brief Converts borrowed parameters for the C++ function and preserves callback exceptions.
  static datamunge_status evaluate(void* user, double x, const double* parameters, std::size_t n, double* out) {
    return base::guard([&] {
      auto& call = *static_cast<CurveCall*>(user);
      if (n) std::copy_n(parameters, n, call.theta.begin());
      *out = call.model(x, call.theta);
    });
  }
};
/// @brief Preserves exceptions without retaining a refit's recoverable failure in the generic bridge.
struct ProfileCurve {
  CurveCall curve;              ///< User curve and parameter buffer.
  std::exception_ptr exception; ///< Last callback exception, for a fatal profile failure.

  /// @brief Reports standard exceptions as failed fits and other exceptions as fatal.
  static datamunge_status evaluate(void* user, double x, const double* parameters, std::size_t n, double* out) {
    auto& self = *static_cast<ProfileCurve*>(user);
    const auto status = CurveCall::evaluate(&self.curve, x, parameters, n, out);
    if (status == DATAMUNGE_OK) return status;
    self.exception = std::exchange(base::detail::pending_exception, nullptr);
    try {
      std::rethrow_exception(self.exception);
    } catch (const std::exception&) {
      return status;
    } catch (...) {
      return DATAMUNGE_UNSUPPORTED;
    }
  }
};
} // namespace

RPlot plot_nls_fit(const std::vector<double>& x, const std::vector<double>& y, const CurveModel& model,
                   const NonlinearLeastSquaresResult& fit, double level) {
  CurveCall call{model, std::vector<double>(fit.parameters.size())};
  return build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_nls_fit(b, x.data(), x.size(), y.data(), y.size(), CurveCall::evaluate,
        &call, fit.parameters.data(), fit.parameters.size(), cview(fit.covariance), level);
  });
}

NlsProfile nls_profile(const std::vector<double>& x, const std::vector<double>& y, const CurveModel& model,
                       const NonlinearLeastSquaresResult& fit, std::vector<std::string> names, double width,
                       std::size_t points, const std::vector<double>& weights) {
  const graphics::detail::TextArray labels(names);
  ProfileCurve call{{model, std::vector<double>(fit.parameters.size())}, {}};
  datamunge_stats_NlsProfile native{};
  const base::Handle<datamunge_stats_NlsProfile, datamunge_stats_NlsProfile_clear> owner(&native);
  const auto status = datamunge_stats_nls_profile(x.data(), x.size(), y.data(), y.size(), ProfileCurve::evaluate,
      &call, fit.parameters.data(), fit.parameters.size(), cview(fit.covariance), fit.residual_variance,
      fit.residual_sum_squares, labels.data(), labels.size(), width, points, weights.data(), weights.size(), &native);
  if ((status == DATAMUNGE_RUNTIME_ERROR || status == DATAMUNGE_UNSUPPORTED) && call.exception)
    std::rethrow_exception(call.exception);
  base::check(status);

  NlsProfile out;
  const auto p = native.p, n = native.points;
  out.names = names.size() == p ? std::move(names) : std::vector<std::string>(native.names, native.names + p);
  out.estimate.assign(native.estimate, native.estimate + p);
  out.grid.reserve(p);
  out.tau.reserve(p);
  out.trace.resize(p);
  out.surface.resize(p * p);
  for (std::size_t j = 0; j < p; ++j) {
    out.grid.emplace_back(native.grid + j * n, native.grid + (j + 1) * n);
    out.tau.emplace_back(native.tau + j * n, native.tau + (j + 1) * n);
    out.trace[j].reserve(n);
    for (std::size_t k = 0; k < n; ++k)
      out.trace[j].emplace_back(native.trace + (j * n + k) * p, native.trace + (j * n + k + 1) * p);
    for (std::size_t k = j + 1; k < p; ++k) {
      auto& surface = out.surface[j * p + k];
      const auto* values = native.surface + (j * p + k) * n * n;
      surface.reserve(n);
      for (std::size_t i = 0; i < n; ++i) surface.emplace_back(values + i * n, values + (i + 1) * n);
    }
  }
  return out;
}

RLayout plot_nls_profile(const NlsProfile& pr) {
  const std::size_t p = pr.names.size();
  if (p == 0 || pr.grid.size() != p) throw std::invalid_argument("plot_nls_profile: empty profile");
  const std::size_t pairs = p * (p - 1) / 2, cols = std::clamp<std::size_t>(std::max(p, pairs), 1, 3);
  const std::size_t total = p + pairs, rows = (total + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  if (pr.tau.size() < p || pr.estimate.size() < p || (p > 1 && (pr.surface.size() < p * p || pr.trace.size() < p)))
    throw std::invalid_argument("plot_nls_profile: incomplete profile");
  for (std::size_t j = 0; j < p; ++j) {
    if (pr.tau[j].size() < pr.grid[j].size())
      throw std::invalid_argument("plot_nls_profile: incomplete trace");
    layout.add(build_plot([&](datamunge_plot_PlotBuilder* b) {
      return datamunge_stats_plot_nls_profile_trace(b, pr.grid[j].data(), pr.tau[j].data(), pr.grid[j].size(),
          pr.estimate[j], base::text(pr.names[j]));
    }));
  }
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t k = j + 1; k < p; ++k) {
      const auto z = graphics::detail::rows(pr.surface[j * p + k]);
      const auto nx = pr.grid[j].size(), ny = pr.grid[k].size();
      if (pr.trace[j].size() < nx || pr.trace[k].size() < ny)
        throw std::invalid_argument("plot_nls_profile: incomplete trace");
      std::vector<double> trace_x, trace_y;
      trace_x.reserve(ny);
      trace_y.reserve(nx);
      for (std::size_t i = 0; i < nx; ++i) {
        if (pr.trace[j][i].size() <= k) throw std::invalid_argument("plot_nls_profile: incomplete trace");
        trace_y.push_back(pr.trace[j][i][k]);
      }
      for (std::size_t i = 0; i < ny; ++i) {
        if (pr.trace[k][i].size() <= j) throw std::invalid_argument("plot_nls_profile: incomplete trace");
        trace_x.push_back(pr.trace[k][i][j]);
      }
      layout.add(build_plot([&](datamunge_plot_PlotBuilder* b) {
        return datamunge_stats_plot_nls_profile_pair(b, pr.grid[j].data(), nx, pr.grid[k].data(), ny, z.data(),
            z.size(), trace_y.data(), trace_x.data(), pr.estimate[j], pr.estimate[k],
            base::text(pr.names[j]), base::text(pr.names[k]));
      }));
    }
  layout.title("Profile traces and pairwise profile contours").size(430 * cols, 380 * rows).fit_panels();
  return layout;
}

RPlot plot_isotonic(const std::vector<double>& x, const std::vector<double>& y, const IsotonicModel& fit) {
  const auto& blocks = fit.blocks();
  return build_plot([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_isotonic(p, x.data(), x.size(), y.data(), y.size(),
                                         reinterpret_cast<const datamunge_stats_IsotonicBlock*>(blocks.data()),
                                         blocks.size());
  });
}

// ---------------------------------------------------------------- method comparison

LineCoefficients passing_bablok_regression(const std::vector<double>& x, const std::vector<double>& y) {
  datamunge_stats_LineCoefficients out{};
  base::check(datamunge_stats_passing_bablok_regression(x.data(), x.size(), y.data(), y.size(), &out));
  return {out.intercept, out.slope};
}

RPlot plot_line_fits(const std::vector<double>& x, const std::vector<double>& y, const std::string& x_label,
                     const std::string& y_label, double variance_ratio) {
  return build_plot([&](datamunge_plot_PlotBuilder* p) {
    return datamunge_stats_plot_line_fits(p, x.data(), x.size(), y.data(), y.size(), base::text(x_label),
                                          base::text(y_label), variance_ratio);
  });
}

RLayout plot_anova_decomposition(const LM& fit, const dstruct::DataFrame& data, const std::string& factor, double level) {
  const auto c = marginal_means_comparison(fit, data, factor, level);
  const graphics::detail::TextArray levels(c.levels);
  const auto& fitted = fit.fitted_values();
  auto means = build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_anova_means(b, levels.data(), levels.size(), c.estimate.data(), c.lower.data(),
        c.upper.data(), fitted.data(), fitted.size(), level, base::text(factor), base::text(fit.design().response_name));
  });
  const auto rows = fit.anova();
  std::vector<datamunge_text> terms;
  std::vector<double> ss_value, p_value;
  terms.reserve(rows.size());
  ss_value.reserve(rows.size());
  p_value.reserve(rows.size());
  for (const auto& row : rows) {
    terms.push_back(base::text(row.term));
    ss_value.push_back(row.sum_sq);
    p_value.push_back(row.p_value);
  }
  auto ss = build_plot([&](datamunge_plot_PlotBuilder* b) {
    return datamunge_stats_plot_anova_sums(b, terms.data(), ss_value.data(), p_value.data(), rows.size());
  });
  auto layout = RLayout::create(1, 2);
  layout.add(means).add(ss).title("Analysis of variance").size(1250, 430).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- designed experiments

RPlot plot_response_surface(const QuadraticSurface& s, const linalg::DenseMatrix<double>& runs, std::size_t a,
                            std::size_t b, double radius, const std::vector<std::string>& names) {
  const graphics::detail::TextArray labels(names);
  const datamunge_stats_SurfaceView native{s.intercept, s.linear.data(), s.linear.size(), cview(s.quadratic),
      s.stationary_point.data(), s.stationary_point.size(), s.stationary_response, static_cast<std::size_t>(s.kind)};
  return build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_response_surface(plot, &native, cview(runs), a, b, radius, labels.data(), labels.size());
  });
}

FactorialEffects factorial_effects(const linalg::DenseMatrix<double>& runs, const std::vector<double>& y,
                                   std::vector<std::string> names, std::size_t max_order) {
  const graphics::detail::TextArray n(names);
  datamunge_stats_FactorialEffects c{};
  base::check(datamunge_stats_factorial_effects(cview(runs), y.data(), y.size(), n.data(), n.size(), max_order, &c));
  const base::Handle<datamunge_stats_FactorialEffects, datamunge_stats_FactorialEffects_clear> guard(&c);
  FactorialEffects e{};
  e.labels.assign(c.labels, c.labels + c.count);
  e.effects.assign(c.effects, c.effects + c.count);
  e.pse = c.pse, e.margin = c.margin, e.simultaneous_margin = c.simultaneous_margin;
  return e;
}

RLayout plot_factorial(const linalg::DenseMatrix<double>& runs, const std::vector<double>& y, std::vector<std::string> names) {
  const graphics::detail::TextArray labels(names);
  const auto design = cview(runs);
  datamunge_stats_FactorialEffects effects{};
  const base::Handle<datamunge_stats_FactorialEffects, datamunge_stats_FactorialEffects_clear> owner(&effects);
  base::check(datamunge_stats_factorial_effects(design, y.data(), y.size(), labels.data(), labels.size(), 0, &effects));
  auto main = build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_factorial_main(plot, design, y.data(), y.size(), labels.data(), labels.size());
  });
  auto interaction = build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_factorial_interaction(plot, design, y.data(), y.size(), labels.data(), labels.size(), &effects);
  });
  auto half = build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_factorial_half_normal(plot, &effects);
  });
  auto pareto = build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_factorial_pareto(plot, &effects);
  });
  auto layout = RLayout::create(2, 2);
  layout.add(main).add(interaction).add(half).add(pareto).title("Two-level factorial analysis").size(1200, 900).fit_panels();
  return layout;
}

double scaled_prediction_variance(const linalg::DenseMatrix<double>& runs, DesignModel model, const std::vector<double>& point) {
  double out = 0;
  base::check(datamunge_stats_scaled_prediction_variance(cview(runs), static_cast<datamunge_stats_DesignModel>(model),
                                                         point.data(), point.size(), &out));
  return out;
}

RLayout plot_design_variance(const std::vector<NamedDesign>& designs, DesignModel model, double radius) {
  std::vector<datamunge_stats_NamedDesignView> views;
  views.reserve(designs.size());
  for (const auto& design : designs) views.push_back({base::text(design.name), cview(design.runs)});
  const auto native_model = static_cast<datamunge_stats_DesignModel>(model);
  auto surface = build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_design_variance_surface(plot, views.data(), views.size(), native_model, radius);
  });
  auto fraction = build_plot([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_fraction_design_space(plot, views.data(), views.size(), native_model, radius);
  });
  auto layout = RLayout::create(1, 2);
  layout.add(surface).add(fraction).title("Prediction variance of the design").size(1250, 470).fit_panels();
  return layout;
}

}  // namespace datamunge::stats
