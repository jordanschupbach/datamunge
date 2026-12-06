/// @file glm.cpp
/// @brief IRLS, grouped binomial fitting, finite-domain guards and GLM diagnostic tables.
#include <algorithm>
#include <cmath>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/glm.hpp>
#include <datamunge/stats/glm.h>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "glm_impl.hpp"
#include "glm_family.hpp"
#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

/// @brief Internal GLM family arithmetic, validation and text formatting.
namespace {

/// @brief Bridges the native iteration callback into the C++ model's history.
struct IterationHistory {
  std::vector<std::vector<double>>& coefficients; ///< Accepted coefficients.
  std::vector<double>& deviance;                  ///< Weighted deviance at each update.
  std::vector<double>& change;                    ///< Relative change at each update.
  std::vector<double>& step;                      ///< Accepted step fractions.
};

/// @brief Copies one accepted C iteration into the C++ history vectors.
/// @param coefficients Borrowed current coefficients.
/// @param deviance Weighted deviance.
/// @param change Relative deviance change.
/// @param step Step fraction.
/// @param userdata Borrowed IterationHistory.
/// @return DATAMUNGE_OK or the status for a captured C++ exception.
datamunge_status save_iteration(datamunge_cvec_f64 coefficients, double deviance, double change,
                                double step, void* userdata) noexcept {
  return base::guard([&] {
    auto& history = *static_cast<IterationHistory*>(userdata);
    history.coefficients.emplace_back(coefficients.data, coefficients.data + coefficients.size);
    history.deviance.push_back(deviance);
    history.change.push_back(change);
    history.step.push_back(step);
  });
}

} // namespace

GLM::GLM(const dstruct::DataFrame& data, const std::string& formula, GLMOptions options)
    : formula_(formula) {
  fit(data, std::move(options));
}

void GLM::fit(const dstruct::DataFrame& data, GLMOptions options) {
  options_ = options;
  if (!(options_.tol > 0.0) || !std::isfinite(options_.tol))
    throw std::invalid_argument("GLM: tol must be positive and finite");
  switch (options_.family) {
    case GLMFamily::Gaussian:
    case GLMFamily::Binomial:
    case GLMFamily::Poisson:
    case GLMFamily::Gamma:
      break;
    default:
      throw std::invalid_argument("GLM: unknown family");
  }
  if (options_.max_iter == 0)
    throw std::invalid_argument("GLM: max_iter must be at least 1");
  if (options_.binomial_link != GLMBinomialLink::Logit && options_.binomial_link != GLMBinomialLink::Probit &&
      options_.binomial_link != GLMBinomialLink::Cloglog)
    throw std::invalid_argument("GLM: unknown binomial link");
  const datamunge_text trials = options_.trials_column ? base::text(*options_.trials_column) : datamunge_text{};
  const datamunge_text weights = options_.weights_column ? base::text(*options_.weights_column) : datamunge_text{};
  iteration_coefficients_.clear();
  iteration_deviance_.clear();
  iteration_change_.clear();
  iteration_steps_.clear();
  IterationHistory history{iteration_coefficients_, iteration_deviance_, iteration_change_, iteration_steps_};
  const datamunge_stats_GLMOptions native{detail::native_family(options_.family),
      detail::native_link(options_.binomial_link), options_.max_iter, options_.tol, 0, save_iteration, &history};
  datamunge_stats_GLMFormulaFit model{};
  const base::Handle<datamunge_stats_GLMFormulaFit, datamunge_stats_GLMFormulaFit_clear> owner(&model);
  design_ = detail::fit_glm_frame(data, base::text(formula_.text()), native, options_.trials_column ? &trials : nullptr,
      options_.weights_column ? &weights : nullptr, &model);
  const auto& fit = model.fit;
  const auto n = fit.observations, p = fit.coefficients_count;
  design_matrix_ = linalg::DenseMatrix<double>(n, p, {model.design_matrix, model.design_matrix + n * p});
  fitted_rows_.assign(model.fitted_rows, model.fitted_rows + n);
  response_.assign(model.response, model.response + n);
  if (model.prior_weights)
    prior_weights_.assign(model.prior_weights, model.prior_weights + n);
  else
    prior_weights_.clear();
  coefficients_.assign(fit.coefficients, fit.coefficients + p);
  fitted_.assign(fit.fitted, fit.fitted + n);
  linear_predictor_.assign(fit.linear_predictor, fit.linear_predictor + n);
  final_weights_.assign(fit.final_weights, fit.final_weights + n);
  standard_errors_.assign(fit.standard_errors, fit.standard_errors + p);
  test_statistics_.assign(fit.test_statistics, fit.test_statistics + p);
  p_values_.assign(fit.p_values, fit.p_values + p);
  leverage_.assign(fit.leverage, fit.leverage + n);
  deviance_residuals_.assign(fit.deviance_residuals, fit.deviance_residuals + n);
  pearson_residuals_.assign(fit.pearson_residuals, fit.pearson_residuals + n);
  standardized_residuals_.assign(fit.standardized_residuals, fit.standardized_residuals + n);
  xtx_inverse_ = linalg::DenseMatrix<double>(p, p, {fit.information_inverse, fit.information_inverse + p * p});
  covariance_ = linalg::DenseMatrix<double>(p, p, {fit.covariance, fit.covariance + p * p});
  observations_ = n;
  degrees_of_freedom_ = n - p;
  converged_ = fit.converged != 0;
  boundary_ = fit.boundary != 0;
  deviance_ = fit.deviance;
  null_deviance_ = fit.null_deviance;
  dispersion_ = fit.dispersion;
  aic_ = fit.aic;
}

std::vector<GLM::Interval> GLM::confidence_intervals(double level) const {
  std::vector<double> lower(rank()), upper(rank());
  base::check(datamunge_stats_glm_coefficient_intervals(base::cview(coefficients_), base::cview(standard_errors_),
      detail::native_family(options_.family), degrees_of_freedom_, level, base::view(lower), base::view(upper)));
  std::vector<Interval> result(rank());
  for (std::size_t j = 0; j < result.size(); ++j) result[j] = {lower[j], upper[j]};
  return result;
}

std::string GLM::summary() const {
  std::vector<datamunge_text> names;
  names.reserve(design_.coefficient_names.size());
  for (const auto& name : design_.coefficient_names) names.push_back(base::text(name));
  const datamunge_stats_GLMSummaryView view{base::text(formula_.text()), detail::native_family(options_.family),
      detail::native_link(options_.binomial_link), design_.has_intercept, names.data(), base::cview(coefficients_),
      base::cview(standard_errors_), base::cview(test_statistics_), base::cview(p_values_), base::cview(deviance_residuals_),
      deviance_, null_deviance_, dispersion_, aic_, iterations(), converged_, boundary_};
  char* formatted = nullptr;
  std::size_t size;
  base::check(datamunge_stats_glm_summary(&view, &formatted, &size));
  const std::unique_ptr<char, base::CFree> owner(formatted);
  return std::string(formatted, size);
}

void GLM::print_summary(std::ostream& os) const {
  os << summary();
}

void GLM::print_summary() const {
  print_summary(std::cout);
}

void GLM::validate_categorical_levels(const dstruct::DataFrame& newdata) const {
  design_.validate_categorical_levels(newdata, "GLM::predict");
}

std::vector<double> GLM::predict(const dstruct::DataFrame& newdata) const {
  return predict(newdata, GLMPredictionInterval::None).fit;
}

GLMPrediction GLM::predict(
    const dstruct::DataFrame& newdata,
    GLMPredictionInterval     interval,
    double                    level) const {
  if (!(level > 0.0 && level < 1.0) || !std::isfinite(level))
    throw std::invalid_argument("GLM: confidence level must be finite and in (0,1)");
  if (interval != GLMPredictionInterval::None && interval != GLMPredictionInterval::Confidence)
    throw std::invalid_argument("GLM: unknown prediction interval");
  validate_categorical_levels(newdata);
  const bool confidence = interval == GLMPredictionInterval::Confidence;
  GLMPrediction result;
  result.fit.resize(newdata.nrows());
  if (confidence) {
    result.se_fit.resize(result.fit.size());
    result.lower.resize(result.fit.size());
    result.upper.resize(result.fit.size());
  }
  const datamunge_stats_GLMMeanInterval native{
      datamunge_cmat_f64_of(xtx_inverse_.data().data(), xtx_inverse_.rows(), xtx_inverse_.cols()),
      dispersion_, degrees_of_freedom_, level, base::view(result.se_fit), base::view(result.lower), base::view(result.upper)};
  detail::predict_glm_frame(design_, newdata, base::cview(coefficients_), detail::native_family(options_.family),
      detail::native_link(options_.binomial_link), base::view(result.fit), confidence ? &native : nullptr);
  return result;
}

dstruct::DataFrame GLM::predict_frame(
    const dstruct::DataFrame& newdata,
    GLMPredictionInterval     interval,
    double                    level) const {
  const auto         pred = predict(newdata, interval, level);
  dstruct::DataFrame frame;
  frame.add_column("fit", pred.fit);
  if (interval != GLMPredictionInterval::None) {
    frame.add_column("se_fit", pred.se_fit);
    frame.add_column("lwr", pred.lower);
    frame.add_column("upr", pred.upper);
  }
  return frame;
}

dstruct::DataFrame GLM::iteration_history() const {
  dstruct::DataFrame  out;
  std::vector<double> index(iterations());
  for (std::size_t i = 0; i < iterations(); ++i)
    index[i] = static_cast<double>(i + 1);
  out.add_column("iteration", index);
  out.add_column("deviance", iteration_deviance_);
  out.add_column("relative_change", iteration_change_);
  out.add_column("step_fraction", iteration_steps_);
  for (std::size_t j = 0; j < rank(); ++j) {
    std::vector<double> column(iterations());
    for (std::size_t i = 0; i < iterations(); ++i)
      column[i] = iteration_coefficients_[i][j];
    out.add_column("beta:" + coefficient_names()[j], column);
  }
  return out;
}

dstruct::DataFrame GLM::working_data(std::size_t iteration) const {
  if (iteration >= iterations())
    throw std::out_of_range("GLM::working_data: invalid iteration");
  std::vector<double> row(observations_), mu(observations_), eta(observations_), w(observations_),
      z(observations_);
  for (std::size_t i = 0; i < observations_; ++i) row[i] = static_cast<double>(fitted_rows_[i]);
  const auto beta = iteration ? base::cview(iteration_coefficients_[iteration - 1]) : datamunge_cvec_f64{};
  base::check(datamunge_stats_glm_working_state(
      datamunge_cmat_f64_of(design_matrix_.data().data(), design_matrix_.rows(), design_matrix_.cols()),
      base::cview(response_), base::cview(prior_weights_), beta, detail::native_family(options_.family),
      detail::native_link(options_.binomial_link), {base::view(mu), base::view(eta), base::view(w), base::view(z)}));
  dstruct::DataFrame out;
  out.add_column("row", row);
  out.add_column("response", response_);
  out.add_column("mu", mu);
  out.add_column("eta", eta);
  out.add_column("weight", w);
  out.add_column("z", z);
  return out;
}

dstruct::DataFrame GLM::coefficient_table(double level) const {
  const auto          ci = confidence_intervals(level);
  std::vector<double> lo(rank()), hi(rank());
  for (std::size_t j = 0; j < rank(); ++j) {
    lo[j] = ci[j].lower;
    hi[j] = ci[j].upper;
  }
  dstruct::DataFrame out;
  out.add_column("term", coefficient_names());
  out.add_column("estimate", coefficients_);
  out.add_column("std_error", standard_errors_);
  out.add_column("statistic", test_statistics_);
  out.add_column("p_value", p_values_);
  out.add_column("lower", lo);
  out.add_column("upper", hi);
  return out;
}

dstruct::DataFrame GLM::training_details() const {
  std::vector<double> row(observations_), prior(observations_, 1.0);
  for (std::size_t i = 0; i < observations_; ++i)
    row[i] = static_cast<double>(fitted_rows_[i]);
  if (!prior_weights_.empty())
    prior = prior_weights_;
  dstruct::DataFrame out;
  out.add_column("row", row);
  out.add_column("response", response_);
  out.add_column("fitted", fitted_);
  out.add_column("eta", linear_predictor_);
  out.add_column("prior_weight", prior);
  out.add_column("working_weight", final_weights_);
  out.add_column("deviance_residual", deviance_residuals_);
  out.add_column("pearson_residual", pearson_residuals_);
  out.add_column("standardized_residual", standardized_residuals_);
  out.add_column("leverage", leverage_);
  return out;
}

dstruct::DataFrame GLM::model_summary() const {
  dstruct::DataFrame out;
  out.add_column("family", std::vector<std::string>{datamunge_stats_glm_family_name(detail::native_family(family()))});
  out.add_column("link", std::vector<std::string>{datamunge_stats_glm_link_name(detail::native_family(family()), detail::native_link(options_.binomial_link))});
  out.add_column("n", std::vector<double>{static_cast<double>(observations_)});
  out.add_column("p", std::vector<double>{static_cast<double>(rank())});
  out.add_column("df", std::vector<double>{static_cast<double>(degrees_of_freedom_)});
  out.add_column("deviance", std::vector<double>{deviance_});
  out.add_column("null_deviance", std::vector<double>{null_deviance_});
  out.add_column("dispersion", std::vector<double>{dispersion_});
  out.add_column("aic", std::vector<double>{aic_});
  out.add_column("iterations", std::vector<double>{static_cast<double>(iterations())});
  out.add_column("converged", std::vector<std::string>{converged_ ? "yes" : "no"});
  out.add_column("boundary", std::vector<std::string>{boundary_ ? "yes" : "no"});
  return out;
}

dstruct::DataFrame GLM::binomial_score(const dstruct::DataFrame& data, double threshold) const {
  if (family() != GLMFamily::Binomial)
    throw std::invalid_argument("GLM::binomial_score: binomial family required");
  if (!(threshold > 0 && threshold < 1) || !std::isfinite(threshold))
    throw std::invalid_argument("GLM::binomial_score: threshold must be in (0,1)");
  validate_categorical_levels(data);
  double scores[3];
  const auto count = detail::score_glm_frame(design_, data, base::cview(coefficients_),
      detail::native_link(options_.binomial_link), threshold, scores);
  dstruct::DataFrame out;
  out.add_column("n", std::vector<double>{static_cast<double>(count)});
  out.add_column("accuracy", std::vector<double>{scores[0]});
  out.add_column("brier", std::vector<double>{scores[1]});
  out.add_column("log_loss", std::vector<double>{scores[2]});
  return out;
}

namespace {

/// @brief Adapts the native diagnostic builder to the C++ plot result.
/// @param diagnostic Panel to build.
/// @param x Horizontal series, empty for Q-Q.
/// @param residuals Vertical series.
/// @return A complete C++ diagnostic plot.
graphics::RPlot diagnostic_plot(datamunge_stats_GLMDiagnostic diagnostic, datamunge_cvec_f64 x,
                                datamunge_cvec_f64 residuals) {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_glm_diagnostic(builder.c(), diagnostic, x, residuals));
  }
  return plot;
}

} // namespace

graphics::RPlot GLM::plot_residuals_vs_fitted() const {
  return diagnostic_plot(DATAMUNGE_STATS_GLM_RESIDUALS_VS_FITTED, base::cview(fitted_), base::cview(deviance_residuals_));
}

graphics::RPlot GLM::plot_normal_qq() const {
  return diagnostic_plot(DATAMUNGE_STATS_GLM_NORMAL_QQ, {}, base::cview(standardized_residuals_));
}

graphics::RPlot GLM::plot_scale_location() const {
  return diagnostic_plot(DATAMUNGE_STATS_GLM_SCALE_LOCATION, base::cview(fitted_), base::cview(standardized_residuals_));
}

graphics::RPlot GLM::plot_residuals_vs_leverage() const {
  return diagnostic_plot(DATAMUNGE_STATS_GLM_RESIDUALS_VS_LEVERAGE, base::cview(leverage_), base::cview(standardized_residuals_));
}

void GLM::save_diagnostic_plots(const std::string& path_prefix) const {
  plot_residuals_vs_fitted().save(path_prefix + "_residuals_vs_fitted.svg");
  plot_normal_qq().save(path_prefix + "_normal_qq.svg");
  plot_scale_location().save(path_prefix + "_scale_location.svg");
  plot_residuals_vs_leverage().save(path_prefix + "_residuals_vs_leverage.svg");
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout GLM::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_normal_qq(), plot_scale_location(), plot_residuals_vs_leverage()};
  return graphics::diagnostic_panels(panels);
}

}  // namespace datamunge::stats
