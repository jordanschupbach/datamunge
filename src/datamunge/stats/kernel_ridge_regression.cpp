/// @file kernel_ridge_regression.cpp
/// @brief Formula resolution, DataFrame tables and C++ callbacks for native kernel ridge regression.

#include <datamunge/stats/kernel_ridge_regression.hpp>
#include <datamunge/stats/kernel_ridge_regression.h>

#include <datamunge/plot/diagnostic_panels.hpp>

#include "../plot/detail/builder.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {
/// @brief Borrowed native views and formula adapters.
namespace {

/// @brief Owned dense matrix used by the public C++ interface.
using Matrix = linalg::DenseMatrix<double>;
using base::cview;
using base::text;
using base::view;
using graphics::detail::Builder;

/// @brief Positive quiet NaN for omitted design rows.
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

/// @brief Borrows the settings, retaining the exact kernel name and candidate order.
datamunge_stats_KernelRidgeRegressionOptions native_options(const KernelRidgeRegressionOptions& o) {
  return {text(o.kernel), o.lambda, o.gamma, o.degree, o.coef0, o.n_lambda_grid, o.n_gamma_grid,
          o.standardize, o.fit_intercept, cview(o.lambda_candidates), cview(o.gamma_candidates)};
}

/// @brief Borrows packed row-major C++ storage.
datamunge_cmat_f64 matrix_view(const Matrix& x) {
  return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Borrows caller storage for native predictions or smoothing weights.
datamunge_mat_f64 matrix_view(Matrix& x) {
  return datamunge_mat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Copies a packed native result backing an existing vector-returning C++ field.
std::vector<double> copy(datamunge_cvec_f64 x) { return x.size ? std::vector<double>(x.data, x.data + x.size) : std::vector<double>{}; }

/// @brief Copies a native row-major matrix backing an existing owned C++ result.
Matrix copy(datamunge_cmat_f64 x) { return Matrix(x.rows, x.cols, std::vector<double>(x.data, x.data + x.rows * x.cols)); }

/// @brief Data needed to resolve a fresh fitting formula in each cross-validation fold.
struct FoldContext {
  const dstruct::DataFrame& data;                        ///< Original labelled frame.
  const std::string& formula;                           ///< Original formula text.
  const std::vector<std::size_t>& kept;                  ///< Original indices of complete rows.
  const std::vector<std::string>& names;                 ///< Expected expanded column schema.
  const std::vector<KernelRidgeRegressionOptions>& opts;  ///< Fixed candidate controls.
};

/// @brief Translates compact fold indices to original DataFrame rows.
std::vector<std::size_t> source_rows(const std::vector<std::size_t>& kept, datamunge_cvec_sz rows) {
  std::vector<std::size_t> out;
  out.reserve(rows.size);
  for (std::size_t i = 0; i < rows.size; ++i) out.push_back(kept[datamunge_cvec_sz_get(rows, i)]);
  return out;
}

/// @brief Refits the formula and writes caller-owned outputs without unwinding through C.
datamunge_status fit_fold(void* user, std::size_t candidate, datamunge_cvec_sz training,
    datamunge_cvec_sz held, datamunge_vec_f64 predictions, datamunge_vec_f64 means,
    datamunge_vec_f64 scales, std::size_t* training_count, bool* matching) noexcept {
  return base::guard([&] {
    const auto& context = *static_cast<const FoldContext*>(user);
    const KernelRidgeRegression model(context.data.take_rows(source_rows(context.kept, training)),
        context.formula, context.opts[candidate]);
    const auto fit = model.predict(context.data.take_rows(source_rows(context.kept, held)));
    for (std::size_t i = 0; i < predictions.size; ++i) *datamunge_vec_f64_at(predictions, i) = fit[i];
    *training_count = model.observations();
    *matching = model.predictor_names() == context.names;
    if (*matching) for (std::size_t i = 0; i < means.size; ++i) {
      *datamunge_vec_f64_at(means, i) = model.feature_mean()[i];
      *datamunge_vec_f64_at(scales, i) = model.feature_scale()[i];
    }
  });
}

/// @brief Legacy seeded distribution objects, retained for the public C++ fixture sequence.
struct WaveSource {
  std::mt19937_64 rng;                           ///< Local generator.
  std::uniform_real_distribution<double> uniform;///< Predictor distribution.
  std::normal_distribution<double> normal;       ///< Additive noise, with distribution cache.
};

/// @brief Supplies draws in the historical uniform-then-normal order.
datamunge_status wave_draw(void* user, double* x, double* noise) noexcept {
  return base::guard([&] {
    auto& source = *static_cast<WaveSource*>(user);
    *x = source.uniform(source.rng);
    *noise = source.normal(source.rng);
  });
}

} // namespace

KernelRidgeRegression::KernelRidgeRegression(const dstruct::DataFrame& data, const std::string& formula,
    KernelRidgeRegressionOptions options) : formula_(formula), options_(std::move(options)) {
  const auto o = native_options(options_);
  base::check(datamunge_stats_KernelRidgeRegressionOptions_check(&o));
  fit(data);
}

void KernelRidgeRegression::fit(const dstruct::DataFrame& data) {
  design_ = formula_.resolve(data, ResponseKind::Numeric, true);
  const auto dm = design_.build_matrix(data, true);
  const auto o = native_options(options_);
  datamunge_stats_KernelRidgeRegression* ptr = nullptr;
  base::check(datamunge_stats_KernelRidgeRegression_create(matrix_view(dm.X), cview(dm.y), &o, &ptr));
  model_ = std::shared_ptr<const datamunge_stats_KernelRidgeRegression>(ptr, datamunge_stats_KernelRidgeRegression_free);
  const auto fit = datamunge_stats_KernelRidgeRegression_view(ptr);
  predictor_names_ = design_.coefficient_names;
  kept_rows_ = dm.used_row_indices;
  observations_ = fit.observations;
  feature_mean_ = copy(fit.feature_mean);
  feature_scale_ = copy(fit.feature_scale);
  training_X_std_ = copy(fit.design);
  training_y_ = copy(fit.response);
  gram_ = copy(fit.gram);
  centered_gram_ = copy(fit.centered_gram);
  alpha_ = copy(fit.alpha);
  fitted_ = copy(fit.fitted);
  training_predictions_ = copy(fit.training);
  lambda_grid_ = copy(fit.lambda_grid);
  cv_mse_ = copy(fit.cv_mse);
  lambda_used_ = fit.lambda;
  gamma_used_ = fit.gamma;
  effective_dof_ = fit.df;
  lambda_was_selected_ = fit.lambda_selected;
  gamma_was_selected_ = fit.gamma_selected;
  y_mean_ = fit.response_mean;
  intercept_ = fit.intercept;
}

Matrix KernelRidgeRegression::query_design(const dstruct::DataFrame& data) const {
  design_.validate_categorical_levels(data, "KernelRidgeRegression::predict");
  Matrix x(data.nrows(), predictor_names_.size(), missing);
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    for (std::size_t j = 0; j < design_.columns.size(); ++j) {
      double v = 0;
      if (!design_.columns[j].evaluate(data, i, v) || !std::isfinite(v)) break;
      x(i, j) = v;
    }
  }
  return x;
}

std::vector<double> KernelRidgeRegression::predict(const dstruct::DataFrame& data) const {
  const auto x = query_design(data);
  std::vector<double> out(data.nrows());
  base::check(datamunge_stats_KernelRidgeRegression_predict(model_.get(), matrix_view(x), view(out), {}));
  return out;
}

Matrix KernelRidgeRegression::prediction_weights(const dstruct::DataFrame& data) const {
  const auto x = query_design(data);
  Matrix out(data.nrows(), observations_);
  base::check(datamunge_stats_KernelRidgeRegression_predict(model_.get(), matrix_view(x), {}, matrix_view(out)));
  return out;
}

Matrix KernelRidgeRegression::smoothing_matrix() const {
  Matrix out(observations_, observations_);
  base::check(datamunge_stats_KernelRidgeRegression_smoothing_matrix(model_.get(), matrix_view(out)));
  return out;
}

double KernelRidgeRegression::rmse() const {
  double result;
  datamunge_stats_KernelRidgeRegression_loo_metrics(model_.get(), &result, nullptr);
  return result;
}

double KernelRidgeRegression::r_squared() const {
  double result;
  datamunge_stats_KernelRidgeRegression_loo_metrics(model_.get(), nullptr, &result);
  return result;
}

dstruct::DataFrame KernelRidgeRegression::training_diagnostics() const {
  const auto fit = datamunge_stats_KernelRidgeRegression_view(model_.get());
  std::vector<double> residual(observations_), loo_residual(observations_);
  base::check(datamunge_stats_KernelRidgeRegression_residuals(model_.get(), view(residual), view(loo_residual)));
  dstruct::DataFrame out;
  out.add_column("row", std::vector<double>(kept_rows_.begin(), kept_rows_.end()));
  out.add_column("response", training_y_);
  out.add_column("training_prediction", training_predictions_);
  out.add_column("loo_prediction", fitted_);
  out.add_column("leverage", copy(fit.leverage));
  out.add_column("dual", alpha_);
  out.add_column("training_residual", std::move(residual));
  out.add_column("loo_residual", std::move(loo_residual));
  return out;
}

dstruct::DataFrame KernelRidgeRegression::spectrum() const {
  const auto fit = datamunge_stats_KernelRidgeRegression_view(model_.get());
  std::vector<double> index(observations_), shrinkage(observations_);
  for (std::size_t i = 0; i < observations_; ++i) index[i] = static_cast<double>(i);
  base::check(datamunge_stats_KernelRidgeRegression_shrinkage(model_.get(), view(shrinkage)));
  dstruct::DataFrame out;
  out.add_column("mode", std::move(index));
  out.add_column("eigenvalue", copy(fit.eigenvalue));
  out.add_column("shrinkage", std::move(shrinkage));
  out.add_column("response_projection", copy(fit.projection));
  return out;
}

dstruct::DataFrame KernelRidgeRegression::diagnostics() const {
  const auto fit = datamunge_stats_KernelRidgeRegression_view(model_.get());
  const auto metrics = datamunge_stats_KernelRidgeRegression_diagnostics(model_.get());
  dstruct::DataFrame out;
  for (const auto& [name, value] : std::vector<std::pair<std::string, double>>{
      {"observations", double(observations_)}, {"lambda", lambda_used_}, {"gamma", gamma_used_},
      {"intercept", intercept_}, {"rank", double(fit.rank)}, {"df", effective_dof_},
      {"training_rmse", metrics.training_rmse}, {"loo_rmse", metrics.loo_rmse},
      {"rkhs_norm_squared", metrics.rkhs_norm_squared}, {"objective", metrics.objective},
      {"system_residual", metrics.system_residual}, {"alpha_sum", metrics.alpha_sum}})
    out.add_column(name, std::vector<double>{value});
  return out;
}

dstruct::DataFrame KernelRidgeRegression::selection_table() const {
  const auto fit = datamunge_stats_KernelRidgeRegression_view(model_.get());
  std::vector<double> id, gamma, lambda, mse, df, selected;
  for (std::size_t i = 0; i < fit.candidate_count; ++i) {
    const auto& candidate = fit.candidates[i];
    id.push_back(i);
    gamma.push_back(candidate.gamma);
    lambda.push_back(candidate.lambda);
    mse.push_back(candidate.loo_mse);
    df.push_back(candidate.df);
    selected.push_back(i == fit.best_candidate ? 1 : 0);
  }
  dstruct::DataFrame out;
  out.add_column("candidate", std::move(id));
  out.add_column("gamma", std::move(gamma));
  out.add_column("lambda", std::move(lambda));
  out.add_column("conditional_loo_mse", std::move(mse));
  out.add_column("df", std::move(df));
  out.add_column("selected", std::move(selected));
  return out;
}

dstruct::DataFrame KernelRidgeRegression::score(const dstruct::DataFrame& data) const {
  if (data.nrows() == 0 || !data.has_column(design_.response_name) ||
      data.column_type(design_.response_name) != dstruct::DataFrame::ColumnType::Numeric)
    throw std::invalid_argument("KRR score: labelled nonempty frame required");
  const auto prediction = predict(data);
  std::vector<double> y;
  y.reserve(data.nrows());
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    if (data.is_null(design_.response_name, i)) throw std::invalid_argument("KRR score: missing response");
    const double v = data.double_at(design_.response_name, i);
    if (!std::isfinite(v) || !std::isfinite(prediction[i]))
      throw std::invalid_argument("KRR score: nonfinite response/prediction");
    y.push_back(v);
  }
  datamunge_stats_KernelRidgeScore metrics{};
  base::check(datamunge_stats_KernelRidgeRegression_score(model_.get(), cview(y), cview(prediction), &metrics));
  dstruct::DataFrame out;
  out.add_column("rows", std::vector<double>{double(y.size())});
  out.add_column("rmse", std::vector<double>{metrics.rmse});
  out.add_column("r_squared", std::vector<double>{metrics.r_squared});
  out.add_column("baseline_rmse", std::vector<double>{metrics.baseline_rmse});
  return out;
}

std::string KernelRidgeRegression::summary() const {
  std::ostringstream out;
  print_summary(out);
  return out.str();
}

void KernelRidgeRegression::print_summary() const { print_summary(std::cout); }

void KernelRidgeRegression::print_summary(std::ostream& out) const {
  out << "Kernel Ridge Regression\nFormula: " << formula_.text() << "\nKernel: " << options_.kernel
      << ", observations: " << observations_ << "\n"
      << std::setprecision(6) << "lambda: " << lambda_used_ << ", gamma: " << gamma_used_
      << ", free intercept: " << options_.fit_intercept
      << "\nEffective df (including intercept): " << effective_dof_
      << "\nFixed-metric LOO R^2: " << r_squared() << ", RMSE: " << rmse()
      << "\nLOO does not refit predictor scaling or hyperparameter selection.\n";
}

graphics::RPlot KernelRidgeRegression::plot_fit(const dstruct::DataFrame& data, std::size_t resolution) const {
  if (predictor_names_.size() != 1 || design_.columns[0].kind != ResolvedColumnKind::Numeric || resolution < 2)
    throw std::invalid_argument("KRR plot_fit: plain numeric predictor and at least two locations required");
  const auto& feature = design_.columns[0].source_column;
  std::vector<double> x(resolution);
  base::check(datamunge_stats_KernelRidgeRegression_fit_grid(model_.get(), view(x)));
  dstruct::DataFrame query;
  query.add_column(feature, x);
  std::vector<double> observed_x, observed_y;
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    const auto a = data.optional_double_at(feature, i), b = data.optional_double_at(design_.response_name, i);
    if (a && b && std::isfinite(*a) && std::isfinite(*b)) {
      observed_x.push_back(*a);
      observed_y.push_back(*b);
    }
  }
  if (observed_x.empty()) base::check(datamunge_plot_require_xy(0, 0, "RPlot::points"));
  const auto fit = predict(query);
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRidgeRegression_plot_fit(builder.c(), observed_x.data(), observed_y.data(),
      observed_x.size(), x.data(), fit.data(), x.size(), text(feature), text(design_.response_name)));
  return plot;
}

graphics::RPlot KernelRidgeRegression::plot_predicted_vs_actual() const {
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRidgeRegression_plot_predicted_vs_actual(model_.get(), builder.c()));
  return plot;
}

graphics::RPlot KernelRidgeRegression::plot_residuals_vs_fitted() const {
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRidgeRegression_plot_residuals_vs_fitted(model_.get(), builder.c()));
  return plot;
}

graphics::RPlot KernelRidgeRegression::plot_cv_curve() const {
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRidgeRegression_plot_cv_curve(model_.get(), builder.c()));
  return plot;
}

graphics::RLayout KernelRidgeRegression::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual()};
  graphics::optional_panel(panels, [&] { return plot_cv_curve(); });
  return graphics::diagnostic_panels(panels);
}

KernelRidgeCVResult kernel_ridge_cross_validate(const dstruct::DataFrame& data, const std::string& formula,
    const std::vector<KernelRidgeRegressionOptions>& candidates, const std::vector<std::size_t>& ids) {
  if (candidates.empty() || ids.size() != data.nrows())
    throw std::invalid_argument("KRR CV: candidates and original-row fold IDs required");
  const auto design = Formula(formula).resolve(data, ResponseKind::Numeric, true);
  const auto complete = design.build_matrix(data, true);
  const auto& kept = complete.used_row_indices;
  std::vector<std::size_t> folds;
  folds.reserve(kept.size());
  for (auto i : kept) folds.push_back(ids[i]);
  std::vector<datamunge_stats_KernelRidgeRegressionOptions> options;
  options.reserve(candidates.size());
  for (const auto& candidate : candidates) options.push_back(native_options(candidate));
  FoldContext context{data, formula, kept, design.coefficient_names, candidates};
  datamunge_stats_KernelRidgeCVResult result{};
  base::Handle<datamunge_stats_KernelRidgeCVResult, datamunge_stats_KernelRidgeCVResult_clear> cleanup(&result);
  base::check(datamunge_stats_kernel_ridge_cross_validate(matrix_view(complete.X), cview(complete.y),
      datamunge_cvec_sz_of(folds.data(), folds.size()), datamunge_cvec_sz_of(kept.data(), kept.size()),
      options.data(), options.size(), fit_fold, &context, &result));

  KernelRidgeCVResult out;
  out.best_candidate = result.best_candidate;
  std::vector<double> ci, lambda, gamma, mse, rmse, selected;
  std::vector<std::string> kernels;
  for (std::size_t c = 0; c < result.candidate_count; ++c) {
    ci.push_back(c);
    kernels.push_back(candidates[c].kernel);
    lambda.push_back(candidates[c].lambda);
    gamma.push_back(candidates[c].kernel == "linear" ? 1 : candidates[c].gamma);
    mse.push_back(result.mse[c]);
    rmse.push_back(std::sqrt(result.mse[c]));
    selected.push_back(c == result.best_candidate ? 1 : 0);
  }
  out.candidates.add_column("candidate", std::move(ci));
  out.candidates.add_column("kernel", std::move(kernels));
  out.candidates.add_column("lambda", std::move(lambda));
  out.candidates.add_column("gamma", std::move(gamma));
  out.candidates.add_column("mse", std::move(mse));
  out.candidates.add_column("rmse", std::move(rmse));
  out.candidates.add_column("selected", std::move(selected));

  std::vector<double> fc, fold, ntrain, ntest, loss;
  for (std::size_t i = 0; i < result.fold_count; ++i) {
    const auto& row = result.folds[i];
    fc.push_back(row.candidate);
    fold.push_back(row.fold);
    ntrain.push_back(row.training);
    ntest.push_back(row.validation);
    loss.push_back(row.mse);
  }
  out.folds.add_column("candidate", std::move(fc));
  out.folds.add_column("fold", std::move(fold));
  out.folds.add_column("training_rows", std::move(ntrain));
  out.folds.add_column("validation_rows", std::move(ntest));
  out.folds.add_column("mse", std::move(loss));
  for (std::size_t j = 0; j < result.predictors; ++j) {
    std::vector<double> a, b;
    for (std::size_t i = 0; i < result.fold_count; ++i) {
      a.push_back(result.feature_mean[i * result.predictors + j]);
      b.push_back(result.feature_scale[i * result.predictors + j]);
    }
    out.folds.add_column("mean_" + std::to_string(j), std::move(a));
    out.folds.add_column("scale_" + std::to_string(j), std::move(b));
  }
  std::vector<double> pc, pf, pr, py, pp;
  for (std::size_t i = 0; i < result.prediction_count; ++i) {
    const auto& row = result.predictions[i];
    pc.push_back(row.candidate);
    pf.push_back(row.fold);
    pr.push_back(row.row);
    py.push_back(row.observed);
    pp.push_back(row.prediction);
  }
  out.predictions.add_column("candidate", std::move(pc));
  out.predictions.add_column("fold", std::move(pf));
  out.predictions.add_column("row", std::move(pr));
  out.predictions.add_column("observed", std::move(py));
  out.predictions.add_column("prediction", std::move(pp));
  return out;
}

dstruct::DataFrame kernel_ridge_wave(std::size_t n, std::uint64_t seed, double noise_sd) {
  if (n < 2 || !std::isfinite(noise_sd) || noise_sd <= 0)
    throw std::invalid_argument("KRR wave: at least two rows and finite positive noise SD required");
  WaveSource source{std::mt19937_64(seed), std::uniform_real_distribution<double>(0, 1),
      std::normal_distribution<double>(0, noise_sd)};
  std::vector<double> x(n), y(n), truth(n);
  base::check(datamunge_stats_kernel_ridge_wave(nullptr, noise_sd, view(x), view(y), view(truth), wave_draw, &source));
  dstruct::DataFrame out;
  out.add_column("x", std::move(x));
  out.add_column("y", std::move(y));
  out.add_column("truth", std::move(truth));
  return out;
}

} // namespace datamunge::stats
