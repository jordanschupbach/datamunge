/// @file kernel_regression.cpp
/// @brief Formula and DataFrame adapters for native Nadaraya-Watson regression.

#include <datamunge/stats/kernel_regression.hpp>
#include <datamunge/stats/kernel_regression.h>

#include <datamunge/plot/diagnostic_panels.hpp>

#include "../plot/detail/builder.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Resolved formula validation and borrowed adapters for native kernel regression.
namespace {

using base::cview;
using base::text;
using base::view;
using graphics::detail::Builder;

/// @brief Validates a source column independently of any particular row's null values.
/// @param data Query schema.
/// @param name Required source name.
/// @param categorical Whether a string column is required, otherwise numeric.
void require_source(
    const dstruct::DataFrame& data,
    const std::string&        name,
    bool                      categorical = false) {
  const auto expected = categorical ? dstruct::DataFrame::ColumnType::String
                                    : dstruct::DataFrame::ColumnType::Numeric;
  if (!data.has_column(name) || data.column_type(name) != expected)
    throw std::invalid_argument(
        "KernelRegression: missing or incompatible predictor column: " + name);
}
/// @brief Validates numeric columns referenced inside an arithmetic expression.
/// @param data Query schema.
/// @param expression Expression node; null nodes are ignored.
void require_expression(
    const dstruct::DataFrame&        data,
    const std::shared_ptr<ExprNode>& expression) {
  if (!expression)
    return;
  if (expression->op == ExprOp::Column)
    require_source(data, expression->column);
  require_expression(data, expression->left);
  require_expression(data, expression->right);
}
/// @brief Recursively validates the source schema of a frozen resolved design column.
/// @param data Query schema.
/// @param column Resolved training design column.
void require_design_column(const dstruct::DataFrame& data, const ResolvedColumn& column) {
  switch (column.kind) {
    case ResolvedColumnKind::Numeric:
    case ResolvedColumnKind::Function:
      require_source(data, column.source_column);
      break;
    case ResolvedColumnKind::CategoricalDummy:
      require_source(data, column.source_column, true);
      break;
    case ResolvedColumnKind::BSpline:
      for (const auto& name : column.bspline_columns)
        require_source(data, name);
      break;
    case ResolvedColumnKind::Interaction:
      for (const auto& part : column.interaction_parts)
        require_design_column(data, part);
      break;
    case ResolvedColumnKind::Expression:
      require_expression(data, column.expression);
      break;
  }
}
/// @brief Copies a packed native result into the corresponding vector-owning public field.
std::vector<double> copy_column(datamunge_cvec_f64 values) {
  if (!values.size) return {};
  return {values.data, values.data + values.size};
}

/// @brief Supplies formula coordinates from original query rows.
struct FormulaQuery {
  const dstruct::DataFrame& data; ///< Query frame.
  const DesignInfo& design;      ///< Frozen design and its evaluators.
};

/// @brief Evaluates a resolved formula coordinate without unwinding an exception through C.
datamunge_status evaluate_feature(void* context, std::size_t row, std::size_t column, double* value,
                                  bool* present) noexcept {
  return base::guard([&] {
    const auto& q = *static_cast<const FormulaQuery*>(context);
    *present = q.design.columns[column].evaluate(q.data, row, *value);
  });
}

/// @brief Checks query schema even if individual rows would be skipped due to missing values.
void validate_query(const DesignInfo& design, const dstruct::DataFrame& data, const char* who) {
  if (data.nrows())
    for (const auto& column : design.columns) require_design_column(data, column);
  design.validate_categorical_levels(data, who);
}

/// @brief Borrows formula rows and lets the C predictor align their results and optional weights.
void predict_rows(const datamunge_stats_KernelRegression* model, const DesignInfo& design,
    const dstruct::DataFrame& data, datamunge_stats_KernelRegressionPrediction* out, datamunge_mat_f64 weights) {
  FormulaQuery query{data, design};
  base::check(datamunge_stats_KernelRegression_predict_rows(model, data.nrows(), evaluate_feature, &query, out, weights));
}

/// @brief Text used by the existing row-aligned diagnostics table.
const char* query_state(datamunge_stats_KernelRegressionQueryState state) {
  switch (state) {
    case DATAMUNGE_STATS_KERNEL_REGRESSION_MISSING_PREDICTOR: return "missing_predictor";
    case DATAMUNGE_STATS_KERNEL_REGRESSION_NONFINITE_PREDICTOR: return "nonfinite_predictor";
    case DATAMUNGE_STATS_KERNEL_REGRESSION_NO_SUPPORT: return "no_support";
    default: return "ok";
  }
}

} // namespace

KernelRegression::KernelRegression(const dstruct::DataFrame& data, const std::string& formula,
    KernelRegressionOptions options) : formula_(formula), options_(std::move(options)) {
  fit(data);
}

void KernelRegression::fit(const dstruct::DataFrame& data) {
  const datamunge_stats_KernelRegressionOptions opts{
      static_cast<datamunge_stats_KernelRegressionKernel>(options_.kernel), options_.bandwidth,
      options_.n_bandwidth, options_.standardize, cview(options_.bandwidth_candidates)};
  base::check(datamunge_stats_KernelRegressionOptions_check(&opts));
  design_ = formula_.resolve(data, ResponseKind::Numeric, true);
  const auto matrix = design_.build_matrix(data, true);
  datamunge_stats_KernelRegression* handle = nullptr;
  base::check(datamunge_stats_KernelRegression_create(
      datamunge_cmat_f64_of(matrix.X.data().data(), matrix.X.rows(), matrix.X.cols()), cview(matrix.y), &opts, &handle));
  model_ = std::shared_ptr<const datamunge_stats_KernelRegression>(handle, datamunge_stats_KernelRegression_free);
  const auto fit = datamunge_stats_KernelRegression_view(handle);
  observations_ = fit.observations;
  predictor_names_ = design_.coefficient_names;
  kept_rows_ = matrix.used_row_indices;
  feature_mean_ = copy_column(fit.feature_mean);
  feature_scale_ = copy_column(fit.feature_scale);
  fitted_ = copy_column(fit.fitted);
  full_fitted_ = copy_column(fit.full_fitted);
  bandwidth_grid_ = copy_column(fit.bandwidth_grid);
  cv_mse_ = copy_column(fit.cv_mse);
  bandwidth_used_ = fit.bandwidth;
  bandwidth_was_selected_ = fit.selected;
}

std::vector<double> KernelRegression::predict(const dstruct::DataFrame& data) const {
  if (!data.nrows()) return {};
  validate_query(design_, data, "KernelRegression::predict");
  std::vector<datamunge_stats_KernelRegressionPrediction> fits(data.nrows());
  predict_rows(model_.get(), design_, data, fits.data(), {});
  std::vector<double> out;
  out.reserve(fits.size());
  for (const auto& fit : fits) out.push_back(fit.prediction);
  return out;
}

dstruct::DataFrame KernelRegression::prediction_details(const dstruct::DataFrame& data) const {
  validate_query(design_, data, "KernelRegression::prediction_details");
  std::vector<datamunge_stats_KernelRegressionPrediction> fits(data.nrows());
  predict_rows(model_.get(), design_, data, fits.data(), {});
  std::vector<double> row, prediction, count, effective, nearest;
  std::vector<std::string> status;
  for (std::size_t i = 0; i < fits.size(); ++i) {
    const auto& fit = fits[i];
    row.push_back(i);
    prediction.push_back(fit.prediction);
    count.push_back(fit.positive_weights);
    effective.push_back(fit.effective_n);
    nearest.push_back(fit.nearest_distance);
    status.emplace_back(query_state(fit.state));
  }
  dstruct::DataFrame out;
  out.add_column("query_row", std::move(row));
  out.add_column("prediction", std::move(prediction));
  out.add_column("positive_weights", std::move(count));
  out.add_column("effective_n", std::move(effective));
  out.add_column("nearest_distance", std::move(nearest));
  out.add_column("status", std::move(status));
  return out;
}

linalg::DenseMatrix<double> KernelRegression::query_weights(const dstruct::DataFrame& data) const {
  validate_query(design_, data, "KernelRegression::query_weights");
  linalg::DenseMatrix<double> out(data.nrows(), observations_);
  predict_rows(model_.get(), design_, data, nullptr, datamunge_mat_f64_of(out.data().data(), out.rows(), out.cols()));
  return out;
}

linalg::DenseMatrix<double> KernelRegression::smoothing_matrix() const {
  linalg::DenseMatrix<double> out(observations_, observations_);
  base::check(datamunge_stats_KernelRegression_smoothing_matrix(
      model_.get(), datamunge_mat_f64_of(out.data().data(), out.rows(), out.cols())));
  return out;
}

dstruct::DataFrame KernelRegression::training_details() const {
  const auto fit = datamunge_stats_KernelRegression_view(model_.get());
  std::vector<double> row(kept_rows_.begin(), kept_rows_.end()), residual(observations_);
  base::check(datamunge_stats_KernelRegression_training_residuals(model_.get(), view(residual)));
  dstruct::DataFrame out;
  out.add_column("row", std::move(row));
  out.add_column("actual", copy_column(fit.observed));
  out.add_column("full_fit", full_fitted_);
  out.add_column("loo_fit", fitted_);
  out.add_column("loo_residual", std::move(residual));
  out.add_column("leverage", copy_column(fit.leverage));
  out.add_column("effective_n", copy_column(fit.effective_n));
  out.add_column("loo_effective_n", copy_column(fit.loo_effective_n));
  return out;
}

dstruct::DataFrame KernelRegression::bandwidth_diagnostics() const {
  std::vector<datamunge_stats_KernelRegressionBandwidthDiagnostic> rows(
      bandwidth_was_selected_ ? bandwidth_grid_.size() : 1);
  base::check(datamunge_stats_KernelRegression_bandwidth_diagnostics(model_.get(), rows.data(), rows.size()));
  std::vector<double> h, count, coverage, conditional, objective, eligible, selected;
  for (const auto& r : rows) {
    h.push_back(r.bandwidth);
    count.push_back(r.loo_n);
    coverage.push_back(r.coverage);
    conditional.push_back(r.conditional_mse);
    objective.push_back(r.objective_mse);
    eligible.push_back(r.eligible);
    selected.push_back(r.selected);
  }
  dstruct::DataFrame out;
  out.add_column("bandwidth", std::move(h));
  out.add_column("loo_n", std::move(count));
  out.add_column("coverage", std::move(coverage));
  out.add_column("conditional_mse", std::move(conditional));
  out.add_column("objective_mse", std::move(objective));
  out.add_column("eligible", std::move(eligible));
  out.add_column("selected", std::move(selected));
  return out;
}

double KernelRegression::r_squared() const {
  return datamunge_stats_KernelRegression_training_errors(model_.get(), true).r2;
}

double KernelRegression::rmse() const {
  return datamunge_stats_KernelRegression_training_errors(model_.get(), true).rmse;
}

dstruct::DataFrame KernelRegression::model_summary() const {
  const auto summary = datamunge_stats_KernelRegression_summary(model_.get());
  dstruct::DataFrame out;
  out.add_column("n", std::vector<double>{double(observations_)});
  out.add_column("p", std::vector<double>{double(predictor_names_.size())});
  out.add_column("bandwidth", std::vector<double>{bandwidth_used_});
  out.add_column("loo_n", std::vector<double>{double(summary.loo.n)});
  out.add_column("loo_coverage", std::vector<double>{summary.loo.coverage});
  out.add_column("loo_rmse", std::vector<double>{summary.loo.rmse});
  out.add_column("loo_r_squared", std::vector<double>{summary.loo.r2});
  out.add_column("apparent_rmse", std::vector<double>{summary.full.rmse});
  out.add_column("effective_df", std::vector<double>{summary.effective_df});
  out.add_column("cv_selected", std::vector<double>{double(bandwidth_was_selected_)});
  out.add_column("search_boundary", std::vector<double>{double(summary.search_boundary)});
  return out;
}

dstruct::DataFrame KernelRegression::score(const dstruct::DataFrame& data) const {
  if (!data.has_column(design_.response_name) ||
      data.column_type(design_.response_name) != dstruct::DataFrame::ColumnType::Numeric)
    throw std::invalid_argument("KernelRegression::score: numeric response column required");
  std::vector<std::size_t> rows;
  std::vector<double> actual;
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    const auto y = data.optional_double_at(design_.response_name, i);
    if (!y) continue;
    if (!std::isfinite(*y))
      throw std::invalid_argument("KernelRegression::score: observed responses must be finite");
    rows.push_back(i);
    actual.push_back(*y);
  }
  const auto predicted = predict(data.take_rows(rows));
  datamunge_stats_KernelRegressionErrors e{};
  base::check(datamunge_stats_KernelRegression_score(model_.get(), cview(actual), cview(predicted), &e));
  dstruct::DataFrame out;
  out.add_column("n", std::vector<double>{double(data.nrows())});
  out.add_column("n_response", std::vector<double>{double(rows.size())});
  out.add_column("n_predicted", std::vector<double>{double(e.n)});
  out.add_column("coverage", std::vector<double>{e.coverage});
  out.add_column("rmse", std::vector<double>{e.rmse});
  out.add_column("mae", std::vector<double>{e.mae});
  out.add_column("r_squared", std::vector<double>{e.r2});
  out.add_column("mean_baseline_rmse", std::vector<double>{e.baseline_rmse});
  return out;
}

std::string KernelRegression::summary() const {
  const auto errors = datamunge_stats_KernelRegression_training_errors(model_.get(), true);
  std::ostringstream out;
  out << "Kernel Regression (Nadaraya-Watson)\nFormula: " << formula_.text()
      << "\nKernel: " << datamunge_stats_KernelRegressionKernel_name(
          static_cast<datamunge_stats_KernelRegressionKernel>(options_.kernel))
      << "\nBandwidth: " << std::setprecision(6) << bandwidth_used_
      << (bandwidth_was_selected_ ? " (selected by conditional leave-one-out CV)" : " (fixed)")
      << "\nLeave-one-out coverage: " << double(errors.n) << " / " << observations_
      << "\nLeave-one-out R-squared: " << errors.r2 << "\nLeave-one-out RMSE: " << errors.rmse << "\n";
  return out.str();
}

void KernelRegression::print_summary(std::ostream& os) const { os << summary(); }
void KernelRegression::print_summary() const { print_summary(std::cout); }

graphics::RPlot KernelRegression::plot_fit(const dstruct::DataFrame& data, std::size_t resolution) const {
  if (design_.columns.size() != 1 || design_.columns[0].kind != ResolvedColumnKind::Numeric || resolution < 2)
    throw std::invalid_argument(
        "KernelRegression::plot_fit: one direct numeric predictor and resolution>=2 required");
  const auto& name = design_.columns[0].source_column;
  std::vector<double> x(resolution);
  base::check(datamunge_stats_KernelRegression_fit_grid(model_.get(), view(x)));
  dstruct::DataFrame grid;
  grid.add_column(name, x);
  const auto y = predict(grid);
  std::vector<double> actual_x, actual_y;
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    const auto a = data.optional_double_at(name, i), b = data.optional_double_at(design_.response_name, i);
    if (a && b && std::isfinite(*a) && std::isfinite(*b)) {
      actual_x.push_back(*a);
      actual_y.push_back(*b);
    }
  }
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRegression_plot_fit(builder.c(), actual_x.data(), actual_y.data(), actual_x.size(),
      x.data(), y.data(), x.size(), text(name), text(design_.response_name)));
  return plot;
}

graphics::RPlot KernelRegression::plot_predicted_vs_actual() const {
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRegression_plot_predicted_vs_actual(model_.get(), builder.c()));
  return plot;
}

graphics::RPlot KernelRegression::plot_residuals_vs_fitted() const {
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRegression_plot_residuals_vs_fitted(model_.get(), builder.c()));
  return plot;
}

graphics::RPlot KernelRegression::plot_cv_curve() const {
  auto plot = graphics::RPlot::create();
  Builder builder(plot);
  base::check(datamunge_stats_KernelRegression_plot_cv_curve(model_.get(), builder.c()));
  return plot;
}

graphics::RLayout KernelRegression::plot_diagnostics() const {
  std::vector<graphics::RPlot> panels{plot_residuals_vs_fitted(), plot_predicted_vs_actual()};
  graphics::optional_panel(panels, [&] { return plot_cv_curve(); });
  return graphics::diagnostic_panels(panels);
}

} // namespace datamunge::stats
