/** @file glm_formula_test.c
 *  @brief End-to-end native formula GLM with zero trial groups and missing observations.
 */
#include "../check.h"
#include <datamunge/base/alloc.h>
#include <datamunge/stats/glm.h>

static datamunge_status observe(datamunge_cvec_f64 beta, double deviance, double change, double step, void* context) {
  CHECK(beta.size == 2 && beta.data);
  CHECK(isfinite(deviance) && isfinite(change));
  CHECK(step > 0 && step <= 1);
  ++*(size_t*)context;
  return DATAMUNGE_OK;
}

static datamunge_status stop(datamunge_cvec_f64 beta, double deviance, double change, double step, void* context) {
  (void)beta; (void)deviance; (void)change; (void)step; (void)context;
  return datamunge_error(DATAMUNGE_IO_ERROR, "stop GLM update");
}

int main(void) {
  double successes[] = {1, 0, 2, 1, 0}, trials[] = {4, 0, 4, 2, 2}, weights[] = {2, -1, 1, 3, -1};
  const unsigned char factor_valid[] = {1, 1, 1, 1, 0};
  const datamunge_text names[] = {datamunge_text_of("s"), datamunge_text_of("n"),
      datamunge_text_of("factor"), datamunge_text_of("w")};
  const datamunge_text factor[] = {datamunge_text_of("A"), datamunge_text_of("unused"),
      datamunge_text_of("B"), datamunge_text_of("B"), {0}};
  const datamunge_dstruct_ColumnView columns[] = {{0, 5, successes, NULL, NULL}, {0, 5, trials, NULL, NULL},
      {1, 5, NULL, factor, factor_valid}, {0, 5, weights, NULL, NULL}};
  const datamunge_stats_FormulaFrame frame = {5, 4, names, columns, 0};
  datamunge_stats_Formula formula = {0};
  datamunge_stats_GLMFormulaFit model = {0};
  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
  options.family = DATAMUNGE_STATS_GLM_BINOMIAL;
  options.tolerance = 1e-12;
  size_t updates = 0;
  options.iteration = observe;
  options.userdata = &updates;
  CHECK_OK(datamunge_stats_formula_parse(datamunge_text_of("s ~ factor"), &formula));
  CHECK_OK(datamunge_stats_glm_fit_formula(&formula, &frame, &options, &names[1], &names[3], &model));
  CHECK(model.fit.observations == 3 && model.fit.coefficients_count == 2);
  if (model.fit.observations != 3 || model.fit.coefficients_count != 2) return 1;
  CHECK(model.design.categorical_count == 1 && model.design.categorical_levels[0].level_count == 2);
  CHECK(model.design.coefficient_names[1].size == 7 &&
      memcmp(model.design.coefficient_names[1].data, "factorB", 7) == 0);
  CHECK(updates == model.fit.iterations && updates > 0);
  CHECK(model.fitted_rows[0] == 0 && model.fitted_rows[1] == 2 && model.fitted_rows[2] == 3);
  CHECK(model.prior_weights[0] == 8 && model.prior_weights[1] == 4 && model.prior_weights[2] == 6);
  CHECK(model.response[0] == .25 && model.response[1] == .5 && model.response[2] == .5);
  CHECK_NEAR(model.fit.fitted[0], .25, 1e-12);
  CHECK_NEAR(model.fit.fitted[1], .5, 1e-12);
  CHECK(model.design_matrix[0] == 1 && model.design_matrix[1] == 0 && model.design_matrix[3] == 1);
  const datamunge_stats_GLMSummaryView summary = {
      .formula = formula.text, .family = options.family, .link = options.link, .has_intercept = model.design.has_intercept,
      .names = model.design.coefficient_names, .coefficients = datamunge_cvec_f64_of(model.fit.coefficients, 2),
      .standard_errors = datamunge_cvec_f64_of(model.fit.standard_errors, 2),
      .statistics = datamunge_cvec_f64_of(model.fit.test_statistics, 2),
      .p_values = datamunge_cvec_f64_of(model.fit.p_values, 2),
      .deviance_residuals = datamunge_cvec_f64_of(model.fit.deviance_residuals, 3), .deviance = model.fit.deviance,
      .null_deviance = model.fit.null_deviance, .dispersion = model.fit.dispersion,
      .aic = model.fit.aic, .iterations = model.fit.iterations, .converged = model.fit.converged};
  char* formatted = NULL;
  size_t size;
  CHECK_OK(datamunge_stats_glm_summary(&summary, &formatted, &size));
  CHECK(size == strlen(formatted));
  CHECK_CONTAINS(formatted, "glm(formula = s ~ factor, family = binomial(link = \"logit\"))");
  CHECK_CONTAINS(formatted, "factorB");
  CHECK_CONTAINS(formatted, "Pr(>|z|)");
  datamunge_free(formatted);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_glm_diagnostic(&builder, DATAMUNGE_STATS_GLM_NORMAL_QQ,
      (datamunge_cvec_f64){0}, datamunge_cvec_f64_of(model.fit.standardized_residuals, 3)));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 1 && view.title.size == strlen("Normal Q-Q"));
  if (view.n_series == 1) CHECK(view.series[0].x[1] == 0);
  datamunge_plot_RPlot_free(plot);

  const datamunge_dstruct_ColumnView query_columns[] = {{1, 3, NULL, factor + 2, factor_valid + 2}};
  const datamunge_stats_FormulaFrame query = {3, 1, names + 2, query_columns, 0};
  const datamunge_cvec_f64 beta = datamunge_cvec_f64_of(model.fit.coefficients, 2);
  double means[3], se[3], lo[3], hi[3];
  const datamunge_stats_GLMMeanInterval intervals = {
      datamunge_cmat_f64_of(model.fit.information_inverse, 2, 2), model.fit.dispersion, 1, .95,
      datamunge_vec_f64_of(se, 3), datamunge_vec_f64_of(lo, 3), datamunge_vec_f64_of(hi, 3)};
  CHECK_OK(datamunge_stats_glm_predict_formula(&model.design, &query, beta, options.family,
      options.link, datamunge_vec_f64_of(means, 3), &intervals));
  CHECK_NEAR(means[0], .5, 1e-12);
  CHECK_NEAR(means[1], .5, 1e-12);
  CHECK(lo[0] < means[0] && means[0] < hi[0] && se[0] > 0);
  CHECK(isnan(means[2]) && isnan(se[2]) && isnan(lo[2]) && isnan(hi[2]));
  const double binary[] = {1, 0, 1};
  const datamunge_text score_names[] = {names[2], names[0]};
  const datamunge_dstruct_ColumnView score_columns[] = {query_columns[0], {0, 3, binary, NULL, NULL}};
  const datamunge_stats_FormulaFrame score_frame = {3, 2, score_names, score_columns, 0};
  double scores[3];
  size_t count;
  CHECK_OK(datamunge_stats_glm_binomial_score_formula(&model.design, &score_frame, beta, options.link,
      .5, &count, scores));
  CHECK(count == 2);
  CHECK_NEAR(scores[0], .5, 1e-12);
  CHECK_NEAR(scores[1], .25, 1e-12);
  CHECK_NEAR(scores[2], log(2), 1e-12);
  CHECK_STATUS(datamunge_stats_glm_predict_formula(&model.design, &frame, beta, options.family,
      options.link, datamunge_vec_f64_of(means, 3), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLM: query design and coefficient shapes must match");
  double full[5] = {7, 7, 7, 7, 7};
  CHECK_STATUS(datamunge_stats_glm_predict_formula(&model.design, &frame, beta, options.family,
      options.link, datamunge_vec_f64_of(full, 5), NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "unseen level 'unused'");
  CHECK(full[0] == 7 && full[4] == 7);
  datamunge_stats_GLMFormulaFit_clear(&model);

  successes[1] = 1;
  CHECK_STATUS(datamunge_stats_glm_fit_formula(&formula, &frame, &options, &names[1], &names[3], &model),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLM: zero trials require zero successes");
  CHECK(!model.design.storage && !model.design_matrix && !model.fit.fitted);
  successes[1] = 0;
  weights[0] = 0;
  CHECK_STATUS(datamunge_stats_glm_fit_formula(&formula, &frame, &options, &names[1], &names[3], &model),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLM: fitted row weights must be finite and strictly positive");
  weights[0] = 2;
  options.iteration = stop;
  CHECK_STATUS(datamunge_stats_glm_fit_formula(&formula, &frame, &options, &names[1], NULL, &model),
      DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "stop GLM update");
  CHECK(!model.response && !model.fitted_rows);
  CHECK_STATUS(datamunge_stats_glm_fit_formula(&formula, &frame, &options, &names[2], NULL, &model),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DataFrame column has wrong type, expected numeric: factor");
  datamunge_stats_Formula_free(&formula);
  return check_finish();
}
