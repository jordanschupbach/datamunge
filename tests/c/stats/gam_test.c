/** @file gam_test.c
 *  @brief Native penalized GAM fits, inference, and input guards.
 */
#include "../check.h"

#include <datamunge/stats/gam.h>

/** @brief Checks centered columns, tensor metadata, the penalty, and group indicators. */
static void prepared_design(void) {
  const double x[] = {0, 1, 2, 3, 4, 5}, z[] = {2, 0, 3, 1, 5, 4};
  const size_t groups[] = {0, 0, 1, 1, 0, 1};
  const datamunge_cvec_f64 columns[] = {datamunge_cvec_f64_of(x, 6), datamunge_cvec_f64_of(z, 6)};
  const datamunge_stats_GAMSmooth terms[] = {{0, 0}, {4, 2}};
  const datamunge_stats_GAMTensorMargin margins[] = {{1, 4, 1}, {0, 4, 0.5}};
  const datamunge_stats_GAMTensorMargin reordered[] = {{0, 4, 1}, {1, 4, 1}};
  const datamunge_stats_GAMTensorSmooth tensors[] = {{margins, 2}, {reordered, 2}};
  const datamunge_cvec_sz group_view = datamunge_cvec_sz_of(groups, 6);
  datamunge_stats_GAMDesign design = {0};
  CHECK_OK(datamunge_stats_gam_prepare_design(columns, 2, terms, tensors, 1, group_view, 2, 3, &design));
  if (design.matrix) {
    const size_t p = design.columns;
    CHECK(design.observations == 6 && p == 16);
    CHECK(design.term_count == 2 && design.tensor_count == 1);
    CHECK_NEAR(design.terms[0].centers[0], 2.5, 1e-14);
    CHECK(design.terms[1].width == 3 && design.terms[1].knot_count == 8);
    CHECK(design.tensors[0].offset == 5 && design.tensors[0].width == 9);
    CHECK(design.tensors[0].strides[0] == 3 && design.tensors[0].predictors[0] == 1);
    CHECK_NEAR(design.penalty[2 * p + 2], 2, 1e-14);
    CHECK_NEAR(design.penalty[2 * p + 3], -4, 1e-14);
    CHECK_NEAR(design.penalty[14 * p + 14], 3, 1e-14);
    CHECK_NEAR(design.penalty[15 * p + 15], 3, 1e-14);
    for (size_t i = 0; i < 6; ++i) {
      CHECK(design.matrix[i * p] == 1);
      CHECK_NEAR(design.matrix[i * p + 1], x[i] - 2.5, 1e-14);
      CHECK(design.matrix[i * p + 14 + groups[i]] == 1);
      CHECK(design.matrix[i * p + 15 - groups[i]] == 0);
    }
    for (size_t j = 1; j < 14; ++j) {
      double sum = 0;
      for (size_t i = 0; i < 6; ++i) sum += design.matrix[i * p + j];
      CHECK_NEAR(sum, 0, 1e-14);
    }
    double coefficients[16] = {0}, contributions[6];
    coefficients[5] = 1;
    const datamunge_cvec_f64 axes[] = {columns[1], columns[0]};
    CHECK_OK(datamunge_stats_gam_tensor_smooth(&design, 0, datamunge_cvec_f64_of(coefficients, 16),
        axes, 2, datamunge_vec_f64_of(contributions, 6)));
    for (size_t i = 0; i < 6; ++i) CHECK_NEAR(contributions[i], design.matrix[i * p + 5], 1e-14);
  }
  datamunge_stats_GAMDesign_clear(&design);
  CHECK_STATUS(datamunge_stats_gam_prepare_design(columns, 2, terms, tensors, 2, group_view, 2, 3, &design),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GAM: duplicate tensor interaction");
  CHECK(!design.matrix && !design.terms && !design.tensors);
  CHECK_STATUS(datamunge_stats_gam_prepare_design(columns, 2, terms, tensors, 1, group_view, 1, 3, &design),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_GAMDesign_clear(&design);
}

/** @brief Checks bytewise labels, smooth uncertainty, prediction, and the editable plot. */
static void predict_and_plot(void) {
  const char binary_label[] = {'A', 0, 'x'};
  const datamunge_text a = datamunge_text_n(binary_label, sizeof binary_label), b = datamunge_text_of("B");
  const datamunge_text labels[] = {b, a, b, a};
  const datamunge_text queries[] = {a, b, datamunge_text_of("new")};
  const double x[] = {0, 1, 2, 3}, q[] = {0, 1, 2}, coefficients[] = {10, 2, 1, -1};
  const datamunge_cvec_f64 train = datamunge_cvec_f64_of(x, 4), query = datamunge_cvec_f64_of(q, 3);
  const datamunge_cvec_f64 beta = datamunge_cvec_f64_of(coefficients, 4);
  const datamunge_stats_GAMSmooth linear = {0, 0};
  datamunge_stats_GAMGroups groups = {0};
  datamunge_stats_GAMDesign design = {0};
  double penalty;

  CHECK_OK(datamunge_stats_gam_group_penalty(4, 4, DATAMUNGE_STATS_GLM_GAUSSIAN, .5, 1, &penalty));
  CHECK_NEAR(penalty, 4, 1e-14);
  CHECK_OK(datamunge_stats_gam_encode_groups(labels, 4, &groups));
  if (!groups.ids) return;
  CHECK(groups.count == 2 && groups.levels[0].size == sizeof binary_label);
  CHECK(groups.ids[0] == 1 && groups.ids[1] == 0);
  CHECK_OK(datamunge_stats_gam_prepare_design(&train, 1, &linear, NULL, 0, datamunge_cvec_sz_of(groups.ids, 4),
      groups.count, penalty, &design));
  if (design.matrix) {
    double result[3];
    const datamunge_vec_f64 out = datamunge_vec_f64_of(result, 3);
    CHECK_OK(datamunge_stats_gam_predict(&design, DATAMUNGE_STATS_GLM_GAUSSIAN, beta,
        &query, 1, queries, 3, groups.levels, groups.count, out));
    CHECK_NEAR(result[0], 8, 1e-14);
    CHECK_NEAR(result[1], 8, 1e-14);
    CHECK_NEAR(result[2], 11, 1e-14);
    CHECK_OK(datamunge_stats_gam_predict(&design, DATAMUNGE_STATS_GLM_GAUSSIAN, beta,
        &query, 1, NULL, 0, NULL, 0, out));
    CHECK_NEAR(result[0], 7, 1e-14);
    CHECK_NEAR(result[1], 9, 1e-14);
    double covariance[16] = {0};
    covariance[5] = 4;
    CHECK_OK(datamunge_stats_gam_smooth_se(&design, 0, datamunge_cmat_f64_of(covariance, 4, 4), query, out));
    CHECK_NEAR(result[0], 3, 1e-14);
    CHECK_NEAR(result[1], 1, 1e-14);
    CHECK_NEAR(result[2], 1, 1e-14);

    datamunge_plot_RPlot* plot = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&plot));
    if (plot) {
      datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
      CHECK_OK(datamunge_stats_gam_plot_smooth(&builder, &design, 0, beta, 9));
      datamunge_plot_PlotView view;
      datamunge_plot_RPlot_view(plot, &view);
      CHECK(view.n_series == 1 && view.n_ablines == 1);
      CHECK(view.x_label.size == 11 && memcmp(view.x_label.data, "Predictor 1", 11) == 0);
    }
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_GAMDesign_clear(&design);
  datamunge_stats_GAMGroups_clear(&groups);
}

/** @brief Checks the ridge fit, EDF and covariance against closed-form values. */
static void gaussian_ridge(void) {
  const double x[] = {1, 1, 1, 1, 0, -1};
  const double y[] = {3, 0, 2, 0, 1};
  const double penalty[] = {0, 0, 0, 0, 2, 0};
  const datamunge_cmat_f64 design = {x + 2, 3, 2, -1, 3};
  const datamunge_cmat_f64 regularizer = {penalty, 2, 2, 3, 1};
  const datamunge_cvec_f64 response = {y + 4, 3, -2};
  datamunge_stats_GAMFit fit = {0};

  CHECK_OK(datamunge_stats_gam_fit_design(design, regularizer, response,
      DATAMUNGE_STATS_GLM_GAUSSIAN, 25, 1e-8, &fit));
  CHECK(fit.observations == 3 && fit.columns == 2);
  if (fit.coefficients && fit.fitted && fit.covariance) {
    CHECK(fit.converged && fit.iterations == 2);
    CHECK_NEAR(fit.coefficients[0], 2, 1e-14);
    CHECK_NEAR(fit.coefficients[1], .5, 1e-14);
    CHECK_NEAR(fit.edf[0], 1, 1e-14);
    CHECK_NEAR(fit.edf[1], .5, 1e-14);
    CHECK_NEAR(fit.eta[0], 1.5, 1e-14);
    CHECK_NEAR(fit.eta[1], 2, 1e-14);
    CHECK_NEAR(fit.fitted[2], 2.5, 1e-14);
    CHECK_NEAR(fit.deviance, .5, 1e-14);
    CHECK_NEAR(fit.dispersion, 1. / 3, 1e-14);
    CHECK_NEAR(fit.covariance[0], 1. / 9, 1e-14);
    CHECK_NEAR(fit.covariance[1], 0, 1e-14);
    CHECK_NEAR(fit.covariance[2], 0, 1e-14);
    CHECK_NEAR(fit.covariance[3], 1. / 12, 1e-14);

    double work[3], dev[5] = {0, 11, 0, 11, 0};
    datamunge_vec_f64 working = datamunge_vec_f64_of(work, 3);
    datamunge_vec_f64 deviance = {dev + 4, 3, -2};
    CHECK_OK(datamunge_stats_gam_residuals(DATAMUNGE_STATS_GLM_GAUSSIAN, response,
        datamunge_cvec_f64_of(fit.fitted, 3), &working, &deviance));
    for (size_t i = 0; i < 3; ++i) {
      CHECK_NEAR(work[i], -.5 + .5 * (double)i, 1e-14);
      CHECK_NEAR(dev[4 - 2 * i], work[i], 1e-14);
    }
    CHECK(dev[1] == 11 && dev[3] == 11);
  }
  datamunge_stats_GAMFit_clear(&fit);
  datamunge_stats_GAMFit_clear(&fit);
  CHECK(!fit.coefficients && !fit.edf && !fit.eta && !fit.fitted && !fit.covariance && !fit.columns);
}

/** @brief Exercises all non-Gaussian family links using intercept-only fits. */
static void intercept_fit(int family, const double* y, double mean, double intercept) {
  const double unit[] = {1, 1, 1, 1}, zero = 0;
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 4);
  datamunge_stats_GAMFit fit = {0};
  double start = 0;

  CHECK_OK(datamunge_stats_gam_initial_intercept(response, family, &start));
  CHECK_NEAR(start, intercept, 1e-14);
  CHECK_OK(datamunge_stats_gam_fit_design(datamunge_cmat_f64_of(unit, 4, 1),
      datamunge_cmat_f64_of(&zero, 1, 1), response, family, 25, 1e-8, &fit));
  if (fit.coefficients && fit.fitted) {
    CHECK(fit.converged && fit.iterations == 1);
    CHECK_NEAR(fit.coefficients[0], intercept, 1e-14);
    for (size_t i = 0; i < 4; ++i) CHECK_NEAR(fit.fitted[i], mean, 1e-14);
    CHECK_NEAR(fit.edf[0], 1, 1e-14);
    CHECK_NEAR(fit.dispersion, family == DATAMUNGE_STATS_GLM_GAMMA ? 1. / 3 : 1, 1e-14);
  }
  datamunge_stats_GAMFit_clear(&fit);
}

/** @brief Checks invalid family, invalid outcomes, bad dimensions and rank deficiency. */
static void invalid_fit(void) {
  const double x[] = {1, 0, 1, 0, 1, 0, 1, 0}, y[] = {1, 1, 1, 1}, zero[] = {0, 0, 0, 0};
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 4);
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(x, 4, 2);
  const datamunge_cmat_f64 penalty = datamunge_cmat_f64_of(zero, 2, 2);
  double intercept;
  datamunge_stats_GAMFit fit = {0};

  CHECK_STATUS(datamunge_stats_gam_initial_intercept(response, -1, &intercept), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GAM: unknown family");
  CHECK_STATUS(datamunge_stats_gam_initial_intercept(response, DATAMUNGE_STATS_GLM_BINOMIAL, &intercept),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GAM: response mean lies on the family boundary");
  CHECK_STATUS(datamunge_stats_gam_fit_design(design, penalty, response, DATAMUNGE_STATS_GLM_GAUSSIAN, 0, 1e-8, &fit),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_gam_fit_design(design, penalty, response, DATAMUNGE_STATS_GLM_GAUSSIAN, 25, 1e-8, &fit),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "GAM: unidentifiable or nonfinite design");
  CHECK(!fit.coefficients && !fit.eta && !fit.columns);
  CHECK_STATUS(datamunge_stats_gam_residuals(DATAMUNGE_STATS_GLM_GAUSSIAN, response,
      datamunge_cvec_f64_of(zero, 3), NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  prepared_design();
  predict_and_plot();
  gaussian_ridge();
  intercept_fit(DATAMUNGE_STATS_GLM_POISSON, (const double[]){1, 2, 2, 3}, 2, log(2));
  intercept_fit(DATAMUNGE_STATS_GLM_BINOMIAL, (const double[]){1, 0, 0, 0}, .25, log(1. / 3));
  intercept_fit(DATAMUNGE_STATS_GLM_GAMMA, (const double[]){1, 1, 3, 3}, 2, .5);
  invalid_fit();
  return check_finish();
}
