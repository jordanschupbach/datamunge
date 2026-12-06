/** @file glm_plots_test.c
 *  @brief Native checks for GLM residual diagnostics and editable figures.
 */
#include <datamunge/stats/glm_plots.h>
#include <datamunge/stats/ordinal_regression.h>
#include <fenv.h>
#include <math.h>
#include <string.h>
#include "../check.h"

/** @brief Checks equality of a plot label and a C string. */
static bool text_is(datamunge_text text, const char* expected) {
  return text.size == strlen(expected) && memcmp(text.data, expected, text.size) == 0;
}

/** @brief Simulates a monotone shift in magnitude, with an optional injected error. */
static datamunge_status simulate(void* context, size_t simulation, double* out, size_t count) {
  if (context && simulation == 3)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "simulation failed");
  for (size_t i = 0; i < count; ++i) out[i] = -(double)(simulation + i);
  return DATAMUNGE_OK;
}

/** @brief Checks bin construction on strided data and the native scatter panel. */
static void binned_residuals(void) {
  const double fitted[] = {.4, 0, .2, 0, .2, 0, .8, 0, .5};
  const double observed[] = {1, 0, 1, 1, 0};
  const datamunge_cvec_f64 f = {fitted, 5, 2}, y = datamunge_cvec_f64_of(observed, 5);
  datamunge_stats_BinnedResiduals b = {0};
  CHECK_OK(datamunge_stats_binned_residuals(f, y, 2, (datamunge_cvec_f64){0}, &b));
  CHECK(b.count == 2 && b.size[0] == 2 && b.size[1] == 3);
  CHECK_NEAR(b.fitted[0], .2, 1e-14);
  CHECK_NEAR(b.residual[0], .3, 1e-14);
  CHECK_NEAR(b.bound[0], sqrt(.32), 1e-14);
  CHECK_NEAR(b.fitted[1], 1.7 / 3, 1e-14);
  CHECK_STATUS(datamunge_stats_binned_residuals(f, y, 6, (datamunge_cvec_f64){0}, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(b.count == 2);

  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_binned_residuals(&plot, b.fitted, b.residual, b.bound, b.count));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Binned residuals"));
  CHECK(text_is(display.subtitle, "2 bins; 100% inside ±2 SE (about 95% expected)"));
  CHECK(display.n_series == 3 && display.n_ablines == 1);
  datamunge_plot_RPlot_free(scene);
  datamunge_stats_BinnedResiduals_clear(&b);
  CHECK(b.count == 0 && b.bound == NULL);
}

/** @brief Checks continuous and discrete CDFs and seeded residual quantiles. */
static void quantile_residuals(void) {
  const double a[] = {0, .25, .5, 1}, b[] = {0, .75, .5, 1};
  double out[4], repeat[4];
  CHECK_OK(datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64_of(a, 4), datamunge_cvec_f64_of(b, 4), 12, out));
  CHECK_OK(datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64_of(a + 1, 1),
      datamunge_cvec_f64_of(b + 1, 1), 12, repeat));
  CHECK(out[0] == -8 && out[1] == repeat[0] && out[2] == 0 && out[3] == 8);
  CHECK_STATUS(datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64_of(b, 4),
      datamunge_cvec_f64_of(a, 4), 12, repeat), DATAMUNGE_INVALID_ARGUMENT);

  const double fitted[] = {3, 4, 5, 6}, observed[] = {1, 4, 5, 10}, weight[] = {1, 1, 1, 1};
  const datamunge_stats_GLMResidualData model = {datamunge_cvec_f64_of(fitted, 4),
      datamunge_cvec_f64_of(observed, 4), datamunge_cvec_f64_of(weight, 4), DATAMUNGE_STATS_GLM_GAUSSIAN, 4};
  CHECK_OK(datamunge_stats_glm_quantile_residuals(&model, 12, out));
  CHECK_NEAR(out[0], -1, 1e-12);
  CHECK_NEAR(out[3], 2, 1e-12);
}

/** @brief Checks callback failures, sorted ties and pointwise quantiles. */
static void half_normal(void) {
  const double residuals[] = {2, -.5, -.5, 1};
  datamunge_stats_HalfNormalEnvelope e = {0};
  CHECK_OK(datamunge_stats_half_normal_envelope(residuals, 4, simulate, NULL, 19, .8, &e));
  CHECK(e.count == 4 && e.order[0] == 1 && e.order[1] == 2 && e.order[3] == 0);
  CHECK_NEAR(e.lower[0], 1.8, 1e-14);
  CHECK_NEAR(e.median[3], 12, 1e-14);
  CHECK_NEAR(e.upper[3], 19.2, 1e-14);
  CHECK_STATUS(datamunge_stats_half_normal_envelope(residuals, 4, simulate, &e, 19, .8, &e), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "simulation failed");
  CHECK(e.count == 4);

  const datamunge_stats_HalfNormalEnvelopeView input = {e.quantile, e.observed, e.lower, e.median, e.upper, e.order,
      e.count, e.level};
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_half_normal(&plot, &input, NULL, 0));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Half-normal plot"));
  CHECK(text_is(display.subtitle, "80% simulated envelope; 4 of 4 points outside"));
  datamunge_plot_RPlot_free(scene);
  datamunge_stats_HalfNormalEnvelope_clear(&e);
  CHECK(e.count == 0 && e.median == NULL);
}

/** @brief Returns the same three-point count law for each observation. */
static datamunge_status count_probability(void* context, size_t observation, size_t count, double* out) {
  (void)context;
  (void)observation;
  *out = count == 1 ? .5 : .25;
  return DATAMUNGE_OK;
}

/** @brief Checks expected frequencies and the native hanging-bar geometry. */
static void count_diagnostics(void) {
  const size_t counts[] = {0, 1, 1, 2};
  datamunge_stats_Rootogram r = {0};
  CHECK_OK(datamunge_stats_rootogram(counts, 4, count_probability, NULL, 0, &r));
  CHECK(r.size == 3 && r.count[2] == 2 && r.observed[1] == 2 && r.expected[1] == 2);
  const datamunge_stats_RootogramView input = {r.count, r.observed, r.expected, r.size, {"Count fit", 9}};
  double lower, upper;
  CHECK_OK(datamunge_stats_rootogram_limits(&input, 1, &lower, &upper));
  CHECK_NEAR(lower, -.05 * sqrt(2), 1e-14);
  CHECK_NEAR(upper, 1.05 * sqrt(2), 1e-14);
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_rootogram(&plot, &input));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Count fit"));
  CHECK(display.n_series >= 3 && display.n_ablines == 1);
  datamunge_plot_RPlot_free(scene);
  datamunge_stats_Rootogram_clear(&r);
  CHECK(r.count == NULL && r.size == 0);
  double p;
  const datamunge_stats_NB2Probability poisson = datamunge_stats_glm_nb2_parameters(0);
  CHECK_OK(datamunge_stats_glm_nb2_probability(0, 1, poisson, &p));
  CHECK_NEAR(p, exp(-1), 1e-14);
  CHECK_OK(datamunge_stats_glm_zero_augmented_probability(0, 1, poisson, .25, true, &p));
  CHECK(p == .25);
  CHECK_OK(datamunge_stats_glm_zero_augmented_probability(0, 1, poisson, .25, false, &p));
  CHECK_NEAR(p, .25 + .75 * exp(-1), 1e-14);
  const datamunge_stats_NB2Probability prepared = datamunge_stats_glm_nb2_parameters(.7);
  const int rounding = fegetround();
  if (rounding >= 0 && fesetround(FE_UPWARD) == 0) {
    double fresh;
    CHECK_OK(datamunge_stats_glm_nb2_probability(4, 1.5, prepared, &p));
    CHECK_OK(datamunge_stats_glm_nb2_probability(4, 1.5, datamunge_stats_glm_nb2_parameters(.7), &fresh));
    CHECK(p == fresh && fegetround() == FE_UPWARD);
    CHECK(fesetround(rounding) == 0);
  }
}

/** @brief Checks numeric-setting aggregation and the rectangular probability surface. */
static void probability_panels(void) {
  const double x[] = {0, 2}, y[] = {0, 1, 3}, response[] = {0, 1};
  double axis[3];
  CHECK_OK(datamunge_stats_glm_probability_axis(datamunge_cvec_f64_of(x, 2), true, 3, axis));
  CHECK_NEAR(axis[0], -.1, 1e-14);
  CHECK_NEAR(axis[1], 1, 1e-14);
  CHECK_NEAR(axis[2], 2.1, 1e-14);
  const size_t groups[] = {0, 1, 0, 1, 2, 3, 4, 5};
  const double probability[] = {.1, .7, .3, .9, .3, .4, .6, 1};
  const double lo[] = {0, .6, .2, .8}, hi[] = {.2, .8, .4, 1};
  datamunge_stats_GLMPredictionRows pred = {groups, probability, lo, hi, 4};
  const datamunge_stats_GLMObservedPoints obs = {x, y, response, 2};

  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_logistic_curve(&plot, x, 2, &pred, &obs, .95, datamunge_text_of("distance")));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Fitted probability") && text_is(display.x_label, "distance"));
  CHECK(display.n_series == 4);
  if (display.n_series == 4) {
    CHECK_NEAR(display.series[1].y[0], .2, 1e-14);
    CHECK_NEAR(display.series[1].y[1], .8, 1e-14);
  }
  datamunge_plot_RPlot_free(scene);

  pred.count = 8;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_logistic_surface(&plot, x, 2, y, 3, &pred, &obs,
      datamunge_text_of("longitude"), datamunge_text_of("latitude")));
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Fitted probability surface") && text_is(display.y_label, "latitude"));
  CHECK(display.n_series > 4);
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks native odds and mean–variance calculations and panels. */
static void model_comparisons(void) {
  const double beta[] = {0, 1}, cov[] = {1, 0, 0, .25};
  const datamunge_text names[] = {{"x", 1}, {"z", 1}};
  datamunge_stats_CoefficientEstimateView terms[2];
  CHECK_OK(datamunge_stats_glm_wald_terms(names, datamunge_cvec_f64_of(beta, 2), datamunge_cmat_f64_of(cov, 2, 2),
      .95, terms));
  CHECK_NEAR(terms[1].lower, .0200180077299729, 1e-13);
  CHECK_NEAR(terms[1].upper, 1.979981992270027, 1e-13);
  terms[1].upper = INFINITY;
  const datamunge_stats_CoefficientSetView model = {{"Model A", 7}, terms, 2};
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_odds_ratios(&plot, &model, 1, datamunge_text_of("Ratio")));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Odds ratios") && text_is(display.x_label, "Ratio"));
  CHECK(text_is(display.subtitle, "values beyond 1e-10 or 1e10 are cut at the axis edge"));
  datamunge_plot_RPlot_free(scene);

  const double fitted[] = {2, 20, 20, 2}, observed[] = {1, 10, 30, 3};
  double mean[2], variance[2];
  size_t sizes[2];
  CHECK_OK(datamunge_stats_mean_variance(datamunge_cvec_f64_of(observed, 4), datamunge_cvec_f64_of(fitted, 4),
      2, mean, variance, sizes));
  CHECK(mean[0] == 2 && mean[1] == 20 && sizes[0] == 2 && variance[0] == 1 && variance[1] == 100);
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_mean_variance(&plot, datamunge_cvec_f64_of(mean, 2), datamunge_cvec_f64_of(variance, 2),
      NULL, 0));
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Mean–variance relationship"));
  CHECK(text_is(display.subtitle, "2 groups of similar fitted mean"));
  datamunge_plot_RPlot_free(scene);

  const datamunge_cvec_f64 paths[] = {datamunge_cvec_f64_of(beta, 2), datamunge_cvec_f64_of(fitted, 2)};
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_glm_iterations(&plot, datamunge_cvec_f64_of(beta, 2), paths, names, 2,
      datamunge_cvec_f64_of(beta, 2), datamunge_text_of("Target"), 1, true, false));
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Coefficients by iteration"));
  CHECK(text_is(display.subtitle, "1 iterations; converged: yes; boundary: no"));
  CHECK(display.n_series == 4 && display.n_ablines == 2);
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks design sweeps, native ordinal probabilities and the binary-split fit. */
static void ordinal_panels(void) {
  const double data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const int64_t labels[] = {-10, -10, 3, -10, -10, 3, 3, -10, 3, 3};
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(data, 10, 1);
  const double paired[] = {0, 2, 4, 1, 5, 7};
  double swept[6], axis[3];
  CHECK_OK(datamunge_stats_glm_sweep_design(datamunge_cmat_f64_of(paired, 3, 2), 0,
      datamunge_mat_f64_of(swept, 3, 2), axis));
  CHECK(axis[0] == 0 && axis[1] == 2.5 && axis[2] == 5);
  CHECK(swept[3] == 10.0 / 3 && swept[4] == 5 && swept[5] == 10.0 / 3);

  datamunge_stats_OrdinalRegressionResult fit = {0};
  CHECK_OK(datamunge_stats_ordinal_regression(design, labels, 10, NULL, &fit));
  if (fit.level_count != 2 || !fit.covariance) {
    datamunge_stats_OrdinalRegressionResult_clear(&fit);
    CHECK(false);
    return;
  }
  const datamunge_stats_OrdinalPlotFit model = {datamunge_cvec_f64_of(fit.cutpoints, 1),
      datamunge_cvec_f64_of(fit.coefficients, 1), 2, datamunge_cmat_f64_of(fit.covariance, 2, 2)};
  const datamunge_text names[] = {{"low", 3}, {"high", 4}};
  datamunge_plot_RPlot *first = NULL, *second = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&first));
  CHECK_OK(datamunge_plot_RPlot_create(&second));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(first), b = datamunge_plot_RPlot_builder(second);
  CHECK_OK(datamunge_stats_plot_ordinal_probabilities(&a, &b, design, 0, &model, names, 2, datamunge_text_of("age")));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(first, &display);
  CHECK(text_is(display.title, "Cumulative probabilities") && display.n_series == 1 && display.n_ablines == 2);
  datamunge_plot_RPlot_view(second, &display);
  CHECK(text_is(display.title, "Category probabilities") && display.n_series == 2);
  datamunge_plot_RPlot_free(first);
  datamunge_plot_RPlot_free(second);

  datamunge_stats_ThresholdSlopes table = {0};
  CHECK_OK(datamunge_stats_threshold_slopes(design, labels, 10, &model, (datamunge_cvec_f64){0}, .95, &table));
  CHECK(table.splits == 1 && table.coefficients == 1);
  if (table.splits == 1 && table.coefficients == 1) {
    CHECK_NEAR(table.estimate[0], table.pooled[0], 1e-6);
    CHECK_NEAR(table.lower[0], table.pooled_lower[0], 1e-5);
    const datamunge_text split = {"> low", 5};
    const datamunge_stats_ThresholdSlopePanel panel = {{"age", 3}, &split,
        datamunge_cvec_f64_of(table.estimate, 1), datamunge_cvec_f64_of(table.lower, 1),
        datamunge_cvec_f64_of(table.upper, 1), table.pooled[0], table.pooled_lower[0], table.pooled_upper[0]};
    first = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&first));
    a = datamunge_plot_RPlot_builder(first);
    CHECK_OK(datamunge_stats_plot_threshold_slope(&a, &panel));
    datamunge_plot_RPlot_view(first, &display);
    CHECK(text_is(display.title, "age") && display.n_series == 3 && display.n_ablines == 1);
    datamunge_plot_RPlot_free(first);
  }
  const double bad[] = {2, 2, 1, 1, 0, 1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_threshold_slopes(design, labels, 10, &model, datamunge_cvec_f64_of(bad, 10), .95,
      &table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "threshold_slopes: weights must be positive");
  CHECK(table.splits == 1);
  datamunge_stats_ThresholdSlopes_clear(&table);
  CHECK(table.estimate == NULL && table.splits == 0);
  datamunge_stats_OrdinalRegressionResult_clear(&fit);
}

/** @brief Checks both C decision maps and label matching for labels containing NUL. */
static void decision_regions(void) {
  const double data[] = {0, 0, 1, 0, 0, 1, 2, 2, 3, 2, 2, 3};
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(data, 6, 2);
  const datamunge_stats_GLMRegionView region = {design, 0, 1, {"a", 1}, {"b", 1}, 9};
  const datamunge_text names[] = {{"A\0part", 6}, {"B", 1}};
  const size_t classes[] = {0, 0, 0, 1, 1, 1};
  const int64_t class_labels[] = {1, 2};
  const double slopes[] = {2, -1};
  const datamunge_stats_MultinomialPlotFit model = {class_labels, 2, 1, datamunge_cmat_f64_of(slopes, 1, 2)};
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_multinomial_regions(&plot, &region, &model, classes, 6, names, 2));
  datamunge_plot_PlotView display;
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Decision regions") && display.n_series > 4);
  datamunge_plot_RPlot_free(scene);

  datamunge_text labels[] = {names[0], names[0], names[0], names[1], names[1], names[1]};
  datamunge_stats_RegularizedDiscriminantFit fit = {0};
  CHECK_OK(datamunge_stats_fit_regularized_discriminant(design, labels, 6, NULL, &fit));
  scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_discriminant_regions(&plot, &region, &fit, labels, 6));
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Discriminant regions") && display.n_series > 8);
  labels[0] = datamunge_text_of("A");
  CHECK_STATUS(datamunge_stats_plot_discriminant_regions(&plot, &region, &fit, labels, 6), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_discriminant_regions: unknown label A");
  datamunge_plot_RPlot_free(scene);
  datamunge_stats_RegularizedDiscriminantFit_clear(&fit);
}

/** @brief Profiles a quadratic centered at two, optionally failing at the first grid point. */
static datamunge_status trace_quadratic(void* context, double x, double* out) {
  size_t* visits = context;
  if (visits && x == -1 && ++*visits == 2)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "profile callback failed");
  const double d = x - 2;
  *out = -.5 * d * d;
  return DATAMUNGE_OK;
}

/** @brief Checks asymmetric bounds, native plot data, and cleanup of an interrupted trace. */
static void likelihood_plots(void) {
  const size_t n = 21;
  datamunge_stats_LikelihoodPlotSummary summary;
  double* trace = NULL;
  CHECK_OK(datamunge_stats_likelihood_profile(2, 1, trace_quadratic, NULL, .95, n, 3, -1, 3,
                                            &summary, &trace));
  CHECK(trace != NULL);
  if (!trace) return;
  CHECK_NEAR(summary.lower, .040036, 1e-6);
  CHECK_NEAR(summary.upper, 3, 0);
  CHECK_NEAR(summary.wald_upper, 3.959964, 1e-6);
  CHECK_NEAR(trace[0], -1, 0);
  CHECK_NEAR(trace[n - 1], 3, 0);
  CHECK_NEAR(trace[n], -4.5, 0);
  CHECK_NEAR(trace[2 * n - 1], -.5, 0);
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_likelihood_profile(&plot, datamunge_text_of("exposure"), &summary,
                                                  datamunge_cvec_f64_of(trace, n),
                                                  datamunge_cvec_f64_of(trace + n, n)));
  datamunge_plot_PlotView display = {0};
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.title, "Profile likelihood") && text_is(display.x_label, "exposure"));
  CHECK(display.n_series == 2 && display.n_ablines == 5);
  datamunge_plot_RPlot_free(scene);
  datamunge_free(trace);

  trace = NULL;
  size_t visits = 0;
  CHECK_STATUS(datamunge_stats_likelihood_profile(2, 1, trace_quadratic, &visits, .95, n, 3, -1, 3,
                                                &summary, &trace), DATAMUNGE_DOMAIN_ERROR);
  CHECK(trace == NULL);
  CHECK_STR(datamunge_last_error(), "profile callback failed");
}

/** @brief Checks finite profile filtering, the interpolated limit and the open search bound. */
static void tweedie_panel(void) {
  const datamunge_stats_TweedieProfilePoint profile[] = {
    {1.1, 1, -4}, {1.2, 1, -INFINITY}, {1.4, 1, 0}, {1.7, 1, -1}
  };
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_tweedie_profile(&plot, 1.4, profile, 4, .95));
  datamunge_plot_PlotView display = {0};
  datamunge_plot_RPlot_view(scene, &display);
  CHECK(text_is(display.subtitle, "estimated power 1.400; 95% interval [1.256, search bound]"));
  CHECK(display.n_series == 2 && display.n_ablines == 3);
  if (display.n_series != 0) {
    CHECK(display.series[0].nx == 3);
    CHECK_NEAR(display.series[0].x[1], 1.4, 0);
  }
  CHECK_STATUS(datamunge_stats_plot_tweedie_profile(&plot, 1.4, profile, 3, .95), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_tweedie_profile: need at least three finite profile points");
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks the working correlation and the covariance diagonal comparison. */
static void gee_panels(void) {
  const double model[] = {4, 0, 0, 1}, sandwich[] = {9, 0, 0, 4};
  const datamunge_text names[] = {datamunge_text_of("intercept"), datamunge_text_of("dose")};
  datamunge_plot_RPlot* heatmap = NULL;
  datamunge_plot_RPlot* errors = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&heatmap));
  CHECK_OK(datamunge_plot_RPlot_create(&errors));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(heatmap);
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(errors);
  CHECK_OK(datamunge_stats_plot_gee_correlation(&a, &b, DATAMUNGE_STATS_GEE_AR1, .4, 4,
      datamunge_cmat_f64_of(model, 2, 2), datamunge_cmat_f64_of(sandwich, 2, 2), names, 2));
  datamunge_plot_PlotView display = {0};
  datamunge_plot_RPlot_view(heatmap, &display);
  CHECK(text_is(display.subtitle, "AR(1), parameter 0.400"));
  bool lag_found = false;
  for (size_t i = 0; i < display.n_series; ++i)
    if (text_is(display.series[i].label, "0.06")) lag_found = true;
  CHECK(lag_found);
  datamunge_plot_RPlot_view(errors, &display);
  CHECK(display.n_series == 3 && display.n_ablines == 1);
  if (display.n_series != 0 && display.series[0].nx == 2 && display.series[0].ny == 2) {
    CHECK_NEAR(display.series[0].x[0], 2, 0);
    CHECK_NEAR(display.series[0].y[0], 3, 0);
    CHECK_NEAR(display.series[0].x[1], 1, 0);
    CHECK_NEAR(display.series[0].y[1], 2, 0);
  } else {
    CHECK(false);
  }
  CHECK_STATUS(datamunge_stats_plot_gee_correlation(&a, &b, DATAMUNGE_STATS_GEE_AR1, .4, 4,
      datamunge_cmat_f64_of(model, 2, 1), datamunge_cmat_f64_of(sandwich, 2, 2), names, 2),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(heatmap);
  datamunge_plot_RPlot_free(errors);
}

/** @brief Checks strided beta residuals and the three prediction and residual panels. */
static void beta_panels(void) {
  const double x[] = {1, -1, 1, 0, 1, 1}, z[] = {1, -.1, 1, 0, 1, .1};
  const double beta[] = {0, 1}, gamma[] = {2.3, .2};
  const double mu[] = {.3, .5, .7}, phi[] = {10, 10, 10}, y[] = {.4, 0, .51, 0, .65};
  const datamunge_cvec_f64 response = {y, 3, 2};
  const datamunge_stats_BetaPlotFit fit = {datamunge_cvec_f64_of(beta, 2), datamunge_cvec_f64_of(gamma, 2),
                                          datamunge_cvec_f64_of(mu, 3), datamunge_cvec_f64_of(phi, 3)};
  double residual[3];
  CHECK_OK(datamunge_stats_beta_weighted_residuals(fit.fitted_mean, fit.fitted_precision, response, residual));
  CHECK(residual[0] > 0 && residual[1] > 0 && residual[2] < 0);
  CHECK_STATUS(datamunge_stats_beta_weighted_residuals(fit.fitted_mean, fit.fitted_precision,
      datamunge_cvec_f64_of(y, 3), residual), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot *prediction = NULL, *errors = NULL, *qq = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&prediction));
  CHECK_OK(datamunge_plot_RPlot_create(&errors));
  CHECK_OK(datamunge_plot_RPlot_create(&qq));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(prediction);
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(errors);
  datamunge_plot_PlotBuilder c = datamunge_plot_RPlot_builder(qq);
  const datamunge_cvec_f64 fixed = datamunge_cvec_f64_of(z, 2);
  CHECK_OK(datamunge_stats_plot_beta_regression(&a, &b, &c, &fit, datamunge_cmat_f64_of(x, 3, 2),
      datamunge_cmat_f64_of(z, 3, 2), response, 1, datamunge_text_of("dose"), fixed));
  datamunge_plot_PlotView display = {0};
  datamunge_plot_RPlot_view(prediction, &display);
  CHECK(text_is(display.title, "Fitted mean") && text_is(display.x_label, "dose"));
  CHECK(display.n_series == 4);
  if (display.n_series == 4 && display.series[3].ny == 101) {
    CHECK_NEAR(display.series[3].y[50], .5, 0);
  } else {
    CHECK(false);
  }
  datamunge_plot_RPlot_view(errors, &display);
  CHECK(display.n_series == 1 && display.n_ablines == 3);
  datamunge_plot_RPlot_view(qq, &display);
  CHECK(text_is(display.title, "Normal QQ of weighted residuals"));
  datamunge_plot_RPlot_free(prediction);
  datamunge_plot_RPlot_free(errors);
  datamunge_plot_RPlot_free(qq);
}

/** @brief Checks ternary projection and model paths driven by the native predictor. */
static void dirichlet_panels(void) {
  double xy[2];
  CHECK_OK(datamunge_stats_ternary_xy(0, 0, 2, xy));
  CHECK_NEAR(xy[0], .5, 0);
  CHECK_NEAR(xy[1], sqrt(3.0) / 2, 1e-15);
  CHECK_STATUS(datamunge_stats_ternary_xy(0, 0, 0, xy), DATAMUNGE_INVALID_ARGUMENT);
  const double coef[] = {0, .1, -.1, 0, .8, -.4}, log_precision = 2;
  const double x[] = {1, -1, 1, 0, 1, 1}, z[] = {1, 1, 1};
  const double y[] = {.7, .2, .1, .4, .3, .3, .3, .5, .2};
  const datamunge_text parts[] = {{"A", 1}, {"B", 1}, {"C", 1}};
  const datamunge_stats_DirichletPlotFit fit = {
    datamunge_cmat_f64_of(coef, 2, 3), datamunge_cvec_f64_of(&log_precision, 1), 0
  };
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_dirichlet_paths(&plot, &fit, datamunge_cmat_f64_of(x, 3, 2),
      datamunge_cmat_f64_of(z, 3, 1), datamunge_cmat_f64_of(y, 3, 3), 1, parts, datamunge_text_of("dose")));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(text_is(view.title, "Fitted compositions"));
  CHECK(text_is(view.subtitle, "blue path: fitted mean as dose rises from -1 to 1"));
  CHECK(view.settings->hide_axes && view.settings->width == 640);
  CHECK(view.n_series == 24);
  if (view.n_series == 24 && view.series[17].nx == 101) {
    const double a = 1, b = exp(-.7), c = exp(.3);
    CHECK_NEAR(view.series[17].x[0], (b + .5 * c) / (a + b + c), 1e-14);
  } else {
    CHECK(false);
  }
  CHECK_STATUS(datamunge_stats_plot_dirichlet_paths(&plot, &fit, datamunge_cmat_f64_of(x, 3, 2),
      datamunge_cmat_f64_of(z, 2, 1), datamunge_cmat_f64_of(y, 3, 3), 1, parts, datamunge_text_of("dose")),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks deterministic C sampling and formula refits against an immutable source frame. */
static void glm_envelope(void) {
  const double y[] = {1, 2, 3, 4}, means[] = {2.5, 2.5, 2.5, 2.5};
  const double residuals[] = {-1.5, -.5, .5, 1.5};
  const size_t rows[] = {0, 1, 2, 3};
  const datamunge_text name = {"y", 1};
  const datamunge_dstruct_ColumnView column = {0, 4, y, NULL, NULL};
  const datamunge_stats_FormulaFrame frame = {4, 1, &name, &column, 0};
  datamunge_stats_Formula formula = {0};
  CHECK_OK(datamunge_stats_formula_parse(datamunge_text_of("y ~ 1"), &formula));
  const datamunge_stats_GLMResidualData model = {datamunge_cvec_f64_of(means, 4), datamunge_cvec_f64_of(y, 4),
      {0}, DATAMUNGE_STATS_GLM_GAUSSIAN, 1};
  datamunge_stats_GLMEnvelopeRefit refit = {&formula, &frame, NULL, NULL, NULL, rows};
  datamunge_stats_HalfNormalEnvelope first = {0}, again = {0};
  CHECK_OK(datamunge_stats_glm_refit_half_normal(&model, residuals, &refit, 19, .95, 42, NULL, NULL, &first));
  CHECK_OK(datamunge_stats_glm_refit_half_normal(&model, residuals, &refit, 19, .95, 42, NULL, NULL, &again));
  CHECK(first.count == 4 && again.count == 4);
  if (first.count == 4 && again.count == 4) {
    CHECK(memcmp(first.lower, again.lower, 4 * sizeof(double)) == 0);
    CHECK(memcmp(first.upper, again.upper, 4 * sizeof(double)) == 0);
    CHECK_NEAR(first.observed[0], .5, 0);
    CHECK_NEAR(first.observed[3], 1.5, 0);
  }
  CHECK_NEAR(y[0], 1, 0);
  CHECK_NEAR(y[3], 4, 0);
  datamunge_stats_HalfNormalEnvelope_clear(&first);
  datamunge_stats_HalfNormalEnvelope_clear(&again);
  const size_t invalid[] = {0, 1, 2, 4};
  refit.fitted_rows = invalid;
  CHECK_STATUS(datamunge_stats_glm_refit_half_normal(&model, residuals, &refit, 19, .95, 42, NULL, NULL, &first),
               DATAMUNGE_INVALID_ARGUMENT);
  refit.fitted_rows = rows;
  datamunge_stats_GLMResidualData sampled = model;
  sampled.family = DATAMUNGE_STATS_GLM_POISSON;
  CHECK_OK(datamunge_stats_glm_refit_half_normal(&sampled, residuals, &refit, 19, .95, 42, NULL, NULL, &first));
  datamunge_stats_HalfNormalEnvelope_clear(&first);
  sampled.family = DATAMUNGE_STATS_GLM_GAMMA;
  CHECK_OK(datamunge_stats_glm_refit_half_normal(&sampled, residuals, &refit, 19, .95, 42, NULL, NULL, &first));
  datamunge_stats_HalfNormalEnvelope_clear(&first);

  const double trials[] = {5, 5, 5, 5}, fractions[] = {.2, .4, .6, .8}, probabilities[] = {.5, .5, .5, .5};
  const datamunge_text names[] = {{"y", 1}, {"trial", 5}};
  const datamunge_dstruct_ColumnView binomial_columns[] = {{0, 4, y, NULL, NULL}, {0, 4, trials, NULL, NULL}};
  const datamunge_stats_FormulaFrame binomial_frame = {4, 2, names, binomial_columns, 0};
  sampled.family = DATAMUNGE_STATS_GLM_BINOMIAL;
  sampled.observed = datamunge_cvec_f64_of(fractions, 4);
  sampled.fitted = datamunge_cvec_f64_of(probabilities, 4);
  sampled.prior_weight = datamunge_cvec_f64_of(trials, 4);
  refit.frame = &binomial_frame;
  refit.trials = &names[1];
  CHECK_OK(datamunge_stats_glm_refit_half_normal(&sampled, residuals, &refit, 19, .95, 42, NULL, NULL, &first));
  datamunge_stats_HalfNormalEnvelope_clear(&first);
  datamunge_stats_Formula_free(&formula);
}

/** @brief Checks native formula-grid prediction and equal weighting of trained factor levels. */
static void formula_probability_panels(void) {
  const double x[] = {-1, 0, 1}, y[] = {1, -1, 0}, response[] = {0, 1, 1};
  const double nuisance[] = {2, 100, 6};
  const unsigned char valid[] = {1, 0, 1};
  const double coefficients[] = {0, 1, .2, .1, 1};
  const double inverse[] = {1,0,0,0,0, 0,1,0,0,0, 0,0,1,0,0, 0,0,0,1,0, 0,0,0,0,1};
  const size_t rows[] = {0, 1, 2};
  const datamunge_text names[] = {{"x", 1}, {"y", 1}, {"z", 1}, {"f", 1}};
  const datamunge_dstruct_ColumnView columns[] = {
    {0, 3, x, NULL, NULL}, {0, 3, y, NULL, NULL}, {0, 3, nuisance, NULL, valid}, {1, 3, NULL, NULL, NULL}
  };
  const datamunge_stats_FormulaFrame frame = {3, 4, names, columns, 0};
  const datamunge_text levels[] = {{"a", 1}, {"b", 1}};
  const datamunge_stats_ResolvedColumn predictors[] = {
    {.kind = DATAMUNGE_STATS_COLUMN_NUMERIC, .source_column = {"x", 1}},
    {.kind = DATAMUNGE_STATS_COLUMN_NUMERIC, .source_column = {"y", 1}},
    {.kind = DATAMUNGE_STATS_COLUMN_NUMERIC, .source_column = {"z", 1}},
    {.kind = DATAMUNGE_STATS_COLUMN_CATEGORICAL_DUMMY, .source_column = {"f", 1}, .level = {"b", 1}}
  };
  const datamunge_stats_CategoricalLevels factor = {{"f", 1}, levels, 2};
  const datamunge_stats_DesignInfo design = {.has_intercept = 1, .columns = predictors, .column_count = 4,
      .coefficient_count = 5, .categorical_levels = &factor, .categorical_count = 1};
  const datamunge_stats_GLMFormulaPlotFit fit = {&design, datamunge_cvec_f64_of(coefficients, 5),
      datamunge_cmat_f64_of(inverse, 5, 5), datamunge_cvec_f64_of(response, 3), rows, 1, 1,
      DATAMUNGE_STATS_GLM_BINOMIAL, DATAMUNGE_STATS_GLM_LOGIT};
  datamunge_plot_RPlot *curve = NULL, *surface = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&curve));
  CHECK_OK(datamunge_plot_RPlot_create(&surface));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(curve);
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(surface);
  CHECK_OK(datamunge_stats_plot_logistic_formula_curve(&a, &fit, &frame, names[0], .95));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(curve, &view);
  bool found = false;
  for (size_t i = 0; i < view.n_series; ++i) {
    const datamunge_plot_DataSeriesView* series = &view.series[i];
    if (series->nx == 101) {
      const double expected = .5 * (1 / (1 + exp(-.4)) + 1 / (1 + exp(-1.4)));
      CHECK_NEAR(series->y[50], expected, 1e-14);
      found = true;
    }
  }
  CHECK(found);
  CHECK_OK(datamunge_stats_plot_logistic_formula_surface(&b, &fit, &frame, names[0], names[1], 7));
  CHECK_STATUS(datamunge_stats_plot_logistic_formula_surface(&b, &fit, &frame, names[0], names[0], 7),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_logistic_surface: x and y must differ");
  CHECK_STATUS(datamunge_stats_plot_logistic_formula_curve(&a, &fit, &frame, names[3], .95),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_logistic_curve: f is categorical");
  datamunge_plot_RPlot_free(curve);
  datamunge_plot_RPlot_free(surface);
}

/** @brief Checks coefficient intervals and optional omission of the named intercept. */
static void interval_terms(void) {
  const datamunge_text names[] = {{"(Intercept)", 11}, {"dose", 4}};
  const double beta[] = {1, .3}, se[] = {.1, .2};
  const datamunge_cvec_f64 estimates = datamunge_cvec_f64_of(beta, 2);
  datamunge_stats_CoefficientEstimateView terms[2];
  size_t count = 0;
  CHECK_OK(datamunge_stats_glm_interval_terms(names, estimates, datamunge_cvec_f64_of(se, 2),
      DATAMUNGE_STATS_GLM_BINOMIAL, 20, .95, false, terms, &count));
  CHECK(count == 1 && text_is(terms[0].term, "dose"));
  CHECK_NEAR(terms[0].estimate, .3, 0);
  CHECK_NEAR(terms[0].lower, -.0919928, 1e-6);
  const datamunge_stats_ProfileLikelihoodInterval intervals[] = {
    {.lower = {.value = .4}, .upper = {.value = 1.2}},
    {.lower = {.value = -.2}, .upper = {.value = .5}}
  };
  CHECK_OK(datamunge_stats_firth_interval_terms(names, estimates, intervals, 2, true, terms, &count));
  CHECK(count == 2 && text_is(terms[0].term, "(Intercept)"));
  CHECK_NEAR(terms[1].upper, .5, 0);
  CHECK_STATUS(datamunge_stats_firth_interval_terms(names, estimates, NULL, 0, true, terms, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "coefficient_set: the Firth fit has no profile intervals");
}

int main(void) {
  binned_residuals();
  quantile_residuals();
  half_normal();
  count_diagnostics();
  probability_panels();
  model_comparisons();
  ordinal_panels();
  decision_regions();
  likelihood_plots();
  tweedie_panel();
  gee_panels();
  beta_panels();
  dirichlet_panels();
  glm_envelope();
  formula_probability_panels();
  interval_terms();
  return check_finish();
}
