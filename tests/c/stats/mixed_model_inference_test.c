/** @file mixed_model_inference_test.c
 *  @brief C tests for datamunge/stats/mixed_model_inference.h. */
#include "../check.h"

#include <datamunge/stats/mixed_model_inference.h>
#include <datamunge/stats/variance_components.h>

#include <math.h>

int main(void) {
  /* Intercept-only model without random effects: the F test is the squared one-sample t test. */
  {
    const double y[6] = {1.2, 0.4, 2.2, 1.9, 0.7, 1.6};
    const double ones[6] = {1, 1, 1, 1, 1, 1};
    const double c[1] = {1};
    datamunge_stats_MixedModelFitView view;
    datamunge_stats_MixedModelContrastTest t;
    double mean = 0, ss = 0;
    for (int i = 0; i < 6; ++i) mean += y[i] / 6;
    for (int i = 0; i < 6; ++i) ss += (y[i] - mean) * (y[i] - mean);
    /* The REML fit of this model: the mean and the sample variance. */
    view.coefficients = &mean;
    view.coefficient_count = 1;
    view.fitted_count = 6;
    view.variances = NULL;
    view.variance_count = 0;
    view.effect_sizes = NULL;
    view.effect_count = 0;
    view.residual_variance = ss / 5;
    view.status = DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED;
    view.reml = 1;
    CHECK_OK(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(ones, 6, 1), y, 6, NULL, 0,
                                                       datamunge_cmat_f64_of(c, 1, 1),
                                                       DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE, NULL, 0, &t));
    CHECK(t.numerator_df == 1 && t.denominator_df == 5 && t.scale == 1 && t.p == 1);
    CHECK_NEAR(t.statistic, 6 * mean * mean / (ss / 5), 1e-9);
    CHECK_NEAR(t.covariance[0], ss / 5 / 6, 1e-12);
    CHECK(t.p_value > 0 && t.p_value < 0.01);
    datamunge_stats_MixedModelContrastTest_free(&t);
    CHECK(t.covariance == NULL);
    datamunge_stats_MixedModelContrastTest_free(NULL);
    /* Testing the true mean gives F = 0 and p = 1. */
    {
      const double nv[1] = {mean};
      CHECK_OK(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(ones, 6, 1), y, 6, NULL, 0,
                                                         datamunge_cmat_f64_of(c, 1, 1),
                                                         DATAMUNGE_STATS_MIXED_MODEL_DF_KENWARD_ROGER, nv, 1, &t));
      CHECK_NEAR(t.statistic, 0, 1e-20);
      CHECK_NEAR(t.p_value, 1, 1e-12);
      datamunge_stats_MixedModelContrastTest_free(&t);
    }
    /* Errors. */
    {
      const double zero[1] = {0};
      CHECK_STATUS(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(ones, 6, 1), y, 6, NULL, 0,
                                                             datamunge_cmat_f64_of(zero, 1, 1),
                                                             DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE, NULL, 0, &t),
                   DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "mixed-model inference: zero contrast row");
      CHECK_STATUS(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(ones, 6, 1), y, 5, NULL, 0,
                                                             datamunge_cmat_f64_of(c, 1, 1),
                                                             DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE, NULL, 0, &t),
                   DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "mixed-model inference: invalid training data, contrast, or REML fit");
      CHECK_STATUS(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(ones, 6, 1), y, 6, NULL, 0,
                                                             datamunge_cmat_f64_of(c, 1, 1), 9, NULL, 0, &t),
                   DATAMUNGE_INVALID_ARGUMENT);
      view.reml = 0;
      CHECK_STATUS(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(ones, 6, 1), y, 6, NULL, 0,
                                                             datamunge_cmat_f64_of(c, 1, 1),
                                                             DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE, NULL, 0, &t),
                   DATAMUNGE_INVALID_ARGUMENT);
    }
  }

  /* Random intercepts: both approximations give finite results with df in (0, n - p]. */
  {
    double y[24], z[24 * 4];
    const double c[2] = {0, 1};
    datamunge_stats_VarianceComponentsOptions o = datamunge_stats_VarianceComponentsOptions_default();
    datamunge_stats_VarianceComponentsFit fit;
    datamunge_stats_MixedModelFitView view;
    datamunge_stats_MixedModelContrastTest s, k;
    datamunge_cmat_f64 zv;
    const double shift[4] = {-1.5, 0.3, 1.1, -0.2};
    {
      double design[48];
      for (int i = 0; i < 24; ++i) {
        const int g = i % 4;
        design[2 * i] = 1;
        design[2 * i + 1] = (i * 7 % 11) / 5.0;
        for (int j = 0; j < 4; ++j) z[i * 4 + j] = j == g;
        y[i] = 1 + 0.5 * design[2 * i + 1] + shift[g] + ((i * 13 % 7) - 3) * 0.15;
      }
      zv = datamunge_cmat_f64_of(z, 24, 4);
      CHECK_OK(datamunge_stats_fit_variance_components(datamunge_cmat_f64_of(design, 24, 2), y, 24, &zv, 1, &o, &fit));
      view = datamunge_stats_MixedModelFitView_of(&fit);
      CHECK_OK(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(design, 24, 2), y, 24, &zv, 1,
                                                         datamunge_cmat_f64_of(c, 1, 2),
                                                         DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE, NULL, 0, &s));
      CHECK_OK(datamunge_stats_mixed_model_contrast_test(&view, datamunge_cmat_f64_of(design, 24, 2), y, 24, &zv, 1,
                                                         datamunge_cmat_f64_of(c, 1, 2),
                                                         DATAMUNGE_STATS_MIXED_MODEL_DF_KENWARD_ROGER, NULL, 0, &k));
      CHECK(s.denominator_df > 0 && s.denominator_df <= 22 && s.scale == 1);
      CHECK(k.denominator_df > 0 && k.scale > 0);
      CHECK(s.statistic > 0 && s.p_value >= 0 && s.p_value <= 1 && k.p_value >= 0 && k.p_value <= 1);
      CHECK(s.covariance[1] == s.covariance[2] && k.covariance[1] == k.covariance[2]);
      /* Kenward-Roger only inflates the covariance. */
      CHECK(k.covariance[3] >= s.covariance[3]);
      datamunge_stats_MixedModelContrastTest_free(&s);
      datamunge_stats_MixedModelContrastTest_free(&k);
      datamunge_stats_VarianceComponentsFit_clear(&fit);
    }
  }
  return check_finish();
}
