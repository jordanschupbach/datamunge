/** @file heterogeneity_test.c
 *  @brief Native subgroup effects, strided unit views, and an HC1 projection. */
#include <datamunge/causal/heterogeneity.h>

#include "../check.h"
#include <string.h>

/** @brief Exercises first-appearance subgroup ordering and owned binary labels. */
static void check_groups(void) {
  const double y[] = {1, 5, 3, 7, 6, 2, 8, 4};
  char binary[] = {'z', '\0', 'a'};
  const datamunge_text labels[] = {
      {binary, 3}, {"", 0}, {binary, 3}, {"", 0},
      {"z", 1}, {"z", 1}, {"a", 1}, {"a", 1},
  };
  datamunge_causal_SubgroupEffect* result = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_causal_subgroup_effects(datamunge_cvec_f64_of(y, 8), labels, 8, .95, &result, &n));
  CHECK(result && n == 4);
  if (n == 4) {
    binary[0] = 'x';
    CHECK(result[0].group.size == 3 && memcmp(result[0].group.data, "z\0a", 3) == 0);
    CHECK(result[1].group.size == 0);
    CHECK(result[2].group.size == 1 && result[2].group.data[0] == 'z');
    CHECK(result[3].group.size == 1 && result[3].group.data[0] == 'a');
    CHECK(result[0].size == 2 && result[0].estimate == 2 && result[0].standard_error == 1);
    CHECK(result[1].estimate == 6 && result[2].estimate == 4 && result[3].estimate == 6);
    CHECK_NEAR(result[0].lower, 0.040036015459946, 1e-14);
  }
  datamunge_causal_SubgroupEffect_array_free(result, n);

  result = NULL;
  n = 123;
  CHECK_STATUS(datamunge_causal_subgroup_effects(datamunge_cvec_f64_of(y, 3), labels, 3, .95, &result, &n),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "subgroup_effects: each subgroup needs at least two units");
  CHECK(result == NULL && n == 123);
}

/** @brief Checks the projection against an independent two-column HC1 formula. */
static void check_projection(void) {
  const double x[] = {0, -99, 1, -99, 2, -99, 3, -99, 5, -99};
  const double y[] = {1, 3.5, 4.5, 7, 10};
  datamunge_cmat_f64 covariates = {x, 5, 1, 2, 1};
  datamunge_causal_LinearCate fit = {0};
  CHECK_OK(datamunge_causal_best_linear_projection(datamunge_cvec_f64_of(y, 5), covariates, .95, &fit));
  CHECK(fit.n_coefficients == 2 && fit.n_cases == 5);
  const double mx = 11.0 / 5.0, my = 26.0 / 5.0;
  double sxx = 0, sxy = 0;
  for (size_t i = 0; i < 5; ++i) {
    const double centered = x[2 * i] - mx;
    sxx += centered * centered;
    sxy += centered * (y[i] - my);
  }
  const double slope = sxy / sxx, intercept = my - slope * mx;
  double meat = 0;
  for (size_t i = 0; i < 5; ++i) {
    const double centered = x[2 * i] - mx, e = y[i] - intercept - slope * x[2 * i];
    meat += centered * centered * e * e;
  }
  if (fit.n_coefficients == 2 && fit.n_cases == 5) {
    CHECK_NEAR(fit.coefficients[0], intercept, 1e-12);
    CHECK_NEAR(fit.coefficients[1], slope, 1e-12);
    CHECK_NEAR(fit.standard_errors[1], sqrt(meat / (sxx * sxx) * 5 / 3), 1e-12);
    CHECK_NEAR(fit.cate[4], intercept + slope * 5, 1e-12);
    CHECK(fit.cate_lower[4] < fit.cate[4] && fit.cate_upper[4] > fit.cate[4]);
  }
  datamunge_causal_LinearCate_free(&fit);
  CHECK(!fit.cate && !fit.standard_errors && fit.n_cases == 0);
  covariates.row_stride = 0;
  CHECK_STATUS(datamunge_causal_best_linear_projection(datamunge_cvec_f64_of(y, 5), covariates, .95, &fit),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "best_linear_projection: collinear covariates");
}

int main(void) {
  double amounts[] = {.5, 123, -.5, 123};
  CHECK_OK(datamunge_causal_aipw_pseudo_outcomes(2, (datamunge_cvec_f64){amounts, 2, 2},
                                              (datamunge_vec_f64){amounts, 2, 2}));
  CHECK(amounts[0] == 2.5 && amounts[2] == 1.5 && amounts[1] == 123);
  check_groups();
  check_projection();
  return check_finish();
}
