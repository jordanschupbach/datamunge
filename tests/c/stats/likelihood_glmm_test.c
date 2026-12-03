/* C tests for datamunge/stats/likelihood_glmm.h. */
#include <datamunge/stats/likelihood_glmm.h>

#include <math.h>
#include <string.h>

#include "../check.h"

/* Four groups of five rows with an intercept and one covariate. */
static double X[40];
static size_t Y[20], G[20];

static void make_data(int poisson) {
  static const double x[5] = {-1, -0.5, 0, 0.5, 1};
  static const size_t bin[20] = {0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1};
  static const size_t cnt[20] = {0, 1, 1, 2, 3, 2, 3, 4, 4, 6, 0, 0, 1, 1, 2, 1, 2, 2, 3, 5};
  size_t i;
  for (i = 0; i < 20; ++i) {
    X[2 * i] = 1;
    X[2 * i + 1] = x[i % 5];
    Y[i] = poisson ? cnt[i] : bin[i];
    G[i] = 10 - i / 5; /* labels 10, 9, 8, 7: sorted output reverses them */
  }
}

static datamunge_stats_LikelihoodGLMMOptions defaults(datamunge_stats_GLMMFamily family) {
  datamunge_stats_LikelihoodGLMMOptions o;
  memset(&o, 0, sizeof o);
  o.family = family;
  o.quadrature_points = 15;
  o.max_iterations = 300;
  o.tolerance = 1e-9;
  return o;
}

static void test_fit(datamunge_stats_GLMMFamily family) {
  datamunge_stats_LikelihoodGLMMOptions o = defaults(family);
  datamunge_stats_LikelihoodGLMMFit f, laplace;
  double pred[2];
  size_t i;
  make_data(family == DATAMUNGE_STATS_GLMM_POISSON);
  CHECK_OK(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, G, 20, &o, &f));
  CHECK(f.family == family && f.ncoefficients == 2 && f.ngroups == 4 && f.nfitted == 20);
  CHECK(f.group_levels[0] == 7 && f.group_levels[3] == 10);
  CHECK(f.coefficients[1] > 0);
  CHECK(f.random_intercept_sd >= 0 && isfinite(f.log_likelihood) && f.log_likelihood < 0);
  CHECK(f.status == DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED || f.status == DATAMUNGE_STATS_LIKELIHOOD_GLMM_ZERO_VARIANCE);
  if (f.status == DATAMUNGE_STATS_LIKELIHOOD_GLMM_CONVERGED) {
    CHECK(f.covariance_dim == 3 && f.covariance[0] > 0 && f.covariance[8] > 0);
    CHECK(f.covariance[1] == f.covariance[3]);
  }
  for (i = 0; i < 20; ++i) CHECK(f.fitted[i] > 0 && (family == DATAMUNGE_STATS_GLMM_POISSON || f.fitted[i] < 1));
  {
    const size_t groups[2] = {10, 99};
    CHECK_OK(datamunge_stats_likelihood_glmm_predict(family, f.coefficients, 2, f.group_levels, 4, f.group_modes, 4,
                                                     X, 2, 2, groups, 2, NULL, 0, pred));
    CHECK_NEAR(pred[0], f.fitted[0], 1e-15);
    CHECK_STATUS(datamunge_stats_likelihood_glmm_predict(family, f.coefficients, 2, f.group_levels, 4, f.group_modes,
                                                         3, X, 2, 2, groups, 2, NULL, 0, pred),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "likelihood GLMM: invalid prediction input");
  }
  o.quadrature_points = 1;
  CHECK_OK(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, G, 20, &o, &laplace));
  CHECK_NEAR(laplace.coefficients[1], f.coefficients[1], 0.1);
  datamunge_stats_LikelihoodGLMMFit_free(&laplace);
  datamunge_stats_LikelihoodGLMMFit_free(&f);
  CHECK(f.coefficients == NULL && f.covariance == NULL);
}

static void test_errors(void) {
  datamunge_stats_LikelihoodGLMMOptions o = defaults(DATAMUNGE_STATS_GLMM_BINOMIAL);
  datamunge_stats_LikelihoodGLMMFit f;
  size_t one_group[20], trials[20];
  size_t i;
  make_data(0);
  o.quadrature_points = 49;
  CHECK_STATUS(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, G, 20, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "likelihood GLMM: invalid designs, family or controls");
  o.quadrature_points = 15;
  for (i = 0; i < 20; ++i) one_group[i] = 3;
  CHECK_STATUS(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, one_group, 20, &o, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "likelihood GLMM: need outcome variation and at least two groups");
  for (i = 0; i < 20; ++i) trials[i] = 1;
  trials[4] = 0;
  o.trials = trials;
  o.ntrials = 20;
  CHECK_STATUS(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, G, 20, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "likelihood GLMM: binomial successes exceed trials or trials are zero");
  o.trials = NULL;
  o.ntrials = 0;
  for (i = 0; i < 20; ++i) X[2 * i + 1] = 0;
  CHECK_STATUS(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, G, 20, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "likelihood GLMM: zero fixed design column");
  for (i = 0; i < 20; ++i) X[2 * i + 1] = 3;
  CHECK_STATUS(datamunge_stats_fit_likelihood_glmm(X, 20, 2, Y, 20, G, 20, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "likelihood GLMM: rank-deficient fixed design");
}

int main(void) {
  test_fit(DATAMUNGE_STATS_GLMM_BINOMIAL);
  test_fit(DATAMUNGE_STATS_GLMM_POISSON);
  test_errors();
  return check_finish();
}
