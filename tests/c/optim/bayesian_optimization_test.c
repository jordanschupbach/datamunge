/* C tests for optim/bayesian_optimization with a distance-to-incumbent surrogate. */
#include <datamunge/optim/bayesian_optimization.h>

#include "../check.h"

static datamunge_status parabola(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = (x[0] - 0.3) * (x[0] - 0.3);
  return DATAMUNGE_OK;
}

/** Surrogate that interpolates the parabola exactly and scores by -prediction. */
typedef struct Model {
  size_t fits;
  size_t last_count;
  int    fail;
} Model;

static datamunge_status
fit(void* self, const double* points, size_t count, size_t dimension, const double* values) {
  Model* m = (Model*)self;
  (void)points;
  (void)values;
  if (m->fail)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit failed");
  CHECK(dimension == 1);
  CHECK(count > m->last_count);
  m->last_count = count;
  ++m->fits;
  return DATAMUNGE_OK;
}

static datamunge_status
acquisition(void* self, const double* point, size_t dimension, double incumbent, double* value) {
  (void)self;
  (void)dimension;
  (void)incumbent;
  *value = -(point[0] - 0.3) * (point[0] - 0.3);
  return DATAMUNGE_OK;
}

int main(void) {
  Model                                       m = {0, 0, 0};
  datamunge_optim_ArbitraryFunction           f = {NULL, parabola};
  datamunge_optim_BayesianSurrogate           s = {&m, fit, acquisition};
  datamunge_optim_BayesianOptimizationOptions o =
      datamunge_optim_BayesianOptimizationOptions_default();
  datamunge_optim_BayesianOptimizationResult r;
  const double                               lower[1] = {-1.0}, upper[1] = {2.0};
  double                                     x[1] = {0.0}, value = 0.0;
  size_t                                     i;
  CHECK(
      o.initial_samples == 8 && o.max_iterations == 50 && o.seed == 42 && o.candidates == 128 &&
      o.refine_iterations == 20);

  o.max_iterations = 5;
  CHECK_OK(datamunge_optim_BayesianOptimization_run(&o, &f, lower, 1, upper, 1, &s, &r));
  CHECK(r.dimension == 1 && r.count == 13 && r.acquisition_count == 5 && m.fits == 5);
  CHECK_NEAR(r.best_point[0], 0.3, 1e-6);
  CHECK(r.best_value == (r.best_point[0] - 0.3) * (r.best_point[0] - 0.3));
  for (i = 0; i < r.count; ++i) {
    CHECK(r.points[i] >= -1.0 && r.points[i] <= 2.0);
    CHECK(r.values[i] == (r.points[i] - 0.3) * (r.points[i] - 0.3));
    if (i)
      CHECK(r.best_values[i] <= r.best_values[i - 1]);
  }
  datamunge_optim_BayesianOptimizationResult_free(&r);
  CHECK(r.points == NULL && r.count == 0);

  /* optimize() returns the best point; zero initial samples act as one. */
  o.initial_samples = 0;
  o.max_iterations  = 0;
  m.last_count      = 0;
  CHECK_OK(
      datamunge_optim_BayesianOptimization_optimize(&o, &f, x, 1, lower, 1, upper, 1, &s, &value));
  CHECK(x[0] >= -1.0 && x[0] <= 2.0 && value == (x[0] - 0.3) * (x[0] - 0.3));

  CHECK_STATUS(
      datamunge_optim_BayesianOptimization_optimize(&o, &f, x, 2, lower, 1, upper, 1, &s, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BayesianOptimization: bounds must match coordinates");
  CHECK_STATUS(
      datamunge_optim_BayesianOptimization_run(&o, &f, lower, 0, upper, 0, &s, &r),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BayesianOptimization: bounds must be non-empty and match");
  CHECK_STATUS(
      datamunge_optim_BayesianOptimization_run(&o, &f, upper, 1, lower, 1, &s, &r),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BayesianOptimization: invalid bounds");

  m.fail           = 1;
  o.max_iterations = 1;
  CHECK_STATUS(
      datamunge_optim_BayesianOptimization_run(&o, &f, lower, 1, upper, 1, &s, &r),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "fit failed");
  datamunge_optim_BayesianOptimizationResult_free(NULL);
  return check_finish();
}
