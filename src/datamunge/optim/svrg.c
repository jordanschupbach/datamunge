/** @file svrg.c
 *  @brief SVRG epoch loop (C port of the former svrg.cpp).
 *
 *  Terms are drawn with datamunge_random_uniform_u64 on the MT19937-64 stream seeded with
 *  options.seed (the C++ std::uniform_int_distribution draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/svrg.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_SVRGOptions datamunge_optim_SVRGOptions_default(void) {
  datamunge_optim_SVRGOptions o;
  o.step_size = 0.01;
  o.max_epochs = 100;
  o.inner_iterations = 0;
  o.tolerance = 1e-8;
  o.seed = 42;
  return o;
}

/** @brief Copies the first @p n entries of the gradient at @p x (at least @p n required). */
static datamunge_status gradient_into(datamunge_optim_VectorFn fn, void* self, const double* x, size_t n, double* out) {
  const double* g = NULL;
  DATAMUNGE_TRY(datamunge_optim_call_vector(fn, self, x, n, "DifferentiableSeparableFunction::gradient", &g, NULL));
  if (n) memcpy(out, g, n * sizeof(double));
  return DATAMUNGE_OK;
}

/** @brief Copies the first @p n entries of term @p i's gradient at @p x (at least @p n required). */
static datamunge_status term_into(datamunge_optim_TermVectorFn fn, void* self, const double* x, size_t n, size_t i,
                                  double* out) {
  const double* g = NULL;
  size_t count = 0;
  DATAMUNGE_TRY(fn(self, x, n, i, &g, &count));
  if (count < n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DifferentiableSeparableFunction::gradient_term returned %zu values for %zu coordinates",
                           count, n);
  if (n) memcpy(out, g, n * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_SVRG_optimize(const datamunge_optim_SVRGOptions* options,
                                               const datamunge_optim_DifferentiableSeparableFunction* function, double* coordinates,
                                               size_t n, double* value) {
  const datamunge_optim_SVRGOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  double *snapshot, *snapshot_gradient, *current_gradient, *snapshot_term_gradient;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t terms = 0, inner, epoch, j;
  if (o.step_size <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVRG: step_size must be positive");
  if (o.tolerance < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVRG: tolerance must be non-negative");
  DATAMUNGE_TRY(function->num_functions(function->self, &terms));
  if (terms == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVRG: function has zero terms");
  inner = o.inner_iterations == 0 ? terms : o.inner_iterations;
  if (n > (size_t)-1 / sizeof(double) / 4 - 1) return datamunge_error(DATAMUNGE_NO_MEMORY, "SVRG: out of memory");
  snapshot = (double*)datamunge_alloc((4 * n + 1) * sizeof(double));
  if (!snapshot) return datamunge_error(DATAMUNGE_NO_MEMORY, "SVRG: out of memory");
  snapshot_gradient = snapshot + n;
  current_gradient = snapshot_gradient + n;
  snapshot_term_gradient = current_gradient + n;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
  for (epoch = 0; epoch < o.max_epochs; ++epoch) {
    size_t step;
    double next_value = 0.0;
    if (n) memcpy(snapshot, coordinates, n * sizeof(double));
    if ((st = gradient_into(function->gradient, function->self, snapshot, n, snapshot_gradient)) != DATAMUNGE_OK) goto done;
    /* Components are sampled uniformly, as in SGD/SAGA: use the mean snapshot. */
    for (j = 0; j < n; ++j) snapshot_gradient[j] /= (double)terms;
    for (step = 0; step < inner; ++step) {
      uint64_t pick = 0;
      if ((st = datamunge_random_uniform_u64(&source, 0, (uint64_t)(terms - 1), &pick)) != DATAMUNGE_OK) goto done;
      if ((st = term_into(function->gradient_term, function->self, coordinates, n, (size_t)pick, current_gradient)) !=
          DATAMUNGE_OK)
        goto done;
      if ((st = term_into(function->gradient_term, function->self, snapshot, n, (size_t)pick, snapshot_term_gradient)) !=
          DATAMUNGE_OK)
        goto done;
      for (j = 0; j < n; ++j)
        coordinates[j] -= o.step_size * (current_gradient[j] - snapshot_term_gradient[j] + snapshot_gradient[j]);
    }
    if ((st = function->evaluate(function->self, coordinates, n, &next_value)) != DATAMUNGE_OK) goto done;
    if (fabs(next_value - result) <= o.tolerance) {
      result = next_value;
      break;
    }
    result = next_value;
  }
  *value = result;
done:
  datamunge_free(snapshot);
  return st;
}
