/** @file saga.c
 *  @brief SAGA update loop with a per-term gradient table (C port of the former saga.cpp).
 *
 *  Terms are drawn with datamunge_random_uniform_u64 on the MT19937-64 stream seeded with
 *  options.seed (the C++ std::uniform_int_distribution draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/saga.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_SAGAOptions datamunge_optim_SAGAOptions_default(void) {
  datamunge_optim_SAGAOptions o;
  o.step_size = 0.01;
  o.max_iterations = 10000;
  o.tolerance = 1e-8;
  o.seed = 42;
  return o;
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

datamunge_status datamunge_optim_SAGA_optimize(const datamunge_optim_SAGAOptions* options,
                                               const datamunge_optim_DifferentiableSeparableFunction* function, double* coordinates,
                                               size_t n, double* value) {
  const datamunge_optim_SAGAOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  double *table = NULL, *average_gradient = NULL, *gradient;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t terms = 0, dimensions = n, i, j, iteration;
  if (o.step_size <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SAGA: step_size must be positive");
  if (o.tolerance < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SAGA: tolerance must be non-negative");
  DATAMUNGE_TRY(function->num_functions(function->self, &terms));
  if (terms == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SAGA: function has zero terms");
  if ((dimensions && terms > (size_t)-1 / sizeof(double) / dimensions - 1) ||
      dimensions > (size_t)-1 / sizeof(double) / 2 - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SAGA: out of memory");
  table = (double*)datamunge_alloc((terms * dimensions + 1) * sizeof(double));
  average_gradient = (double*)datamunge_alloc((2 * dimensions + 1) * sizeof(double));
  if (!table || !average_gradient) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SAGA: out of memory");
    goto done;
  }
  gradient = average_gradient + dimensions;
  for (j = 0; j < dimensions; ++j) average_gradient[j] = 0.0;
  for (i = 0; i < terms; ++i) {
    double* row = table + i * dimensions;
    if ((st = term_into(function->gradient_term, function->self, coordinates, n, i, row)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < dimensions; ++j) average_gradient[j] += row[j] / (double)terms;
  }
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;
  for (iteration = 0; iteration < o.max_iterations; ++iteration) {
    uint64_t pick = 0;
    double* row;
    double estimator_norm_sq = 0.0;
    if ((st = datamunge_random_uniform_u64(&source, 0, (uint64_t)(terms - 1), &pick)) != DATAMUNGE_OK) goto done;
    i = (size_t)pick;
    row = table + i * dimensions;
    if ((st = term_into(function->gradient_term, function->self, coordinates, n, i, gradient)) != DATAMUNGE_OK) goto done;
    for (j = 0; j < dimensions; ++j) {
      const double estimator = gradient[j] - row[j] + average_gradient[j];
      coordinates[j] -= o.step_size * estimator;
      average_gradient[j] += (gradient[j] - row[j]) / (double)terms;
      row[j] = gradient[j];
      estimator_norm_sq += estimator * estimator;
    }
    if ((iteration + 1) % terms == 0) {
      double next_value = 0.0;
      if ((st = function->evaluate(function->self, coordinates, n, &next_value)) != DATAMUNGE_OK) goto done;
      if (fabs(next_value - result) <= o.tolerance || sqrt(estimator_norm_sq) <= o.tolerance) {
        result = next_value;
        break;
      }
      result = next_value;
    }
  }
  st = function->evaluate(function->self, coordinates, n, &result);
  if (st == DATAMUNGE_OK) *value = result;
done:
  datamunge_free(table);
  datamunge_free(average_gradient);
  return st;
}
