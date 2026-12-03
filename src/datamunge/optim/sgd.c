/** @file sgd.c
 *  @brief Mini-batch SGD epoch loop (C port of the former sgd.cpp).
 *
 *  The per-epoch shuffle is a Fisher-Yates pass over datamunge_random_uniform_u64 on the
 *  MT19937-64 stream seeded with options.seed (the C++ std::shuffle draws differed). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/sgd.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_SGDOptions datamunge_optim_SGDOptions_default(void) {
  datamunge_optim_SGDOptions o;
  o.step_size = 0.01;
  o.max_epochs = 100;
  o.batch_size = 1;
  o.tolerance = 1e-8;
  o.shuffle = 1;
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

datamunge_status datamunge_optim_SGD_optimize(const datamunge_optim_SGDOptions* options,
                                              const datamunge_optim_DifferentiableSeparableFunction* function, double* coordinates,
                                              size_t n, double* value) {
  const datamunge_optim_SGDOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  size_t* indices = NULL;
  double *grad = NULL, *term_grad;
  double result = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  size_t n_terms = 0, epoch, j;
  if (o.batch_size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SGD: batch_size must be positive");
  DATAMUNGE_TRY(function->num_functions(function->self, &n_terms));
  if (n_terms == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SGD::optimize: function has zero terms");
  if (n_terms > (size_t)-1 / sizeof(size_t) || n > (size_t)-1 / sizeof(double) / 2 - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SGD: out of memory");
  indices = (size_t*)datamunge_alloc(n_terms * sizeof(size_t));
  grad = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  if (!indices || !grad) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SGD: out of memory");
    goto done;
  }
  term_grad = grad + n;
  for (j = 0; j < n_terms; ++j) indices[j] = j;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  if ((st = function->evaluate(function->self, coordinates, n, &result)) != DATAMUNGE_OK) goto done;

  for (epoch = 0; epoch < o.max_epochs; ++epoch) {
    size_t start;
    double new_value = 0.0;
    int converged;
    if (o.shuffle) {
      size_t i;
      for (i = n_terms; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
        uint64_t pick = 0;
        size_t t;
        if ((st = datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick)) != DATAMUNGE_OK) goto done;
        t = indices[i - 1];
        indices[i - 1] = indices[(size_t)pick];
        indices[(size_t)pick] = t;
      }
    }
    for (start = 0; start < n_terms; start += o.batch_size) {
      const size_t end = n_terms - start < o.batch_size ? n_terms : start + o.batch_size;
      double batch_n;
      size_t k;
      for (j = 0; j < n; ++j) grad[j] = 0.0;
      for (k = start; k < end; ++k) {
        if ((st = term_into(function->gradient_term, function->self, coordinates, n, indices[k], term_grad)) != DATAMUNGE_OK)
          goto done;
        for (j = 0; j < n; ++j) grad[j] += term_grad[j];
      }
      batch_n = (double)(end - start);
      for (j = 0; j < n; ++j) coordinates[j] -= o.step_size * grad[j] / batch_n;
    }
    if ((st = function->evaluate(function->self, coordinates, n, &new_value)) != DATAMUNGE_OK) goto done;
    converged = fabs(new_value - result) < o.tolerance;
    result = new_value;
    if (converged) break;
  }
  *value = result;
done:
  datamunge_free(indices);
  datamunge_free(grad);
  return st;
}
