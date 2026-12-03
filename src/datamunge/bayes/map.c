/** @file map.c
 *  @brief MAP estimation by L-BFGS on the negated log posterior (see map.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/map.h>
#include <datamunge/optim/lbfgs.h>

#include <stdint.h>

/** @brief Negating adapter state. */
typedef struct Negated {
  const datamunge_optim_DifferentiableFunction* inner; /**< The log posterior. */
  double* gradient;                                    /**< Negated gradient storage. */
  size_t capacity;                                     /**< Its capacity. */
} Negated;

static datamunge_status negated_evaluate(void* self, const double* x, size_t n, double* value) {
  const Negated* s = (const Negated*)self;
  double v = 0.0;
  DATAMUNGE_TRY(s->inner->evaluate(s->inner->self, x, n, &v));
  *value = -v;
  return DATAMUNGE_OK;
}

static datamunge_status negated_gradient(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Negated* s = (Negated*)self;
  const double* g = NULL;
  size_t count = 0;
  DATAMUNGE_TRY(s->inner->gradient(s->inner->self, x, n, &g, &count));
  if (count > s->capacity) {
    if (count > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    double* grown = (double*)datamunge_realloc(s->gradient, count * sizeof(double));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    s->gradient = grown;
    s->capacity = count;
  }
  for (size_t i = 0; i < count; ++i) s->gradient[i] = -g[i];
  *out = s->gradient;
  *size = count;
  return DATAMUNGE_OK;
}

datamunge_bayes_MAPOptions datamunge_bayes_MAPOptions_default(void) {
  datamunge_bayes_MAPOptions o = {500, 1e-8, 10};
  return o;
}

datamunge_status datamunge_bayes_map_optimize(const datamunge_bayes_MAPOptions* options,
                                              const datamunge_optim_DifferentiableFunction* log_posterior,
                                              double* coordinates, size_t n, double* value) {
  const datamunge_bayes_MAPOptions o = options ? *options : datamunge_bayes_MAPOptions_default();
  datamunge_optim_LBFGSOptions lo = datamunge_optim_LBFGSOptions_default();
  lo.max_iterations = o.max_iterations;
  lo.tolerance = o.tolerance;
  lo.history_size = o.history_size;
  Negated state = {log_posterior, NULL, 0};
  const datamunge_optim_DifferentiableFunction table = {&state, negated_evaluate, negated_gradient};
  double negated_value = 0.0;
  const datamunge_status st = datamunge_optim_LBFGS_optimize(&lo, &table, coordinates, n, &negated_value);
  datamunge_free(state.gradient);
  if (st != DATAMUNGE_OK) return st;
  *value = -negated_value;
  return DATAMUNGE_OK;
}
