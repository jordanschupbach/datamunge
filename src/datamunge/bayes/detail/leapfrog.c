/** @file leapfrog.c
 *  @brief Leapfrog step and Hamiltonian (leapfrog.h). */
#include <datamunge/bayes/detail/leapfrog.h>

#include <string.h>

/** @brief Gradient at @p x, which must have exactly @p d values. */
static datamunge_status gradient(const datamunge_optim_DifferentiableFunction* f, const double* x, size_t d,
                                 const char* message, const double** out) {
  size_t count = 0;
  const datamunge_status status = f->gradient(f->self, x, d, out, &count);
  if (status != DATAMUNGE_OK) return status;
  if (count != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_leapfrog_step(const datamunge_optim_DifferentiableFunction* log_posterior,
                                               const double* q, size_t d, const double* p, size_t p_size,
                                               double step_size, double* q_out, double* p_out) {
  const double* grad = NULL;
  size_t j;
  if (p_size < d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "leapfrog momentum is shorter than the current point");
  DATAMUNGE_TRY(gradient(log_posterior, q, d, "leapfrog gradient dimension does not match the current point", &grad));
  if (p_out != p && p_size) memmove(p_out, p, p_size * sizeof(double));
  for (j = 0; j < d; ++j) p_out[j] += 0.5 * step_size * grad[j];

  if (q_out != q && d) memmove(q_out, q, d * sizeof(double));
  for (j = 0; j < d; ++j) q_out[j] += step_size * p_out[j];

  DATAMUNGE_TRY(
      gradient(log_posterior, q_out, d, "leapfrog gradient dimension does not match the proposed point", &grad));
  for (j = 0; j < d; ++j) p_out[j] += 0.5 * step_size * grad[j];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_hamiltonian(const datamunge_optim_DifferentiableFunction* log_posterior,
                                             const double* q, size_t q_size, const double* p, size_t p_size,
                                             double* out) {
  double kinetic = 0.0, lp = 0.0;
  size_t j;
  for (j = 0; j < p_size; ++j) kinetic += p[j] * p[j];
  DATAMUNGE_TRY(log_posterior->evaluate(log_posterior->self, q, q_size, &lp));
  *out = -lp + 0.5 * kinetic;
  return DATAMUNGE_OK;
}
