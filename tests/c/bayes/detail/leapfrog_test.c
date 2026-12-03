/** @file leapfrog_test.c
 *  @brief C tests for the leapfrog step and Hamiltonian (bayes/detail/leapfrog.h). */
#include "../../check.h"

#include <datamunge/bayes/detail/leapfrog.h>

/** @brief Standard normal log density in n dimensions; self points at the gradient length offset. */
typedef struct Normal {
  double g[4];  /**< Gradient storage. */
  int extra;    /**< Added to the reported gradient length. */
} Normal;

static datamunge_status ld(void* self, const double* x, size_t n, double* value) {
  size_t i;
  double s = 0.0;
  (void)self;
  for (i = 0; i < n; ++i) s += -0.5 * x[i] * x[i];
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Normal* f = (Normal*)self;
  size_t i;
  for (i = 0; i < n; ++i) f->g[i] = -x[i];
  *out = f->g;
  *size = (size_t)((int)n + f->extra);
  return DATAMUNGE_OK;
}

int main(void) {
  Normal state = {{0, 0, 0, 0}, 0};
  datamunge_optim_DifferentiableFunction f = {&state, ld, grad};
  double q[2] = {1.0, -2.0}, p[3] = {0.0, 1.0, 7.0}, qo[2], po[3], h = 0.0;

  CHECK_OK(datamunge_bayes_leapfrog_step(&f, q, 1, p, 1, 0.1, qo, po));
  CHECK_NEAR(qo[0], 0.995, 1e-15);
  CHECK_NEAR(po[0], -0.09975, 1e-15);

  /* Extra momentum entries are copied; in-place update. */
  CHECK_OK(datamunge_bayes_leapfrog_step(&f, q, 2, p, 3, 0.1, q, p));
  CHECK_NEAR(q[0], 0.995, 1e-15);
  CHECK_NEAR(q[1], -2.0 + 0.1 * (1.0 + 0.05 * 2.0), 1e-15);
  CHECK(p[2] == 7.0);

  /* Energy is nearly conserved over many small steps. */
  q[0] = 1.0;
  p[0] = 0.5;
  CHECK_OK(datamunge_bayes_hamiltonian(&f, q, 1, p, 1, &h));
  CHECK(h == 0.5 + 0.125);
  {
    int k;
    double h2 = 0.0;
    for (k = 0; k < 1000; ++k) CHECK_OK(datamunge_bayes_leapfrog_step(&f, q, 1, p, 1, 0.01, q, p));
    CHECK_OK(datamunge_bayes_hamiltonian(&f, q, 1, p, 1, &h2));
    CHECK_NEAR(h2, h, 1e-4);
  }

  state.extra = 1;
  CHECK_STATUS(datamunge_bayes_leapfrog_step(&f, q, 1, p, 1, 0.1, qo, po), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "leapfrog gradient dimension does not match the current point");
  CHECK_STATUS(datamunge_bayes_leapfrog_step(&f, q, 2, p, 1, 0.1, qo, po), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "leapfrog momentum is shorter than the current point");
  return check_finish();
}
