/** @file ode_test.c
 *  @brief C tests for datamunge/algorithms/ode.h. */
#include "../check.h"

#include <datamunge/algorithms/ode.h>
#include <datamunge/base/alloc.h>

#include <math.h>

/* y' = -k y with k in user. */
static datamunge_status decay(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  const double k = *(const double*)user;
  for (size_t i = 0; i < dim; ++i) dydt[i] = -k * y[i];
  return DATAMUNGE_OK;
}
static datamunge_status failing(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  (void)y;
  (void)dim;
  (void)dydt;
  (void)user;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rhs failed");
}

int main(void) {
  double k = 1.0;
  const double y0[1] = {1.0};
  datamunge_algorithms_OdeSolution s;
  CHECK_OK(datamunge_algorithms_backward_euler(decay, &k, y0, 1, 0, 1, 4, 1e-12, 50, &s));
  CHECK(s.count == 5 && s.dim == 1 && s.t[4] == 1);
  /* linear problem: Newton converges to y_{n+1} = y_n / (1 + h) */
  CHECK_NEAR(s.y[4], pow(1.0 / 1.25, 4), 1e-12);
  datamunge_free(s.t);
  datamunge_free(s.y);
  CHECK_OK(datamunge_algorithms_backward_euler(decay, &k, y0, 1, 0, 1, 0, 1e-12, 50, &s));
  CHECK(s.count == 1 && s.y[0] == 1);
  datamunge_free(s.t);
  datamunge_free(s.y);
  CHECK_STATUS(datamunge_algorithms_backward_euler(failing, NULL, y0, 1, 0, 1, 2, 1e-12, 50, &s),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(s.t == NULL);

  datamunge_algorithms_AdaptiveOdeResult a;
  k = 50.0; /* stiff */
  CHECK_OK(datamunge_algorithms_backward_euler_adaptive(decay, &k, y0, 1, 0, 1, 1e-3, 1e-6, 0.1, INFINITY, &a));
  CHECK(a.accepted > 0 && a.solution.count == (size_t)a.accepted + 1 && a.step_count == (size_t)a.accepted);
  CHECK(a.solution.t[a.solution.count - 1] == 1);
  CHECK(fabs(a.solution.y[a.solution.count - 1]) < 1e-3);
  CHECK(a.f_evaluations > 0 && a.newton_iterations > 0);
  double sum = 0;
  for (size_t i = 0; i < a.step_count; ++i) sum += a.step_sizes[i];
  CHECK_NEAR(sum, 1, 1e-12);
  datamunge_algorithms_AdaptiveOdeResult_free(&a);
  CHECK(a.step_sizes == NULL);
  datamunge_algorithms_AdaptiveOdeResult_free(NULL);
  CHECK_OK(datamunge_algorithms_backward_euler_adaptive(decay, &k, y0, 1, 0, 1, 1e-3, 1e-6, 0.1, 0.05, &a));
  for (size_t i = 0; i < a.step_count; ++i) CHECK(a.step_sizes[i] <= 0.05);
  datamunge_algorithms_AdaptiveOdeResult_free(&a);
  CHECK_STATUS(datamunge_algorithms_backward_euler_adaptive(decay, &k, y0, 1, 1, 1, 1e-3, 1e-6, 0.1, INFINITY, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backward_euler_adaptive: t1 must exceed t0");
  CHECK_STATUS(datamunge_algorithms_backward_euler_adaptive(decay, &k, y0, 1, 0, 1, 1e-3, 0, 0.1, INFINITY, &a),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "backward_euler_adaptive: tolerances and h0 must be positive");

  datamunge_algorithms_OdeComplex z = {-1.0, 0.0}, r;
  r = datamunge_algorithms_stability_function(DATAMUNGE_ALGORITHMS_ODE_FORWARD_EULER, z);
  CHECK(r.re == 0 && r.im == 0);
  r = datamunge_algorithms_stability_function(DATAMUNGE_ALGORITHMS_ODE_BACKWARD_EULER, z);
  CHECK(r.re == 0.5);
  r = datamunge_algorithms_stability_function(DATAMUNGE_ALGORITHMS_ODE_TRAPEZOIDAL, z);
  CHECK_NEAR(r.re, 1.0 / 3.0, 1e-16);
  r = datamunge_algorithms_stability_function(DATAMUNGE_ALGORITHMS_ODE_RUNGE_KUTTA4, z);
  CHECK_NEAR(r.re, 1 - 1 + 0.5 - 1.0 / 6 + 1.0 / 24, 1e-16);
  z.re = 0;
  z.im = 1;
  r = datamunge_algorithms_stability_function(DATAMUNGE_ALGORITHMS_ODE_TRAPEZOIDAL, z);
  CHECK_NEAR(r.re * r.re + r.im * r.im, 1, 1e-15); /* A-stable boundary */
  r = datamunge_algorithms_stability_function((datamunge_algorithms_OdeMethod)9, z);
  CHECK(r.re == 0 && r.im == 0);
  return check_finish();
}
