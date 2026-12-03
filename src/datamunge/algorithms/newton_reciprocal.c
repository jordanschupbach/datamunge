/** @file newton_reciprocal.c
 *  @brief Checked double reciprocal-Newton update retaining the rounded operands.
 */
#include <datamunge/algorithms/newton_reciprocal.h>

#include <math.h>
#include <stdint.h>

datamunge_status datamunge_algorithms_newton_reciprocal_step(double d, double x,
                                                             datamunge_algorithms_NewtonReciprocalStep* s) {
  if (!isfinite(d) || d <= 0 || !isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "reciprocal Newton: positive finite denominator and finite seed required");
  datamunge_algorithms_NewtonReciprocalStep r;
  r.before = x;
  r.product = d * x;
  r.factor = 2. - r.product;
  r.after = x * r.factor;
  r.residual_before = fma(-d, x, 1.);
  r.residual_after = fma(-d, r.after, 1.);
  if (!isfinite(r.product) || !isfinite(r.factor) || !isfinite(r.after) || !isfinite(r.residual_before) ||
      !isfinite(r.residual_after))
    return datamunge_error(DATAMUNGE_OVERFLOW, "reciprocal Newton: nonfinite update");
  *s = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_newton_reciprocal_trace_check(double d, double x, size_t n, size_t cap,
                                                                   double* initial_residual) {
  if (!isfinite(d) || d <= 0 || !isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reciprocal Newton: complete input domain");
  /* the C++ original also bounded n by std::vector<NewtonReciprocalStep>::max_size() */
  if (n > SIZE_MAX - 4 || n > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_NewtonReciprocalStep) ||
      (cap && n + 4 > cap))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reciprocal Newton: complete history geometry/quota");
  const double r = fma(-d, x, 1.);
  if (!isfinite(r)) return datamunge_error(DATAMUNGE_OVERFLOW, "reciprocal Newton: initial diagnostic overflow");
  *initial_residual = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_newton_reciprocal_trace(double d, double x, size_t n, size_t cap,
                                                             datamunge_algorithms_NewtonReciprocalStep* steps,
                                                             double* final_value, double* initial_residual) {
  DATAMUNGE_TRY(datamunge_algorithms_newton_reciprocal_trace_check(d, x, n, cap, initial_residual));
  double current = x;
  for (size_t i = 0; i < n; ++i) {
    DATAMUNGE_TRY(datamunge_algorithms_newton_reciprocal_step(d, current, &steps[i]));
    current = steps[i].after;
  }
  *final_value = current;
  return DATAMUNGE_OK;
}
