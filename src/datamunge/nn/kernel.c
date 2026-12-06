/** @file kernel.c
 *  @brief Summation method names and error bounds. */
#include <datamunge/nn/kernel.h>
#include <float.h>
#include <math.h>

/** @brief Higham's gamma for depth k and unit roundoff u. */
static double gamma_bound(double k, double u) {
  return k * u < 1.0 ? k * u / (1.0 - k * u) : INFINITY;
}

const char* datamunge_nn_summation_name(int method) {
  switch (method) {
    case DATAMUNGE_NN_SUM_NAIVE:
      return "naive";
    case DATAMUNGE_NN_SUM_PAIRWISE:
      return "pairwise";
    case DATAMUNGE_NN_SUM_KAHAN:
      return "kahan";
    case DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR:
      return "wide accumulator";
  }
  return "unknown";
}

datamunge_status datamunge_nn_summation_error_bound(int method, int64_t n, int dtype, double* out) {
  if (n < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "summation_error_bound: n must be at least 1");
  if (!datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "summation_error_bound: expected float32 or float64, got %s",
        datamunge_nn_dtype_name(dtype));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "summation_error_bound: missing result");
  const double u = ldexp(1.0, -(dtype == DATAMUNGE_NN_FLOAT32 ? FLT_MANT_DIG : DBL_MANT_DIG));
  const double k = (double)(n - 1);
  switch (method) {
    case DATAMUNGE_NN_SUM_NAIVE:
      *out = gamma_bound(k, u);
      return DATAMUNGE_OK;
    case DATAMUNGE_NN_SUM_PAIRWISE:
      *out = n <= 8 ? gamma_bound(k, u) : gamma_bound(ceil(log2((double)n)) + 7.0, u);
      return DATAMUNGE_OK;
    case DATAMUNGE_NN_SUM_KAHAN:
      *out = 2.0 * u + 2.0 * (double)n * u * u;
      return DATAMUNGE_OK;
    case DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR:
      *out = (dtype == DATAMUNGE_NN_FLOAT64 ? 0.0 : u) + gamma_bound(k, ldexp(1.0, -53));
      return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "summation_error_bound: unknown method");
}
