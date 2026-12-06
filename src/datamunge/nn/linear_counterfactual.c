/** @file linear_counterfactual.c
 *  @brief Box-constrained linear recourse via scalar dual bisection. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/linear_counterfactual.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Compute the midpoint with the original C++ overflow and underflow guards. */
static long double midpoint(long double a, long double b) {
  if (fabsl(a) <= LDBL_MAX / 2 && fabsl(b) <= LDBL_MAX / 2) return (a + b) / 2;
  if (fabsl(a) < LDBL_MIN * 2) return a + b / 2;
  if (fabsl(b) < LDBL_MIN * 2) return a / 2 + b;
  return a / 2 + b / 2;
}

datamunge_status datamunge_nn_linear_counterfactual(
    const double* input, const double* weight, const double* cost, const double* lower,
    const double* upper, size_t count, double bias, double target, double* output, bool* feasible) {
  if (!count || !input || !weight || !cost || !lower || !upper || !output || !feasible ||
      !isfinite(bias) || !isfinite(target))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid linear counterfactual dimensions or score");
  if (count > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Linear counterfactual extent overflow");

  long double high = 0, initial = bias, maximum = bias;
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(input[i]) || !isfinite(weight[i]) || !isfinite(cost[i]) ||
        !isfinite(lower[i]) || !isfinite(upper[i]) ||
        !(lower[i] <= input[i] && input[i] <= upper[i]) || !(cost[i] > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid linear counterfactual coordinate");
    const long double w = weight[i];
    const double bound = w > 0 ? upper[i] : w < 0 ? lower[i] : input[i];
    if (w != 0) {
      const long double end = ((long double)bound - input[i]) * cost[i] / w;
      if (high < end) high = end;
    }
    initial += w * input[i];
    maximum += w * bound;
  }
  if (initial >= target) {
    memcpy(output, input, count * sizeof(double));
    *feasible = true;
    return DATAMUNGE_OK;
  }
  if (maximum < target) {
    *feasible = false;
    return DATAMUNGE_OK;
  }

  double* scratch = datamunge_alloc(count * sizeof *scratch);
  if (!scratch)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Linear counterfactual workspace");
  for (size_t i = 0; i < count; ++i)
    output[i] = weight[i] > 0 ? upper[i] : weight[i] < 0 ? lower[i] : input[i];

  double* result = output;
  double* candidate = scratch;
  long double low = 0;
  for (int step = 0; step < 96; ++step) {
    const long double mid = midpoint(low, high);
    if (mid == low || mid == high) break;
    long double score = bias;
    for (size_t i = 0; i < count; ++i) {
      const long double moved = input[i] + mid * weight[i] / cost[i];
      candidate[i] = (double)(moved < lower[i] ? lower[i] : upper[i] < moved ? upper[i] : moved);
      score += (long double)weight[i] * candidate[i];
    }
    if (score >= target) {
      high = mid;
      double* previous = result;
      result = candidate;
      candidate = previous;
    } else {
      low = mid;
    }
  }
  if (result != output)
    memcpy(output, result, count * sizeof(double));
  datamunge_free(scratch);
  *feasible = true;
  return DATAMUNGE_OK;
}
