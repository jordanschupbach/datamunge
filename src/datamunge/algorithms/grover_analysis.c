/** @file grover_analysis.c
 *  @brief Grover theory and state mass (C port of grover_analysis.hpp).
 */
#include <datamunge/algorithms/grover_analysis.h>
#include <datamunge/algorithms/grover.h>
#include <math.h>

datamunge_status datamunge_algorithms_grover_ideal_probability(int n, int iterations, double* out) {
  if (iterations < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Grover theory needs nonnegative steps");
  int peak = 0;
  DATAMUNGE_TRY(datamunge_algorithms_grover_first_peak_iterations(n, &peak));
  if (n == 0) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  if (n == 1) {
    *out = .5;
    return DATAMUNGE_OK;
  }
  const double theta = asin(1 / sqrt(ldexp(1., n)));
  const double p = sin((2. * iterations + 1) * theta);
  *out = p * p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_grover_state_mass(const datamunge_algorithms_c128* s, size_t size, double* out) {
  double mass = 0;
  for (size_t i = 0; i < size; ++i) {
    const datamunge_algorithms_c128 z = s[i];
    if (!isfinite(z.re) || !isfinite(z.im))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "state mass needs finite input");
    mass += z.re * z.re + z.im * z.im;
    if (!isfinite(mass)) return datamunge_error(DATAMUNGE_OVERFLOW, "state mass overflow");
  }
  *out = mass;
  return DATAMUNGE_OK;
}
