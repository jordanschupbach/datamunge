/** @file approximate_counting.c
 *  @brief Morris counter updates, the exact variance and the exact exponent distribution
 *         (see approximate_counting.h).
 */
#include <datamunge/algorithms/approximate_counting.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>

datamunge_status datamunge_algorithms_MorrisCounter_init(datamunge_algorithms_MorrisCounter* counter, double base) {
  if (!(base > 1.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MorrisCounter: base must be greater than 1");
  counter->base = base;
  counter->exponent = 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_MorrisCounter_increment(datamunge_algorithms_MorrisCounter* counter,
                                                              datamunge_random_Source* source) {
  double u = 0.0;
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
  if (u < pow(counter->base, -counter->exponent)) counter->exponent += 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_MorrisCounter_add(datamunge_algorithms_MorrisCounter* counter, uint64_t events,
                                                        datamunge_random_Source* source) {
  while (events > 0) {
    const double p = pow(counter->base, -counter->exponent);
    uint64_t wait = 1; /* events up to and including the next increment */
    if (p < 1.0) {
      double unit = 0.0;
      DATAMUNGE_TRY(datamunge_random_uniform01(source, &unit));
      const double u = 1.0 - unit; /* in (0, 1] */
      const double k = ceil(log(u) / log1p(-p));
      wait = k < 1.0 ? 1 : (k >= (double)events ? events + 1 : (uint64_t)k);
    }
    if (wait > events) return DATAMUNGE_OK;
    events -= wait;
    counter->exponent += 1.0;
  }
  return DATAMUNGE_OK;
}

int datamunge_algorithms_MorrisCounter_register_bits(const datamunge_algorithms_MorrisCounter* counter) {
  int bits = 0;
  for (uint64_t c = (uint64_t)counter->exponent; c > 0; c >>= 1) ++bits;
  return bits;
}

double datamunge_algorithms_MorrisCounter_estimate(const datamunge_algorithms_MorrisCounter* counter) {
  const double a = counter->base, c = counter->exponent;
  return a == 2.0 ? pow(2.0, c) - 1.0 : (pow(a, c) - 1.0) / (a - 1.0);
}

double datamunge_algorithms_morris_variance(double n, double base) { return (base - 1.0) * n * (n - 1.0) / 2.0; }

datamunge_status datamunge_algorithms_morris_exponent_pmf(uint64_t n, double base, size_t max_level, double** out) {
  *out = NULL;
  if (!(base > 1.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "morris_exponent_pmf: base must be greater than 1");
  if (max_level >= (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  const size_t levels = max_level + 1;
  double* p = datamunge_calloc(levels, sizeof *p);
  double* up = datamunge_alloc(levels * sizeof *up);
  if (!p || !up) {
    datamunge_free(p);
    datamunge_free(up);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "morris_exponent_pmf: out of memory");
  }
  for (size_t c = 0; c <= max_level; ++c) up[c] = pow(base, -(double)c);
  p[0] = 1.0;
  for (uint64_t e = 0; e < n; ++e) {
    const size_t hi = e < max_level ? (size_t)e : max_level;
    for (size_t c = hi + 1; c-- > 0;) {
      if (c == max_level) continue;
      const double moved = p[c] * up[c];
      p[c + 1] += moved;
      p[c] -= moved;
    }
  }
  datamunge_free(up);
  *out = p;
  return DATAMUNGE_OK;
}
