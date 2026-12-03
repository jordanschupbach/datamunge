/** @file checksums.c
 *  @brief Adler-32: incremental update, combination, rolling windows and a collision model.
 */
#include <datamunge/algorithms/checksums.h>

#include <math.h>

/** @brief pi as std::numbers::pi. */
#define CHECKSUMS_PI 3.141592653589793238462643383279502884

uint32_t datamunge_algorithms_adler32_update(uint32_t adler, const unsigned char* data, size_t n) {
  uint32_t a = adler & 0xFFFFU, b = adler >> 16;
  const unsigned char* byte = data;
  size_t left = n;
  while (left > 0) {
    const size_t run = DATAMUNGE_ALGORITHMS_ADLER32_NMAX < left ? DATAMUNGE_ALGORITHMS_ADLER32_NMAX : left;
    for (size_t i = 0; i < run; ++i) {
      a += byte[i];
      b += a;
    }
    a %= DATAMUNGE_ALGORITHMS_ADLER32_MODULUS;
    b %= DATAMUNGE_ALGORITHMS_ADLER32_MODULUS;
    byte += run;
    left -= run;
  }
  return (b << 16) | a;
}

uint32_t datamunge_algorithms_adler32(const unsigned char* data, size_t n) {
  return datamunge_algorithms_adler32_update(1U, data, n);
}

uint32_t datamunge_algorithms_adler32_combine(uint32_t adler1, uint32_t adler2, uint64_t length2) {
  const uint64_t p = DATAMUNGE_ALGORITHMS_ADLER32_MODULUS;
  const uint64_t a1 = adler1 & 0xFFFFU, b1 = adler1 >> 16;
  const uint64_t a2 = adler2 & 0xFFFFU, b2 = adler2 >> 16;
  const uint64_t m = length2 % p;
  const uint64_t a = (a1 + a2 + p - 1) % p;
  const uint64_t b = (b1 + b2 + m * ((a1 + p - 1) % p)) % p;
  return (uint32_t)((b << 16) | a);
}

uint32_t datamunge_algorithms_adler32_roll(uint32_t adler, size_t window, unsigned char out_byte,
                                           unsigned char in_byte) {
  const uint64_t p = DATAMUNGE_ALGORITHMS_ADLER32_MODULUS;
  const uint64_t a = adler & 0xFFFFU, b = adler >> 16;
  const uint64_t a_new = (a + p - out_byte + in_byte) % p;
  const uint64_t drop = ((uint64_t)window % p) * out_byte % p;
  const uint64_t b_new = (b + 2 * p - drop + a_new - 1) % p; /* a_new - 1 >= -1, so +2p is enough */
  return (uint32_t)((b_new << 16) | a_new);
}

datamunge_status datamunge_algorithms_adler32_windows(const unsigned char* data, size_t n, size_t window,
                                                      uint32_t* out, size_t* count) {
  if (window == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adler32_windows: window must be at least 1");
  *count = 0;
  if (n < window) return DATAMUNGE_OK;
  out[0] = datamunge_algorithms_adler32(data, window);
  size_t k = 1;
  for (size_t s = 1; s + window <= n; ++s, ++k)
    out[k] = datamunge_algorithms_adler32_roll(out[k - 1], window, data[s - 1], data[s + window - 1]);
  *count = k;
  return DATAMUNGE_OK;
}

/** @brief P(X is a multiple of 65521) for integer-valued X ~ N(0, variance) (wrapped normal).
 *  @param variance The variance.
 *  @return The probability. */
static double multiple_of_modulus_probability(double variance) {
  const double p = DATAMUNGE_ALGORITHMS_ADLER32_MODULUS;
  const double sd = sqrt(variance);
  if (sd < p) {
    double total = 0.0;
    for (int k = -6; k <= 6; ++k) total += exp(-0.5 * (k * p) * (k * p) / variance);
    return total / (sd * sqrt(2.0 * CHECKSUMS_PI));
  }
  double total = 1.0;
  for (int m = 1; m <= 6; ++m)
    total += 2.0 * exp(-2.0 * CHECKSUMS_PI * CHECKSUMS_PI * m * m * variance / (p * p));
  return total / p;
}

datamunge_status datamunge_algorithms_adler32_collision_probability(uint64_t length, double byte_variance,
                                                                    double* out) {
  if (length < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adler32_collision_probability: length must be at least 3");
  if (!(byte_variance > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "adler32_collision_probability: byte_variance must be positive");
  const double n = (double)length, v = byte_variance;
  const double var_a = n * v;
  const double var_b = v * n * (n + 1.0) * (2.0 * n + 1.0) / 6.0;
  const double cov = v * n * (n + 1.0) / 2.0;
  const double var_b_given_a = var_b - cov * cov / var_a;
  *out = multiple_of_modulus_probability(2.0 * var_a) * multiple_of_modulus_probability(2.0 * var_b_given_a);
  return DATAMUNGE_OK;
}
