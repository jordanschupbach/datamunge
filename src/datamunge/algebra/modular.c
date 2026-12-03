/** @file modular.c
 *  @brief Modular power, inverse and Chinese remaindering on exact-integer doubles. */
#include <datamunge/algebra/modular.h>

datamunge_status datamunge_algebra_mod_pow(double base, double exponent, double modulus, double* out) {
  int64_t b = datamunge_algebra_to_integer(base);
  int64_t e = datamunge_algebra_to_integer(exponent);
  const int64_t m = datamunge_algebra_to_integer(modulus);
  if (m <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "modulus must be positive");
  if (e < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exponent must be nonnegative");
  b %= m;
  if (b < 0) b += m;
  int64_t result = 1 % m;
  while (e > 0) {
    if (e & 1) result = (result * b) % m;
    b = (b * b) % m;
    e >>= 1;
  }
  *out = (double)result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_mod_inverse(double a, double m, double* out) {
  const int64_t modulus = datamunge_algebra_to_integer(m);
  if (modulus <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "modulus must be positive");
  int64_t r0 = modulus;
  int64_t r1 = datamunge_algebra_to_integer(a) % modulus;
  if (r1 < 0) r1 += modulus;
  int64_t s0 = 0, s1 = 1;
  while (r1 != 0) {
    const int64_t q = r0 / r1;
    const int64_t r2 = r0 - q * r1;
    r0 = r1;
    r1 = r2;
    const int64_t s2 = s0 - q * s1;
    s0 = s1;
    s1 = s2;
  }
  if (r0 != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "a has no inverse mod m (gcd(a, m) != 1)");
  int64_t inv = s0 % modulus;
  if (inv < 0) inv += modulus;
  *out = (double)inv;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_crt(const double* remainders, size_t remainder_count, const double* moduli,
                                       size_t modulus_count, double* out) {
  if (remainder_count != modulus_count || remainder_count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "remainders/moduli must be the same nonzero size");
  const int64_t max_exact_modulus = (int64_t)1 << 53;
  int64_t m = datamunge_algebra_to_integer(moduli[0]);
  if (m <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "moduli must be positive");
  int64_t x = datamunge_algebra_to_integer(remainders[0]) % m;
  if (x < 0) x += m;
  for (size_t i = 1; i < remainder_count; ++i) {
    const int64_t mi = datamunge_algebra_to_integer(moduli[i]);
    if (mi <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "moduli must be positive");
    if (m > max_exact_modulus / mi)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "combined modulus exceeds exact double range (2^53)");
    const int64_t new_m = m * mi;
    int64_t ri = datamunge_algebra_to_integer(remainders[i]) % mi;
    if (ri < 0) ri += mi;
    const int64_t m_mod_mi = ((m % mi) + mi) % mi;
    double inverse;
    DATAMUNGE_TRY(datamunge_algebra_mod_inverse((double)m_mod_mi, (double)mi, &inverse));
    const int64_t inv = datamunge_algebra_to_integer(inverse);
    const int64_t diff = ((ri - x) % mi + mi) % mi;
    const int64_t t = (diff * inv) % mi;
    x = x + m * t;
    m = new_m;
    x %= m;
    if (x < 0) x += m;
  }
  *out = (double)x;
  return DATAMUNGE_OK;
}
