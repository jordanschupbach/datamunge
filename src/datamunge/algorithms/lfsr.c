/** @file lfsr.c
 *  @brief LFSR generation, period search, linear complexity profiles and the Geffe combiner (see lfsr.h). */
#include <datamunge/algorithms/lfsr.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Parity of the set bits of @p x (popcount & 1). */
static uint64_t lfsr_parity(uint64_t x) {
  x ^= x >> 32;
  x ^= x >> 16;
  x ^= x >> 8;
  x ^= x >> 4;
  x ^= x >> 2;
  x ^= x >> 1;
  return x & 1u;
}

datamunge_status datamunge_algorithms_lfsr_sequence(const int* connection, size_t connection_size, const int* seed,
                                                    size_t seed_size, size_t n, int* out) {
  if (connection_size == 0 || connection[0] != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_sequence: the connection polynomial must start with 1");
  const size_t L = connection_size - 1;
  if (seed_size != L)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_sequence: the seed must hold one bit per register stage");
  for (size_t i = 0; i < L && i < n; ++i) out[i] = seed[i] & 1;
  for (size_t i = L; i < n; ++i) {
    int bit = 0;
    for (size_t j = 1; j <= L; ++j) bit ^= connection[j] & out[i - j];
    out[i] = bit;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lfsr_period(const int* connection, size_t connection_size, const int* seed,
                                                  size_t seed_size, long long max_steps, long long* out) {
  if (connection_size < 2 || connection[0] != 1 || (connection[connection_size - 1] & 1) == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_period: the connection polynomial must be {1, ..., 1}");
  const size_t L = connection_size - 1;
  if (L > 62) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_period: at most 62 stages");
  if (seed_size != L)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_period: the seed must hold one bit per register stage");
  uint64_t taps = 0, state = 0;
  for (size_t j = 1; j <= L; ++j)
    if (connection[j] & 1) taps |= (uint64_t)1 << (j - 1);
  for (size_t j = 0; j < L; ++j)
    if (seed[L - 1 - j] & 1) state |= (uint64_t)1 << j;
  if (state == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_period: the all-zero seed never moves");
  const uint64_t mask = ((uint64_t)1 << L) - 1;
  const uint64_t start = state;
  for (long long step = 1; step <= max_steps; ++step) {
    state = ((state << 1) | lfsr_parity(state & taps)) & mask;
    if (state == start) {
      *out = step;
      return DATAMUNGE_OK;
    }
  }
  *out = 0;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_lfsr_seed(long long code, int length, int* out) {
  for (int i = 0; i < length; ++i) out[i] = (int)((code >> i) & 1);
}

datamunge_status datamunge_algorithms_lfsr_correlation_scan(const int* connection, size_t connection_size,
                                                            const int* observed, size_t observed_size, int* score) {
  if (connection_size == 0 || connection[0] != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "lfsr_correlation_scan: the connection polynomial must start with 1");
  const size_t L = connection_size - 1;
  if (L == 0 || L > 30) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lfsr_correlation_scan: need 1 to 30 stages");
  uint64_t taps = 0;
  for (size_t j = 1; j <= L; ++j)
    if (connection[j] & 1) taps |= (uint64_t)1 << (j - 1);
  const uint64_t mask = ((uint64_t)1 << L) - 1;
  const size_t head = L < observed_size ? L : observed_size;
  for (uint64_t code = 0; code <= mask; ++code) {
    int agree = 0;
    uint64_t state = 0;
    for (size_t i = 0; i < L; ++i) {
      const uint64_t bit = (code >> i) & 1;
      if (i < head && (observed[i] == 0 || observed[i] == 1)) agree += (int)bit == observed[i];
      state = (state << 1) | bit;
    }
    for (size_t i = L; i < observed_size; ++i) {
      const uint64_t bit = lfsr_parity(state & taps);
      if (observed[i] == 0 || observed[i] == 1) agree += (int)bit == observed[i];
      state = ((state << 1) | bit) & mask;
    }
    score[code] = agree;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_linear_complexity_profile(const int* s, size_t n, int* profile) {
  if (n + 1 > (size_t)PTRDIFF_MAX / (3 * sizeof(int))) return DATAMUNGE_NO_MEMORY;
  int* buf = datamunge_alloc(3 * (n + 1) * sizeof(int));
  if (!buf) return DATAMUNGE_NO_MEMORY;
  memset(buf, 0, 3 * (n + 1) * sizeof(int));
  int *c = buf, *b = buf + (n + 1), *t = buf + 2 * (n + 1);
  c[0] = b[0] = 1;
  size_t L = 0, m = 1;
  for (size_t i = 0; i < n; ++i) {
    int d = s[i] & 1;
    for (size_t j = 1; j <= L; ++j) d ^= c[j] & s[i - j];
    if (d == 0) {
      ++m;
    } else if (2 * L <= i) {
      memcpy(t, c, (n + 1) * sizeof(int));
      for (size_t j = 0; j + m <= n; ++j) c[j + m] ^= b[j];
      L = i + 1 - L;
      int* sw = b;
      b = t;
      t = sw;
      m = 1;
    } else {
      for (size_t j = 0; j + m <= n; ++j) c[j + m] ^= b[j];
      ++m;
    }
    profile[i] = (int)L;
  }
  datamunge_free(buf);
  return DATAMUNGE_OK;
}

double datamunge_algorithms_expected_linear_complexity(size_t n) {
  if (n == 0) return 0.0;
  const double nd = (double)n;
  return nd / 2.0 + (4.0 + (double)(n % 2)) / 18.0 - ldexp(nd / 3.0 + 2.0 / 9.0, -(int)(n < 2000 ? n : 2000));
}

void datamunge_algorithms_geffe_sequence(const int* x1, size_t n1, const int* x2, size_t n2, const int* x3, size_t n3,
                                         int* out) {
  size_t n = n1 < n2 ? n1 : n2;
  n = n < n3 ? n : n3;
  for (size_t i = 0; i < n; ++i) out[i] = (x2[i] & 1) ? (x1[i] & 1) : (x3[i] & 1);
}

void datamunge_algorithms_bytes_to_bits(datamunge_text text, int* out) {
  size_t at = 0;
  for (size_t i = 0; i < text.size; ++i) {
    const unsigned char byte = (unsigned char)text.data[i];
    for (int k = 7; k >= 0; --k) out[at++] = (byte >> k) & 1;
  }
}

void datamunge_algorithms_bits_to_bytes(const int* bits, size_t n, char* out) {
  const size_t bytes = (n + 7) / 8;
  if (bytes) memset(out, 0, bytes);
  for (size_t i = 0; i < n; ++i)
    if (bits[i] & 1) out[i / 8] = (char)((unsigned char)out[i / 8] | (0x80u >> (i % 8)));
}

void datamunge_algorithms_xor_bits(const int* a, size_t na, const int* b, size_t nb, int* out) {
  const size_t n = na < nb ? na : nb;
  for (size_t i = 0; i < n; ++i) out[i] = (a[i] ^ b[i]) & 1;
}
