/** @file integer_arithmetic.c
 *  @brief Division-based integer roots and decimal conversion (integer_arithmetic.h). */
#include <datamunge/algorithms/integer_arithmetic.h>

uint64_t datamunge_algorithms_integer_sqrt_u64(uint64_t n) {
  uint64_t low = 0, high = (uint64_t)1 << 32;
  while (low + 1 < high) {
    const uint64_t middle = low + (high - low) / 2;
    if (middle <= n / middle)
      low = middle;
    else
      high = middle;
  }
  return low;
}

static unsigned bit_width64(uint64_t x) {
  unsigned w = 0;
  while (x) {
    ++w;
    x >>= 1;
  }
  return w;
}

uint64_t datamunge_algorithms_integer_sqrt_u128(datamunge_algorithms_uint128 n) {
  uint64_t upper;
  unsigned bits;
  datamunge_algorithms_uint128 high, low;
  if (!n) return 0;
  upper = (uint64_t)(n >> 64);
  bits = upper ? 64 + bit_width64(upper) : bit_width64((uint64_t)n);
  high = (datamunge_algorithms_uint128)1 << ((bits + 1) / 2);
  low = high / 2;
  while (low + 1 < high) {
    const datamunge_algorithms_uint128 middle = low + (high - low) / 2;
    if (middle <= n / middle)
      low = middle;
    else
      high = middle;
  }
  return (uint64_t)low;
}

size_t datamunge_algorithms_uint128_text(datamunge_algorithms_uint128 value,
                                         char* out) {
  char digits[40];
  size_t n = 0, i;
  do {
    digits[n++] = (char)('0' + (int)(value % 10));
    value /= 10;
  } while (value);
  for (i = 0; i < n; ++i) out[i] = digits[n - 1 - i];
  out[n] = '\0';
  return n;
}

size_t datamunge_algorithms_int128_text(datamunge_algorithms_int128 value,
                                        char* out) {
  const datamunge_algorithms_uint128 magnitude =
      value < 0 ? (datamunge_algorithms_uint128)(-(value + 1)) + 1 : (datamunge_algorithms_uint128)value;
  if (value < 0) {
    out[0] = '-';
    return 1 + datamunge_algorithms_uint128_text(magnitude, out + 1);
  }
  return datamunge_algorithms_uint128_text(magnitude, out);
}
