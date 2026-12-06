/** @file int128.h
 *  @brief Private portability layer: 64 x 64 -> 128-bit products and 128-bit remainders.
 *
 *  Library-internal (not installed). Uses unsigned __int128 where the compiler has it (GCC,
 *  Clang), _umul128 on MSVC x64, and a portable 32-bit split elsewhere.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_INT128_H
#define DATAMUNGE_BASE_PLATFORM_INT128_H

#include <stdint.h>

#if defined(__SIZEOF_INT128__) && !defined(DATAMUNGE_SOFTWARE_INT128)
__extension__ typedef unsigned __int128 datamunge_u128;
#define DATAMUNGE_HAVE_U128 1
#elif defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

/** @brief High 64 bits of a * b; *low receives the low 64 bits. */
static inline uint64_t datamunge_mul64(uint64_t a, uint64_t b, uint64_t* low) {
#if defined(DATAMUNGE_HAVE_U128)
  const datamunge_u128 p = (datamunge_u128)a * b;
  *low = (uint64_t)p;
  return (uint64_t)(p >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
  uint64_t high;
  *low = _umul128(a, b, &high);
  return high;
#else
  const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
  const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
  *low = (mid << 32) | (p00 & 0xffffffffu);
  return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

/** @brief (high * 2^64 + low) mod m for m > 0 (any high). */
static inline uint64_t datamunge_mod128(uint64_t high, uint64_t low, uint64_t m) {
#if defined(DATAMUNGE_HAVE_U128)
  return (uint64_t)((((datamunge_u128)high << 64) | low) % m);
#else
  /* shift-subtract, one bit at a time, from the top of the 128-bit value */
  uint64_t r = high % m;
  for (int bit = 63; bit >= 0; --bit) {
    const uint64_t carry = r >> 63;
    r = (r << 1) | ((low >> bit) & 1u);
    if (carry || r >= m) r -= m;
  }
  return r;
#endif
}

/** @brief a * b mod m for m > 0. */
static inline uint64_t datamunge_mulmod64(uint64_t a, uint64_t b, uint64_t m) {
  uint64_t low;
  const uint64_t high = datamunge_mul64(a, b, &low);
  return datamunge_mod128(high, low, m);
}

#endif /* DATAMUNGE_BASE_PLATFORM_INT128_H */
