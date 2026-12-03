/** @file incircle.c
 *  @brief Exact four-coordinate determinant monomials accumulated as bounded dyadic integers. */
#include <datamunge/geometry/incircle.h>

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "incircle requires IEEE binary64");

/** @brief Magnitude words in units 2^-4296; 8448 bits exceed the 8398-bit 48-term bound. */
#define INCIRCLE_WORDS 264

/** @brief At most 53 mantissa bits times a power of two, with an independent sign. */
typedef struct incircle_dyadic {
  uint64_t mantissa; /**< At most 53 bits, zero for either signed zero. */
  int exponent;      /**< Binary exponent in [-1074, 971]. */
  int negative;      /**< Stored sign bit. */
} incircle_dyadic;

/** @brief Decodes a validated finite double exactly. */
static incircle_dyadic incircle_decode(double v) {
  uint64_t bits;
  memcpy(&bits, &v, 8);
  const unsigned e = (unsigned)((bits >> 52) & 2047);
  incircle_dyadic d;
  d.mantissa = (bits & 0xfffffffffffffULL) | (e ? 0x10000000000000ULL : 0);
  d.exponent = e ? (int)e - 1075 : -1074;
  d.negative = (int)(bits >> 63);
  return d;
}

/** @brief Adds one signed product of four decoded factors to the matching accumulator. */
static void incircle_term(uint32_t* positive, uint32_t* negative, const incircle_dyadic factors[4], int subtract) {
  uint32_t product[8] = {0};
  product[0] = 1;
  size_t length = 1;
  int shift = 4296;
  int sign = subtract;
  for (int k = 0; k < 4; ++k) {
    const incircle_dyadic* f = &factors[k];
    if (!f->mantissa) return;
    shift += f->exponent;
    sign ^= f->negative;
    const uint32_t words[2] = {(uint32_t)f->mantissa, (uint32_t)(f->mantissa >> 32)};
    uint32_t next[8] = {0};
    for (size_t i = 0; i < length; ++i) {
      uint64_t carry = 0;
      for (size_t j = 0; j < 2; ++j) {
        assert(i + j < 8);
        const uint64_t v = (uint64_t)product[i] * words[j] + next[i + j] + carry;
        next[i + j] = (uint32_t)v;
        carry = v >> 32;
      }
      if (carry) {
        assert(i + 2 < 8);
        next[i + 2] = (uint32_t)carry;
      }
    }
    memcpy(product, next, sizeof product);
    length = length + 2 < 8 ? length + 2 : 8;
    while (length > 1 && !product[length - 1]) --length;
  }
  uint32_t* sum = sign ? negative : positive;
  const unsigned base = (unsigned)shift / 32, bits = (unsigned)shift % 32;
  uint64_t carry = 0;
  for (size_t offset = 0; offset <= length || carry; ++offset) {
    uint32_t word = offset < length ? (uint32_t)((uint64_t)product[offset] << bits) : 0;
    if (bits && offset && offset <= length) word |= product[offset - 1] >> (32 - bits);
    assert(base + offset < INCIRCLE_WORDS);
    const uint64_t v = (uint64_t)sum[base + offset] + word + carry;
    sum[base + offset] = (uint32_t)v;
    carry = v >> 32;
  }
}

/** @brief Advances @p p to the next lexicographic permutation; returns 0 after the last one. */
static int incircle_next_permutation(unsigned p[4]) {
  int i = 2;
  while (i >= 0 && p[i] >= p[i + 1]) --i;
  if (i < 0) return 0;
  int j = 3;
  while (p[j] <= p[i]) --j;
  unsigned t = p[i];
  p[i] = p[j];
  p[j] = t;
  for (int l = i + 1, r = 3; l < r; ++l, --r) {
    t = p[l];
    p[l] = p[r];
    p[r] = t;
  }
  return 1;
}

datamunge_status datamunge_geometry_incircle_sign(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                  datamunge_geometry_Point2D c, datamunge_geometry_Point2D d,
                                                  int* out) {
  const datamunge_geometry_Point2D points[4] = {a, b, c, d};
  incircle_dyadic coordinates[4][2];
  for (size_t r = 0; r < 4; ++r) {
    if (!isfinite(points[r].x) || !isfinite(points[r].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "incircle: nonfinite coordinate");
    coordinates[r][0] = incircle_decode(points[r].x);
    coordinates[r][1] = incircle_decode(points[r].y);
  }
  uint32_t positive[INCIRCLE_WORDS] = {0}, negative[INCIRCLE_WORDS] = {0};
  unsigned permutation[4] = {0, 1, 2, 3};
  do {
    unsigned row_for_column[4] = {0};
    unsigned inversions = 0;
    for (unsigned r = 0; r < 4; ++r) {
      row_for_column[permutation[r]] = r;
      for (unsigned s = 0; s < r; ++s) inversions += permutation[s] > permutation[r];
    }
    for (unsigned square = 0; square < 2; ++square) {
      const incircle_dyadic q = coordinates[row_for_column[2]][square];
      const incircle_dyadic f[4] = {coordinates[row_for_column[0]][0], coordinates[row_for_column[1]][1], q, q};
      incircle_term(positive, negative, f, (int)(inversions % 2));
    }
  } while (incircle_next_permutation(permutation));
  for (size_t i = INCIRCLE_WORDS; i-- > 0;) {
    if (positive[i] > negative[i]) {
      *out = 1;
      return DATAMUNGE_OK;
    }
    if (positive[i] < negative[i]) {
      *out = -1;
      return DATAMUNGE_OK;
    }
  }
  *out = 0;
  return DATAMUNGE_OK;
}
