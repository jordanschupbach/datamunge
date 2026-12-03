/** @file orientation.c
 *  @brief Exact binary64 determinant signs via bounded aligned integer products. */
#include <datamunge/geometry/orientation.h>

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024
#error "exact orientation requires IEEE binary64 double"
#endif

/* Unsigned magnitude scaled by 2^-2148, enough for eight full-range products: a product has at
 * most 106 + 4090 = 4196 bits; eight terms need at most 4199, below 132 * 32 = 4224 bits. */
#define OR_WORDS 132

typedef struct or_magnitude {
  uint32_t w[OR_WORDS];
} or_magnitude;

/* A finite double as sign * mantissa * 2^exponent. */
typedef struct or_dyadic {
  uint64_t mantissa;
  int exponent;
  int negative;
} or_dyadic;

static or_dyadic or_decode(double value) {
  uint64_t bits;
  memcpy(&bits, &value, sizeof bits);
  const unsigned exponent = (unsigned)((bits >> 52) & 2047);
  or_dyadic d;
  d.mantissa = (bits & 0xfffffffffffffULL) | (exponent ? 0x10000000000000ULL : 0);
  d.exponent = exponent ? (int)exponent - 1075 : -1074;
  d.negative = (int)(bits >> 63);
  return d;
}

/* Adds one nonnegative mantissa product at its exact dyadic bit offset. */
static void or_add_product(or_magnitude* sum, const or_dyadic* a, const or_dyadic* b) {
  if (!a->mantissa || !b->mantissa) return;
  const uint32_t x[2] = {(uint32_t)a->mantissa, (uint32_t)(a->mantissa >> 32)};
  const uint32_t y[2] = {(uint32_t)b->mantissa, (uint32_t)(b->mantissa >> 32)};
  uint32_t product[4] = {0, 0, 0, 0};
  for (size_t i = 0; i < 2; ++i) {
    uint64_t carry = 0;
    for (size_t j = 0; j < 2; ++j) {
      const uint64_t value = (uint64_t)x[i] * y[j] + product[i + j] + carry;
      product[i + j] = (uint32_t)value;
      carry = value >> 32;
    }
    product[i + 2] = (uint32_t)carry;
  }
  const unsigned shift = (unsigned)(a->exponent + b->exponent + 2148);
  const unsigned base = shift / 32, bits = shift % 32;
  uint64_t carry = 0;
  for (size_t offset = 0; offset < 5 || carry; ++offset) {
    uint32_t word = offset < 4 ? (uint32_t)((uint64_t)product[offset] << bits) : 0;
    if (bits && offset > 0 && offset <= 4) word |= product[offset - 1] >> (32 - bits);
    assert(base + offset < OR_WORDS);
    const uint64_t value = (uint64_t)sum->w[base + offset] + word + carry;
    sum->w[base + offset] = (uint32_t)value;
    carry = value >> 32;
  }
}

static void or_term(or_magnitude* positive, or_magnitude* negative, const or_dyadic* x, const or_dyadic* y,
                    int subtract) {
  or_add_product(((x->negative != y->negative) != subtract) ? negative : positive, x, y);
}

/* Exact |(b - a) x (p - q)| in fixed 2^-2148 units with its sign. */
static datamunge_status or_cross_magnitude(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                           datamunge_geometry_Point2D p, datamunge_geometry_Point2D q,
                                           or_magnitude* words, int* sign_out) {
  const double values[8] = {a.x, a.y, b.x, b.y, p.x, p.y, q.x, q.y};
  for (int i = 0; i < 8; ++i)
    if (!isfinite(values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross_difference_sign: nonfinite coordinate");
  const or_dyadic ax = or_decode(a.x), ay = or_decode(a.y), bx = or_decode(b.x), by = or_decode(b.y),
                  px = or_decode(p.x), py = or_decode(p.y), qx = or_decode(q.x), qy = or_decode(q.y);
  or_magnitude positive, negative;
  memset(&positive, 0, sizeof positive);
  memset(&negative, 0, sizeof negative);
  or_term(&positive, &negative, &bx, &py, 0);
  or_term(&positive, &negative, &bx, &qy, 1);
  or_term(&positive, &negative, &ax, &py, 1);
  or_term(&positive, &negative, &ax, &qy, 0);
  or_term(&positive, &negative, &by, &px, 1);
  or_term(&positive, &negative, &by, &qx, 0);
  or_term(&positive, &negative, &ay, &px, 0);
  or_term(&positive, &negative, &ay, &qx, 1);
  int sign = 0;
  for (size_t i = OR_WORDS; i-- > 0;) {
    if (positive.w[i] != negative.w[i]) {
      sign = positive.w[i] > negative.w[i] ? 1 : -1;
      break;
    }
  }
  memset(words, 0, sizeof *words);
  *sign_out = sign;
  if (!sign) return DATAMUNGE_OK;
  const or_magnitude* large = sign > 0 ? &positive : &negative;
  const or_magnitude* small = sign > 0 ? &negative : &positive;
  uint64_t borrow = 0;
  for (size_t i = 0; i < OR_WORDS; ++i) {
    const uint64_t lower = (uint64_t)small->w[i] + borrow;
    words->w[i] = (uint32_t)((uint64_t)large->w[i] - lower);
    borrow = (uint64_t)large->w[i] < lower;
  }
  return DATAMUNGE_OK;
}

/* Normalized leading words of a nonzero magnitude and the omitted word exponent. */
static long double or_leading(const or_magnitude* x, int* exponent) {
  size_t high = OR_WORDS - 1;
  while (!x->w[high]) --high;
  long double value = x->w[high];
  if (high) value += ldexpl((long double)x->w[high - 1], -32);
  if (high > 1) value += ldexpl((long double)x->w[high - 2], -64);
  *exponent = (int)high * 32;
  return value;
}

datamunge_status datamunge_geometry_orientation_sign(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                     datamunge_geometry_Point2D c, int* out) {
  const double values[6] = {a.x, a.y, b.x, b.y, c.x, c.y};
  for (int i = 0; i < 6; ++i)
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "orientation: nonfinite coordinate");
  const or_dyadic ax = or_decode(a.x), ay = or_decode(a.y), bx = or_decode(b.x), by = or_decode(b.y),
                  cx = or_decode(c.x), cy = or_decode(c.y);
  or_magnitude positive, negative;
  memset(&positive, 0, sizeof positive);
  memset(&negative, 0, sizeof negative);
  or_term(&positive, &negative, &bx, &cy, 0);
  or_term(&positive, &negative, &bx, &ay, 1);
  or_term(&positive, &negative, &ax, &cy, 1);
  or_term(&positive, &negative, &by, &cx, 1);
  or_term(&positive, &negative, &by, &ax, 0);
  or_term(&positive, &negative, &ay, &cx, 0);
  for (size_t i = OR_WORDS; i-- > 0;) {
    if (positive.w[i] > negative.w[i]) {
      *out = 1;
      return DATAMUNGE_OK;
    }
    if (positive.w[i] < negative.w[i]) {
      *out = -1;
      return DATAMUNGE_OK;
    }
  }
  *out = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_cross_difference_sign(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                          datamunge_geometry_Point2D p, datamunge_geometry_Point2D q,
                                                          int* out) {
  or_magnitude words;
  return or_cross_magnitude(a, b, p, q, &words, out);
}

datamunge_status datamunge_geometry_cross_difference_ratio(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b,
                                                           datamunge_geometry_Point2D p, datamunge_geometry_Point2D q,
                                                           datamunge_geometry_Point2D c, datamunge_geometry_Point2D d,
                                                           datamunge_geometry_Point2D r, datamunge_geometry_Point2D s,
                                                           long double* out) {
  or_magnitude numerator, denominator;
  int ns = 0, ds = 0;
  DATAMUNGE_TRY(or_cross_magnitude(a, b, p, q, &numerator, &ns));
  DATAMUNGE_TRY(or_cross_magnitude(c, d, r, s, &denominator, &ds));
  if (!ds) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "cross quotient: exact zero denominator");
  if (!ns) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  int ne = 0, ve = 0;
  const long double n = or_leading(&numerator, &ne);
  const long double v = or_leading(&denominator, &ve);
  const long double result = ldexpl(n / v, ne - ve) * (ns * ds);
  if (!isfinite(result) || result == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "cross quotient: widened range");
  *out = result;
  return DATAMUNGE_OK;
}
