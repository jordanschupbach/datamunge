/** @file division.c
 *  @brief Exact 64-bit register division and guarded floating-estimate/exact-correction
 *         histories. 128-bit values use portable two-word arithmetic.
 */
#include <datamunge/algorithms/division.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#include "../base/platform/int128.h"

typedef datamunge_algorithms_DivisionWideValue Wide;
typedef datamunge_algorithms_DivisionAnalysis Analysis;

/** @brief A 128-bit two's complement register. */
typedef struct Reg {
  uint64_t hi; /**< High word. */
  uint64_t lo; /**< Low word. */
} Reg;

/** @brief Whether @p r is negative.  @return Nonzero when the top bit is set. */
static bool reg_negative(Reg r) { return (r.hi >> 63) != 0; }

/** @brief r + d (d unsigned 64-bit).  @return The sum. */
static Reg reg_add(Reg r, uint64_t d) {
  const uint64_t lo = r.lo + d;
  r.hi += lo < r.lo;
  r.lo = lo;
  return r;
}

/** @brief r - d (d unsigned 64-bit).  @return The difference. */
static Reg reg_sub(Reg r, uint64_t d) {
  r.hi -= r.lo < d;
  r.lo -= d;
  return r;
}

/** @brief Magnitude/sign of a signed register.  @return The wide value. */
static Wide signed_wide(Reg r) {
  Wide w;
  w.negative = reg_negative(r);
  if (w.negative) {
    w.low = ~r.lo + 1;
    w.high = ~r.hi + (w.low == 0);
  } else {
    w.low = r.lo;
    w.high = r.hi;
  }
  return w;
}

/** @brief Exact unsigned 64x64 product as a wide value.  @return The product. */
static Wide product_wide(uint64_t a, uint64_t b) {
  Wide w;
  w.high = datamunge_mul64(a, b, &w.low);
  w.negative = false;
  return w;
}

/** @brief Whether the unsigned wide @p w exceeds @p n.  @return The comparison. */
static bool wide_greater(Wide w, uint64_t n) { return w.high != 0 || w.low > n; }

/** @brief Capture policy check.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status admit(size_t count, size_t cap) {
  if (cap && count > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "integer division: capture quota");
  return DATAMUNGE_OK;
}

double datamunge_algorithms_division_wide_approximation(Wide value) {
  double result;
  if (value.high == 0) {
    result = (double)value.low;
  } else {
    int s = 0;
    while (!((value.high << s) >> 63)) ++s;
    uint64_t top = s ? (value.high << s) | (value.low >> (64 - s)) : value.high;
    const uint64_t rest = s ? value.low << s : value.low;
    top |= rest != 0; /* sticky bit: keeps round-to-nearest-even of the full value */
    result = ldexp((double)top, 64 - s);
  }
  return value.negative ? -result : result;
}

size_t datamunge_algorithms_division_wide_decimal(Wide value, char* out) {
  uint32_t limb[4] = {(uint32_t)(value.high >> 32), (uint32_t)value.high, (uint32_t)(value.low >> 32),
                      (uint32_t)value.low};
  if (!(limb[0] | limb[1] | limb[2] | limb[3])) {
    out[0] = '0';
    out[1] = '\0';
    return 1;
  }
  char digits[DATAMUNGE_ALGORITHMS_DIVISION_DECIMAL_SIZE];
  size_t n = 0;
  while (limb[0] | limb[1] | limb[2] | limb[3]) {
    uint64_t rem = 0;
    for (int i = 0; i < 4; ++i) {
      const uint64_t cur = (rem << 32) | limb[i];
      limb[i] = (uint32_t)(cur / 10);
      rem = cur % 10;
    }
    digits[n++] = (char)('0' + rem);
  }
  size_t k = 0;
  if (value.negative) out[k++] = '-';
  while (n) out[k++] = digits[--n];
  out[k] = '\0';
  return k;
}

/** @brief Compare-before-subtract restoring division.
 *  @param n Dividend.  @param d Divisor.  @param out Optional trace (steps appended).
 *  @return The analysis. */
static Analysis restoring(uint64_t n, uint64_t d, datamunge_algorithms_RestoringDivisionTrace* out) {
  Analysis a;
  memset(&a, 0, sizeof a);
  if (!d) return a;
  a.valid_divisor = true;
  uint64_t q = 0, r = 0;
  for (int bit = 63; bit >= 0; --bit) {
    datamunge_algorithms_RestoringDivisionStep s;
    s.bit = bit;
    s.quotient_before = q;
    s.remainder_before = r;
    r = (r << 1) | ((n >> bit) & 1);
    s.shifted = r;
    ++a.comparison_tests;
    s.subtracted = r >= d;
    if (s.subtracted) {
      r -= d;
      q |= (uint64_t)1 << bit;
      ++a.subtractions;
    } else
      ++a.hypothetical_restores;
    s.quotient_after = q;
    s.remainder_after = r;
    ++a.bit_steps;
    if (out) out->steps[out->step_count++] = s;
  }
  a.result.quotient = q;
  a.result.remainder = r;
  a.result.iterations = 64;
  return a;
}

/** @brief Signed-register non-restoring division.
 *  @param n Dividend.  @param d Divisor.  @param out Optional trace.
 *  @return The analysis. */
static Analysis nonrestoring(uint64_t n, uint64_t d, datamunge_algorithms_NonRestoringDivisionTrace* out) {
  Analysis a;
  memset(&a, 0, sizeof a);
  if (!d) return a;
  a.valid_divisor = true;
  Reg remainder = {0, 0};
  uint64_t q = n;
  for (int i = 0; i < 64; ++i) {
    datamunge_algorithms_NonRestoringDivisionStep s;
    s.bit = 63 - i;
    s.quotient_before = q;
    s.incoming = (q >> 63) & 1;
    s.before = signed_wide(remainder);
    remainder.hi = (remainder.hi << 1) | (remainder.lo >> 63);
    remainder.lo = (remainder.lo << 1) | (uint64_t)s.incoming;
    s.shifted = signed_wide(remainder);
    q <<= 1;
    s.subtracted = !reg_negative(remainder);
    ++a.comparison_tests;
    if (s.subtracted) {
      remainder = reg_sub(remainder, d);
      ++a.subtractions;
    } else {
      remainder = reg_add(remainder, d);
      ++a.additions;
    }
    s.after = signed_wide(remainder);
    s.output_bit = !reg_negative(remainder);
    ++a.comparison_tests;
    if (s.output_bit) q |= 1;
    s.quotient_after = q;
    ++a.bit_steps;
    if (out) out->steps[out->step_count++] = s;
  }
  if (out) out->final_before = signed_wide(remainder);
  ++a.comparison_tests;
  const bool correct = reg_negative(remainder);
  if (correct) {
    remainder = reg_add(remainder, d);
    ++a.additions;
  }
  if (out) {
    out->final_corrected = correct;
    out->final_after = signed_wide(remainder);
  }
  a.result.quotient = q;
  a.result.remainder = remainder.lo;
  a.result.iterations = 64;
  return a;
}

/** @brief Admits one more Newton history record.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status record(datamunge_algorithms_IntegerNewtonDivisionTrace* out, size_t cap) {
  if (!out) return DATAMUNGE_OK;
  if (out->captured_entries == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "integer Newton: count overflow");
  DATAMUNGE_TRY(admit(out->captured_entries + 1, cap));
  ++out->captured_entries;
  return DATAMUNGE_OK;
}

/** @brief Appends a check to the trace.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status push_check(datamunge_algorithms_IntegerNewtonDivisionTrace* out, size_t* capacity,
                                   const datamunge_algorithms_IntegerNewtonCheck* check) {
  if (out->check_count == *capacity) {
    const size_t next = *capacity ? 2 * *capacity : 8;
    void* p = datamunge_realloc(out->checks, next * sizeof *check);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "integer Newton: out of memory");
    out->checks = (datamunge_algorithms_IntegerNewtonCheck*)p;
    *capacity = next;
  }
  out->checks[out->check_count++] = *check;
  return DATAMUNGE_OK;
}

/** @brief Five double reciprocal updates, guarded conversion and exact corrections.
 *  @param n Dividend.  @param d Divisor.  @param out Optional trace.  @param cap History cap.
 *  @param a Receives the analysis.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status newton(uint64_t n, uint64_t d, datamunge_algorithms_IntegerNewtonDivisionTrace* out,
                               size_t cap, Analysis* a) {
  size_t capacity = 0;
  if (out) {
    DATAMUNGE_TRY(admit(10, cap));
    out->dividend = n;
    out->divisor = d;
    out->captured_entries = 10;
  }
  memset(a, 0, sizeof *a);
  if (!d) return DATAMUNGE_OK;
  a->valid_divisor = true;
  if (n < d) {
    a->result.remainder = n;
    return DATAMUNGE_OK;
  }
  const double denominator = (double)d;
  double r = 1. / denominator;
  if (out) {
    out->rounded_denominator = denominator;
    out->seed = r;
  }
  for (int i = 0; i < 5; ++i) {
    DATAMUNGE_TRY(record(out, cap));
    datamunge_algorithms_NewtonReciprocalStep s;
    DATAMUNGE_TRY(datamunge_algorithms_newton_reciprocal_step(denominator, r, &s));
    r = s.after;
    ++a->reciprocal_updates;
    if (out) out->steps[out->step_count++] = s;
  }
  const double estimate = (double)n * r;
  if (!isfinite(estimate) || estimate < 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "integer Newton: invalid quotient estimate");
  const bool clamped = estimate >= 0x1p64;
  uint64_t q = clamped ? UINT64_MAX : (uint64_t)estimate;
  if (out) {
    out->reciprocal = r;
    out->quotient_estimate = estimate;
    out->initial_quotient = q;
    out->estimate_clamped = clamped;
  }
  for (;;) {
    DATAMUNGE_TRY(record(out, cap));
    datamunge_algorithms_IntegerNewtonCheck check;
    check.downward = true;
    check.quotient_before = q;
    check.tested_product = product_wide(q, d);
    check.changed = wide_greater(check.tested_product, n);
    ++a->comparison_tests;
    if (check.changed) {
      --q;
      ++a->decrements;
    }
    check.quotient_after = q;
    if (out) DATAMUNGE_TRY(push_check(out, &capacity, &check));
    if (!check.changed) break;
  }
  for (;;) {
    DATAMUNGE_TRY(record(out, cap));
    datamunge_algorithms_IntegerNewtonCheck check;
    check.downward = false;
    check.quotient_before = q;
    if (q == UINT64_MAX) {
      check.tested_product.high = d;
      check.tested_product.low = 0;
      check.tested_product.negative = false;
    } else {
      check.tested_product = product_wide(q + 1, d);
    }
    check.changed = !wide_greater(check.tested_product, n);
    ++a->comparison_tests;
    if (check.changed) {
      ++q;
      ++a->increments;
    }
    check.quotient_after = q;
    if (out) DATAMUNGE_TRY(push_check(out, &capacity, &check));
    if (!check.changed) break;
  }
  a->result.quotient = q;
  a->result.remainder = n - q * d;
  a->result.iterations = 5;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_IntegerNewtonDivisionTrace_free(datamunge_algorithms_IntegerNewtonDivisionTrace* t) {
  if (!t) return;
  datamunge_free(t->checks);
  memset(t, 0, sizeof *t);
}

Analysis datamunge_algorithms_restoring_division_analyze(uint64_t dividend, uint64_t divisor) {
  return restoring(dividend, divisor, NULL);
}

Analysis datamunge_algorithms_non_restoring_division_analyze(uint64_t dividend, uint64_t divisor) {
  return nonrestoring(dividend, divisor, NULL);
}

datamunge_status datamunge_algorithms_integer_newton_division_analyze(uint64_t dividend, uint64_t divisor,
                                                                     Analysis* out) {
  return newton(dividend, divisor, NULL, 0, out);
}

datamunge_status datamunge_algorithms_restoring_division_trace(uint64_t dividend, uint64_t divisor, size_t max_entries,
                                                              datamunge_algorithms_RestoringDivisionTrace* out) {
  memset(out, 0, sizeof *out);
  const size_t count = 5 + (divisor ? 64 : 0);
  DATAMUNGE_TRY(admit(count, max_entries));
  out->dividend = dividend;
  out->divisor = divisor;
  out->captured_entries = count;
  out->analysis = restoring(dividend, divisor, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_non_restoring_division_trace(
    uint64_t dividend, uint64_t divisor, size_t max_entries, datamunge_algorithms_NonRestoringDivisionTrace* out) {
  memset(out, 0, sizeof *out);
  const size_t count = 6 + (divisor ? 64 : 0);
  DATAMUNGE_TRY(admit(count, max_entries));
  out->dividend = dividend;
  out->divisor = divisor;
  out->captured_entries = count;
  out->analysis = nonrestoring(dividend, divisor, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_integer_newton_division_trace(
    uint64_t dividend, uint64_t divisor, size_t max_entries, datamunge_algorithms_IntegerNewtonDivisionTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_IntegerNewtonDivisionTrace t;
  memset(&t, 0, sizeof t);
  Analysis a;
  const datamunge_status s = newton(dividend, divisor, &t, max_entries, &a);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_IntegerNewtonDivisionTrace_free(&t);
    return s;
  }
  t.analysis = a;
  *out = t;
  return DATAMUNGE_OK;
}

static const datamunge_algorithms_DivisionPair newton_pairs[4] = {
    {100, 7}, {1000000, 999}, {123456789, 12345}, {UINT64_MAX, 7}};
static const datamunge_algorithms_DivisionPair nonrestoring_pairs[4] = {
    {217, 13}, {100, 7}, {1000000, 999}, {UINT64_MAX, 3}};
static const uint64_t work_dividends[6] = {217, 4096, 65535, 1000000, 16777215, 4294967295u};

const datamunge_algorithms_DivisionPair* datamunge_algorithms_integer_newton_demo_pairs(size_t* count) {
  *count = 4;
  return newton_pairs;
}

const datamunge_algorithms_DivisionPair* datamunge_algorithms_nonrestoring_demo_pairs(size_t* count) {
  *count = 4;
  return nonrestoring_pairs;
}

const uint64_t* datamunge_algorithms_division_work_dividends(size_t* count) {
  *count = 6;
  return work_dividends;
}
