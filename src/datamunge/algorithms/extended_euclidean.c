/** @file extended_euclidean.c
 *  @brief Shared signed 128-bit Euclid execution, checked narrowing and raw row capture.
 */
#include <datamunge/algorithms/extended_euclidean.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/wide_integer.h"

#include <string.h>

typedef datamunge_algorithms_int128 wide;


static datamunge_status euclid_coefficient(wide value, int64_t* out) {
  if (dm_i128_cmp(value, dm_i128_word(INT64_MIN)) < 0 ||
      dm_i128_cmp(value, dm_i128_word(INT64_MAX)) > 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "extended Euclid: final coefficient exceeds int64");
  *out = dm_i128_narrow(value);
  return DATAMUNGE_OK;
}

/** @brief Admits whole rows (and grows the row array) before they are written. */
static datamunge_status euclid_admit(datamunge_algorithms_EuclidTrace* trace, size_t additional, size_t cap,
                                     size_t* capacity) {
  if (!trace) return DATAMUNGE_OK;
  if (additional > SIZE_MAX - trace->captured_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclid row count overflow");
  const size_t count = trace->captured_entries + additional;
  if (cap && count > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclid row capture limit exceeded");
  if (count > *capacity) {
    size_t next = *capacity ? *capacity * 2 : 8;
    if (next < count) next = count;
    datamunge_algorithms_EuclidRow* rows =
        (datamunge_algorithms_EuclidRow*)datamunge_realloc(trace->rows, next * sizeof *rows);
    if (!rows) return datamunge_error(DATAMUNGE_NO_MEMORY, "Euclid: out of memory");
    trace->rows = rows;
    *capacity = next;
  }
  trace->captured_entries = count;
  return DATAMUNGE_OK;
}

static void euclid_push(datamunge_algorithms_EuclidTrace* trace, wide r, wide s, wide t, wide q, bool divided) {
  datamunge_algorithms_EuclidRow* row = &trace->rows[trace->row_count++];
  row->remainder = r;
  row->s = s;
  row->t = t;
  row->quotient = q;
  row->divided = divided;
}

static datamunge_status euclid_execute(int64_t a, int64_t b, datamunge_algorithms_EuclidTrace* trace, size_t cap,
                                       datamunge_algorithms_EuclidOutcome* result) {
  const wide zero = dm_i128_word(0), one = dm_i128_word(1);
  wide old_r = dm_i128_word(a), r = dm_i128_word(b), old_s = one, s = zero, old_t = zero, t = one;
  datamunge_algorithms_EuclidOutcome out;
  size_t capacity = 0;
  memset(&out, 0, sizeof out);
  if (trace) {
    DATAMUNGE_TRY(euclid_admit(trace, 2, cap, &capacity));
    euclid_push(trace, old_r, old_s, old_t, zero, false);
    euclid_push(trace, r, s, t, zero, false);
  }
  while (dm_i128_cmp(r, zero) != 0) {
    DATAMUNGE_TRY(euclid_admit(trace, 1, cap, &capacity));
    const wide q = dm_i128_div(old_r, r);
    const wide next_r = dm_i128_sub(old_r, dm_i128_mul(q, r));
    const wide next_s = dm_i128_sub(old_s, dm_i128_mul(q, s));
    const wide next_t = dm_i128_sub(old_t, dm_i128_mul(q, t));
    ++out.work.divisions;
    out.work.coefficient_updates += 2;
    if (trace) euclid_push(trace, next_r, next_s, next_t, q, true);
    old_r = r;
    r = next_r;
    old_s = s;
    s = next_s;
    old_t = t;
    t = next_t;
  }
  if (dm_i128_negative(old_r)) {
    old_r = dm_i128_neg(old_r);
    old_s = dm_i128_neg(old_s);
    old_t = dm_i128_neg(old_t);
    out.work.sign_normalized = true;
  }
  out.certificate.gcd = datamunge_algorithms_uint128_low(datamunge_algorithms_int128_bits(old_r));
  DATAMUNGE_TRY(euclid_coefficient(old_s, &out.certificate.x));
  DATAMUNGE_TRY(euclid_coefficient(old_t, &out.certificate.y));
  *result = out;
  return DATAMUNGE_OK;
}

static datamunge_status euclid_modulus(int64_t m) {
  if (m <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "modular_inverse: modulus must be positive");
  return DATAMUNGE_OK;
}

static datamunge_status euclid_inverse(const datamunge_algorithms_ExtendedGcdCertificate* c, int64_t m,
                                       int64_t* out) {
  if (c->gcd != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "modular_inverse: value and modulus are not coprime");
  int64_t result = c->x % m;
  if (result < 0) result += m;
  *out = result;
  return DATAMUNGE_OK;
}

static uint64_t euclid_magnitude(int64_t value) {
  const uint64_t word = (uint64_t)value;
  return value < 0 ? (uint64_t)0 - word : word;
}

void datamunge_algorithms_EuclidTrace_free(datamunge_algorithms_EuclidTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->rows);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_ModularInverseTrace_free(datamunge_algorithms_ModularInverseTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_EuclidTrace_free(&trace->euclid);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_extended_gcd(int64_t a, int64_t b, datamunge_algorithms_ExtendedGcd* out) {
  datamunge_algorithms_EuclidOutcome o;
  DATAMUNGE_TRY(euclid_execute(a, b, NULL, 0, &o));
  if (o.certificate.gcd > (uint64_t)INT64_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "extended_gcd: gcd exceeds signed int64; use extended_gcd_certificate");
  out->gcd = (int64_t)o.certificate.gcd;
  out->x = o.certificate.x;
  out->y = o.certificate.y;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_extended_gcd_certificate(int64_t a, int64_t b,
                                                               datamunge_algorithms_ExtendedGcdCertificate* out) {
  datamunge_algorithms_EuclidOutcome o;
  DATAMUNGE_TRY(euclid_execute(a, b, NULL, 0, &o));
  *out = o.certificate;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_extended_gcd_work(int64_t a, int64_t b, datamunge_algorithms_EuclidOutcome* out) {
  return euclid_execute(a, b, NULL, 0, out);
}

datamunge_status datamunge_algorithms_extended_gcd_trace(int64_t a, int64_t b, size_t max_rows,
                                                         datamunge_algorithms_EuclidTrace* out) {
  datamunge_algorithms_EuclidTrace trace;
  memset(&trace, 0, sizeof trace);
  trace.a = a;
  trace.b = b;
  const datamunge_status st = euclid_execute(a, b, &trace, max_rows, &trace.outcome);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_EuclidTrace_free(&trace);
    return st;
  }
  *out = trace;
  return DATAMUNGE_OK;
}

bool datamunge_algorithms_bezout_certificate_valid(int64_t a, int64_t b,
                                                   const datamunge_algorithms_ExtendedGcdCertificate* c) {
  if (!c->gcd) return a == 0 && b == 0;
  if (euclid_magnitude(a) % c->gcd || euclid_magnitude(b) % c->gcd) return false;
  const wide first = dm_i128_mul(dm_i128_word(a), dm_i128_word(c->x));
  const wide second = dm_i128_mul(dm_i128_word(b), dm_i128_word(c->y));
  const wide sum = dm_i128_add(first, second);
  if (dm_i128_negative(first) == dm_i128_negative(second) &&
      dm_i128_negative(sum) != dm_i128_negative(first))
    return false;
  return dm_i128_cmp(sum, datamunge_algorithms_int128_from_bits(dm_u128_word(c->gcd))) == 0;
}

datamunge_status datamunge_algorithms_modular_inverse(int64_t a, int64_t m, int64_t* out) {
  datamunge_algorithms_EuclidOutcome o;
  DATAMUNGE_TRY(euclid_modulus(m));
  DATAMUNGE_TRY(euclid_execute(a, m, NULL, 0, &o));
  return euclid_inverse(&o.certificate, m, out);
}

datamunge_status datamunge_algorithms_modular_inverse_trace(int64_t a, int64_t m, size_t max_rows,
                                                            datamunge_algorithms_ModularInverseTrace* out) {
  datamunge_algorithms_ModularInverseTrace r;
  DATAMUNGE_TRY(euclid_modulus(m));
  memset(&r, 0, sizeof r);
  r.value = a;
  r.modulus = m;
  DATAMUNGE_TRY(datamunge_algorithms_extended_gcd_trace(a, m, max_rows, &r.euclid));
  const datamunge_status st = euclid_inverse(&r.euclid.outcome.certificate, m, &r.inverse);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ModularInverseTrace_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
