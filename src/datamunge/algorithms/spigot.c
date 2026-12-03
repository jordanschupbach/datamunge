/** @file spigot.c
 *  @brief Factorial-base e spigot and its exact rational prefix certificate (C port of
 *         spigot.cpp). */
#include <datamunge/algorithms/spigot.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

#include "detail/decimal_uint.h"

void datamunge_algorithms_SpigotRun_free(datamunge_algorithms_SpigotRun* run) {
  if (!run) return;
  datamunge_free(run->digits);
  datamunge_free(run->history);
  datamunge_free(run->history_remainders);
  memset(run, 0, sizeof *run);
}

/** @brief Exact certificate: floor(S_m 10^d) == floor((S_m + 1/(m m!)) 10^d) == emitted digits.
 *  @param m Highest column.
 *  @param d Fractional digits.
 *  @param emitted Digits without the point.
 *  @param emitted_size Their count.
 *  @param[out] ok Whether the certificate holds.
 *  @return DATAMUNGE_OK or an arithmetic failure. */
static datamunge_status certify(size_t m, size_t d, const char* emitted, size_t emitted_size, bool* ok) {
  datamunge_decimal_uint factorial = {0}, numerator = {0}, scale = {0}, one = {0}, t1 = {0}, t2 = {0},
                         lower = {0}, upper = {0};
  char* text = NULL;
  size_t text_size = 0;
  datamunge_status s;
#define SP_TRY(expr)                 \
  do {                               \
    s = (expr);                      \
    if (s != DATAMUNGE_OK) goto done; \
  } while (0)
  SP_TRY(datamunge_decimal_uint_set_u64(&factorial, 1));
  SP_TRY(datamunge_decimal_uint_set_u64(&numerator, 1));
  SP_TRY(datamunge_decimal_uint_set_u64(&scale, 1));
  SP_TRY(datamunge_decimal_uint_set_u64(&one, 1));
  for (size_t k = 1; k <= m; ++k) {
    SP_TRY(datamunge_decimal_uint_mul_small(&factorial, (uint32_t)k));
    SP_TRY(datamunge_decimal_uint_mul_small(&numerator, (uint32_t)k));
    SP_TRY(datamunge_decimal_uint_add(&numerator, &one));
  }
  for (size_t k = 0; k < d; ++k) SP_TRY(datamunge_decimal_uint_mul_small(&scale, 10));
  /* lower = numerator * scale / factorial */
  SP_TRY(datamunge_decimal_uint_mul(&t1, &numerator, &scale));
  SP_TRY(datamunge_decimal_uint_div(&lower, &t1, &factorial));
  /* upper = (numerator * m + 1) * scale / (factorial * m) */
  SP_TRY(datamunge_decimal_uint_copy(&t2, &numerator));
  SP_TRY(datamunge_decimal_uint_mul_small(&t2, (uint32_t)m));
  SP_TRY(datamunge_decimal_uint_add(&t2, &one));
  datamunge_decimal_uint_free(&t1);
  SP_TRY(datamunge_decimal_uint_mul(&t1, &t2, &scale));
  SP_TRY(datamunge_decimal_uint_copy(&t2, &factorial));
  SP_TRY(datamunge_decimal_uint_mul_small(&t2, (uint32_t)m));
  SP_TRY(datamunge_decimal_uint_div(&upper, &t1, &t2));
  if (datamunge_decimal_uint_compare(&lower, &upper) != 0) {
    *ok = false;
  } else {
    SP_TRY(datamunge_decimal_uint_to_text(&lower, &text, &text_size));
    *ok = text_size == emitted_size && memcmp(text, emitted, text_size) == 0;
  }
#undef SP_TRY
done:
  datamunge_free(text);
  datamunge_decimal_uint_free(&factorial);
  datamunge_decimal_uint_free(&numerator);
  datamunge_decimal_uint_free(&scale);
  datamunge_decimal_uint_free(&one);
  datamunge_decimal_uint_free(&t1);
  datamunge_decimal_uint_free(&t2);
  datamunge_decimal_uint_free(&lower);
  datamunge_decimal_uint_free(&upper);
  return s;
}

datamunge_status datamunge_algorithms_spigot_e_run(int requested, const datamunge_algorithms_SpigotOptions* o,
                                                   bool capture, datamunge_algorithms_SpigotRun* out) {
  if (requested < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spigot: negative digits");
  const size_t d = (size_t)requested;
  if (d > 100000 || (o->max_digits && d > o->max_digits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spigot: digits");
  const size_t m = d + 20, limit = SIZE_MAX;
  if (d && m - 1 > limit / d) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spigot: work capacity");
  if (o->max_column_updates && d * (m - 1) > o->max_column_updates)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spigot: work policy");
  if (capture && (d && (m + 2 > limit / d || (o->max_history_values && d * (m + 2) > o->max_history_values))))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "spigot: history");

  datamunge_algorithms_SpigotRun r;
  memset(&r, 0, sizeof r);
  int* a = (int*)datamunge_alloc((m + 1) * sizeof(int));
  r.digits = (char*)datamunge_alloc(d + 3);
  if (capture && d) {
    r.history = (datamunge_algorithms_SpigotDigit*)datamunge_alloc(d * sizeof *r.history);
    r.history_remainders = (int*)datamunge_alloc(d * (m + 1) * sizeof(int));
  }
  datamunge_status s = DATAMUNGE_OK;
  if (!a || !r.digits || (capture && d && (!r.history || !r.history_remainders))) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "spigot: out of memory");
    goto fail;
  }
  for (size_t i = 0; i <= m; ++i) a[i] = 1;
  r.digits[0] = '2';
  r.digits[1] = '.';
  r.digits_size = 2;
  r.columns = m;
  r.frequencies[2] = 1;
  for (size_t j = 0; j < d; ++j) {
    int carry = 0;
    for (size_t i = m; i >= 2; --i) {
      const int value = a[i] * 10 + carry;
      a[i] = value % (int)i;
      carry = value / (int)i;
      ++r.column_updates;
    }
    if (carry < 0 || carry > 9) {
      s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spigot: nondecimal carry");
      goto fail;
    }
    r.digits[r.digits_size++] = (char)('0' + carry);
    ++r.frequencies[carry];
    if (capture) {
      r.history[j].index = j;
      r.history[j].digit = carry;
      memcpy(r.history_remainders + j * (m + 1), a, (m + 1) * sizeof(int));
      r.history_count = j + 1;
    }
  }
  r.digits[r.digits_size] = '\0';
  /* emitted = digits without the point: '2' followed by the fractional digits. */
  r.digits[1] = '2';
  bool ok = false;
  s = certify(m, d, r.digits + 1, r.digits_size - 1, &ok);
  r.digits[1] = '.';
  if (s != DATAMUNGE_OK) goto fail;
  if (!ok) {
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spigot: unresolved exact prefix certificate");
    goto fail;
  }
  r.certified = true;
  datamunge_free(a);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(a);
  datamunge_algorithms_SpigotRun_free(&r);
  return s;
}
