/** @file sqrt_digits.c
 *  @brief Exact paired-digit square-root extraction (C port of sqrt_digits.cpp). */
#include <datamunge/algorithms/sqrt_digits.h>
#include <datamunge/base/alloc.h>

#include <stdio.h>
#include <string.h>

#include "detail/decimal_uint.h"

void datamunge_algorithms_SqrtDigitsRun_free(datamunge_algorithms_SqrtDigitsRun* run) {
  if (!run) return;
  for (size_t i = 0; i < run->history_count; ++i) {
    datamunge_free(run->history[i].prefix);
    datamunge_free(run->history[i].remainder);
  }
  datamunge_free(run->history);
  datamunge_free(run->digits);
  memset(run, 0, sizeof *run);
}

#define SQ_TRY(expr)                 \
  do {                               \
    s = (expr);                      \
    if (s != DATAMUNGE_OK) goto done; \
  } while (0)

datamunge_status datamunge_algorithms_sqrt_digits_run(uint64_t n, int digits,
                                                      const datamunge_algorithms_SqrtDigitsOptions* o, bool capture,
                                                      datamunge_algorithms_SqrtDigitsRun* out) {
  if (digits < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sqrt digits: negative count");
  const size_t d = (size_t)digits;
  if (d > 100000 || (o->max_fractional_digits && d > o->max_fractional_digits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sqrt digits: count");
  char text[24];
  int len = snprintf(text + 1, sizeof text - 1, "%llu", (unsigned long long)n);
  const char* str = text + 1;
  size_t size = (size_t)len;
  if (size % 2) {
    text[0] = '0';
    str = text;
    ++size;
  }
  const size_t pairs = size / 2, total = pairs + d;

  datamunge_algorithms_SqrtDigitsRun r;
  memset(&r, 0, sizeof r);
  datamunge_decimal_uint root = {0}, remainder = {0}, product = {0}, t = {0};
  datamunge_status s = DATAMUNGE_OK;
  size_t retained = 0;
  r.digits = (char*)datamunge_alloc(total + 2);
  if (capture) r.history = (datamunge_algorithms_SqrtDigit*)datamunge_alloc(total * sizeof *r.history);
  if (!r.digits || (capture && !r.history)) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "sqrt digits: out of memory");
    goto done;
  }
  for (size_t step = 0; step < total; ++step) {
    const int pair = step < pairs ? (str[2 * step] - '0') * 10 + str[2 * step + 1] - '0' : 0;
    SQ_TRY(datamunge_decimal_uint_mul_small(&remainder, 100));
    SQ_TRY(datamunge_decimal_uint_set_u64(&t, (uint64_t)pair));
    SQ_TRY(datamunge_decimal_uint_add(&remainder, &t));
    int digit = 9;
    for (; digit >= 0; --digit) {
      /* product = (20 * root + digit) * digit */
      SQ_TRY(datamunge_decimal_uint_copy(&product, &root));
      SQ_TRY(datamunge_decimal_uint_mul_small(&product, 20));
      SQ_TRY(datamunge_decimal_uint_set_u64(&t, (uint64_t)digit));
      SQ_TRY(datamunge_decimal_uint_add(&product, &t));
      SQ_TRY(datamunge_decimal_uint_mul_small(&product, (uint32_t)digit));
      ++r.candidate_tests;
      if (datamunge_decimal_uint_compare(&product, &remainder) <= 0) break;
    }
    SQ_TRY(datamunge_decimal_uint_sub(&remainder, &product));
    SQ_TRY(datamunge_decimal_uint_mul_small(&root, 10));
    SQ_TRY(datamunge_decimal_uint_set_u64(&t, (uint64_t)digit));
    SQ_TRY(datamunge_decimal_uint_add(&root, &t));
    r.digits[r.digits_size++] = (char)('0' + digit);
    if (step + 1 == pairs) r.digits[r.digits_size++] = '.';
    if (capture) {
      datamunge_algorithms_SqrtDigit h;
      memset(&h, 0, sizeof h);
      h.step = step;
      h.pair = pair;
      h.digit = digit;
      s = datamunge_decimal_uint_to_text(&root, &h.prefix, &h.prefix_size);
      if (s == DATAMUNGE_OK) s = datamunge_decimal_uint_to_text(&remainder, &h.remainder, &h.remainder_size);
      if (s != DATAMUNGE_OK) {
        datamunge_free(h.prefix);
        goto done;
      }
      const size_t extras[3] = {1, h.prefix_size, h.remainder_size};
      for (int k = 0; k < 3; ++k) {
        if (extras[k] > SIZE_MAX - retained) {
          s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "sqrt digits: history capacity");
        } else {
          retained += extras[k];
          if (o->max_history_characters && retained > o->max_history_characters)
            s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "sqrt digits: history");
        }
        if (s != DATAMUNGE_OK) {
          datamunge_free(h.prefix);
          datamunge_free(h.remainder);
          goto done;
        }
      }
      r.history[r.history_count++] = h;
    }
  }
  r.digits[r.digits_size] = '\0';
done:
  datamunge_decimal_uint_free(&root);
  datamunge_decimal_uint_free(&remainder);
  datamunge_decimal_uint_free(&product);
  datamunge_decimal_uint_free(&t);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_SqrtDigitsRun_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}
