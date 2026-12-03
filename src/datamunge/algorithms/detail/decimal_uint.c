/** @file decimal_uint.c
 *  @brief Schoolbook base-10^9 arithmetic (see decimal_uint.h). */
#include "decimal_uint.h"

#include <datamunge/base/alloc.h>
#include <stdio.h>
#include <string.h>

#define DU_BASE 1000000000ULL

typedef datamunge_decimal_uint du;

void datamunge_decimal_uint_free(du* x) {
  if (!x) return;
  datamunge_free(x->words);
  memset(x, 0, sizeof *x);
}

/** @brief Ensures capacity for @p n words. */
static datamunge_status du_reserve(du* x, size_t n) {
  if (n <= x->capacity) return DATAMUNGE_OK;
  if (n > (size_t)PTRDIFF_MAX / sizeof(uint32_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "decimal uint: product capacity");
  size_t next = x->capacity ? x->capacity : 4;
  while (next < n) next = next > (size_t)PTRDIFF_MAX / sizeof(uint32_t) / 2 ? n : 2 * next;
  uint32_t* w = datamunge_realloc(x->words, next * sizeof(uint32_t));
  if (!w) return DATAMUNGE_NO_MEMORY;
  x->words = w;
  x->capacity = next;
  return DATAMUNGE_OK;
}

/** @brief Appends a word. */
static datamunge_status du_push(du* x, uint32_t w) {
  DATAMUNGE_TRY(du_reserve(x, x->size + 1));
  x->words[x->size++] = w;
  return DATAMUNGE_OK;
}

/** @brief Drops zero top words. */
static void du_normalize(du* x) {
  while (x->size && !x->words[x->size - 1]) --x->size;
}

datamunge_status datamunge_decimal_uint_set_u64(du* x, uint64_t value) {
  x->size = 0;
  while (value) {
    DATAMUNGE_TRY(du_push(x, (uint32_t)(value % DU_BASE)));
    value /= DU_BASE;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_decimal_uint_set_text(du* x, const char* text, size_t size) {
  if (!size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "decimal uint: empty");
  x->size = 0;
  du digit = {NULL, 0, 0};
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < size && s == DATAMUNGE_OK; ++i) {
    const char c = text[i];
    if (c < '0' || c > '9') {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "decimal uint: digit");
      break;
    }
    s = datamunge_decimal_uint_mul_small(x, 10);
    if (s == DATAMUNGE_OK) s = datamunge_decimal_uint_set_u64(&digit, (uint64_t)(c - '0'));
    if (s == DATAMUNGE_OK) s = datamunge_decimal_uint_add(x, &digit);
  }
  datamunge_decimal_uint_free(&digit);
  return s;
}

datamunge_status datamunge_decimal_uint_copy(du* x, const du* y) {
  if (x == y) return DATAMUNGE_OK;
  DATAMUNGE_TRY(du_reserve(x, y->size));
  if (y->size) memcpy(x->words, y->words, y->size * sizeof(uint32_t));
  x->size = y->size;
  return DATAMUNGE_OK;
}

int datamunge_decimal_uint_compare(const du* a, const du* b) {
  if (a->size != b->size) return a->size < b->size ? -1 : 1;
  for (size_t i = a->size; i > 0; --i)
    if (a->words[i - 1] != b->words[i - 1]) return a->words[i - 1] < b->words[i - 1] ? -1 : 1;
  return 0;
}

datamunge_status datamunge_decimal_uint_add(du* x, const du* y) {
  const size_t ys = y->size;
  const size_t n = x->size > ys ? x->size : ys;
  DATAMUNGE_TRY(du_reserve(x, n + 1));
  const uint32_t* yw = y->words; /* valid after reserve when y aliases x */
  for (size_t i = x->size; i < n; ++i) x->words[i] = 0;
  x->size = n;
  uint64_t carry = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t value = (uint64_t)x->words[i] + (i < ys ? yw[i] : 0) + carry;
    x->words[i] = (uint32_t)(value % DU_BASE);
    carry = value / DU_BASE;
  }
  if (carry) x->words[x->size++] = (uint32_t)carry;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_decimal_uint_sub(du* x, const du* y) {
  if (datamunge_decimal_uint_compare(x, y) < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "decimal uint: negative subtraction");
  uint64_t borrow = 0;
  for (size_t i = 0; i < x->size; ++i) {
    const uint64_t sub = (i < y->size ? y->words[i] : 0) + borrow;
    if (x->words[i] < sub) {
      x->words[i] = (uint32_t)(DU_BASE + x->words[i] - sub);
      borrow = 1;
    } else {
      x->words[i] = (uint32_t)(x->words[i] - sub);
      borrow = 0;
    }
  }
  du_normalize(x);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_decimal_uint_mul_small(du* x, uint32_t factor) {
  if (!factor) {
    x->size = 0;
    return DATAMUNGE_OK;
  }
  uint64_t carry = 0;
  for (size_t i = 0; i < x->size; ++i) {
    const uint64_t value = (uint64_t)x->words[i] * factor + carry;
    x->words[i] = (uint32_t)(value % DU_BASE);
    carry = value / DU_BASE;
  }
  while (carry) {
    DATAMUNGE_TRY(du_push(x, (uint32_t)(carry % DU_BASE)));
    carry /= DU_BASE;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_decimal_uint_mul(du* out, const du* a, const du* b) {
  out->size = 0;
  if (!a->size || !b->size) return DATAMUNGE_OK;
  if (a->size > (size_t)PTRDIFF_MAX / sizeof(uint32_t) - b->size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "decimal uint: product capacity");
  const size_t n = a->size + b->size;
  DATAMUNGE_TRY(du_reserve(out, n));
  memset(out->words, 0, n * sizeof(uint32_t));
  out->size = n;
  for (size_t i = 0; i < a->size; ++i) {
    uint64_t carry = 0;
    for (size_t j = 0; j < b->size; ++j) {
      const uint64_t value = (uint64_t)a->words[i] * b->words[j] + out->words[i + j] + carry;
      out->words[i + j] = (uint32_t)(value % DU_BASE);
      carry = value / DU_BASE;
    }
    out->words[i + b->size] = (uint32_t)carry;
  }
  du_normalize(out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_decimal_uint_div(du* out, const du* n, const du* d) {
  if (!d->size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "decimal uint: zero division");
  du remainder = {NULL, 0, 0}, product = {NULL, 0, 0};
  datamunge_status s = du_reserve(out, n->size);
  if (s == DATAMUNGE_OK) {
    if (n->size) memset(out->words, 0, n->size * sizeof(uint32_t));
    out->size = n->size;
  }
  for (size_t i = n->size; i > 0 && s == DATAMUNGE_OK; --i) {
    s = du_reserve(&remainder, remainder.size + 1);
    if (s != DATAMUNGE_OK) break;
    memmove(remainder.words + 1, remainder.words, remainder.size * sizeof(uint32_t));
    remainder.words[0] = n->words[i - 1];
    ++remainder.size;
    du_normalize(&remainder);
    uint32_t low = 0, high = (uint32_t)(DU_BASE - 1), best = 0;
    while (low <= high && s == DATAMUNGE_OK) {
      const uint32_t mid = low + (high - low) / 2;
      s = datamunge_decimal_uint_copy(&product, d);
      if (s == DATAMUNGE_OK) s = datamunge_decimal_uint_mul_small(&product, mid);
      if (s != DATAMUNGE_OK) break;
      if (datamunge_decimal_uint_compare(&product, &remainder) <= 0) {
        best = mid;
        if (mid == DU_BASE - 1) break;
        low = mid + 1;
      } else {
        if (mid == 0) break;
        high = mid - 1;
      }
    }
    if (s != DATAMUNGE_OK) break;
    out->words[i - 1] = best;
    s = datamunge_decimal_uint_copy(&product, d);
    if (s == DATAMUNGE_OK) s = datamunge_decimal_uint_mul_small(&product, best);
    if (s == DATAMUNGE_OK) s = datamunge_decimal_uint_sub(&remainder, &product);
  }
  datamunge_decimal_uint_free(&remainder);
  datamunge_decimal_uint_free(&product);
  if (s != DATAMUNGE_OK) return s;
  du_normalize(out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_decimal_uint_to_text(const du* x, char** out, size_t* size) {
  *out = NULL;
  *size = 0;
  const size_t cap = x->size ? 9 * x->size + 1 : 2;
  char* text = datamunge_alloc(cap);
  if (!text) return DATAMUNGE_NO_MEMORY;
  size_t at = 0;
  if (!x->size) text[at++] = '0';
  else {
    at = (size_t)snprintf(text, cap, "%u", (unsigned)x->words[x->size - 1]);
    for (size_t i = x->size - 1; i > 0; --i) at += (size_t)snprintf(text + at, cap - at, "%09u", (unsigned)x->words[i - 1]);
  }
  text[at] = '\0';
  *out = text;
  *size = at;
  return DATAMUNGE_OK;
}
