/** @file text_impl.h
 *  @brief Shared locale-independent formatting internals. */
#ifndef DATAMUNGE_BASE_TEXT_IMPL_H
#define DATAMUNGE_BASE_TEXT_IMPL_H
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/** @brief Whether @p c can appear in a floating conversion's output besides the radix. */
static inline int datamunge_plain_number_byte(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '+' || c == '-' ||
         c == ' ' || c == '.';
}

/** @brief Rewrites the locale radix in the NUL-terminated conversion output @p s (length @p n)
 *  as '.'; returns the new length. */
static inline size_t datamunge_classic_radix(char* s, size_t n) {
  size_t i = 0, j;
  while (i < n && datamunge_plain_number_byte(s[i])) ++i;
  if (i == n) return n;
  j = i + 1;
  while (j < n && !datamunge_plain_number_byte(s[j])) ++j;
  s[i] = '.';
  if (j > i + 1) {
    memmove(s + i + 1, s + j, n - j + 1);
    n -= j - i - 1;
  }
  return n;
}

/** @brief Format one double with six significant digits without scanning a format string.
 *  The caller supplies 24 writable bytes. The shared radix normalization keeps the result
 *  independent of the C numeric locale. */
static inline const char* datamunge_text_format_g6(char out[24], double value) {
  const int length = snprintf(out, 24, "%g", value);
  if (length >= 0 && length < 24) {
    (void)datamunge_classic_radix(out, (size_t)length);
  } else {
    datamunge_text_snprintf(out, 24, "%g", value);
  }
  return out;
}

#endif
