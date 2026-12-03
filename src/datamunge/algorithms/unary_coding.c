/** @file unary_coding.c
 *  @brief Budgeted unary words. */
#include <datamunge/algorithms/unary_coding.h>
#include <datamunge/base/alloc.h>
#include <string.h>

datamunge_status datamunge_algorithms_unary_encode_value(uint64_t n, size_t existing, unsigned char* out, size_t* width) {
  if (existing >= 1000000 || n >= 1000000 - existing) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "unary bit limit");
  if (out) {
    memset(out, 1, (size_t)n);
    out[n] = 0;
  }
  *width = (size_t)n + 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_unary_encode(const uint64_t* values, size_t count, unsigned char** bits,
                                                   size_t* bit_count) {
  *bits = NULL;
  *bit_count = 0;
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    size_t w = 0;
    DATAMUNGE_TRY(datamunge_algorithms_unary_encode_value(values[i], total, NULL, &w));
    total += w;
  }
  if (!total) return DATAMUNGE_OK;
  unsigned char* out = (unsigned char*)datamunge_alloc(total);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  size_t at = 0;
  for (size_t i = 0; i < count; ++i) {
    size_t w = 0;
    (void)datamunge_algorithms_unary_encode_value(values[i], at, out + at, &w);
    at += w;
  }
  *bits = out;
  *bit_count = total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_unary_decode(const unsigned char* bits, size_t bit_count, int count,
                                                   uint64_t* out) {
  if (count < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative unary count");
  if (count > 1000000 || bit_count > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "unary limit");
  size_t pos = 0;
  for (int c = 0; c < count; ++c) {
    uint64_t n = 0;
    while (pos < bit_count && bits[pos]) {
      ++pos;
      ++n;
    }
    if (pos == bit_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing unary delimiter");
    ++pos;
    out[c] = n;
  }
  if (pos != bit_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trailing unary bits");
  return DATAMUNGE_OK;
}
