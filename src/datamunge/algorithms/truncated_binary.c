/** @file truncated_binary.c
 *  @brief Truncated binary codewords with wide-threshold arithmetic. */
#include <datamunge/algorithms/truncated_binary.h>
#include <datamunge/base/alloc.h>

/** @brief floor(log2 n) for positive n. */
static int floor_log2(uint64_t n) {
  int k = -1;
  while (n) {
    ++k;
    n >>= 1;
  }
  return k;
}

/** @brief 2^(k+1) - n modulo 2^64 (exact, since n > 2^k). */
static uint64_t threshold(int k, uint64_t n) { return k == 63 ? (uint64_t)0 - n : ((uint64_t)1 << (k + 1)) - n; }

datamunge_status datamunge_algorithms_truncated_binary_encode_value(
    uint64_t v, uint64_t n, unsigned char out[DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_MAX_BITS], size_t* width) {
  if (!n || v >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated binary: invalid symbol/alphabet");
  int k = floor_log2(n);
  uint64_t u = threshold(k, n);
  uint64_t x = v < u ? v : v + u;
  int w = v < u ? k : k + 1;
  size_t at = 0;
  for (int i = w - 1; i >= 0; --i) out[at++] = (unsigned char)((x >> i) & 1);
  *width = at;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_truncated_binary_encode(const uint64_t* values, size_t count, uint64_t n,
                                                              unsigned char** bits, size_t* bit_count) {
  *bits = NULL;
  *bit_count = 0;
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zero alphabet");
  for (size_t i = 0; i < count; ++i)
    if (values[i] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated binary: invalid symbol/alphabet");
  int k = floor_log2(n);
  uint64_t u = threshold(k, n);
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) total += (size_t)(values[i] < u ? k : k + 1);
  if (!total) return DATAMUNGE_OK;
  unsigned char* out = (unsigned char*)datamunge_alloc(total);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  size_t at = 0;
  for (size_t i = 0; i < count; ++i) {
    size_t w = 0;
    (void)datamunge_algorithms_truncated_binary_encode_value(values[i], n, out + at, &w);
    at += w;
  }
  *bits = out;
  *bit_count = total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_truncated_binary_decode(const unsigned char* bits, size_t bit_count, uint64_t n,
                                                              int count, uint64_t* out) {
  if (!n || count < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid alphabet/count");
  if (count > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "decode count limit");
  int k = floor_log2(n);
  uint64_t u = threshold(k, n);
  size_t pos = 0;
  for (int c = 0; c < count; ++c) {
    uint64_t x = 0;
    for (int j = 0; j < k; ++j) {
      if (pos == bit_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated stream");
      x = (x << 1) | (uint64_t)(bits[pos++] != 0);
    }
    if (x >= u) {
      if (pos == bit_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated stream");
      x = ((x << 1) | (uint64_t)(bits[pos++] != 0)) - u;
    }
    out[c] = x;
  }
  if (pos != bit_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trailing bits");
  return DATAMUNGE_OK;
}
