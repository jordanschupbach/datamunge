/** @file berlekamp_massey.c
 *  @brief Berlekamp-Massey over GF(2) (see berlekamp_massey.h).
 */
#include <datamunge/algorithms/berlekamp_massey.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <string.h>

datamunge_status datamunge_algorithms_berlekamp_massey(const int* s, size_t size, int* c, int* length) {
  if (size >= (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "berlekamp_massey: sequence too long");
  const int n = (int)size;
  int* b = datamunge_calloc(2 * (size + 1), sizeof *b);
  if (!b) return datamunge_error(DATAMUNGE_NO_MEMORY, "berlekamp_massey: out of memory");
  int* t = b + (size + 1);
  memset(c, 0, (size + 1) * sizeof *c);
  c[0] = b[0] = 1;
  int L = 0, m = 1;
  for (int i = 0; i < n; ++i) {
    int d = s[i] & 1;
    for (int j = 1; j <= L; ++j) d ^= (c[j] & s[i - j]);
    if (d == 0) {
      ++m;
    } else if (2 * L <= i) {
      memcpy(t, c, (size + 1) * sizeof *t);
      for (int j = 0; j + m <= n; ++j) c[j + m] ^= b[j];
      L = i + 1 - L;
      memcpy(b, t, (size + 1) * sizeof *b);
      m = 1;
    } else {
      for (int j = 0; j + m <= n; ++j) c[j + m] ^= b[j];
      ++m;
    }
  }
  datamunge_free(b);
  *length = L;
  return DATAMUNGE_OK;
}
