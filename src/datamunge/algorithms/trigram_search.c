/** @file trigram_search.c
 *  @brief Sorted distinct trigram arrays, merge-based Jaccard and a stable merge ranking. */
#include <datamunge/algorithms/trigram_search.h>
#include <datamunge/base/alloc.h>
#include <stdlib.h>
#include <string.h>

/** @brief Byte-lexicographic trigram order. */
static int compare3(const void* a, const void* b) { return memcmp(a, b, 3); }

datamunge_status datamunge_algorithms_trigrams(datamunge_text s, char** out, size_t* count) {
  *out = NULL;
  *count = 0;
  if (s.size > (size_t)-1 - 3) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  const size_t len = s.size + 3; /* padded length; trigrams = len - 2 */
  char* t = (char*)datamunge_alloc(len);
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  t[0] = t[1] = ' ';
  for (size_t i = 0; i < s.size; ++i) {
    char c = s.data[i];
    t[2 + i] = (char)(c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c);
  }
  t[len - 1] = ' ';
  const size_t m = len - 2;
  char* grams = (char*)datamunge_alloc(m * 3);
  if (!grams) {
    datamunge_free(t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t i = 0; i < m; ++i) memcpy(grams + 3 * i, t + i, 3);
  datamunge_free(t);
  qsort(grams, m, 3, compare3);
  size_t k = 0;
  for (size_t i = 0; i < m; ++i)
    if (k == 0 || memcmp(grams + 3 * (k - 1), grams + 3 * i, 3) != 0) {
      if (k != i) memcpy(grams + 3 * k, grams + 3 * i, 3);
      ++k;
    }
  /* The padded string has at least three bytes, so empty input yields the one trigram "   ". */
  *out = grams;
  *count = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_trigram_similarity(datamunge_text a, datamunge_text b, double* out) {
  char *A = NULL, *B = NULL;
  size_t na = 0, nb = 0;
  DATAMUNGE_TRY(datamunge_algorithms_trigrams(a, &A, &na));
  datamunge_status st = datamunge_algorithms_trigrams(b, &B, &nb);
  if (st != DATAMUNGE_OK) {
    datamunge_free(A);
    return st;
  }
  if (na == 0 && nb == 0) {
    *out = 1.0;
  } else {
    size_t inter = 0, i = 0, j = 0;
    while (i < na && j < nb) {
      int c = memcmp(A + 3 * i, B + 3 * j, 3);
      if (c == 0) {
        ++inter;
        ++i;
        ++j;
      } else if (c < 0) {
        ++i;
      } else {
        ++j;
      }
    }
    const size_t uni = na + nb - inter;
    *out = uni == 0 ? 0.0 : (double)inter / (double)uni;
  }
  datamunge_free(A);
  datamunge_free(B);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_trigram_search(const datamunge_text* candidates, size_t n, datamunge_text query,
                                                     datamunge_algorithms_TrigramScore* out) {
  for (size_t i = 0; i < n; ++i) {
    out[i].index = i;
    DATAMUNGE_TRY(datamunge_algorithms_trigram_similarity(candidates[i], query, &out[i].score));
  }
  if (n < 2) return DATAMUNGE_OK;
  datamunge_algorithms_TrigramScore* tmp =
      (datamunge_algorithms_TrigramScore*)datamunge_alloc(n * sizeof *tmp);
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  /* Bottom-up stable merge sort, descending by score. */
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n;
      size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = out[j].score > out[i].score ? out[j++] : out[i++];
      while (i < mid) tmp[k++] = out[i++];
      while (j < hi) tmp[k++] = out[j++];
    }
    memcpy(out, tmp, n * sizeof *tmp);
  }
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}
