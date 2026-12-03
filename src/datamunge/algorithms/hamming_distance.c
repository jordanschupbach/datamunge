/** @file hamming_distance.c
 *  @brief Byte comparisons, packed population counts and finite Hamming-space diagnostics. */
#include <datamunge/algorithms/hamming_distance.h>

#include <datamunge/algorithms/string_metrics.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief Byte-wise lexicographic order of two text views (std::string order). */
static int text_cmp(const void* pa, const void* pb) {
  const datamunge_text* a = (const datamunge_text*)pa;
  const datamunge_text* b = (const datamunge_text*)pb;
  const size_t n = a->size < b->size ? a->size : b->size;
  const int c = n ? memcmp(a->data, b->data, n) : 0;
  if (c != 0) return c;
  return a->size < b->size ? -1 : (a->size > b->size ? 1 : 0);
}

/** @brief Checks a fixed-width codebook of distinct words. */
static datamunge_status validate_codebook(const datamunge_text* words, size_t m, size_t minimum) {
  if (m < minimum) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamming: too few codewords");
  for (size_t i = 0; i < m; ++i)
    if (words[i].size != words[0].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamming: distinct equal-width codewords required");
  if (m < 2) return DATAMUNGE_OK;
  datamunge_text* sorted = (datamunge_text*)datamunge_alloc(m * sizeof *sorted);
  if (!sorted) return DATAMUNGE_NO_MEMORY;
  memcpy(sorted, words, m * sizeof *sorted);
  qsort(sorted, m, sizeof *sorted, text_cmp);
  bool dup = false;
  for (size_t i = 1; i < m && !dup; ++i) dup = text_cmp(&sorted[i - 1], &sorted[i]) == 0;
  datamunge_free(sorted);
  if (dup) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamming: distinct equal-width codewords required");
  return DATAMUNGE_OK;
}

/** @brief Hamming distance of two equal-width views (no length check). */
static size_t raw_distance(datamunge_text a, datamunge_text b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size; ++i) d += a.data[i] != b.data[i];
  return d;
}

/** @brief Printable ASCII byte, or a "0x%02x" label. */
static void byte_label(unsigned char byte, char out[5]) {
  if (byte >= 33 && byte <= 126) {
    out[0] = (char)byte;
    out[1] = '\0';
  } else {
    snprintf(out, 5, "0x%02x", (unsigned)byte);
  }
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

size_t datamunge_algorithms_hamming_bit_distance(uint64_t a, uint64_t b) {
  uint64_t x = a ^ b;
  x = x - ((x >> 1) & UINT64_C(0x5555555555555555));
  x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
  x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
  return (size_t)((x * UINT64_C(0x0101010101010101)) >> 56);
}

void datamunge_algorithms_HammingComparison_free(datamunge_algorithms_HammingComparison* c) {
  if (!c) return;
  datamunge_free(c->position);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_algorithms_hamming_comparison(datamunge_text a, datamunge_text b,
                                                         datamunge_algorithms_HammingComparison* out) {
  memset(out, 0, sizeof *out);
  size_t d = 0;
  DATAMUNGE_TRY(datamunge_algorithms_hamming_distance(a, b, &d));
  const size_t n = a.size;
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / (5 * sizeof(double))) return DATAMUNGE_NO_MEMORY;
  double* block = (double*)datamunge_alloc(5 * n * sizeof(double));
  if (!block) return DATAMUNGE_NO_MEMORY;
  out->position = block;
  out->a_byte = block + n;
  out->b_byte = block + 2 * n;
  out->mismatch = block + 3 * n;
  out->cumulative_distance = block + 4 * n;
  out->rows = n;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    const bool different = a.data[i] != b.data[i];
    count += different;
    out->position[i] = (double)i;
    out->a_byte[i] = (unsigned char)a.data[i];
    out->b_byte[i] = (unsigned char)b.data[i];
    out->mismatch[i] = different;
    out->cumulative_distance[i] = (double)count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_plot_hamming_comparison(datamunge_plot_PlotBuilder* p, datamunge_text a,
                                                              datamunge_text b) {
  if (a.size == 0 || a.size > 64)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hamming_comparison: use 1..64 byte positions");
  size_t distance = 0;
  DATAMUNGE_TRY(datamunge_algorithms_hamming_distance(a, b, &distance));
  const size_t n = a.size;
  double same[64], different[64], ones[64];
  size_t ns = 0, nd = 0;
  char label[5];
  for (size_t i = 0; i < n; ++i) {
    const bool mismatch = a.data[i] != b.data[i];
    if (mismatch)
      different[nd++] = (double)i;
    else
      same[ns++] = (double)i;
    ones[i] = 1;
    byte_label((unsigned char)a.data[i], label);
    DATAMUNGE_TRY(datamunge_plot_text(p, (double)i, 1.35, datamunge_text_of(label), rgb(31, 41, 55), 18, 0.5));
    byte_label((unsigned char)b.data[i], label);
    DATAMUNGE_TRY(datamunge_plot_text(p, (double)i, .65, datamunge_text_of(label),
                                      mismatch ? rgb(220, 38, 38) : rgb(31, 41, 55), 18, 0.5));
  }
  if (ns) DATAMUNGE_TRY(datamunge_plot_points(p, same, ns, ones, ns, datamunge_text_of("agree"), rgb(22, 163, 74), 7));
  if (nd)
    DATAMUNGE_TRY(
        datamunge_plot_points(p, different, nd, ones, nd, datamunge_text_of("different"), rgb(220, 38, 38), 8));
  char title[96];
  snprintf(title, sizeof title, "Hamming distance: %zu differing positions", distance);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("zero-based byte position")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(st, -.6, (double)n - .4));
  return datamunge_plot_PlotSettings_set_y_limits(st, .25, 1.95);
}

datamunge_status datamunge_algorithms_hamming_distance_matrix(const datamunge_text* words, size_t m, double** out) {
  *out = NULL;
  for (size_t i = 0; i < m; ++i)
    if (words[i].size != words[0].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamming_distance_matrix: unequal widths");
  if (m == 0) return DATAMUNGE_OK;
  if (m > SIZE_MAX / m || m * m > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "hamming_distance_matrix: too many words");
  double* d = (double*)datamunge_alloc(m * m * sizeof(double));
  if (!d) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < m * m; ++i) d[i] = 0;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = i + 1; j < m; ++j) d[i * m + j] = d[j * m + i] = (double)raw_distance(words[i], words[j]);
  *out = d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hamming_code_summary(const datamunge_text* words, size_t m,
                                                           datamunge_algorithms_HammingCodeSummary* out) {
  DATAMUNGE_TRY(validate_codebook(words, m, 2));
  size_t minimum = words[0].size;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = i + 1; j < m; ++j) {
      const size_t d = raw_distance(words[i], words[j]);
      minimum = d < minimum ? d : minimum;
    }
  out->words = (double)m;
  out->width = (double)words[0].size;
  out->minimum_distance = (double)minimum;
  out->detectable_errors = (double)(minimum - 1);
  out->correctable_errors = (double)((minimum - 1) / 2);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hamming_nearest(const datamunge_text* words, size_t m, datamunge_text query,
                                                      double* distance, double* nearest) {
  DATAMUNGE_TRY(validate_codebook(words, m, 1));
  size_t minimum = query.size;
  for (size_t i = 0; i < m; ++i) {
    size_t d = 0;
    DATAMUNGE_TRY(datamunge_algorithms_hamming_distance(words[i], query, &d));
    minimum = d < minimum ? d : minimum;
    distance[i] = (double)d;
  }
  for (size_t i = 0; i < m; ++i) nearest[i] = distance[i] == (double)minimum;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_HammingShells_free(datamunge_algorithms_HammingShells* s) {
  if (!s) return;
  datamunge_free(s->distance);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_algorithms_hamming_shells(size_t n, size_t q, datamunge_algorithms_HammingShells* out) {
  memset(out, 0, sizeof *out);
  if (q < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamming_shells: alphabet_size must be at least two");
  const long double log_total = (long double)n * logl((long double)q);
  if (log_total > logl((long double)DBL_MAX))
    return datamunge_error(DATAMUNGE_OVERFLOW, "hamming_shells: word-space size exceeds double range");
  const long double total = powl((long double)q, (long double)n);
  long double shell = 1, volume = 0;
  const size_t rows = n + 1;
  double* block = (double*)datamunge_alloc(5 * rows * sizeof(double));
  if (!block) return DATAMUNGE_NO_MEMORY;
  out->distance = block;
  out->shell_size = block + rows;
  out->ball_volume = block + 2 * rows;
  out->probability = block + 3 * rows;
  out->cumulative_probability = block + 4 * rows;
  out->rows = rows;
  for (size_t k = 0; k <= n; ++k) {
    volume += shell;
    out->distance[k] = (double)k;
    out->shell_size[k] = (double)shell;
    out->ball_volume[k] = (double)volume;
    out->probability[k] = (double)(shell / total);
    const long double ratio = volume / total;
    out->cumulative_probability[k] = (double)(ratio < 1.L ? ratio : 1.L);
    if (k < n) shell = shell * (long double)(n - k) / (long double)(k + 1) * (long double)(q - 1);
  }
  return DATAMUNGE_OK;
}
