/** @file string_search_extra.c
 *  @brief Digram matching, instrumented scans and record-wise comparisons behind
 *         datamunge/algorithms/string_search_extra.h. */
#include <datamunge/algorithms/string_search_extra.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

#define ALPHABET 256

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "string_search_extra: out of memory");
}

/** @brief Appends @p elem (size @p esize) to a growable array. */
static datamunge_status push(void** data, size_t* count, size_t* cap, size_t esize, const void* elem) {
  if (*count == *cap) {
    const size_t ncap = *cap ? 2 * *cap : 8;
    if (ncap > SIZE_MAX / esize) return no_memory();
    void* p = datamunge_realloc(*data, ncap * esize);
    if (!p) return no_memory();
    *data = p;
    *cap = ncap;
  }
  memcpy((char*)*data + *count * esize, elem, esize);
  ++*count;
  return DATAMUNGE_OK;
}

static datamunge_status push_position(datamunge_algorithms_StringSearchScan* out, size_t* cap, size_t s) {
  void* d = out->positions;
  datamunge_status st = push(&d, &out->count, cap, sizeof(size_t), &s);
  out->positions = (size_t*)d;
  return st;
}

void datamunge_algorithms_StringSearchScan_free(datamunge_algorithms_StringSearchScan* scan) {
  if (!scan) return;
  datamunge_free(scan->positions);
  memset(scan, 0, sizeof *scan);
}

void datamunge_algorithms_horspool_shifts(datamunge_text pattern, size_t out[256]) {
  for (int i = 0; i < ALPHABET; ++i) out[i] = pattern.size;
  for (size_t i = 0; i + 1 < pattern.size; ++i) out[(unsigned char)pattern.data[i]] = pattern.size - 1 - i;
}

datamunge_status datamunge_algorithms_naive_scan(datamunge_text text, datamunge_text pattern,
                                                 datamunge_algorithms_StringSearchScan* out) {
  memset(out, 0, sizeof *out);
  const size_t n = text.size, m = pattern.size;
  size_t cap = 0;
  if (m == 0 || m > n) return DATAMUNGE_OK;
  for (size_t s = 0; s <= n - m; ++s) {
    ++out->alignments;
    size_t i = 0;
    while (i < m) {
      ++out->comparisons;
      if (text.data[s + i] != pattern.data[i]) break;
      ++i;
    }
    if (i == m) {
      datamunge_status st = push_position(out, &cap, s);
      if (st != DATAMUNGE_OK) {
        datamunge_algorithms_StringSearchScan_free(out);
        return st;
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_horspool_scan(datamunge_text text, datamunge_text pattern,
                                                    const size_t shift[256], datamunge_algorithms_StringSearchScan* out,
                                                    datamunge_algorithms_HorspoolAlignment** trace,
                                                    size_t* trace_count) {
  memset(out, 0, sizeof *out);
  if (trace) *trace = NULL;
  if (trace_count) *trace_count = 0;
  const size_t n = text.size, m = pattern.size;
  if (m == 0 || m > n) return DATAMUNGE_OK;
  size_t cap = 0, tcount = 0, tcap = 0;
  void* tdata = NULL;
  datamunge_status st = DATAMUNGE_OK;
  size_t s = 0;
  while (s <= n - m) {
    ++out->alignments;
    const size_t start_comparisons = out->comparisons;
    size_t i = m;
    while (i > 0) {
      if (out->comparisons == SIZE_MAX) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "Horspool: comparison counter overflow");
        goto fail;
      }
      ++out->comparisons;
      if (text.data[s + i - 1] != pattern.data[i - 1]) break;
      --i;
    }
    if (i == 0 && (st = push_position(out, &cap, s)) != DATAMUNGE_OK) goto fail;
    const unsigned char ending_byte = (unsigned char)text.data[s + m - 1];
    const size_t advance = shift[ending_byte];
    if (trace) {
      datamunge_algorithms_HorspoolAlignment a;
      memset(&a, 0, sizeof a);
      a.position = s;
      a.matched_suffix_length = m - i;
      a.mismatch_index = i ? i - 1 : m;
      a.comparisons = out->comparisons - start_comparisons;
      a.ending_byte = ending_byte;
      a.shift = advance;
      a.matched = i == 0;
      if ((st = push(&tdata, &tcount, &tcap, sizeof a, &a)) != DATAMUNGE_OK) goto fail;
    }
    if (advance > n - m - s) break;
    s += advance;
  }
  if (trace) {
    *trace = (datamunge_algorithms_HorspoolAlignment*)tdata;
    if (trace_count) *trace_count = tcount;
  }
  return DATAMUNGE_OK;
fail:
  datamunge_free(tdata);
  datamunge_algorithms_StringSearchScan_free(out);
  return st;
}

/** @brief Strong good-suffix shifts via suffix borders (m >= 2). */
static datamunge_status compute_good_suffix(const unsigned char* x, int m, int* bmGs) {
  int* suff = (int*)datamunge_alloc((size_t)m * sizeof(int));
  if (!suff) return no_memory();
  suff[m - 1] = m;
  int f = 0, g = m - 1;
  for (int i = m - 2; i >= 0; --i) {
    if (i > g && suff[i + m - 1 - f] < i - g) {
      suff[i] = suff[i + m - 1 - f];
    } else {
      if (i < g) g = i;
      f = i;
      while (g >= 0 && x[g] == x[g + m - 1 - f]) --g;
      suff[i] = f - g;
    }
  }
  for (int i = 0; i < m; ++i) bmGs[i] = m;
  int j = 0;
  for (int i = m - 1; i >= 0; --i)
    if (suff[i] == i + 1)
      for (; j < m - 1 - i; ++j)
        if (bmGs[j] == m) bmGs[j] = m - 1 - i;
  for (int i = 0; i <= m - 2; ++i) bmGs[m - 1 - suff[i]] = m - 1 - i;
  datamunge_free(suff);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zhu_takaoka_tables(datamunge_text pattern, int* digram, int* suffix) {
  if (pattern.size > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ZhuTakaoka: pattern exceeds shift-table index range");
  const int m = (int)pattern.size;
  if (m < 2 || !digram || !suffix) return DATAMUNGE_OK;
  const unsigned char* p = (const unsigned char*)pattern.data;
  for (int k = 0; k < ALPHABET * ALPHABET; ++k) digram[k] = m;
  for (int a = 0; a < ALPHABET; ++a) digram[a * ALPHABET + p[0]] = m - 1;
  for (int i = 1; i < m - 1; ++i) digram[p[i - 1] * ALPHABET + p[i]] = m - 1 - i;
  return compute_good_suffix(p, m, suffix);
}

datamunge_status datamunge_algorithms_ZhuTakaoka_scan(const datamunge_algorithms_ZhuTakaoka* zt, datamunge_text text,
                                                      datamunge_algorithms_StringSearchScan* out,
                                                      datamunge_algorithms_ZhuTakaokaStep** steps,
                                                      size_t* step_count) {
  memset(out, 0, sizeof *out);
  if (steps) *steps = NULL;
  if (step_count) *step_count = 0;
  const size_t n = text.size, m = zt->pattern.size;
  const unsigned char* t = (const unsigned char*)text.data;
  const unsigned char* p = (const unsigned char*)zt->pattern.data;
  size_t cap = 0, tcount = 0, tcap = 0;
  void* tdata = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (m > 0 && m <= n) {
    size_t s = 0;
    while (s <= n - m) {
      ++out->alignments;
      const size_t start_comparisons = out->comparisons;
      size_t i = m;
      while (i > 0) {
        ++out->comparisons;
        if (p[i - 1] != t[s + i - 1]) break;
        --i;
      }
      const int found = i == 0;
      if (found && (st = push_position(out, &cap, s)) != DATAMUNGE_OK) goto fail;
      const size_t good = m == 1 ? (size_t)1 : (size_t)zt->suffix[found ? 0 : i - 1];
      const size_t bad = m == 1 || found ? (size_t)0 : (size_t)zt->digram[t[s + m - 2] * ALPHABET + t[s + m - 1]];
      const size_t advance = good < bad ? bad : good;
      if (steps) {
        datamunge_algorithms_ZhuTakaokaStep r;
        memset(&r, 0, sizeof r);
        r.offset = s;
        r.matched_suffix = m - i;
        r.comparisons = out->comparisons - start_comparisons;
        r.match = found;
        r.digram_shift = bad;
        r.suffix_shift = good;
        r.advance = advance;
        if ((st = push(&tdata, &tcount, &tcap, sizeof r, &r)) != DATAMUNGE_OK) goto fail;
      }
      if (advance > n - m - s) break;
      s += advance;
    }
  }
  if (steps) {
    *steps = (datamunge_algorithms_ZhuTakaokaStep*)tdata;
    if (step_count) *step_count = tcount;
  }
  return DATAMUNGE_OK;
fail:
  datamunge_free(tdata);
  datamunge_algorithms_StringSearchScan_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ZhuTakaoka_digram_table(const datamunge_algorithms_ZhuTakaoka* zt,
                                                              datamunge_text alphabet, double* out) {
  if (zt->pattern.size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "digram_table: pattern must have at least two bytes");
  const size_t k = alphabet.size, rows = k * k;
  size_t r = 0;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j, ++r) {
      const unsigned char a = (unsigned char)alphabet.data[i], b = (unsigned char)alphabet.data[j];
      out[r] = a;
      out[rows + r] = b;
      out[2 * rows + r] = zt->digram[a * ALPHABET + b];
    }
  return DATAMUNGE_OK;
}

/** @brief Whether two scans found the same positions. */
static int same_positions(const datamunge_algorithms_StringSearchScan* a, const datamunge_algorithms_StringSearchScan* b) {
  return a->count == b->count && (a->count == 0 || memcmp(a->positions, b->positions, a->count * sizeof(size_t)) == 0);
}

datamunge_status datamunge_algorithms_string_search_comparison(const datamunge_text* texts, const uint8_t* valid,
                                                               size_t nrows, const datamunge_text* patterns,
                                                               size_t npatterns, double* out) {
  const size_t total_rows = 3 * npatterns;
  int* digram = NULL;
  int* suffix = NULL;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t p = 0; p < npatterns; ++p) {
    const datamunge_text pattern = patterns[p];
    if (pattern.size > (size_t)INT_MAX) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "ZhuTakaoka: pattern exceeds shift-table index range");
      goto done;
    }
    datamunge_free(digram);
    datamunge_free(suffix);
    digram = NULL;
    suffix = NULL;
    if (pattern.size >= 2) {
      digram = (int*)datamunge_alloc(DATAMUNGE_ALGORITHMS_ZT_DIGRAM_SIZE * sizeof(int));
      suffix = (int*)datamunge_alloc(pattern.size * sizeof(int));
      if (!digram || !suffix) {
        st = no_memory();
        goto done;
      }
      if ((st = datamunge_algorithms_zhu_takaoka_tables(pattern, digram, suffix)) != DATAMUNGE_OK) goto done;
    }
    const datamunge_algorithms_ZhuTakaoka zt = {pattern, digram, suffix};
    size_t hp[ALPHABET];
    datamunge_algorithms_horspool_shifts(pattern, hp);
    size_t nmatch[3] = {0, 0, 0}, nalign[3] = {0, 0, 0}, ncompare[3] = {0, 0, 0};
    int ok[3] = {1, 1, 1};
    size_t nbytes = 0;
    for (size_t r = 0; r < nrows; ++r) {
      if (valid && !valid[r]) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
        goto done;
      }
      nbytes += texts[r].size;
      datamunge_algorithms_StringSearchScan work[3];
      memset(work, 0, sizeof work);
      st = datamunge_algorithms_naive_scan(texts[r], pattern, &work[0]);
      if (st == DATAMUNGE_OK) st = datamunge_algorithms_horspool_scan(texts[r], pattern, hp, &work[1], NULL, NULL);
      if (st == DATAMUNGE_OK) st = datamunge_algorithms_ZhuTakaoka_scan(&zt, texts[r], &work[2], NULL, NULL);
      if (st == DATAMUNGE_OK)
        for (size_t k = 0; k < 3; ++k) {
          nmatch[k] += work[k].count;
          nalign[k] += work[k].alignments;
          ncompare[k] += work[k].comparisons;
          ok[k] = ok[k] && same_positions(&work[k], &work[0]);
        }
      for (size_t k = 0; k < 3; ++k) datamunge_algorithms_StringSearchScan_free(&work[k]);
      if (st != DATAMUNGE_OK) goto done;
    }
    for (size_t k = 0; k < 3; ++k) {
      const size_t row = 3 * p + k;
      out[0 * total_rows + row] = (double)nrows;
      out[1 * total_rows + row] = (double)nbytes;
      out[2 * total_rows + row] = (double)nmatch[k];
      out[3 * total_rows + row] = (double)nalign[k];
      out[4 * total_rows + row] = (double)ncompare[k];
      out[5 * total_rows + row] = ok[k] ? 1 : 0;
    }
  }
done:
  datamunge_free(digram);
  datamunge_free(suffix);
  return st;
}
