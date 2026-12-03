/** @file boyer_moore.c
 *  @brief Boyer-Moore preprocessing and search with optional alignment recording. */
#include <datamunge/algorithms/boyer_moore.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "boyer_moore: out of memory"); }

static int reserve(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 8;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

datamunge_status datamunge_algorithms_boyer_moore_tables(datamunge_text pattern, datamunge_algorithms_BoyerMooreTables* out) {
  memset(out, 0, sizeof *out);
  if (pattern.size > (size_t)(PTRDIFF_MAX - 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "boyer_moore: pattern exceeds signed border-index range");
  const ptrdiff_t m = (ptrdiff_t)pattern.size;
  const unsigned char* p = (const unsigned char*)pattern.data;
  for (size_t c = 0; c < 256; ++c) out->last[c] = -1;
  for (size_t i = 0; i < pattern.size; ++i) out->last[p[i]] = (ptrdiff_t)i;
  ptrdiff_t* shift = (ptrdiff_t*)datamunge_calloc(pattern.size + 1, sizeof(ptrdiff_t));
  ptrdiff_t* border = (ptrdiff_t*)datamunge_calloc(pattern.size + 1, sizeof(ptrdiff_t));
  if (!shift || !border) {
    datamunge_free(shift);
    datamunge_free(border);
    memset(out, 0, sizeof *out);
    return no_memory();
  }
  ptrdiff_t i = m, j = m + 1;
  border[i] = j;
  while (i > 0) {
    while (j <= m && p[i - 1] != p[j - 1]) {
      if (shift[j] == 0) shift[j] = j - i;
      j = border[j];
    }
    --i;
    --j;
    border[i] = j;
  }
  j = border[0];
  for (i = 0; i <= m; ++i) {
    if (shift[i] == 0) shift[i] = j;
    if (i == j) j = border[j];
  }
  datamunge_free(border);
  out->good_suffix = shift;
  out->good_suffix_count = pattern.size + 1;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BoyerMooreTables_free(datamunge_algorithms_BoyerMooreTables* tables) {
  if (!tables) return;
  datamunge_free(tables->good_suffix);
  memset(tables, 0, sizeof *tables);
}

void datamunge_algorithms_BoyerMooreTrace_free(datamunge_algorithms_BoyerMooreTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_BoyerMooreTables_free(&trace->tables);
  datamunge_free(trace->matches);
  datamunge_free(trace->alignments);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status search(datamunge_text text, datamunge_text pattern, bool record,
                               datamunge_algorithms_BoyerMooreTrace* out) {
  memset(out, 0, sizeof *out);
  out->text_size = text.size;
  out->pattern_size = pattern.size;
  datamunge_status status = DATAMUNGE_OK;
  if (record) {
    status = datamunge_algorithms_boyer_moore_tables(pattern, &out->tables);
    if (status != DATAMUNGE_OK) return status;
  }
  const size_t n = text.size, m = pattern.size;
  if (m == 0 || m > n) return DATAMUNGE_OK;
  if (!record) {
    status = datamunge_algorithms_boyer_moore_tables(pattern, &out->tables);
    if (status != DATAMUNGE_OK) return status;
  }
  const unsigned char* t = (const unsigned char*)text.data;
  const unsigned char* p = (const unsigned char*)pattern.data;
  size_t match_capacity = 0, alignment_capacity = 0;
  size_t position = 0;
  while (position <= n - m) {
    datamunge_algorithms_BoyerMooreAlignment step;
    memset(&step, 0, sizeof step);
    step.position = position;
    size_t j = m;
    while (j > 0) {
      if (record) {
        if (out->comparisons == SIZE_MAX) {
          status = datamunge_error(DATAMUNGE_OVERFLOW, "boyer_moore: comparison counter overflow");
          goto fail;
        }
        ++out->comparisons;
        ++step.comparisons;
      }
      if (p[j - 1] != t[position + j - 1]) break;
      --j;
    }
    step.matched = j == 0;
    step.matched_suffix_length = m - j;
    if (step.matched) {
      step.mismatch_index = m;
      step.good_suffix_shift = out->tables.good_suffix[0];
      step.shift = (size_t)step.good_suffix_shift;
      if (!reserve((void**)&out->matches, &match_capacity, out->match_count + 1, sizeof(size_t))) goto oom;
      out->matches[out->match_count++] = position;
    } else {
      step.mismatch_index = j - 1;
      step.text_byte = t[position + j - 1];
      step.bad_character_shift = (ptrdiff_t)(j - 1) - out->tables.last[step.text_byte];
      step.good_suffix_shift = out->tables.good_suffix[j];
      ptrdiff_t best = 1;
      if (best < step.bad_character_shift) best = step.bad_character_shift;
      if (best < step.good_suffix_shift) best = step.good_suffix_shift;
      step.shift = (size_t)best;
    }
    if (record) {
      if (!reserve((void**)&out->alignments, &alignment_capacity, out->alignment_count + 1, sizeof step)) goto oom;
      out->alignments[out->alignment_count++] = step;
    }
    /* Keep advancement inside the remaining candidate range, even for extreme text lengths. */
    if (step.shift > n - m - position) break;
    position += step.shift;
  }
  return DATAMUNGE_OK;
oom:
  status = no_memory();
fail:
  datamunge_algorithms_BoyerMooreTrace_free(out);
  return status;
}

datamunge_status datamunge_algorithms_boyer_moore_search(datamunge_text text, datamunge_text pattern, size_t** matches,
                                                         size_t* count) {
  datamunge_algorithms_BoyerMooreTrace trace;
  *matches = NULL;
  *count = 0;
  DATAMUNGE_TRY(search(text, pattern, false, &trace));
  *matches = trace.matches;
  *count = trace.match_count;
  trace.matches = NULL;
  datamunge_algorithms_BoyerMooreTrace_free(&trace);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_boyer_moore_trace(datamunge_text text, datamunge_text pattern,
                                                        datamunge_algorithms_BoyerMooreTrace* out) {
  return search(text, pattern, true, out);
}
