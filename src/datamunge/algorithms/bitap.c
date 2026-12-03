/** @file bitap.c
 *  @brief Coupled Shift-And loop for exact and substitution-only byte searches (see bitap.h).
 */
#include <datamunge/algorithms/bitap.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdbool.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "bitap: out of memory"); }

typedef enum emit_mode { FIRST, ALL } emit_mode;

/* Scan output: a growable match list (or just the first) and optional snapshots. */
typedef struct sink {
  emit_mode mode;
  datamunge_algorithms_BitapMatch* matches;
  size_t count, cap;
  bool trace;
  datamunge_algorithms_BitapStep* steps;
  uint64_t* states;
  size_t bytes, updates;
  int budget;
} sink;

/* Records a match; *stop asks the scan to end. */
static bool emit(sink* s, size_t begin, size_t end, int d, bool* stop) {
  if (s->count == s->cap) {
    const size_t cap = s->cap ? 2 * s->cap : 16;
    datamunge_algorithms_BitapMatch* m = datamunge_realloc(s->matches, cap * sizeof *m);
    if (!m) return false;
    s->matches = m;
    s->cap = cap;
  }
  s->matches[s->count].begin = begin;
  s->matches[s->count].end = end;
  s->matches[s->count].substitutions = d;
  ++s->count;
  *stop = s->mode == FIRST;
  return true;
}

static datamunge_status scan(const char* text, size_t n, const char* pattern, size_t m, int requested, sink* s) {
  if (m > 63) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bitap: pattern exceeds 63 bytes");
  s->budget = requested < 0 ? 0 : (requested > (int)m ? (int)m : requested);
  bool stop = false;
  if (m == 0) {
    for (size_t i = 0; i <= n && !stop; ++i)
      if (!emit(s, i, i, 0, &stop)) return no_memory();
    return DATAMUNGE_OK;
  }
  if (s->trace) {
    const size_t width = (size_t)s->budget + 1;
    s->steps = datamunge_alloc((n ? n : 1) * sizeof *s->steps);
    s->states = n > SIZE_MAX / sizeof(uint64_t) / width ? NULL : datamunge_alloc((n ? n * width : 1) * sizeof(uint64_t));
    if (!s->steps || !s->states) return no_memory();
  }
  uint64_t masks[256];
  memset(masks, 0, sizeof masks);
  for (size_t j = 0; j < m; ++j) masks[(unsigned char)pattern[j]] |= (uint64_t)1 << j;
  uint64_t state[64];
  memset(state, 0, sizeof state);
  const uint64_t active = ((uint64_t)1 << m) - 1, accept = (uint64_t)1 << (m - 1);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char byte = (unsigned char)text[i];
    const uint64_t mask = masks[byte];
    uint64_t previous = state[0];
    state[0] = ((state[0] << 1) | 1) & mask;
    for (int d = 1; d <= s->budget; ++d) {
      const uint64_t old = state[d];
      state[d] = ((((old << 1) | 1) & mask) | ((previous << 1) | 1)) & active;
      previous = old;
    }
    ++s->bytes;
    s->updates += (size_t)s->budget + 1;
    if (s->trace) {
      s->steps[i].position = i;
      s->steps[i].byte = byte;
      memcpy(s->states + i * ((size_t)s->budget + 1), state, ((size_t)s->budget + 1) * sizeof *state);
    }
    if (i + 1 < m) continue;
    for (int d = 0; d <= s->budget; ++d)
      if (state[d] & accept) {
        if (!emit(s, i + 1 - m, i + 1, d, &stop)) return no_memory();
        if (stop) return DATAMUNGE_OK;
        break;
      }
  }
  return DATAMUNGE_OK;
}

static void sink_free(sink* s) {
  datamunge_free(s->matches);
  datamunge_free(s->steps);
  datamunge_free(s->states);
}

static datamunge_status legacy_index(size_t value, long* out) {
  if (value > (size_t)LONG_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "bitap: matching offset exceeds long");
  *out = (long)value;
  return DATAMUNGE_OK;
}

/* First match by start (use_end false) or inclusive end (use_end true). */
static datamunge_status first(const char* text, size_t n, const char* pattern, size_t m, int budget, bool use_end,
                              long* out) {
  sink s;
  memset(&s, 0, sizeof s);
  s.mode = FIRST;
  datamunge_status st = scan(text, n, pattern, m, budget, &s);
  *out = -1;
  if (st == DATAMUNGE_OK && s.count)
    st = legacy_index(use_end ? s.matches[0].end - 1 : s.matches[0].begin, out);
  sink_free(&s);
  return st;
}

datamunge_status datamunge_algorithms_bitap_search(const char* text, size_t text_size, const char* pattern,
                                                   size_t pattern_size, long* out) {
  *out = pattern_size == 0 ? 0 : -1;
  if (pattern_size == 0 || pattern_size > 63) return DATAMUNGE_OK;
  return first(text, text_size, pattern, pattern_size, 0, false, out);
}

datamunge_status datamunge_algorithms_bitap_fuzzy_search(const char* text, size_t text_size, const char* pattern,
                                                         size_t pattern_size, int max_errors, long* out) {
  *out = pattern_size == 0 ? 0 : -1;
  if (pattern_size == 0 || pattern_size > 62) return DATAMUNGE_OK;
  return first(text, text_size, pattern, pattern_size, max_errors, true, out);
}

datamunge_status datamunge_algorithms_bitap_matches(const char* text, size_t text_size, const char* pattern,
                                                    size_t pattern_size, int max_substitutions,
                                                    datamunge_algorithms_BitapMatch** out, size_t* count) {
  *out = NULL;
  *count = 0;
  sink s;
  memset(&s, 0, sizeof s);
  s.mode = ALL;
  const datamunge_status st = scan(text, text_size, pattern, pattern_size, max_substitutions, &s);
  if (st != DATAMUNGE_OK) {
    sink_free(&s);
    return st;
  }
  *out = s.matches;
  *count = s.count;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BitapTrace_free(datamunge_algorithms_BitapTrace* t) {
  if (!t) return;
  datamunge_free(t->matches);
  datamunge_free(t->steps);
  datamunge_free(t->states);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_bitap_trace(const char* text, size_t text_size, const char* pattern,
                                                  size_t pattern_size, int max_substitutions,
                                                  datamunge_algorithms_BitapTrace* out) {
  memset(out, 0, sizeof *out);
  sink s;
  memset(&s, 0, sizeof s);
  s.mode = ALL;
  s.trace = true;
  const datamunge_status st = scan(text, text_size, pattern, pattern_size, max_substitutions, &s);
  if (st != DATAMUNGE_OK) {
    sink_free(&s);
    return st;
  }
  out->matches = s.matches;
  out->match_count = s.count;
  out->steps = s.steps;
  out->states = s.states;
  out->step_count = s.bytes;
  out->bytes_scanned = s.bytes;
  out->word_updates = s.updates;
  out->effective_budget = s.budget;
  return DATAMUNGE_OK;
}
