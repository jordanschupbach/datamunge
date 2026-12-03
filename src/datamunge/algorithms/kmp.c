/** @file kmp.c
 *  @brief Original-order prefix/text KMP producer with optional operand records (see kmp.h). */
#include <datamunge/algorithms/kmp.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked counter addition. */
static datamunge_status kmp_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KMP count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief Grows @p *p to hold @p need elements of @p elem bytes. */
static datamunge_status kmp_reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 16;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > (size_t)PTRDIFF_MAX / elem) return DATAMUNGE_NO_MEMORY;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Work counters plus optional capture. */
typedef struct kmp_observer {
  datamunge_algorithms_KMPWork work;          /**< Counters. */
  datamunge_algorithms_KMPSearchTrace* trace; /**< Capture target, NULL in plain mode. */
  size_t cap;                                 /**< Entry ceiling, zero off. */
  size_t comparison_cap;                      /**< Comparison storage capacity. */
} kmp_observer;

/** @brief Admits @p n retained entries in trace mode. */
static datamunge_status kmp_admit(kmp_observer* o, size_t n) {
  if (!o->trace) return DATAMUNGE_OK;
  size_t next = o->trace->captured_entries;
  DATAMUNGE_TRY(kmp_add(&next, n));
  if (o->cap && next > o->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KMP trace quota");
  o->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief One counted (and optionally recorded) byte equality test. */
static datamunge_status kmp_equal(kmp_observer* o, datamunge_algorithms_KMPPhase phase,
                                  datamunge_algorithms_KMPSite site, size_t i, size_t q, char source, char pattern,
                                  bool* same) {
  DATAMUNGE_TRY(kmp_admit(o, 1));
  *same = source == pattern;
  DATAMUNGE_TRY(kmp_add(phase == DATAMUNGE_ALGORITHMS_KMP_PREFIX ? &o->work.prefix_comparisons
                                                                 : &o->work.text_comparisons,
                        1));
  if (o->trace) {
    datamunge_algorithms_KMPSearchTrace* t = o->trace;
    DATAMUNGE_TRY(kmp_reserve((void**)&t->comparisons, &o->comparison_cap, t->comparison_count + 1,
                              sizeof *t->comparisons));
    const datamunge_algorithms_KMPComparison c = {phase, site, i, q, (unsigned char)source, (unsigned char)pattern,
                                                  *same};
    t->comparisons[t->comparison_count++] = c;
  }
  return DATAMUNGE_OK;
}

/** @brief Prefix table into @p pi (pattern.size entries). */
static datamunge_status kmp_prefix(datamunge_text pattern, kmp_observer* o, size_t* pi) {
  const size_t m = pattern.size;
  DATAMUNGE_TRY(kmp_admit(o, m));
  for (size_t i = 0; i < m; ++i) pi[i] = 0;
  size_t q = 0;
  bool same;
  for (size_t i = 1; i < m; ++i) {
    for (;;) {
      if (q == 0) break;
      DATAMUNGE_TRY(kmp_equal(o, DATAMUNGE_ALGORITHMS_KMP_PREFIX, DATAMUNGE_ALGORITHMS_KMP_WHILE, i, q,
                              pattern.data[i], pattern.data[q], &same));
      if (same) break;
      q = pi[q - 1];
      DATAMUNGE_TRY(kmp_add(&o->work.prefix_fallbacks, 1));
    }
    DATAMUNGE_TRY(kmp_equal(o, DATAMUNGE_ALGORITHMS_KMP_PREFIX, DATAMUNGE_ALGORITHMS_KMP_EXTEND, i, q, pattern.data[i],
                            pattern.data[q], &same));
    if (same) ++q;
    pi[i] = q;
  }
  return DATAMUNGE_OK;
}

/** @brief Runs the search; @p matches/@p count receive the starts, @p pi_out keeps the table if non-NULL. */
static datamunge_status kmp_run(datamunge_text text, datamunge_text pattern, kmp_observer* o, size_t** matches,
                                size_t* count, size_t** pi_out, size_t* pi_size) {
  *matches = NULL;
  *count = 0;
  const size_t n = text.size, m = pattern.size;
  if (o->trace) {
    DATAMUNGE_TRY(kmp_admit(o, n));
    DATAMUNGE_TRY(kmp_admit(o, m));
  }
  if (m == 0 || m > n) return DATAMUNGE_OK;
  if (m > (size_t)PTRDIFF_MAX / sizeof(size_t)) return DATAMUNGE_NO_MEMORY;
  size_t* pi = datamunge_alloc(m * sizeof(size_t));
  if (!pi) return DATAMUNGE_NO_MEMORY;
  size_t* out = NULL;
  size_t used = 0, cap = 0;
  datamunge_status st = kmp_prefix(pattern, o, pi);
  size_t q = 0;
  bool same;
  for (size_t i = 0; st == DATAMUNGE_OK && i < n; ++i) {
    for (;;) {
      if (q == 0) break;
      st = kmp_equal(o, DATAMUNGE_ALGORITHMS_KMP_TEXT, DATAMUNGE_ALGORITHMS_KMP_WHILE, i, q, text.data[i],
                     pattern.data[q], &same);
      if (st != DATAMUNGE_OK || same) break;
      q = pi[q - 1];
      st = kmp_add(&o->work.text_fallbacks, 1);
      if (st != DATAMUNGE_OK) break;
    }
    if (st != DATAMUNGE_OK) break;
    st = kmp_equal(o, DATAMUNGE_ALGORITHMS_KMP_TEXT, DATAMUNGE_ALGORITHMS_KMP_EXTEND, i, q, text.data[i],
                   pattern.data[q], &same);
    if (st != DATAMUNGE_OK) break;
    if (same) ++q;
    if (q == m) {
      if ((st = kmp_admit(o, 1)) != DATAMUNGE_OK) break;
      if ((st = kmp_reserve((void**)&out, &cap, used + 1, sizeof *out)) != DATAMUNGE_OK) break;
      out[used++] = i - m + 1;
      q = pi[q - 1];
      st = kmp_add(&o->work.match_resets, 1);
    }
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(pi);
    datamunge_free(out);
    return st;
  }
  if (pi_out) {
    *pi_out = pi;
    *pi_size = m;
  } else {
    datamunge_free(pi);
  }
  *matches = out;
  *count = used;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kmp_prefix_function(datamunge_text pattern, size_t* out) {
  kmp_observer o;
  memset(&o, 0, sizeof o);
  return kmp_prefix(pattern, &o, out);
}

datamunge_status datamunge_algorithms_kmp_search(datamunge_text text, datamunge_text pattern, size_t** matches,
                                                 size_t* count) {
  kmp_observer o;
  memset(&o, 0, sizeof o);
  return kmp_run(text, pattern, &o, matches, count, NULL, NULL);
}

datamunge_status datamunge_algorithms_kmp_search_analyze(datamunge_text text, datamunge_text pattern,
                                                         datamunge_algorithms_KMPSearchAnalysis* out) {
  memset(out, 0, sizeof *out);
  kmp_observer o;
  memset(&o, 0, sizeof o);
  DATAMUNGE_TRY(kmp_run(text, pattern, &o, &out->matches, &out->match_count, NULL, NULL));
  out->work = o.work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kmp_search_trace(datamunge_text text, datamunge_text pattern,
                                                       size_t max_entries, datamunge_algorithms_KMPSearchTrace* out) {
  memset(out, 0, sizeof *out);
  kmp_observer o;
  memset(&o, 0, sizeof o);
  o.trace = out;
  o.cap = max_entries;
  const datamunge_status st =
      kmp_run(text, pattern, &o, &out->matches, &out->match_count, &out->prefix, &out->prefix_size);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_KMPSearchTrace_free(out);
    return st;
  }
  out->work = o.work;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_KMPSearchAnalysis_free(datamunge_algorithms_KMPSearchAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->matches);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_KMPSearchTrace_free(datamunge_algorithms_KMPSearchTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->prefix);
  datamunge_free(trace->matches);
  datamunge_free(trace->comparisons);
  memset(trace, 0, sizeof *trace);
}
