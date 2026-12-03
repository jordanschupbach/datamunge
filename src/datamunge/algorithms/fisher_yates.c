/** @file fisher_yates.c
 *  @brief Seeded/explicit Fisher-Yates shuffles and complete bounded censuses (see
 *         fisher_yates.h).
 */
#include <datamunge/algorithms/fisher_yates.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <limits.h>
#include <stdbool.h>
#include <string.h>

#include "../base/platform/int128.h"

void datamunge_algorithms_ShuffleOutcome_free(datamunge_algorithms_ShuffleOutcome* o) {
  if (!o) return;
  datamunge_free(o->values);
  memset(o, 0, sizeof *o);
}

void datamunge_algorithms_ShuffleTrace_free(datamunge_algorithms_ShuffleTrace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_algorithms_ShuffleOutcome_free(&t->outcome);
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_ShuffleCensus_free(datamunge_algorithms_ShuffleCensus* c) {
  if (!c) return;
  datamunge_free(c->by_position);
  datamunge_free(c->permutations);
  datamunge_free(c->permutation_counts);
  memset(c, 0, sizeof *c);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "shuffle: out of memory"); }

/* Counts the raw words a SplitMix64 source delivers, failing before the count wraps. */
typedef struct counted {
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source inner;
  uint64_t words;
} counted;

static datamunge_status counted_next(void* self, uint64_t* out) {
  counted* c = self;
  if (c->words == UINT64_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "shuffle raw-word count overflow");
  ++c->words;
  return datamunge_random_next_u64(&c->inner, out);
}

/* Accepted-position source: seeded (rng != NULL), explicit list, or mixed-radix rank. */
typedef struct selector {
  counted* rng;
  const size_t* choices;
  size_t step;
  uint64_t digits;
  bool radix;
} selector;

static datamunge_status select_next(selector* s, size_t i, size_t* j, uint64_t* words) {
  if (s->rng) {
    datamunge_random_Source source = datamunge_random_source(counted_next, s->rng);
    const uint64_t before = s->rng->words;
    uint64_t value = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&source, 0, (uint64_t)i, &value));
    *j = (size_t)value;
    *words = s->rng->words - before;
  } else if (s->radix) {
    *j = (size_t)(s->digits % (i + 1));
    s->digits /= i + 1;
    *words = 0;
  } else {
    *j = s->choices[s->step++];
    *words = 0;
  }
  return DATAMUNGE_OK;
}

/* Copy-and-swap loop over values (already holding the input). */
static datamunge_status kernel(int* values, size_t n, selector* s, datamunge_algorithms_ShuffleStep* steps,
                               datamunge_algorithms_ShuffleOutcome* out) {
  size_t k = 0;
  for (size_t remaining = n; remaining > 1; --remaining) {
    const size_t i = remaining - 1;
    size_t j = 0;
    uint64_t words = 0;
    DATAMUNGE_TRY(select_next(s, i, &j, &words));
    if (steps) {
      steps[k].i = i;
      steps[k].j = j;
      steps[k].at_i = values[i];
      steps[k].at_j = values[j];
      steps[k].random_words = words;
      ++k;
    }
    const int t = values[i];
    values[i] = values[j];
    values[j] = t;
    if (out) {
      ++out->stages;
      if (i != j) ++out->nontrivial_swaps;
      if (words > UINT64_MAX - out->random_words)
        return datamunge_error(DATAMUNGE_OVERFLOW, "shuffle word count overflow");
      out->random_words += words;
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status seeded(const int* items, size_t n, uint64_t seed, datamunge_algorithms_ShuffleStep* steps,
                               datamunge_algorithms_ShuffleOutcome* out) {
  memset(out, 0, sizeof *out);
  if (n) {
    out->values = datamunge_alloc(n * sizeof *out->values);
    if (!out->values) return no_memory();
    memcpy(out->values, items, n * sizeof *items);
  }
  out->size = n;
  counted rng;
  datamunge_random_SplitMix64_seed(&rng.engine, seed);
  rng.inner = datamunge_random_SplitMix64_source(&rng.engine);
  rng.words = 0;
  selector s = {&rng, NULL, 0, 0, false};
  const datamunge_status st = kernel(out->values, n, &s, steps, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShuffleOutcome_free(out);
  return st;
}

/* (hi, lo) 128-bit count > SIZE_MAX or above a nonzero cap. */
static datamunge_status budget(uint64_t hi, uint64_t lo, size_t cap, size_t* out) {
  if (hi || lo > SIZE_MAX || (cap && lo > cap))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "complete shuffle budget exceeded");
  *out = (size_t)lo;
  return DATAMUNGE_OK;
}

static void add128(uint64_t* hi, uint64_t* lo, uint64_t bhi, uint64_t blo) {
  const uint64_t sum = *lo + blo;
  *hi += bhi + (sum < *lo);
  *lo = sum;
}

datamunge_status datamunge_algorithms_fisher_yates_shuffle_work(const int* items, size_t n, uint64_t seed,
                                                               datamunge_algorithms_ShuffleOutcome* out) {
  return seeded(items, n, seed, NULL, out);
}

datamunge_status datamunge_algorithms_fisher_yates_shuffle_trace(const int* items, size_t n, uint64_t seed,
                                                                size_t max_entries,
                                                                datamunge_algorithms_ShuffleTrace* out) {
  memset(out, 0, sizeof *out);
  const size_t stages = n ? n - 1 : 0;
  uint64_t lo = 0;
  uint64_t hi = datamunge_mul64((uint64_t)n, 2, &lo);
  add128(&hi, &lo, 0, (uint64_t)stages);
  size_t unused = 0;
  DATAMUNGE_TRY(budget(hi, lo, max_entries, &unused));
  if (stages > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_ShuffleStep))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shuffle stage capacity");
  if (n) {
    out->input = datamunge_alloc(n * sizeof *out->input);
    if (!out->input) return no_memory();
    memcpy(out->input, items, n * sizeof *items);
  }
  out->input_size = n;
  if (stages) {
    out->steps = datamunge_alloc(stages * sizeof *out->steps);
    if (!out->steps) {
      datamunge_algorithms_ShuffleTrace_free(out);
      return no_memory();
    }
  }
  const datamunge_status st = seeded(items, n, seed, out->steps, &out->outcome);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ShuffleTrace_free(out);
    return st;
  }
  out->step_count = stages;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fisher_yates_from_choices(const int* items, size_t n, const size_t* choices,
                                                               size_t choice_count, int* out) {
  if (choice_count != (n ? n - 1 : 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shuffle choice count");
  for (size_t k = 0; k < choice_count; ++k)
    if (choices[k] >= n - k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shuffle choice outside prefix");
  if (n) memcpy(out, items, n * sizeof *items);
  selector s = {NULL, choices, 0, 0, false};
  return kernel(out, n, &s, NULL, NULL);
}

static datamunge_status census_domain(size_t n) {
  if (n > (size_t)INT_MAX || n > (size_t)PTRDIFF_MAX / sizeof(int) || n > (size_t)PTRDIFF_MAX / sizeof(uint64_t) ||
      n > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shuffle census label capacity");
  return DATAMUNGE_OK;
}

/* Census under construction: every outcome is kept, then sorted and counted at the end. */
typedef struct census_state {
  datamunge_algorithms_ShuffleCensus* out;
  int* all;      /* outcomes * n labels */
  size_t filled; /* outcomes recorded */
} census_state;

static datamunge_status census_start(size_t n, uint64_t outcomes, size_t cap, census_state* cs) {
  datamunge_algorithms_ShuffleCensus* out = cs->out;
  DATAMUNGE_TRY(census_domain(n));
  uint64_t lo = 0, lo2 = 0;
  uint64_t hi = datamunge_mul64((uint64_t)n, (uint64_t)n, &lo);
  const uint64_t hi2 = datamunge_mul64(outcomes, (uint64_t)n + 1, &lo2);
  add128(&hi, &lo, hi2, lo2);
  size_t units = 0;
  DATAMUNGE_TRY(budget(hi, lo, cap, &units));
  out->outcomes = outcomes;
  out->work_units = units;
  out->n = n;
  /* Every outcome is stored (outcomes <= units here, since n + 1 >= 1). */
  if (n && (size_t)outcomes > SIZE_MAX / n / sizeof(int)) return no_memory();
  out->by_position = datamunge_calloc(n ? n * n : 1, sizeof *out->by_position);
  cs->all = datamunge_alloc((n && outcomes ? (size_t)outcomes * n : 1) * sizeof *cs->all);
  if (!out->by_position || !cs->all) return no_memory();
  cs->filled = 0;
  return DATAMUNGE_OK;
}

static void census_record(census_state* cs, const int* values) {
  const size_t n = cs->out->n;
  for (size_t p = 0; p < n; ++p) ++cs->out->by_position[p * n + (size_t)values[p]];
  if (n) memcpy(cs->all + cs->filled * n, values, n * sizeof *values);
  ++cs->filled;
}

static int lex_compare(const int* a, const int* b, size_t n) {
  for (size_t k = 0; k < n; ++k) {
    if (a[k] < b[k]) return -1;
    if (b[k] < a[k]) return 1;
  }
  return 0;
}

/* Sorts the recorded outcomes (merge sort of indices) and keeps distinct ones with counts. */
static datamunge_status census_finish(census_state* cs) {
  datamunge_algorithms_ShuffleCensus* out = cs->out;
  const size_t n = out->n, m = cs->filled;
  if (!m) return DATAMUNGE_OK;
  size_t* idx = datamunge_alloc(m * sizeof *idx);
  size_t* tmp = datamunge_alloc(m * sizeof *tmp);
  if (!idx || !tmp) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return no_memory();
  }
  for (size_t k = 0; k < m; ++k) idx[k] = k;
  size_t *src = idx, *dst = tmp;
  for (size_t width = 1; width < m; width *= 2) {
    for (size_t lo = 0; lo < m; lo += 2 * width) {
      const size_t mid = m - lo < width ? m : lo + width;
      const size_t hi = m - mid < width ? m : mid + width;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi)
        dst[k++] = lex_compare(cs->all + src[j] * n, cs->all + src[i] * n, n) < 0 ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
      if (2 * width >= m - lo) break;
    }
    size_t* t = src;
    src = dst;
    dst = t;
  }
  size_t distinct = 1;
  for (size_t k = 1; k < m; ++k)
    if (lex_compare(cs->all + src[k - 1] * n, cs->all + src[k] * n, n) != 0) ++distinct;
  out->permutations = datamunge_alloc((n ? distinct * n : 1) * sizeof *out->permutations);
  out->permutation_counts = datamunge_calloc(distinct, sizeof *out->permutation_counts);
  if (!out->permutations || !out->permutation_counts) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return no_memory();
  }
  size_t d = 0;
  for (size_t k = 0; k < m; ++k) {
    if (k && lex_compare(cs->all + src[k - 1] * n, cs->all + src[k] * n, n) == 0) {
      ++out->permutation_counts[d - 1];
      continue;
    }
    if (n) memcpy(out->permutations + d * n, cs->all + src[k] * n, n * sizeof(int));
    out->permutation_counts[d++] = 1;
  }
  out->permutation_count = distinct;
  datamunge_free(idx);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

static datamunge_status census_done(census_state* cs, datamunge_status st) {
  if (st == DATAMUNGE_OK) st = census_finish(cs);
  datamunge_free(cs->all);
  cs->all = NULL;
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShuffleCensus_free(cs->out);
  return st;
}

datamunge_status datamunge_algorithms_fisher_yates_seed_census(size_t n, uint64_t first_seed, uint64_t trials,
                                                              size_t max_work,
                                                              datamunge_algorithms_ShuffleCensus* out) {
  memset(out, 0, sizeof *out);
  if (trials && first_seed > UINT64_MAX - (trials - 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shuffle seed interval wraps");
  census_state cs = {out, NULL, 0};
  datamunge_status st = census_start(n, trials, max_work, &cs);
  int* labels = NULL;
  if (st == DATAMUNGE_OK) {
    labels = datamunge_alloc((n ? n : 1) * sizeof *labels);
    if (!labels) st = no_memory();
  }
  for (uint64_t k = 0; st == DATAMUNGE_OK && k < trials; ++k) {
    for (size_t i = 0; i < n; ++i) labels[i] = (int)i;
    counted rng;
    datamunge_random_SplitMix64_seed(&rng.engine, first_seed + k);
    rng.inner = datamunge_random_SplitMix64_source(&rng.engine);
    rng.words = 0;
    selector s = {&rng, NULL, 0, 0, false};
    datamunge_algorithms_ShuffleOutcome counters;
    memset(&counters, 0, sizeof counters);
    st = kernel(labels, n, &s, NULL, &counters);
    if (st == DATAMUNGE_OK) census_record(&cs, labels);
  }
  datamunge_free(labels);
  return census_done(&cs, st);
}

static datamunge_status choice_outcomes(size_t n, int rule, uint64_t* out) {
  if (rule == DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_CYCLIC_SHIFT) {
    *out = n ? (uint64_t)n : 1;
    return DATAMUNGE_OK;
  }
  if (rule != DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_FISHER_YATES && rule != DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_ALL_POSITIONS)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown shuffle census rule");
  uint64_t count = 1;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t base = rule == DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_FISHER_YATES ? (uint64_t)i + 1 : (uint64_t)n;
    uint64_t low = 0;
    if (datamunge_mul64(count, base, &low)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shuffle choice count overflow");
    count = low;
  }
  *out = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_shuffle_choice_census(size_t n, int rule, size_t max_work,
                                                           datamunge_algorithms_ShuffleCensus* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(census_domain(n));
  uint64_t outcomes = 0;
  DATAMUNGE_TRY(choice_outcomes(n, rule, &outcomes));
  census_state cs = {out, NULL, 0};
  datamunge_status st = census_start(n, outcomes, max_work, &cs);
  int* values = NULL;
  if (st == DATAMUNGE_OK) {
    values = datamunge_alloc((n ? n : 1) * sizeof *values);
    if (!values) st = no_memory();
  }
  for (uint64_t rank = 0; st == DATAMUNGE_OK && rank < outcomes; ++rank) {
    if (rule == DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_FISHER_YATES) {
      for (size_t i = 0; i < n; ++i) values[i] = (int)i;
      selector s = {NULL, NULL, 0, rank, true};
      st = kernel(values, n, &s, NULL, NULL);
      if (st != DATAMUNGE_OK) break;
    } else if (rule == DATAMUNGE_ALGORITHMS_SHUFFLE_CENSUS_ALL_POSITIONS) {
      for (size_t i = 0; i < n; ++i) values[i] = (int)i;
      uint64_t digits = rank;
      for (size_t i = 0; i < n; ++i) {
        const size_t j = (size_t)(digits % n);
        digits /= n;
        const int t = values[i];
        values[i] = values[j];
        values[j] = t;
      }
    } else {
      for (size_t i = 0; i < n; ++i) values[i] = (int)((i + (size_t)rank) % n);
    }
    census_record(&cs, values);
  }
  datamunge_free(values);
  return census_done(&cs, st);
}
