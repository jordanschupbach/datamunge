/** @file stable_matching.c
 *  @brief FIFO deferred acceptance, blocking-pair scans and bounded enumeration
 *         (C port of stable_matching.cpp). */
#include <datamunge/algorithms/stable_matching.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <stdint.h>
#include <string.h>

#define UNM DATAMUNGE_ALGORITHMS_UNMATCHED

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "stable matching: out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  *out = 0;
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stable matching count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status mul(size_t a, size_t b, size_t* out) {
  *out = 0;
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stable matching count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static size_t* alloc_sizes(size_t count) {
  return (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
}

/* Range and permutation checks (the C++ wrapper checks the row shapes). */
static datamunge_status validate(const size_t* p, const size_t* r, size_t n) {
  size_t cells, k, a;
  const size_t* sides[2];
  unsigned char* seen;
  int s;
  DATAMUNGE_TRY(mul(n, n, &cells));
  sides[0] = p;
  sides[1] = r;
  for (s = 0; s < 2; ++s)
    for (k = 0; k < cells; ++k)
      if (sides[s][k] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gale_shapley: preference ID out of range");
  seen = (unsigned char*)datamunge_alloc(n ? n : 1);
  if (!seen) return nomem();
  for (s = 0; s < 2; ++s)
    for (a = 0; a < n; ++a) {
      memset(seen, 0, n);
      for (k = 0; k < n; ++k) {
        size_t id = sides[s][a * n + k];
        if (seen[id]) {
          datamunge_free(seen);
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gale_shapley: preference row is not a permutation");
        }
        seen[id] = 1;
      }
    }
  datamunge_free(seen);
  return DATAMUNGE_OK;
}

static int feasible(const size_t* pm, size_t pn, const size_t* rm, size_t rn, size_t n) {
  size_t i;
  if (pn != n || rn != n) return 0;
  for (i = 0; i < n; ++i)
    if (pm[i] != UNM && pm[i] >= n) return 0;
  for (i = 0; i < n; ++i)
    if (rm[i] != UNM && rm[i] >= n) return 0;
  for (i = 0; i < n; ++i)
    if (pm[i] != UNM && rm[pm[i]] != i) return 0;
  for (i = 0; i < n; ++i)
    if (rm[i] != UNM && pm[rm[i]] != i) return 0;
  return 1;
}

static int complete(const size_t* pm, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (pm[i] == UNM) return 0;
  return 1;
}

static size_t* rank_table(const size_t* prefs, size_t n, size_t* entries) {
  size_t a, pos;
  size_t* rank = alloc_sizes(n * n);
  if (!rank) return NULL;
  for (a = 0; a < n; ++a)
    for (pos = 0; pos < n; ++pos) {
      rank[a * n + prefs[a * n + pos]] = pos;
      if (entries) ++*entries;
    }
  return rank;
}

/* ------------------------------------------------------------------ freeing */

void datamunge_algorithms_StableMatchingResult_free(datamunge_algorithms_StableMatchingResult* result) {
  if (!result) return;
  datamunge_free(result->proposer_match);
  datamunge_free(result->reviewer_match);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_StableMatchingProfile_free(datamunge_algorithms_StableMatchingProfile* profile) {
  if (!profile) return;
  datamunge_free(profile->proposer_preferences);
  datamunge_free(profile->reviewer_preferences);
  memset(profile, 0, sizeof *profile);
}

void datamunge_algorithms_GaleShapleyTrace_free(datamunge_algorithms_GaleShapleyTrace* trace) {
  size_t i;
  if (!trace) return;
  datamunge_algorithms_StableMatchingResult_free(&trace->result);
  datamunge_free(trace->proposer_preferences);
  datamunge_free(trace->reviewer_preferences);
  datamunge_free(trace->reviewer_rank);
  for (i = 0; i < trace->event_count; ++i) datamunge_free(trace->events[i].next_choice);
  datamunge_free(trace->events);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_StabilityDiagnostics_free(datamunge_algorithms_StabilityDiagnostics* diagnostics) {
  if (!diagnostics) return;
  datamunge_free(diagnostics->blocking_pairs);
  memset(diagnostics, 0, sizeof *diagnostics);
}

void datamunge_algorithms_StableMatchingRanks_free(datamunge_algorithms_StableMatchingRanks* ranks) {
  if (!ranks) return;
  datamunge_free(ranks->proposer_ranks);
  datamunge_free(ranks->reviewer_ranks);
  memset(ranks, 0, sizeof *ranks);
}

void datamunge_algorithms_StableMatchingEnumeration_free(datamunge_algorithms_StableMatchingEnumeration* enumeration) {
  if (!enumeration) return;
  datamunge_free(enumeration->proposer_matches);
  datamunge_free(enumeration->reviewer_matches);
  memset(enumeration, 0, sizeof *enumeration);
}

/* ------------------------------------------------------------------ bounds */

datamunge_status datamunge_algorithms_gale_shapley_proposal_bound(size_t n, size_t* out) {
  size_t m;
  if (!n) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(mul(n, n - 1, &m));
  return add(m, 1, out);
}

/* libstdc++ capacity of the C++ std::vector<GaleShapleyEvent> (192-byte elements on LP64), kept
 * so the C++ API reports the same error for the same n. */
#define EVENT_VECTOR_MAX ((size_t)(PTRDIFF_MAX / 192))

datamunge_status datamunge_algorithms_gale_shapley_trace_entries(size_t n, size_t* out) {
  size_t proposals, nn, a, b, c, d;
  DATAMUNGE_TRY(datamunge_algorithms_gale_shapley_proposal_bound(n, &proposals));
  if (n > (size_t)(PTRDIFF_MAX / 24) || proposals > EVENT_VECTOR_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gale_shapley trace vector capacity");
  DATAMUNGE_TRY(mul(n, n, &nn));
  DATAMUNGE_TRY(add(n, nn, &a));
  DATAMUNGE_TRY(mul(3, a, &a));
  DATAMUNGE_TRY(mul(5, n, &b));
  DATAMUNGE_TRY(add(1, b, &b));
  DATAMUNGE_TRY(mul(proposals, b, &c));
  DATAMUNGE_TRY(add(a, c, &d));
  *out = d;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ deferred acceptance */

typedef struct Fifo {
  size_t* data;
  size_t cap, head, size;
} Fifo;

static void fifo_push(Fifo* q, size_t v) {
  q->data[(q->head + q->size) % q->cap] = v;
  ++q->size;
}

static size_t fifo_pop(Fifo* q) {
  size_t v = q->data[q->head];
  q->head = (q->head + 1) % q->cap;
  --q->size;
  return v;
}

static void fifo_copy(const Fifo* q, size_t* out) {
  size_t i;
  for (i = 0; i < q->size; ++i) out[i] = q->data[(q->head + i) % q->cap];
}

static datamunge_status run(const size_t* p, const size_t* r, size_t n, int capture, size_t cap,
                            datamunge_algorithms_GaleShapleyTrace* out) {
  datamunge_algorithms_GaleShapleyTrace t;
  datamunge_status st = DATAMUNGE_OK;
  size_t* next_choice = NULL;
  Fifo q = {NULL, 0, 0, 0};
  size_t i, bound, event_cap = 0;
  memset(&t, 0, sizeof t);
  DATAMUNGE_TRY(validate(p, r, n));
  DATAMUNGE_TRY(datamunge_algorithms_gale_shapley_proposal_bound(n, &bound));
  if (capture) {
    size_t count;
    DATAMUNGE_TRY(datamunge_algorithms_gale_shapley_trace_entries(n, &count));
    if (cap && count > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gale_shapley: trace admission quota");
  }
  t.n = n;
  if (capture) {
    size_t nn = n * n, a;
    t.proposer_preferences = alloc_sizes(nn);
    t.reviewer_preferences = alloc_sizes(nn);
    if (!t.proposer_preferences || !t.reviewer_preferences) goto oom;
    if (nn) {
      memcpy(t.proposer_preferences, p, nn * sizeof(size_t));
      memcpy(t.reviewer_preferences, r, nn * sizeof(size_t));
    }
    if ((st = add(n, nn, &a)) != DATAMUNGE_OK || (st = mul(3, a, &t.captured_entries)) != DATAMUNGE_OK) goto fail;
  }
  t.reviewer_rank = rank_table(r, n, &t.work.rank_entries);
  t.result.proposer_match = alloc_sizes(n);
  t.result.reviewer_match = alloc_sizes(n);
  next_choice = alloc_sizes(n);
  q.data = alloc_sizes(n);
  q.cap = n ? n : 1;
  if (!t.reviewer_rank || !t.result.proposer_match || !t.result.reviewer_match || !next_choice || !q.data) goto oom;
  t.result.proposer_size = t.result.reviewer_size = n;
  for (i = 0; i < n; ++i) {
    t.result.proposer_match[i] = UNM;
    t.result.reviewer_match[i] = UNM;
    next_choice[i] = 0;
  }
  for (i = 0; i < n; ++i) {
    fifo_push(&q, i);
    ++t.work.queue_pushes;
  }
  t.work.peak_free = q.size;
  while (q.size) {
    datamunge_algorithms_GaleShapleyEvent e;
    size_t pi, j, held, newly_free = UNM;
    const char* decision;
    memset(&e, 0, sizeof e);
    if (capture) {
      /* One block per event: next_choice, proposer_match, reviewer_match, queue_before, queue_after. */
      if (t.event_count == event_cap) {
        size_t new_cap = event_cap ? 2 * event_cap : 16;
        datamunge_algorithms_GaleShapleyEvent* grown;
        if (new_cap > bound) new_cap = bound;
        grown = (datamunge_algorithms_GaleShapleyEvent*)datamunge_realloc(t.events, new_cap * sizeof *grown);
        if (!grown) goto oom;
        t.events = grown;
        event_cap = new_cap;
      }
      e.next_choice = alloc_sizes(5 * n);
      if (!e.next_choice) goto oom;
      e.proposer_match = e.next_choice + n;
      e.reviewer_match = e.next_choice + 2 * n;
      e.queue_before = e.next_choice + 3 * n;
      e.queue_before_size = q.size;
      fifo_copy(&q, e.queue_before);
      e.queue_after = e.queue_before + q.size;
    }
    pi = fifo_pop(&q);
    ++t.work.queue_pops;
    j = p[pi * n + next_choice[pi]++];
    ++t.work.next_choice_advances;
    ++t.result.proposals;
    ++t.work.proposals;
    held = t.result.reviewer_match[j];
    if (held == UNM) {
      decision = "accept-free";
      ++t.work.accepted_free;
      t.result.reviewer_match[j] = pi;
      t.result.proposer_match[pi] = j;
    } else if (t.reviewer_rank[j * n + pi] < t.reviewer_rank[j * n + held]) {
      decision = "replace";
      newly_free = held;
      ++t.work.replacements;
      t.result.proposer_match[held] = UNM;
      fifo_push(&q, held);
      ++t.work.queue_pushes;
      t.result.reviewer_match[j] = pi;
      t.result.proposer_match[pi] = j;
    } else {
      decision = "reject";
      newly_free = pi;
      ++t.work.rejections;
      fifo_push(&q, pi);
      ++t.work.queue_pushes;
    }
    t.work.peak_free = t.work.peak_free < q.size ? q.size : t.work.peak_free;
    if (capture) {
      size_t a, b, c;
      e.number = t.result.proposals;
      e.proposer = pi;
      e.reviewer = j;
      e.held = held;
      e.newly_free = newly_free;
      e.decision = decision;
      if (n) {
        memcpy(e.next_choice, next_choice, n * sizeof(size_t));
        memcpy(e.proposer_match, t.result.proposer_match, n * sizeof(size_t));
        memcpy(e.reviewer_match, t.result.reviewer_match, n * sizeof(size_t));
      }
      /* Each queue snapshot holds at most n proposers, so the 5n block suffices. */
      e.queue_after_size = q.size;
      fifo_copy(&q, e.queue_after);
      t.events[t.event_count++] = e;
      if ((st = mul(3, n, &a)) != DATAMUNGE_OK || (st = add(1, a, &a)) != DATAMUNGE_OK ||
          (st = add(e.queue_before_size, e.queue_after_size, &b)) != DATAMUNGE_OK ||
          (st = add(a, b, &c)) != DATAMUNGE_OK || (st = add(t.captured_entries, c, &t.captured_entries)) != DATAMUNGE_OK)
        goto fail;
    }
  }
  datamunge_free(next_choice);
  datamunge_free(q.data);
  *out = t;
  return DATAMUNGE_OK;
oom:
  st = nomem();
fail:
  datamunge_free(next_choice);
  datamunge_free(q.data);
  datamunge_algorithms_GaleShapleyTrace_free(&t);
  return st;
}

datamunge_status datamunge_algorithms_gale_shapley(const size_t* proposer_preferences,
                                                   const size_t* reviewer_preferences, size_t n,
                                                   datamunge_algorithms_StableMatchingResult* out,
                                                   datamunge_algorithms_GaleShapleyWork* work) {
  datamunge_algorithms_GaleShapleyTrace t;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(proposer_preferences, reviewer_preferences, n, 0, 0, &t));
  *out = t.result;
  if (work) *work = t.work;
  memset(&t.result, 0, sizeof t.result);
  datamunge_algorithms_GaleShapleyTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gale_shapley_trace(const size_t* proposer_preferences,
                                                         const size_t* reviewer_preferences, size_t n,
                                                         size_t max_entries,
                                                         datamunge_algorithms_GaleShapleyTrace* out) {
  memset(out, 0, sizeof *out);
  return run(proposer_preferences, reviewer_preferences, n, 1, max_entries, out);
}

/* ------------------------------------------------------------------ stability */

typedef struct Scan {
  int complete, stable;
  size_t pairs_examined;
  datamunge_algorithms_StableBlockingPair* pairs;
  size_t pair_count;
} Scan;

/* pairs (capacity n*n) receives witnesses when non-NULL. */
static void scan(const size_t* pm, const size_t* rm, const size_t* p_rank, const size_t* r_rank, size_t n,
                 datamunge_algorithms_StableBlockingPair* pairs, int stop_first, Scan* d) {
  size_t i, j;
  d->complete = complete(pm, n);
  d->stable = 1;
  d->pairs_examined = 0;
  d->pair_count = 0;
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) {
      size_t pi, pj;
      ++d->pairs_examined;
      pi = pm[i];
      if (pi != UNM && p_rank[i * n + j] >= p_rank[i * n + pi]) continue;
      pj = rm[j];
      if (pj != UNM && r_rank[j * n + i] >= r_rank[j * n + pj]) continue;
      d->stable = 0;
      if (pairs) {
        datamunge_algorithms_StableBlockingPair b;
        b.proposer = i;
        b.reviewer = j;
        b.proposer_rank = p_rank[i * n + j] + 1;
        b.reviewer_rank = r_rank[j * n + i] + 1;
        b.proposer_partner_rank = pi == UNM ? n + 1 : p_rank[i * n + pi] + 1;
        b.reviewer_partner_rank = pj == UNM ? n + 1 : r_rank[j * n + pj] + 1;
        pairs[d->pair_count++] = b;
      }
      if (stop_first) return;
    }
}

static datamunge_status both_ranks(const size_t* p, const size_t* r, size_t n, size_t** p_rank, size_t** r_rank) {
  *p_rank = rank_table(p, n, NULL);
  *r_rank = rank_table(r, n, NULL);
  if (!*p_rank || !*r_rank) {
    datamunge_free(*p_rank);
    datamunge_free(*r_rank);
    *p_rank = *r_rank = NULL;
    return nomem();
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_is_stable(const size_t* proposer_match, size_t proposer_size,
                                                const size_t* reviewer_match, size_t reviewer_size,
                                                const size_t* proposer_preferences, const size_t* reviewer_preferences,
                                                size_t n, bool* out) {
  size_t *p_rank, *r_rank;
  Scan d;
  DATAMUNGE_TRY(validate(proposer_preferences, reviewer_preferences, n));
  if (!feasible(proposer_match, proposer_size, reviewer_match, reviewer_size, n)) {
    *out = false;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(both_ranks(proposer_preferences, reviewer_preferences, n, &p_rank, &r_rank));
  scan(proposer_match, reviewer_match, p_rank, r_rank, n, NULL, 1, &d);
  datamunge_free(p_rank);
  datamunge_free(r_rank);
  *out = d.stable != 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stable_matching_diagnostics(
    const size_t* proposer_match, size_t proposer_size, const size_t* reviewer_match, size_t reviewer_size,
    const size_t* proposer_preferences, const size_t* reviewer_preferences, size_t n, size_t max_pairs,
    datamunge_algorithms_StabilityDiagnostics* out) {
  size_t count, *p_rank, *r_rank;
  datamunge_algorithms_StableBlockingPair* pairs;
  Scan d;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(proposer_preferences, reviewer_preferences, n));
  if (!feasible(proposer_match, proposer_size, reviewer_match, reviewer_size, n)) return DATAMUNGE_OK;
  DATAMUNGE_TRY(mul(n, n, &count));
  if (count > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_StableBlockingPair) || (max_pairs && count > max_pairs))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stable blocking pair admission quota");
  DATAMUNGE_TRY(both_ranks(proposer_preferences, reviewer_preferences, n, &p_rank, &r_rank));
  pairs = (datamunge_algorithms_StableBlockingPair*)datamunge_alloc((count ? count : 1) * sizeof *pairs);
  if (!pairs) {
    datamunge_free(p_rank);
    datamunge_free(r_rank);
    return nomem();
  }
  scan(proposer_match, reviewer_match, p_rank, r_rank, n, pairs, 0, &d);
  datamunge_free(p_rank);
  datamunge_free(r_rank);
  out->feasible = true;
  out->complete = d.complete != 0;
  out->stable = d.stable != 0;
  out->pairs_examined = d.pairs_examined;
  out->blocking_pairs = pairs;
  out->blocking_pair_count = d.pair_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_reverse_stable_matching(const size_t* proposer_match, size_t proposer_size,
                                                              const size_t* reviewer_match, size_t reviewer_size,
                                                              size_t proposals,
                                                              datamunge_algorithms_StableMatchingResult* out) {
  memset(out, 0, sizeof *out);
  if (!feasible(proposer_match, proposer_size, reviewer_match, reviewer_size, proposer_size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cannot reverse malformed matching");
  out->proposer_match = alloc_sizes(reviewer_size);
  out->reviewer_match = alloc_sizes(proposer_size);
  if (!out->proposer_match || !out->reviewer_match) {
    datamunge_algorithms_StableMatchingResult_free(out);
    return nomem();
  }
  if (reviewer_size) memcpy(out->proposer_match, reviewer_match, reviewer_size * sizeof(size_t));
  if (proposer_size) memcpy(out->reviewer_match, proposer_match, proposer_size * sizeof(size_t));
  out->proposer_size = reviewer_size;
  out->reviewer_size = proposer_size;
  out->proposals = proposals;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stable_matching_ranks(
    const size_t* proposer_match, size_t proposer_size, const size_t* reviewer_match, size_t reviewer_size,
    const size_t* proposer_preferences, const size_t* reviewer_preferences, size_t n,
    datamunge_algorithms_StableMatchingRanks* out) {
  datamunge_algorithms_StableMatchingRanks o;
  size_t *p_rank, *r_rank, p_sum = 0, r_sum = 0, i;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&o, 0, sizeof o);
  DATAMUNGE_TRY(validate(proposer_preferences, reviewer_preferences, n));
  if (!feasible(proposer_match, proposer_size, reviewer_match, reviewer_size, n) || !complete(proposer_match, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rank summary requires perfect mutual maps");
  DATAMUNGE_TRY(both_ranks(proposer_preferences, reviewer_preferences, n, &p_rank, &r_rank));
  o.n = n;
  o.has_agents = n > 0;
  o.proposer_ranks = alloc_sizes(n);
  o.reviewer_ranks = alloc_sizes(n);
  if (!o.proposer_ranks || !o.reviewer_ranks) {
    st = nomem();
    goto done;
  }
  for (i = 0; i < n; ++i) {
    o.proposer_ranks[i] = p_rank[i * n + proposer_match[i]] + 1;
    o.reviewer_ranks[i] = r_rank[i * n + reviewer_match[i]] + 1;
    if ((st = add(p_sum, o.proposer_ranks[i], &p_sum)) != DATAMUNGE_OK) goto done;
    if ((st = add(r_sum, o.reviewer_ranks[i], &r_sum)) != DATAMUNGE_OK) goto done;
    o.proposer_first_choices += o.proposer_ranks[i] == 1;
    o.reviewer_first_choices += o.reviewer_ranks[i] == 1;
  }
  if (n) {
    o.proposer_mean = (double)p_sum / (double)n;
    o.reviewer_mean = (double)r_sum / (double)n;
  }
done:
  datamunge_free(p_rank);
  datamunge_free(r_rank);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_StableMatchingRanks_free(&o);
    return st;
  }
  *out = o;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stable_matching_permutations(size_t n, size_t* out) {
  size_t count = 1, i;
  for (i = 2; i <= n; ++i) DATAMUNGE_TRY(mul(count, i, &count));
  *out = count;
  return DATAMUNGE_OK;
}

/* Lexicographic successor; returns 0 (and leaves the first permutation) after the last one. */
static int next_permutation(size_t* a, size_t n) {
  size_t i, j, t;
  if (n < 2) return 0;
  i = n - 1;
  while (i > 0 && a[i - 1] >= a[i]) --i;
  if (i == 0) {
    for (j = 0; j < n / 2; ++j) {
      t = a[j];
      a[j] = a[n - 1 - j];
      a[n - 1 - j] = t;
    }
    return 0;
  }
  j = n - 1;
  while (a[j] <= a[i - 1]) --j;
  t = a[i - 1];
  a[i - 1] = a[j];
  a[j] = t;
  for (j = n - 1; i < j; ++i, --j) {
    t = a[i];
    a[i] = a[j];
    a[j] = t;
  }
  return 1;
}

datamunge_status datamunge_algorithms_enumerate_stable_matchings(
    const size_t* proposer_preferences, const size_t* reviewer_preferences, size_t n, size_t max_permutations,
    datamunge_algorithms_StableMatchingEnumeration* out) {
  datamunge_algorithms_StableMatchingEnumeration o;
  size_t count, tmp, tmp2, *p_rank = NULL, *r_rank = NULL, *perm = NULL, *inv = NULL, cap = 0, i;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&o, 0, sizeof o);
  DATAMUNGE_TRY(validate(proposer_preferences, reviewer_preferences, n));
  DATAMUNGE_TRY(datamunge_algorithms_stable_matching_permutations(n, &count));
  DATAMUNGE_TRY(mul(n, n, &tmp));
  DATAMUNGE_TRY(mul(count, tmp, &tmp));
  DATAMUNGE_TRY(mul(2, n, &tmp2));
  DATAMUNGE_TRY(add(1, tmp2, &tmp2));
  DATAMUNGE_TRY(mul(count, tmp2, &tmp2));
  if (count > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)) || (max_permutations && count > max_permutations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stable matching enumeration admission quota");
  DATAMUNGE_TRY(both_ranks(proposer_preferences, reviewer_preferences, n, &p_rank, &r_rank));
  o.n = n;
  perm = alloc_sizes(n);
  inv = alloc_sizes(n);
  if (!perm || !inv) goto oom;
  for (i = 0; i < n; ++i) perm[i] = i;
  do {
    Scan d;
    for (i = 0; i < n; ++i) inv[perm[i]] = i;
    scan(perm, inv, p_rank, r_rank, n, NULL, 1, &d);
    ++o.candidates_tested;
    if ((st = add(o.pairs_examined, d.pairs_examined, &o.pairs_examined)) != DATAMUNGE_OK) goto fail;
    if (d.stable) {
      if (o.matching_count == cap) {
        size_t new_cap = cap ? 2 * cap : 4, *gp, *gr;
        if (new_cap > count) new_cap = count;
        gp = (size_t*)datamunge_realloc(o.proposer_matches, (new_cap * n != 0 ? new_cap * n : 1) * sizeof(size_t));
        if (!gp) goto oom;
        o.proposer_matches = gp;
        gr = (size_t*)datamunge_realloc(o.reviewer_matches, (new_cap * n != 0 ? new_cap * n : 1) * sizeof(size_t));
        if (!gr) goto oom;
        o.reviewer_matches = gr;
        cap = new_cap;
      }
      if (n) {
        memcpy(o.proposer_matches + o.matching_count * n, perm, n * sizeof(size_t));
        memcpy(o.reviewer_matches + o.matching_count * n, inv, n * sizeof(size_t));
      }
      ++o.matching_count;
    }
  } while (next_permutation(perm, n));
  datamunge_free(p_rank);
  datamunge_free(r_rank);
  datamunge_free(perm);
  datamunge_free(inv);
  *out = o;
  return DATAMUNGE_OK;
oom:
  st = nomem();
fail:
  datamunge_free(p_rank);
  datamunge_free(r_rank);
  datamunge_free(perm);
  datamunge_free(inv);
  datamunge_algorithms_StableMatchingEnumeration_free(&o);
  return st;
}

/* ------------------------------------------------------------------ generators */

static datamunge_status generator_admit(size_t n, size_t cap) {
  size_t count;
  DATAMUNGE_TRY(mul(n, n, &count));
  DATAMUNGE_TRY(add(n, count, &count));
  DATAMUNGE_TRY(mul(2, count, &count));
  if (n > (size_t)(PTRDIFF_MAX / 24) || (cap && count > cap))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stable preference generation quota");
  return DATAMUNGE_OK;
}

static datamunge_status profile_alloc(size_t n, datamunge_algorithms_StableMatchingProfile* out) {
  out->n = n;
  out->proposer_preferences = alloc_sizes(n * n);
  out->reviewer_preferences = alloc_sizes(n * n);
  if (!out->proposer_preferences || !out->reviewer_preferences) {
    datamunge_algorithms_StableMatchingProfile_free(out);
    return nomem();
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stable_matching_common_preferences(
    size_t n, size_t max_entries, datamunge_algorithms_StableMatchingProfile* out) {
  size_t a, k;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(generator_admit(n, max_entries));
  DATAMUNGE_TRY(profile_alloc(n, out));
  for (a = 0; a < n; ++a)
    for (k = 0; k < n; ++k) out->proposer_preferences[a * n + k] = out->reviewer_preferences[a * n + k] = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stable_matching_mutual_first_preferences(
    size_t n, size_t max_entries, datamunge_algorithms_StableMatchingProfile* out) {
  size_t i, j, k;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(generator_admit(n, max_entries));
  DATAMUNGE_TRY(profile_alloc(n, out));
  for (i = 0; i < n; ++i) {
    size_t* row = out->proposer_preferences + i * n;
    k = 0;
    row[k++] = i;
    for (j = 0; j < n; ++j)
      if (j != i) row[k++] = j;
  }
  if (n) memcpy(out->reviewer_preferences, out->proposer_preferences, n * n * sizeof(size_t));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_stable_matching_example_preferences(datamunge_algorithms_StableMatchingProfile* out) {
  datamunge_random_MersenneTwister64* engine;
  datamunge_random_Source source;
  size_t s, row, i, n = 5;
  DATAMUNGE_TRY(datamunge_algorithms_stable_matching_common_preferences(n, 1000000, out));
  engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
  if (!engine) {
    datamunge_algorithms_StableMatchingProfile_free(out);
    return nomem();
  }
  datamunge_random_MersenneTwister64_seed(engine, 20240927);
  source = datamunge_random_MersenneTwister64_source(engine);
  for (s = 0; s < 2; ++s) {
    size_t* side = s == 0 ? out->proposer_preferences : out->reviewer_preferences;
    for (row = 0; row < n; ++row) {
      size_t* v = side + row * n;
      for (i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
        uint64_t pick = 0;
        size_t t;
        datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick);
        t = v[i - 1];
        v[i - 1] = v[(size_t)pick];
        v[(size_t)pick] = t;
      }
    }
  }
  datamunge_free(engine);
  return DATAMUNGE_OK;
}
