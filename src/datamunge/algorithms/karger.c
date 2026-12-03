/** @file karger.c
 *  @brief Checked random-contraction multigraph kernel with component and trial capture (see karger.h). */
#include <datamunge/algorithms/karger.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Ensures room for @p need elements of @p elem bytes. */
static datamunge_status karger_reserve(void** p, size_t* cap, size_t need, size_t elem) {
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

/** @brief Compressed size-ranked union-find. */
typedef struct karger_dsu {
  size_t* parent; /**< Representative pointers. */
  size_t* size;   /**< Root component sizes. */
  size_t n;       /**< Vertices. */
} karger_dsu;

/** @brief Resets to n singletons. */
static void karger_dsu_reset(karger_dsu* d) {
  for (size_t i = 0; i < d->n; ++i) {
    d->parent[i] = i;
    d->size[i] = 1;
  }
}

/** @brief Root of @p x with path compression. */
static size_t karger_find(karger_dsu* d, size_t x) {
  size_t root = x;
  while (d->parent[root] != root) root = d->parent[root];
  while (d->parent[x] != x) {
    const size_t next = d->parent[x];
    d->parent[x] = root;
    x = next;
  }
  return root;
}

/** @brief Joins two distinct components, smaller under larger. */
static void karger_join(karger_dsu* d, size_t a, size_t b) {
  a = karger_find(d, a);
  b = karger_find(d, b);
  if (d->size[a] > d->size[b]) {
    const size_t t = a;
    a = b;
    b = t;
  }
  d->parent[a] = b;
  d->size[b] += d->size[a];
}

/** @brief Writes minimum-original-id labels to @p out using scratch @p minimum. */
static void karger_labels(karger_dsu* d, size_t* minimum, size_t* out) {
  for (size_t i = 0; i < d->n; ++i) minimum[i] = d->n;
  for (size_t i = 0; i < d->n; ++i) {
    const size_t root = karger_find(d, i);
    if (i < minimum[root]) minimum[root] = i;
  }
  for (size_t i = 0; i < d->n; ++i) out[i] = minimum[karger_find(d, i)];
}

/** @brief Checked increment. */
static datamunge_status karger_inc(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karger work overflow");
  ++*n;
  return DATAMUNGE_OK;
}

/** @brief Validates, then runs every trial; @p capture fills the trace histories. */
static datamunge_status karger_run(size_t n, const datamunge_algorithms_KargerEdge* edges, size_t m, size_t requested,
                                   uint64_t seed, datamunge_algorithms_KargerOptions o, bool capture,
                                   datamunge_algorithms_KargerTrace* out) {
  memset(out, 0, sizeof *out);
  for (size_t i = 0; i < m; ++i)
    if (edges[i].first >= n || edges[i].second >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Karger endpoint");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Karger needs two vertices");
  const size_t max = SIZE_MAX;
  if (m > max - n || n >= (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karger complete shape");
  size_t count = requested;
  if (!count) {
    const size_t factor = (size_t)ceil(log((double)n));
    if (n > max / n || n * n > max / factor) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karger automatic schedule");
    count = n * n * factor;
    if (count < 1) count = 1;
  }
  if ((o.max_input_records && n + m > o.max_input_records) || (o.max_trials && count > o.max_trials))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karger complete admission");
  out->vertex_count = n;
  out->effective_trials = count;
  out->seed = seed;
  out->result.cut_size = max;

  karger_dsu d = {NULL, NULL, n};
  d.parent = datamunge_alloc(n * sizeof(size_t));
  d.size = datamunge_alloc(n * sizeof(size_t));
  size_t* minimum = datamunge_alloc(n * sizeof(size_t));
  size_t* crossing = datamunge_alloc((m ? m : 1) * sizeof(size_t));
  size_t* side = datamunge_alloc(n * sizeof(size_t));
  size_t* best_side = datamunge_alloc(n * sizeof(size_t));
  size_t step_cap = 0, label_cap = 0, trial_cap = 0, sides_cap = 0, best_a = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!d.parent || !d.size || !minimum || !crossing || !side || !best_side) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  size_t records = 0;
#define KARGER_ADMIT()                                                                                    \
  do {                                                                                                    \
    if (capture) {                                                                                        \
      if (n == max || records > max - (n + 1) ||                                                          \
          (o.max_history_records && (records > o.max_history_records || n + 1 > o.max_history_records - records))) { \
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karger complete history record");                   \
        goto done;                                                                                        \
      }                                                                                                   \
      records += n + 1;                                                                                   \
    }                                                                                                     \
  } while (0)
#define KARGER_CHECK(expr)          \
  do {                              \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)
  for (size_t trial = 0; trial < count; ++trial) {
    karger_dsu_reset(&d);
    size_t groups = n, merges = 0;
    const size_t first = out->step_count;
    while (groups > 2) {
      size_t nc = 0;
      for (size_t i = 0; i < m; ++i) {
        KARGER_CHECK(karger_inc(&out->work.candidate_edge_checks));
        const size_t u = edges[i].first, v = edges[i].second;
        if (u != v && karger_find(&d, u) != karger_find(&d, v)) crossing[nc++] = i;
      }
      if (nc == 0) break;
      KARGER_ADMIT();
      const uint64_t bound = (uint64_t)nc, threshold = ((uint64_t)0 - bound) % bound;
      uint64_t word;
      size_t draws = 0;
      do {
        KARGER_CHECK(karger_inc(&out->work.random_draws));
        KARGER_CHECK(karger_inc(&draws));
        word = datamunge_random_MersenneTwister64_next(&rng);
      } while (word < threshold);
      const size_t rank = (size_t)(word % bound), edge = crossing[rank];
      const size_t before = groups;
      karger_join(&d, edges[edge].first, edges[edge].second);
      --groups;
      ++merges;
      KARGER_CHECK(karger_inc(&out->work.contractions));
      if (capture) {
        KARGER_CHECK(karger_reserve((void**)&out->steps, &step_cap, out->step_count + 1, sizeof *out->steps));
        KARGER_CHECK(karger_reserve((void**)&out->step_labels, &label_cap, (out->step_count + 1) * n, sizeof(size_t)));
        const datamunge_algorithms_KargerStep s = {trial, before, groups, nc, rank, edge, word, draws};
        karger_labels(&d, minimum, out->step_labels + out->step_count * n);
        out->steps[out->step_count++] = s;
      }
    }
    KARGER_ADMIT();
    size_t cut = 0;
    for (size_t i = 0; i < m; ++i) {
      KARGER_CHECK(karger_inc(&out->work.cut_edge_checks));
      if (karger_find(&d, edges[i].first) != karger_find(&d, edges[i].second)) KARGER_CHECK(karger_inc(&cut));
    }
    const bool changed = cut < out->result.cut_size;
    size_t na = 0;
    if (capture || changed) {
      const size_t root = karger_find(&d, 0);
      size_t nb = 0;
      for (size_t v = 0; v < n; ++v)
        if (karger_find(&d, v) == root) side[na++] = v;
      for (size_t v = 0; v < n; ++v)
        if (karger_find(&d, v) != root) side[na + nb++] = v;
    }
    if (changed) {
      out->result.cut_size = cut;
      memcpy(best_side, side, n * sizeof(size_t));
      best_a = na;
    }
    if (capture) {
      KARGER_CHECK(karger_reserve((void**)&out->trials, &trial_cap, out->trial_count + 1, sizeof *out->trials));
      KARGER_CHECK(karger_reserve((void**)&out->trial_sides, &sides_cap, (out->trial_count + 1) * n, sizeof(size_t)));
      memcpy(out->trial_sides + out->trial_count * n, side, n * sizeof(size_t));
      const datamunge_algorithms_KargerTrial t = {cut, groups, first, merges, changed, na};
      out->trials[out->trial_count++] = t;
    }
    KARGER_CHECK(karger_inc(&out->work.trials));
  }
#undef KARGER_ADMIT
#undef KARGER_CHECK
  out->result.side_a = datamunge_alloc(best_a ? best_a * sizeof(size_t) : 1);
  out->result.side_b = datamunge_alloc(n - best_a ? (n - best_a) * sizeof(size_t) : 1);
  if (!out->result.side_a || !out->result.side_b) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  memcpy(out->result.side_a, best_side, best_a * sizeof(size_t));
  memcpy(out->result.side_b, best_side + best_a, (n - best_a) * sizeof(size_t));
  out->result.side_a_size = best_a;
  out->result.side_b_size = n - best_a;
done:
  datamunge_free(d.parent);
  datamunge_free(d.size);
  datamunge_free(minimum);
  datamunge_free(crossing);
  datamunge_free(side);
  datamunge_free(best_side);
  if (st != DATAMUNGE_OK) datamunge_algorithms_KargerTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_karger_min_cut(size_t vertex_count, const datamunge_algorithms_KargerEdge* edges,
                                                     size_t edge_count, size_t trials, uint64_t seed,
                                                     datamunge_algorithms_MinCutResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_algorithms_KargerOptions none = {0, 0, 0};
  datamunge_algorithms_KargerTrace t;
  DATAMUNGE_TRY(karger_run(vertex_count, edges, edge_count, trials, seed, none, false, &t));
  *out = t.result;
  memset(&t.result, 0, sizeof t.result);
  datamunge_algorithms_KargerTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_karger_trace(size_t vertex_count, const datamunge_algorithms_KargerEdge* edges,
                                                   size_t edge_count, size_t trials, uint64_t seed,
                                                   datamunge_algorithms_KargerOptions options,
                                                   datamunge_algorithms_KargerTrace* out) {
  return karger_run(vertex_count, edges, edge_count, trials, seed, options, true, out);
}

void datamunge_algorithms_MinCutResult_free(datamunge_algorithms_MinCutResult* result) {
  if (!result) return;
  datamunge_free(result->side_a);
  datamunge_free(result->side_b);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_KargerTrace_free(datamunge_algorithms_KargerTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_MinCutResult_free(&trace->result);
  datamunge_free(trace->steps);
  datamunge_free(trace->step_labels);
  datamunge_free(trace->trials);
  datamunge_free(trace->trial_sides);
  memset(trace, 0, sizeof *trace);
}
