/** @file iterated_lin_kernighan.c
 *  @brief Sequential edge exchanges and perturbation for symmetric cycle search
 *         (iterated_lin_kernighan.h).
 *
 *  Replaces the C++ <random> use: a Fisher-Yates shuffle over uniform_u64() for std::shuffle and
 *  uniform_u64(0, n - 1) for std::uniform_int_distribution. Candidate edges are ordered with a
 *  stable merge sort (as std::stable_sort). */
#include "tour_cost_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/iterated_lin_kernighan.h>
#include <datamunge/optim/permutation_moves.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_LinKernighanOptions datamunge_optim_LinKernighanOptions_default(void) {
  datamunge_optim_LinKernighanOptions o = {1000, 42, 5, 8};
  return o;
}

void datamunge_optim_LinKernighanResult_free(datamunge_optim_LinKernighanResult* result) {
  if (!result) return;
  datamunge_free(result->tour);
  result->tour = NULL;
  result->size = 0;
}

/** @brief Symmetric edge with the smaller city first. */
typedef struct lk_edge {
  size_t first;  /**< Smaller city. */
  size_t second; /**< Larger city. */
} lk_edge;

/** @brief std::minmax(a, b). */
static lk_edge lk_minmax(size_t a, size_t b) {
  lk_edge e;
  e.first  = b < a ? b : a;
  e.second = b < a ? a : b;
  return e;
}

/** @brief Whether @p e occurs among the first @p count edges. */
static int lk_contains(const lk_edge* edges, size_t count, lk_edge e) {
  size_t k;
  for (k = 0; k < count; ++k)
    if (edges[k].first == e.first && edges[k].second == e.second) return 1;
  return 0;
}

/** @brief Run state: borrowed costs and controls, the incumbent and counters. */
typedef struct lk_search {
  const double* const*                       d;      /**< Row pointers of the costs. */
  size_t                                     n;      /**< Cities. */
  const datamunge_optim_LinKernighanOptions* options; /**< Controls. */
  datamunge_optim_LinKernighanResult*        out;    /**< Result (tour preallocated). */
  long double                                record; /**< Precise incumbent cost. */
  lk_edge*                                   removed; /**< Removed-edge stack (n + 1). */
  size_t                                     nremoved; /**< Its size. */
  lk_edge*                                   added;  /**< Added-edge stack (n + 1). */
  size_t                                     nadded; /**< Its size. */
  datamunge_status                           status; /**< First allocation failure. */
} lk_search;

/** @brief Scores a closed tour and records it when it beats the incumbent. */
static long double lk_evaluate(lk_search* s, const size_t* tour) {
  const long double value = datamunge_optim_detail_tour_cost(s->d, tour, s->n);
  ++s->out->evaluations;
  if (value < s->record) {
    s->record = value;
    memcpy(s->out->tour, tour, s->n * sizeof(size_t));
    s->out->size   = s->n;
    s->out->length = (double)value;
  }
  return value;
}

/** @brief Stable merge sort of @p idx by key[path[idx]] (ascending), using @p tmp. */
static void lk_sort(size_t* idx, size_t* tmp, size_t count, const double* row, const size_t* path) {
  size_t width, lo;
  for (width = 1; width < count; width *= 2) {
    for (lo = 0; lo < count; lo += 2 * width) {
      size_t mid = lo + width < count ? lo + width : count;
      size_t hi  = lo + 2 * width < count ? lo + 2 * width : count;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) {
        if (row[path[idx[b]]] < row[path[idx[a]]]) tmp[k++] = idx[b++];
        else tmp[k++] = idx[a++];
      }
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, count * sizeof(size_t));
  }
}

/** @brief Reverses [first, last). */
static void lk_reverse(size_t* first, size_t* last) {
  while (first < last && first < --last) {
    const size_t t = *first;
    *first++       = *last;
    *last          = t;
  }
}

/** @brief Follows sequential positive-gain exchanges from an open path; 1 when a better tour
 *         was found (copied into @p better). Sets s->status on allocation failure. */
static int lk_exchange(lk_search* s, const size_t* path, long double gain, long double* distance, size_t* better) {
  const size_t  n     = s->n;
  const size_t  limit = s->options->max_depth < n ? s->options->max_depth : n;
  const size_t  tail  = path[n - 1];
  const double* row   = s->d[tail];
  size_t *      candidates, *next, count = 0, ncand = 0, i, j;
  int           found = 0;
  if (s->nremoved >= limit) return 0;
  candidates = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  next       = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!candidates || !next) {
    s->status = datamunge_error(DATAMUNGE_NO_MEMORY, "iterated_lin_kernighan: out of memory");
    goto done;
  }
  for (i = 1; i + 2 < n; ++i) {
    const lk_edge y = lk_minmax(tail, path[i]);
    const lk_edge x = lk_minmax(path[i], path[i + 1]);
    if (gain <= row[path[i]] || lk_contains(s->removed, s->nremoved, y) || lk_contains(s->added, s->nadded, x))
      continue;
    candidates[ncand++] = i;
  }
  lk_sort(candidates, candidates + n, ncand, row, path);
  count = s->options->candidate_limit < ncand ? s->options->candidate_limit : ncand;
  for (j = 0; j < count && s->out->evaluations < s->options->evaluations; ++j) {
    const size_t      ci = candidates[j];
    long double       potential;
    lk_edge           close;
    memcpy(next, path, n * sizeof(size_t));
    lk_reverse(next + ci + 1, next + n);
    s->added[s->nadded++]     = lk_minmax(tail, path[ci]);
    s->removed[s->nremoved++] = lk_minmax(path[ci], path[ci + 1]);
    potential                 = gain - row[path[ci]] + s->d[path[ci]][path[ci + 1]];
    close                     = lk_minmax(next[0], next[n - 1]);
    if (potential > s->d[next[0]][next[n - 1]] && !lk_contains(s->removed, s->nremoved, close)) {
      const long double score = lk_evaluate(s, next);
      if (score < *distance) {
        *distance = score;
        memcpy(better, next, n * sizeof(size_t));
        if (s->out->deepest_improvement < s->nremoved) s->out->deepest_improvement = s->nremoved;
        found = 1;
        goto done;
      }
    }
    if (s->out->evaluations < s->options->evaluations && lk_exchange(s, next, potential, distance, better)) {
      found = 1;
      goto done;
    }
    if (s->status != DATAMUNGE_OK) goto done;
    --s->nadded;
    --s->nremoved;
  }
done:
  datamunge_free(candidates);
  datamunge_free(next);
  return found;
}

/** @brief Finds the first locally improving variable-depth move; 1 when @p tour improved. */
static int lk_improve(lk_search* s, size_t* tour, long double* distance, size_t* path, size_t* better) {
  const size_t n = s->n;
  size_t       start;
  int          direction;
  for (start = 0; start < n && s->out->evaluations < s->options->evaluations; ++start) {
    memcpy(path, tour + start, (n - start) * sizeof(size_t));
    memcpy(path + (n - start), tour, start * sizeof(size_t));
    for (direction = 0; direction < 2; ++direction) {
      const lk_edge edge = lk_minmax(path[0], path[n - 1]);
      if (s->out->evaluations == s->options->evaluations) return 0;
      s->removed[0] = edge;
      s->nremoved   = 1;
      s->nadded     = 0;
      if (lk_exchange(s, path, s->d[edge.first][edge.second], distance, better)) {
        memcpy(tour, better, n * sizeof(size_t));
        return 1;
      }
      if (s->status != DATAMUNGE_OK) return 0;
      lk_reverse(path + 1, path + n);
    }
  }
  return 0;
}

/** @brief Random double bridge, or a two-opt kick when four separated cuts do not fit. */
static datamunge_status lk_kick(size_t* tour, size_t n, size_t* scratch, datamunge_random_Source* rng) {
  size_t cuts[4], offset, k, out = 0;
  static const int segments[4] = {0, 3, 2, 1};
  if (n < 8) {
    int                        found = 0;
    datamunge_optim_TwoOptMove move  = {0, 0};
    DATAMUNGE_TRY(datamunge_optim_sample_two_opt(n, rng, &found, &move));
    return datamunge_optim_apply_two_opt(tour, n, move);
  }
  do {
    for (k = 0; k < 4; ++k) {
      uint64_t c;
      DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, (uint64_t)(n - 1), &c));
      cuts[k] = (size_t)c;
    }
    for (k = 1; k < 4; ++k) { /* insertion sort of four values */
      const size_t v = cuts[k];
      size_t       m = k;
      while (m > 0 && v < cuts[m - 1]) {
        cuts[m] = cuts[m - 1];
        --m;
      }
      cuts[m] = v;
    }
  } while (cuts[1] - cuts[0] < 2 || cuts[2] - cuts[1] < 2 || cuts[3] - cuts[2] < 2 || cuts[3] - cuts[0] > n - 2);
  offset = cuts[0];
  for (k = 0; k < 4; ++k) cuts[k] -= offset;
  memcpy(scratch, tour + offset, (n - offset) * sizeof(size_t));
  memcpy(scratch + (n - offset), tour, offset * sizeof(size_t));
  for (k = 0; k < 4; ++k) {
    const int    seg = segments[k];
    const size_t end = seg == 3 ? n : cuts[seg + 1];
    memcpy(tour + out, scratch + cuts[seg], (end - cuts[seg]) * sizeof(size_t));
    out += end - cuts[seg];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_iterated_lin_kernighan(
    const double* const* distances, const size_t* sizes, size_t n, const size_t* initial, size_t initial_size,
    const datamunge_optim_LinKernighanOptions* options, datamunge_optim_LinKernighanResult* out) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  lk_search                          s;
  long double                        minimum = 0, length;
  size_t *                           current = NULL, *path = NULL, *better = NULL, *scratch = NULL;
  unsigned char*                     visited = NULL;
  datamunge_status                   status  = DATAMUNGE_OK;
  size_t                             i;

  out->tour = NULL;
  out->size = 0;
  DATAMUNGE_TRY(datamunge_optim_detail_validate_tour_costs(distances, sizes, n, &minimum));
  if (n < 4 || options->evaluations == 0 || options->max_depth < 2 || options->candidate_limit == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Invalid iterated Lin\xE2\x80\x93Kernighan dimensions or controls");
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  memset(&s, 0, sizeof s);
  current   = (size_t*)datamunge_alloc(n * sizeof(size_t));
  path      = (size_t*)datamunge_alloc(n * sizeof(size_t));
  better    = (size_t*)datamunge_alloc(n * sizeof(size_t));
  scratch   = (size_t*)datamunge_alloc(n * sizeof(size_t));
  visited   = (unsigned char*)datamunge_alloc(n);
  s.removed = (lk_edge*)datamunge_alloc((n + 1) * sizeof(lk_edge));
  s.added   = (lk_edge*)datamunge_alloc((n + 1) * sizeof(lk_edge));
  out->tour = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!current || !path || !better || !scratch || !visited || !s.removed || !s.added || !out->tour) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "iterated_lin_kernighan: out of memory");
    goto fail;
  }

  if (initial_size == 0) {
    for (i = 0; i < n; ++i) current[i] = i;
    for (i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
      uint64_t     pick = 0;
      size_t       t;
      status = datamunge_random_uniform_u64(&rng, 0, (uint64_t)(i - 1), &pick);
      if (status != DATAMUNGE_OK) goto fail;
      t                     = current[i - 1];
      current[i - 1]        = current[(size_t)pick];
      current[(size_t)pick] = t;
    }
  } else {
    if (initial_size != n) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wrong initial tour length");
      goto fail;
    }
    memset(visited, 0, n);
    for (i = 0; i < n; ++i) {
      const size_t city = initial[i];
      if (city >= n || visited[city]) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Initial tour must be a permutation");
        goto fail;
      }
      visited[city] = 1;
    }
    memcpy(current, initial, n * sizeof(size_t));
  }

  s.d                      = distances;
  s.n                      = n;
  s.options                = options;
  s.out                    = out;
  s.record                 = (long double)INFINITY;
  s.status                 = DATAMUNGE_OK;
  out->length              = 0;
  out->evaluations         = 0;
  out->kicks               = 0;
  out->deepest_improvement = 0;
  length                   = lk_evaluate(&s, current);
  while (out->evaluations < options->evaluations) {
    if (lk_improve(&s, current, &length, path, better)) continue;
    if (s.status != DATAMUNGE_OK) {
      status = s.status;
      goto fail;
    }
    if (out->evaluations == options->evaluations) break;
    memcpy(current, out->tour, n * sizeof(size_t));
    status = lk_kick(current, n, scratch, &rng);
    if (status != DATAMUNGE_OK) goto fail;
    length = lk_evaluate(&s, current);
    ++out->kicks;
  }
  goto done;

fail:
  datamunge_free(out->tour);
  out->tour = NULL;
  out->size = 0;
done:
  datamunge_free(current);
  datamunge_free(path);
  datamunge_free(better);
  datamunge_free(scratch);
  datamunge_free(visited);
  datamunge_free(s.removed);
  datamunge_free(s.added);
  return status;
}
