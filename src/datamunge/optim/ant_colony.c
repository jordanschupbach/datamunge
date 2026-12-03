/** @file ant_colony.c
 *  @brief Discrete ant-colony tour construction and pheromone updates (ant_colony.h and
 *         pareto_ant_colony.h).
 *
 *  Draws: datamunge_random_uniform_u64 replaces std::uniform_int_distribution for the start city,
 *  datamunge_random_uniform01 std::uniform_real_distribution for the ACS greedy test, a
 *  cumulative-weight roulette over datamunge_random_uniform01 std::discrete_distribution, and
 *  datamunge_random_exponential std::exponential_distribution; the engine stays MT19937-64.
 *  Batch ranking and archive truncation use a stable merge sort.
 */
#include <datamunge/optim/ant_colony.h>
#include <datamunge/optim/pareto_ant_colony.h>

#include <datamunge/base/alloc.h>
#include <datamunge/optim/multi_objective.h>
#include <datamunge/optim/nsga2.h>
#include <datamunge/random/random.h>

#include "tour_cost_detail.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static const char k_oom[] = "ant_colony_tour: out of memory";
static const char k_pareto_oom[] = "pareto_ant_colony_tour: out of memory";

/* ------------------------------------------------------------------ shared helpers */

/** @brief Allocates @p count elements of @p size bytes (NULL on overflow or failure; count 0 gives
 *         a one-byte block so that NULL always means failure). */
static void* alloc_array(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count ? count * size : 1);
}

/** @brief Ordering callback of the stable sort: nonzero when element @p a goes before @p b. */
typedef int (*ac_less)(const void* ctx, size_t a, size_t b);

/** @brief Stable bottom-up merge sort of @p n indices (@p tmp holds n more). */
static void merge_sort(size_t* a, size_t* tmp, size_t n, ac_less less, const void* ctx) {
  size_t width, lo, i, j, k, mid, hi;
  size_t *src = a, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = less(ctx, src[j], src[i]) ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != a) memcpy(a, src, n * sizeof *a);
}

/** @brief Ascending long double keys. */
static int less_length(const void* ctx, size_t a, size_t b) {
  const long double* key = (const long double*)ctx;
  return key[a] < key[b];
}

/** @brief Descending crowding distance. */
static int more_crowded(const void* ctx, size_t a, size_t b) {
  const double* key = (const double*)ctx;
  return key[a] > key[b];
}

/** @brief Applies a trail update to both directions of edge (i, j). */
static void update_edge(long double* trail, size_t n, size_t i, size_t j, long double retain, long double deposit) {
  const long double value = retain * trail[i * n + j] + deposit;
  trail[i * n + j] = LDBL_MIN < value ? value : LDBL_MIN;
  trail[j * n + i] = trail[i * n + j];
}

/** @brief Applies the same update to all edges of a cycle of @p n cities. */
static void update_tour(long double* trail, size_t n, const size_t* cities, long double retain, long double deposit) {
  size_t previous = cities[n - 1], k;
  for (k = 0; k < n; ++k) {
    update_edge(trail, n, previous, cities[k], retain, deposit);
    previous = cities[k];
  }
}

/** @brief Index drawn with probability proportional to @p weights (cumulative roulette; replaces
 *         std::discrete_distribution). The weights are finite and nonnegative with a positive sum. */
static datamunge_status roulette(datamunge_random_Source* rng, const double* weights, size_t size, size_t* out) {
  double total = 0, u = 0, acc = 0;
  size_t i, last = 0;
  for (i = 0; i < size; ++i) total += weights[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (i = 0; i < size; ++i) {
    if (weights[i] > 0) last = i;
    acc += weights[i];
    if (weights[i] > 0 && u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = last;
  return DATAMUNGE_OK;
}

/** @brief Scratch of one tour construction. */
typedef struct Workspace {
  size_t* candidates;       /**< n unvisited cities. */
  long double* log_weights; /**< n transition log weights. */
  double* weights;          /**< n relative weights. */
  unsigned char* used;      /**< n visited flags. */
} Workspace;

/** @brief Allocates a workspace for @p n cities. */
static int workspace_init(Workspace* w, size_t n) {
  w->candidates = (size_t*)alloc_array(n, sizeof *w->candidates);
  w->log_weights = (long double*)alloc_array(n, sizeof *w->log_weights);
  w->weights = (double*)alloc_array(n, sizeof *w->weights);
  w->used = (unsigned char*)alloc_array(n, 1);
  return w->candidates && w->log_weights && w->weights && w->used;
}

/** @brief Releases a workspace. */
static void workspace_free(Workspace* w) {
  datamunge_free(w->candidates);
  datamunge_free(w->log_weights);
  datamunge_free(w->weights);
  datamunge_free(w->used);
}

/** @brief Transition controls of one construction. */
typedef struct Construction {
  int acs;             /**< Ant Colony System rules (greedy choice, local decay). */
  long double alpha;   /**< Pheromone exponent (1 under ACS). */
  long double beta;    /**< Inverse-distance exponent. */
  double exploitation; /**< ACS greedy probability. */
  double local_decay;  /**< ACS local decay. */
  long double initial; /**< ACS starting trail, the target of local updates. */
} Construction;

/** @brief Constructs and scores one ant tour into @p cities, including ACS local updates. */
static datamunge_status construct_tour(const double* const* d, size_t n, long double* trail, const Construction* c,
                                       datamunge_random_Source* rng, Workspace* w, size_t* cities,
                                       long double* length) {
  uint64_t start = 0;
  size_t size = 1, j, count, best, index, from, next;
  double u;
  int greedy;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, (uint64_t)(n - 1), &start));
  memset(w->used, 0, n);
  cities[0] = (size_t)start;
  *length = 0;
  w->used[start] = 1;
  while (size < n) {
    from = cities[size - 1];
    count = 0;
    for (j = 0; j < n; ++j) {
      if (w->used[j]) continue;
      w->candidates[count] = j;
      w->log_weights[count] = c->alpha * logl(trail[from * n + j]) - c->beta * logl((long double)d[from][j]);
      ++count;
    }
    best = 0;
    for (j = 1; j < count; ++j)
      if (w->log_weights[best] < w->log_weights[j]) best = j;
    index = best;
    greedy = 0;
    if (c->acs) {
      DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
      greedy = u < c->exploitation;
    }
    if (!greedy) {
      for (j = 0; j < count; ++j) w->weights[j] = (double)expl(w->log_weights[j] - w->log_weights[best]);
      DATAMUNGE_TRY(roulette(rng, w->weights, count, &index));
    }
    next = w->candidates[index];
    w->used[next] = 1;
    cities[size++] = next;
    *length += d[from][next];
    if (c->acs) update_edge(trail, n, from, next, 1 - c->local_decay, c->local_decay * c->initial);
  }
  *length += d[cities[n - 1]][start];
  if (c->acs) update_edge(trail, n, cities[n - 1], (size_t)start, 1 - c->local_decay, c->local_decay * c->initial);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ ant_colony_tour */

datamunge_optim_AntColonyOptions datamunge_optim_AntColonyOptions_default(void) {
  datamunge_optim_AntColonyOptions o;
  o.evaluations = 1000;
  o.ants = 20;
  o.seed = 42;
  o.policy = DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_SYSTEM;
  o.alpha = 1;
  o.beta = 2;
  o.evaporation = 0.2;
  o.exploitation = 0.9;
  o.local_decay = 0.1;
  o.rank_count = 6;
  o.elite_weight = 2;
  o.min_trail_ratio = 0.05;
  o.restart_after = 25;
  return o;
}

void datamunge_optim_AntColonyResult_free(datamunge_optim_AntColonyResult* result) {
  if (!result) return;
  datamunge_free(result->tour);
  memset(result, 0, sizeof *result);
}

/** @brief Checks the controls and the graph; @p scale receives the smallest edge cost. */
static datamunge_status validate(const double* const* distances, const size_t* sizes, size_t n,
                                 const datamunge_optim_AntColonyOptions* o, long double* scale) {
  if (n < 3 || o->evaluations == 0 || o->ants == 0 || !(o->alpha >= 0 && isfinite(o->alpha)) ||
      !(o->beta >= 0 && isfinite(o->beta)) || !(o->evaporation > 0 && o->evaporation < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid ant colony size, budget or transition controls");
  switch (o->policy) {
    case DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_SYSTEM:
      break;
    case DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_COLONY_SYSTEM:
      if (!(o->exploitation >= 0 && o->exploitation <= 1 && o->local_decay >= 0 && o->local_decay <= 1))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid ACS probability or local decay");
      break;
    case DATAMUNGE_OPTIM_ANT_COLONY_POLICY_MAX_MIN:
      if (!(o->min_trail_ratio > 0 && o->min_trail_ratio <= 1))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid MMAS trail ratio");
      break;
    case DATAMUNGE_OPTIM_ANT_COLONY_POLICY_RANK_BASED:
      if (o->rank_count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rank count must be positive");
      break;
    case DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ELITIST:
      if (!(o->elite_weight >= 0 && isfinite(o->elite_weight)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid elitist deposit weight");
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Unknown ant colony policy");
  }
  return datamunge_optim_detail_validate_tour_costs(distances, sizes, n, scale);
}

/** @brief Nearest-neighbour tour from city zero into @p cities; returns its length. */
static long double nearest_tour(const double* const* d, size_t n, unsigned char* used, size_t* cities) {
  long double length = 0;
  size_t size = 1, from, next, j;
  memset(used, 0, n);
  cities[0] = 0;
  used[0] = 1;
  while (size < n) {
    from = cities[size - 1];
    next = n;
    for (j = 0; j < n; ++j)
      if (!used[j] && (next == n || d[from][j] < d[from][next])) next = j;
    length += d[from][next];
    used[next] = 1;
    cities[size++] = next;
  }
  length += d[cities[n - 1]][0];
  return length;
}

datamunge_status datamunge_optim_ant_colony_tour(const double* const* distances, const size_t* sizes, size_t n,
                                                 const datamunge_optim_AntColonyOptions* options,
                                                 datamunge_optim_AntColonyResult* out) {
  const datamunge_optim_AntColonyOptions o = *options;
  const datamunge_optim_AntColonyPolicy policy = o.policy;
  const int acs = policy == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_COLONY_SYSTEM;
  const int max_min = policy == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_MAX_MIN;
  const long double evaporation = o.evaporation;
  long double scale = 0, initial = 1, best_length = INFINITY, previous_best, maximum, minimum, value;
  size_t evaluations = 0, stagnant = 0, restarts = 0, capacity, count, ant, i, j, rank, limit, weight;
  size_t *best = NULL, *cities = NULL, *order = NULL;
  long double *lengths = NULL, *trail = NULL;
  Workspace w = {NULL, NULL, NULL, NULL};
  Construction c;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source rng;
  datamunge_status st = DATAMUNGE_OK;
  int restart;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(distances, sizes, n, &o, &scale));
  capacity = o.evaluations - (acs ? 1 : 0);
  capacity = capacity < o.ants ? capacity : o.ants;
  best = (size_t*)alloc_array(n, sizeof *best);
  trail = (long double*)alloc_array(n * n, sizeof *trail);
  cities = (size_t*)alloc_array(capacity, n * sizeof *cities);
  lengths = (long double*)alloc_array(capacity, sizeof *lengths);
  order = (size_t*)alloc_array(capacity, 2 * sizeof *order);
  if (!workspace_init(&w, n) || !best || !trail || !cities || !lengths || !order || capacity > SIZE_MAX / 2) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  if (acs) {
    best_length = nearest_tour(distances, n, w.used, best);
    ++evaluations;
    initial = scale / best_length;
  } else if (max_min) {
    initial = 1 / evaporation;
  }
  for (i = 0; i < n * n; ++i) trail[i] = initial;
  c.acs = acs;
  c.alpha = acs ? 1 : o.alpha;
  c.beta = o.beta;
  c.exploitation = o.exploitation;
  c.local_decay = o.local_decay;
  c.initial = initial;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  while (evaluations < o.evaluations) {
    count = o.evaluations - evaluations < o.ants ? o.evaluations - evaluations : o.ants;
    previous_best = best_length;
    for (ant = 0; ant < count; ++ant) {
      st = construct_tour(distances, n, trail, &c, &rng, &w, cities + ant * n, &lengths[ant]);
      if (st != DATAMUNGE_OK) goto done;
      if (lengths[ant] < best_length) {
        best_length = lengths[ant];
        memcpy(best, cities + ant * n, n * sizeof *best);
      }
    }
    evaluations += count;
    if (acs) {
      update_tour(trail, n, best, 1 - evaporation, evaporation * n * scale / best_length);
      continue;
    }
    for (i = 0; i < n; ++i)
      for (j = i + 1; j < n; ++j) update_edge(trail, n, i, j, 1 - evaporation, 0);
    for (i = 0; i < count; ++i) order[i] = i;
    if (max_min || policy == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_RANK_BASED)
      merge_sort(order, order + count, count, less_length, lengths);
    if (max_min) {
      update_tour(trail, n, cities + order[0] * n, 1, n * scale / lengths[order[0]]);
      maximum = n * scale / best_length / evaporation;
      minimum = maximum * o.min_trail_ratio;
      stagnant = best_length < previous_best ? 0 : stagnant + 1;
      restart = o.restart_after > 0 && stagnant >= o.restart_after && evaluations < o.evaluations;
      for (i = 0; i < n * n; ++i) {
        if (restart) {
          trail[i] = maximum;
        } else {
          value = trail[i] < minimum ? minimum : trail[i];
          trail[i] = maximum < value ? maximum : value;
        }
      }
      if (restart) {
        stagnant = 0;
        ++restarts;
      }
    } else if (policy == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_RANK_BASED) {
      limit = o.rank_count - 1 < count ? o.rank_count - 1 : count;
      for (rank = 0; rank < limit; ++rank) {
        weight = o.rank_count - rank - 1;
        update_tour(trail, n, cities + order[rank] * n, 1, (long double)weight * n * scale / lengths[order[rank]]);
      }
      update_tour(trail, n, best, 1, (long double)o.rank_count * n * scale / best_length);
    } else {
      for (i = 0; i < count; ++i) update_tour(trail, n, cities + i * n, 1, n * scale / lengths[i]);
      if (policy == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ELITIST)
        update_tour(trail, n, best, 1, (long double)o.elite_weight * n * scale / best_length);
    }
  }
  out->tour = best;
  best = NULL;
  out->size = n;
  out->length = (double)best_length;
  out->evaluations = evaluations;
  out->restarts = restarts;
done:
  datamunge_free(best);
  datamunge_free(trail);
  datamunge_free(cities);
  datamunge_free(lengths);
  datamunge_free(order);
  workspace_free(&w);
  return st;
}

/* ------------------------------------------------------------------ pareto_ant_colony_tour */

datamunge_optim_ParetoAntOptions datamunge_optim_ParetoAntOptions_default(void) {
  datamunge_optim_ParetoAntOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.ants = 16;
  o.capacity = 32;
  o.alpha = 1;
  o.beta = 2;
  o.evaporation = 0.2;
  return o;
}

void datamunge_optim_ParetoAntResult_free(datamunge_optim_ParetoAntResult* result) {
  if (!result) return;
  datamunge_free(result->tours);
  datamunge_free(result->objectives);
  memset(result, 0, sizeof *result);
}

/** @brief Ranks @p count objective vectors of length @p m after scaling every objective to [0, 1]
 *         (the C++ rank_view() + nsga2_rank()).
 *  @param work Scratch of count * m doubles, count row pointers and count sizes. */
static datamunge_status rank_view(const double* objectives, size_t count, size_t m, double* work, const double** rows,
                                  size_t* sizes, datamunge_optim_NSGA2Ranking* ranking) {
  size_t i, j;
  double lo, hi, span, value, normalized;
  for (i = 0; i < count * m; ++i)
    if (!isfinite(objectives[i])) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Nonfinite Pareto tour length");
  for (j = 0; j < m; ++j) {
    lo = objectives[j], hi = lo;
    for (i = 0; i < count; ++i) {
      value = objectives[i * m + j];
      lo = value < lo ? value : lo;
      hi = hi < value ? value : hi;
    }
    span = hi - lo;
    for (i = 0; i < count; ++i) {
      value = objectives[i * m + j];
      normalized = 0;
      if (hi != lo) normalized = isfinite(span) ? (value - lo) / span : (value / 2 - lo / 2) / (hi / 2 - lo / 2);
      work[i * m + j] = normalized;
    }
  }
  for (i = 0; i < count; ++i) {
    rows[i] = work + i * m;
    sizes[i] = m;
  }
  return datamunge_optim_nsga2_rank(rows, sizes, NULL, NULL, count, ranking);
}

/** @brief Growable archive of (tour, objectives) points. */
typedef struct Archive {
  size_t count;       /**< Points held. */
  size_t capacity;    /**< Points allocated. */
  size_t* tours;      /**< capacity x n cities. */
  double* objectives; /**< capacity x m values. */
} Archive;

/** @brief Ensures room for one more point. */
static int archive_reserve(Archive* a, size_t n, size_t m) {
  size_t cap;
  size_t* tours;
  double* objectives;
  if (a->count < a->capacity) return 1;
  cap = a->capacity ? 2 * a->capacity : 8;
  if (cap < a->capacity || cap > SIZE_MAX / n / sizeof(size_t) || cap > SIZE_MAX / m / sizeof(double)) return 0;
  tours = (size_t*)datamunge_realloc(a->tours, cap * n * sizeof *tours);
  if (!tours) return 0;
  a->tours = tours;
  objectives = (double*)datamunge_realloc(a->objectives, cap * m * sizeof *objectives);
  if (!objectives) return 0;
  a->objectives = objectives;
  a->capacity = cap;
  return 1;
}

datamunge_status datamunge_optim_pareto_ant_colony_tour(const double* const* const* costs, const size_t* const* sizes,
                                                        const size_t* rows, size_t m,
                                                        const datamunge_optim_ParetoAntOptions* options,
                                                        datamunge_optim_ParetoAntResult* out) {
  const datamunge_optim_ParetoAntOptions o = *options;
  size_t n, i, k, a, b, j, count, batch_cap, rank_cap, evaluations = 0, write;
  double maximum, value, total, e;
  long double length;
  double *normalized = NULL, *heuristic = NULL, *weights = NULL, *objectives = NULL, *work = NULL;
  const double** heuristic_rows = NULL;
  const double** rank_rows = NULL;
  size_t *rank_sizes = NULL, *cities = NULL, *order = NULL;
  long double *trail = NULL;
  Workspace w = {NULL, NULL, NULL, NULL};
  Archive front = {0, 0, NULL, NULL};
  Construction c;
  datamunge_optim_NSGA2Ranking ranking;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source rng;
  datamunge_status st = DATAMUNGE_OK;
  int skip;
  memset(out, 0, sizeof *out);
  memset(&ranking, 0, sizeof ranking);
  if (m < 2 || o.evaluations == 0 || o.ants == 0 || o.capacity == 0 ||
      !(o.alpha >= 0 && isfinite(o.alpha) && o.beta >= 0 && isfinite(o.beta) && o.evaporation > 0 &&
        o.evaporation < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid Pareto ant controls or objective count");
  n = rows[0];
  for (i = 0; i < m; ++i) {
    long double ignored;
    if (rows[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Pareto tour objective shapes must match");
    DATAMUNGE_TRY(datamunge_optim_detail_validate_tour_costs(costs[i], sizes[i], n, &ignored));
  }
  batch_cap = o.evaluations < o.ants ? o.evaluations : o.ants;
  /* The archive holds at most capacity points after truncation plus one batch. */
  rank_cap = batch_cap;
  normalized = (double*)alloc_array(m, n * n * sizeof *normalized);
  heuristic = (double*)alloc_array(n * n, sizeof *heuristic);
  heuristic_rows = (const double**)alloc_array(n, sizeof *heuristic_rows);
  weights = (double*)alloc_array(m, sizeof *weights);
  trail = (long double*)alloc_array(n * n, sizeof *trail);
  cities = (size_t*)alloc_array(batch_cap, n * sizeof *cities);
  objectives = (double*)alloc_array(batch_cap, m * sizeof *objectives);
  if (!workspace_init(&w, n) || !normalized || !heuristic || !heuristic_rows || !weights || !trail || !cities ||
      !objectives) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_pareto_oom);
    goto done;
  }
  for (i = 0; i < m; ++i) {
    maximum = 0;
    for (a = 0; a < n; ++a) {
      const double* row = costs[i][a];
      double largest = row[0];
      for (b = 1; b < n; ++b)
        if (largest < row[b]) largest = row[b];
      maximum = maximum < largest ? largest : maximum;
    }
    for (a = 0; a < n; ++a)
      for (b = 0; b < n; ++b) {
        if (a != b) {
          value = costs[i][a][b] / maximum;
          normalized[(i * n + a) * n + b] = 1e-300 < value ? value : 1e-300;
        } else {
          normalized[(i * n + a) * n + b] = costs[i][a][b];
        }
      }
  }
  for (i = 0; i < n * n; ++i) {
    trail[i] = 1;
    heuristic[i] = 0;
  }
  for (a = 0; a < n; ++a) heuristic_rows[a] = heuristic + a * n;
  c.acs = 0;
  c.alpha = o.alpha;
  c.beta = o.beta;
  c.exploitation = 0.9;
  c.local_decay = 0.1;
  c.initial = 1;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  while (evaluations < o.evaluations) {
    count = o.evaluations - evaluations < o.ants ? o.evaluations - evaluations : o.ants;
    for (k = 0; k < count; ++k) {
      for (j = 0; j < m; ++j) {
        st = datamunge_random_exponential(&rng, 1.0, &e);
        if (st != DATAMUNGE_OK) goto done;
        weights[j] = 1e-12 < e ? e : 1e-12;
      }
      total = 0.0;
      for (j = 0; j < m; ++j) total += weights[j];
      for (a = 0; a < n; ++a)
        for (b = a + 1; b < n; ++b) {
          value = 0;
          for (j = 0; j < m; ++j) value += weights[j] / total * normalized[(j * n + a) * n + b];
          heuristic[a * n + b] = heuristic[b * n + a] = value;
        }
      st = construct_tour(heuristic_rows, n, trail, &c, &rng, &w, cities + k * n, &length);
      if (st != DATAMUNGE_OK) goto done;
      for (j = 0; j < m; ++j)
        objectives[k * m + j] = (double)datamunge_optim_detail_tour_cost(costs[j], cities + k * n, n);
      ++evaluations;
    }

    /* Rank scratch must cover the batch and the archive. */
    if (front.count + count > rank_cap || !work) {
      size_t need = front.count + count > rank_cap ? front.count + count : rank_cap;
      datamunge_free(work);
      datamunge_free(rank_rows);
      datamunge_free(rank_sizes);
      datamunge_free(order);
      work = (double*)alloc_array(need, m * sizeof *work);
      rank_rows = (const double**)alloc_array(need, sizeof *rank_rows);
      rank_sizes = (size_t*)alloc_array(need, sizeof *rank_sizes);
      order = need <= SIZE_MAX / 2 ? (size_t*)alloc_array(need, 2 * sizeof *order) : NULL;
      if (!work || !rank_rows || !rank_sizes || !order) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, k_pareto_oom);
        goto done;
      }
      rank_cap = need;
    }
    st = rank_view(objectives, count, m, work, rank_rows, rank_sizes, &ranking);
    if (st != DATAMUNGE_OK) goto done;
    for (a = 0; a < n; ++a)
      for (b = a + 1; b < n; ++b) update_edge(trail, n, a, b, 1 - o.evaporation, 0);
    for (k = 0; k < count; ++k) {
      const double* candidate = objectives + k * m;
      update_tour(trail, n, cities + k * n, 1, 1.0L / (long double)(ranking.ranks[k] + 1) / (long double)count);
      skip = 0;
      for (i = 0; i < front.count && !skip; ++i) {
        const double* point = front.objectives + i * m;
        int equal = 1;
        for (j = 0; j < m; ++j)
          if (!(point[j] == candidate[j])) equal = 0;
        if (equal || datamunge_optim_dominates(point, candidate, m)) skip = 1;
      }
      if (skip) continue;
      write = 0;
      for (i = 0; i < front.count; ++i) {
        if (datamunge_optim_dominates(candidate, front.objectives + i * m, m)) continue;
        if (write != i) {
          memmove(front.tours + write * n, front.tours + i * n, n * sizeof *front.tours);
          memmove(front.objectives + write * m, front.objectives + i * m, m * sizeof *front.objectives);
        }
        ++write;
      }
      front.count = write;
      if (!archive_reserve(&front, n, m)) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, k_pareto_oom);
        goto done;
      }
      memcpy(front.tours + front.count * n, cities + k * n, n * sizeof *front.tours);
      memcpy(front.objectives + front.count * m, candidate, m * sizeof *front.objectives);
      ++front.count;
    }
    datamunge_optim_NSGA2Ranking_free(&ranking);
    if (front.count > o.capacity) {
      size_t* kept_tours;
      double* kept_objectives;
      st = rank_view(front.objectives, front.count, m, work, rank_rows, rank_sizes, &ranking);
      if (st != DATAMUNGE_OK) goto done;
      for (i = 0; i < front.count; ++i) order[i] = i;
      merge_sort(order, order + front.count, front.count, more_crowded, ranking.crowding);
      kept_tours = (size_t*)alloc_array(o.capacity, n * sizeof *kept_tours);
      kept_objectives = (double*)alloc_array(o.capacity, m * sizeof *kept_objectives);
      if (!kept_tours || !kept_objectives) {
        datamunge_free(kept_tours);
        datamunge_free(kept_objectives);
        st = datamunge_error(DATAMUNGE_NO_MEMORY, k_pareto_oom);
        goto done;
      }
      for (i = 0; i < o.capacity; ++i) {
        memcpy(kept_tours + i * n, front.tours + order[i] * n, n * sizeof *kept_tours);
        memcpy(kept_objectives + i * m, front.objectives + order[i] * m, m * sizeof *kept_objectives);
      }
      datamunge_free(front.tours);
      datamunge_free(front.objectives);
      front.tours = kept_tours;
      front.objectives = kept_objectives;
      front.count = front.capacity = o.capacity;
      datamunge_optim_NSGA2Ranking_free(&ranking);
    }
    for (i = 0; i < front.count; ++i)
      update_tour(trail, n, front.tours + i * n, 1, 1.0L / (long double)front.count);
  }
  out->count = front.count;
  out->cities = n;
  out->m = m;
  out->tours = front.tours;
  out->objectives = front.objectives;
  out->evaluations = evaluations;
  front.tours = NULL;
  front.objectives = NULL;
done:
  datamunge_optim_NSGA2Ranking_free(&ranking);
  datamunge_free(front.tours);
  datamunge_free(front.objectives);
  datamunge_free(normalized);
  datamunge_free(heuristic);
  datamunge_free(heuristic_rows);
  datamunge_free(weights);
  datamunge_free(trail);
  datamunge_free(cities);
  datamunge_free(objectives);
  datamunge_free(work);
  datamunge_free(rank_rows);
  datamunge_free(rank_sizes);
  datamunge_free(order);
  workspace_free(&w);
  return st;
}
