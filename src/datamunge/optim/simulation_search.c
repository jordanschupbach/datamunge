/** @file simulation_search.c
 *  @brief Sequential screening, rank comparisons and adaptive replication ratios.
 */
#include <datamunge/optim/simulation_search.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/nonparametric.h>

#include <math.h>
#include <string.h>

/** @brief Online sample count, mean and second central moment (Welford). */
typedef struct ss_Moments {
  size_t count;     /**< Number of observations. */
  long double mean;  /**< Online sample mean. */
  long double total; /**< Unnormalised sum of squared mean deviations. */
} ss_Moments;

/** @brief Adds one sample. */
static void ss_add(ss_Moments* m, long double value) {
  long double delta;
  ++m->count;
  delta = value - m->mean;
  m->mean += delta / (long double)m->count;
  m->total += delta * (value - m->mean);
}

/** @brief Unbiased variance, or 0 with fewer than two observations. */
static long double ss_variance(const ss_Moments* m) {
  if (m->count > 1) {
    const long double v = m->total / (long double)(m->count - 1);
    return 0.0L < v ? v : 0.0L;
  }
  return 0;
}

/** @brief Candidate furthest below its OCBA target share of total + 1 replications. */
static size_t ss_choose_ocba(const ss_Moments* s, size_t n, size_t total, long double* allocation) {
  static const long double floor_ = 1e-12L;
  size_t winner = 0, i, next;
  long double magnitude = 0, square = 0, sum = 0, largest = -INFINITY;
  for (i = 1; i < n; ++i)
    if (s[i].mean < s[winner].mean) winner = i;
  for (i = 0; i < n; ++i) {
    const long double a = fabsl(s[i].mean), d = sqrtl(ss_variance(&s[i]));
    magnitude = magnitude < a ? a : magnitude;
    magnitude = magnitude < d ? d : magnitude;
  }
  if (magnitude == 0) magnitude = 1;
  for (i = 0; i < n; ++i) allocation[i] = 0;
  for (i = 0; i < n; ++i) {
    long double dev, gap, ratio;
    if (i == winner) continue;
    dev = sqrtl(ss_variance(&s[i])) / magnitude;
    dev = floor_ < dev ? dev : floor_;
    gap = s[i].mean / magnitude - s[winner].mean / magnitude;
    gap = floor_ < gap ? gap : floor_;
    ratio = dev / gap;
    allocation[i] = ratio * ratio;
    square += powl(allocation[i] / dev, 2);
    sum += allocation[i];
  }
  {
    long double dev = sqrtl(ss_variance(&s[winner])) / magnitude;
    dev = floor_ < dev ? dev : floor_;
    allocation[winner] = dev * sqrtl(square);
  }
  sum += allocation[winner];
  next = winner;
  for (i = 0; i < n; ++i) {
    const long double deficit = ((long double)total + 1) * allocation[i] / sum - (long double)s[i].count;
    if (deficit > largest) largest = deficit, next = i;
  }
  return next;
}

/** @brief Stable merge sort of @p idx[0, n) by key[idx] with `<` (tmp has room for n). */
static void ss_stable_sort(size_t* idx, size_t n, const double* key, size_t* tmp) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) tmp[o++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < end) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

/** @brief Working state of one search. */
typedef struct ss_State {
  ss_Moments* stats;        /**< Per-candidate moments. */
  size_t* active;           /**< Active candidate identifiers. */
  size_t n_active;          /**< Number of active candidates. */
  double* history;          /**< Completed blocks, candidates values each. */
  size_t n_history;         /**< Number of stored blocks. */
  size_t cap_history;       /**< Block capacity. */
  long double* variances;   /**< Kim-Nelson paired variances, candidates^2. */
  long double* allocation;  /**< OCBA allocation scratch. */
  unsigned char* remove;    /**< Elimination flags in active order. */
  double* block;            /**< The current block. */
  double* sub;              /**< Friedman subgroups, blocks x active. */
  datamunge_cvec_f64* rows; /**< Views of sub. */
  long double* means;       /**< Mean ranks. */
  size_t* order;            /**< Rank order. */
  size_t* tmp;              /**< Sort scratch. */
} ss_State;

/** @brief Releases the state's arrays. */
static void ss_state_free(ss_State* s) {
  datamunge_free(s->tmp);
  datamunge_free(s->order);
  datamunge_free(s->means);
  datamunge_free(s->rows);
  datamunge_free(s->sub);
  datamunge_free(s->block);
  datamunge_free(s->remove);
  datamunge_free(s->allocation);
  datamunge_free(s->variances);
  datamunge_free(s->history);
  datamunge_free(s->active);
  datamunge_free(s->stats);
}

/** @brief Out-of-memory error. */
static datamunge_status ss_oom(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "simulation_search: out of memory");
}

/** @brief Appends the current block to the history. */
static datamunge_status ss_push_block(ss_State* s, size_t candidates) {
  if (s->n_history == s->cap_history) {
    const size_t cap = s->cap_history ? 2 * s->cap_history : 8;
    double* grown;
    if (cap > SIZE_MAX / sizeof(double) / candidates) return ss_oom();
    grown = (double*)datamunge_realloc(s->history, cap * candidates * sizeof(double));
    if (!grown) return ss_oom();
    s->history = grown, s->cap_history = cap;
  }
  memcpy(s->history + s->n_history * candidates, s->block, candidates * sizeof(double));
  ++s->n_history;
  return DATAMUNGE_OK;
}

/** @brief Paired sample variances of the pilot blocks (Kim-Nelson). */
static void ss_paired_variance(ss_State* s, size_t n) {
  size_t i, j, b;
  for (i = 0; i < n; ++i) s->variances[i * n + i] = 0;
  for (i = 0; i < n; ++i)
    for (j = i + 1; j < n; ++j) {
      ss_Moments d = {0, 0, 0};
      for (b = 0; b < s->n_history; ++b) {
        const double* block = s->history + b * n;
        ss_add(&d, (long double)block[i] - block[j]);
      }
      s->variances[i * n + j] = s->variances[j * n + i] = ss_variance(&d);
    }
}

/** @brief Friedman racing screen: flags treatments separated from the best mean rank. */
static datamunge_status ss_friedman_screen(ss_State* s, size_t candidates, double alpha) {
  const size_t na = s->n_active, nb = s->n_history;
  int variation = 0;
  size_t b, i, q;
  datamunge_stats_HypothesisTestResult test;
  datamunge_status st;
  long double best, k, se;
  for (i = 0; i < na; ++i) s->remove[i] = 0;
  if (nb > SIZE_MAX / sizeof(double) / (na ? na : 1)) return ss_oom();
  datamunge_free(s->sub);
  datamunge_free(s->rows);
  s->sub = (double*)datamunge_alloc((nb && na ? nb * na : 1) * sizeof(double));
  s->rows = (datamunge_cvec_f64*)datamunge_alloc((nb ? nb : 1) * sizeof(datamunge_cvec_f64));
  if (!s->sub || !s->rows) return ss_oom();
  for (b = 0; b < nb; ++b) {
    double* row = s->sub + b * na;
    for (q = 0; q < na; ++q) {
      row[q] = s->history[b * candidates + s->active[q]];
      variation = variation || row[q] != row[0];
    }
    s->rows[b] = datamunge_cvec_f64_of(row, na);
  }
  if (!variation) return DATAMUNGE_OK;
  test = datamunge_stats_HypothesisTestResult_init();
  st = datamunge_stats_friedman_test(s->rows, nb, &test);
  if (st != DATAMUNGE_OK) return st;
  if (test.p_value >= alpha) {
    datamunge_stats_HypothesisTestResult_clear(&test);
    return DATAMUNGE_OK;
  }
  datamunge_stats_HypothesisTestResult_clear(&test);
  /* Mean within-block ranks (ties averaged), with the order carried from block to block. */
  for (q = 0; q < na; ++q) s->means[q] = 0, s->order[q] = q;
  for (b = 0; b < nb; ++b) {
    const double* block = s->sub + b * na;
    ss_stable_sort(s->order, na, block, s->tmp);
    i = 0;
    while (i < na) {
      size_t end = i + 1;
      long double rank;
      while (end < na && block[s->order[end]] == block[s->order[i]]) ++end;
      rank = 0.5L * ((long double)i + 1 + (long double)end) / (long double)nb;
      for (; i < end; ++i) s->means[s->order[i]] += rank;
    }
  }
  best = s->means[0];
  for (q = 1; q < na; ++q)
    if (s->means[q] < best) best = s->means[q];
  k = (long double)na;
  se = sqrtl(k * (k + 1) / (long double)(6 * nb));
  for (q = 0; q < na; ++q) {
    const long double z = (s->means[q] - best) / se;
    s->remove[q] = erfcl(z / sqrtl(2.0L)) < alpha / (k - 1);
  }
  return DATAMUNGE_OK;
}

void datamunge_optim_SimulationSearchResult_free(datamunge_optim_SimulationSearchResult* r) {
  if (!r) return;
  datamunge_free(r->estimates);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_optim_simulation_search(datamunge_optim_SimulationObjective simulation, void* user,
                                                   size_t candidates,
                                                   const datamunge_optim_SimulationSearchOptions* o,
                                                   datamunge_optim_SimulationSearchResult* out) {
  const int method = o->method;
  const int ocba = method == DATAMUNGE_OPTIM_SIMULATION_SEARCH_OCBA;
  const int kn = method == DATAMUNGE_OPTIM_SIMULATION_SEARCH_KIM_NELSON;
  const int confidence = method == DATAMUNGE_OPTIM_SIMULATION_SEARCH_CONFIDENCE_RACE;
  const int friedman = method == DATAMUNGE_OPTIM_SIMULATION_SEARCH_FRIEDMAN_RACE;
  const size_t pilot = o->pilot;
  ss_State s;
  datamunge_random_MersenneTwister64 rng;
  datamunge_optim_SimulationEstimate* est = NULL;
  size_t evaluations = 0, rounds = 0, i, j, q;
  long double h2 = 0;
  int screened = 0, has_selected = 0;
  size_t selected = 0;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  if (!simulation || candidates == 0 || o->evaluations == 0 || pilot < 2 || !(ocba || kn || confidence || friedman) ||
      (!ocba && !(o->alpha > 0 && o->alpha < 0.5)) || (kn && !(isfinite(o->indifference) && o->indifference > 0)) ||
      (confidence && !(isfinite(o->lower_loss) && isfinite(o->upper_loss) && o->lower_loss < o->upper_loss)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid simulation search objective or controls");

  memset(&s, 0, sizeof s);
  if (candidates > SIZE_MAX / sizeof(long double) / candidates) return ss_oom();
  s.stats = (ss_Moments*)datamunge_alloc(candidates * sizeof(ss_Moments));
  s.active = (size_t*)datamunge_alloc(candidates * sizeof(size_t));
  s.allocation = (long double*)datamunge_alloc(candidates * sizeof(long double));
  s.remove = (unsigned char*)datamunge_alloc(candidates);
  s.block = (double*)datamunge_alloc(candidates * sizeof(double));
  s.means = (long double*)datamunge_alloc(candidates * sizeof(long double));
  s.order = (size_t*)datamunge_alloc(candidates * sizeof(size_t));
  s.tmp = (size_t*)datamunge_alloc(candidates * sizeof(size_t));
  if (kn) s.variances = (long double*)datamunge_alloc(candidates * candidates * sizeof(long double));
  if (!s.stats || !s.active || !s.allocation || !s.remove || !s.block || !s.means || !s.order || !s.tmp ||
      (kn && !s.variances)) {
    st = ss_oom();
    goto done;
  }
  for (i = 0; i < candidates; ++i) s.stats[i].count = 0, s.stats[i].mean = 0, s.stats[i].total = 0, s.active[i] = i;
  s.n_active = candidates;
  datamunge_random_MersenneTwister64_seed(&rng, o->seed);
  if (kn && candidates > 1) {
    const long double log_error = logl(2.0L * o->alpha) - logl((long double)(candidates - 1));
    h2 = (long double)(pilot - 1) * expm1l(-2 * log_error / (long double)(pilot - 1));
  }

/* Scores one replication of candidate I with SEED into VALUE and updates its estimate. */
#define SS_EVALUATE(I, SEED, VALUE)                                                                          \
  do {                                                                                                       \
    if ((st = simulation(user, (I), (SEED), &(VALUE))) != DATAMUNGE_OK) goto done;                           \
    if (!isfinite(VALUE) || (confidence && ((VALUE) < o->lower_loss || (VALUE) > o->upper_loss))) {         \
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,                                                          \
                           "Simulation outcome must be finite and inside any configured bounds");            \
      goto done;                                                                                             \
    }                                                                                                        \
    ++evaluations;                                                                                           \
    ss_add(&s.stats[(I)], (VALUE));                                                                          \
  } while (0)

  while (evaluations < o->evaluations) {
    uint64_t shared_seed;
    int use_block, complete = 1;
    if (ocba && rounds >= pilot) {
      const size_t next = candidates == 1 ? 0 : ss_choose_ocba(s.stats, candidates, evaluations, s.allocation);
      double value = 0;
      SS_EVALUATE(next, datamunge_random_MersenneTwister64_next(&rng), value);
      continue;
    }
    shared_seed = ocba ? 0 : datamunge_random_MersenneTwister64_next(&rng);
    use_block = friedman || (kn && rounds < pilot);
    if (use_block)
      for (i = 0; i < candidates; ++i) s.block[i] = 0;
    for (q = 0; q < s.n_active; ++q) {
      const size_t c = s.active[q];
      double value = 0;
      if (evaluations == o->evaluations) {
        complete = 0;
        break;
      }
      SS_EVALUATE(c, ocba ? datamunge_random_MersenneTwister64_next(&rng) : shared_seed, value);
      if (use_block) s.block[c] = value;
    }
    if (!complete) break;
    ++rounds;
    if (use_block && (st = ss_push_block(&s, candidates)) != DATAMUNGE_OK) goto done;
    if (rounds < pilot || ocba || s.n_active < 2) continue;
    if (kn && rounds == pilot) {
      ss_paired_variance(&s, candidates);
      s.n_history = 0;
    }

    for (q = 0; q < s.n_active; ++q) s.remove[q] = 0;
    if (friedman) {
      if ((st = ss_friedman_screen(&s, candidates, o->alpha)) != DATAMUNGE_OK) goto done;
    } else if (confidence) {
      const long double offset = logl(2.0L * (long double)candidates) + logl((long double)rounds) +
                                 logl((long double)rounds + 1) - (long double)log(o->alpha);
      const long double radius = ((long double)o->upper_loss - (long double)o->lower_loss) *
                                 sqrtl(offset / (2.0L * (long double)rounds));
      long double best = INFINITY;
      for (q = 0; q < s.n_active; ++q) {
        const long double m = s.stats[s.active[q]].mean;
        best = m < best ? m : best;
      }
      for (q = 0; q < s.n_active; ++q) s.remove[q] = s.stats[s.active[q]].mean - best > 2 * radius;
    } else {
      const long double delta = o->indifference;
      for (q = 0; q < s.n_active; ++q) {
        const size_t a = s.active[q];
        for (j = 0; j < s.n_active; ++j) {
          const size_t b = s.active[j];
          const long double v = s.variances[a * candidates + b];
          long double radius = 0.0L;
          if (a == b) continue;
          if (v != 0) {
            const long double r = (h2 * v / ((long double)rounds * delta) - delta) / 2;
            radius = 0.0L < r ? r : 0.0L;
          }
          if (s.stats[a].mean - s.stats[b].mean > radius) {
            s.remove[q] = 1;
            break;
          }
        }
      }
    }
    for (q = 0, j = 0; q < s.n_active; ++q)
      if (!s.remove[q]) s.active[j++] = s.active[q];
    s.n_active = j;
    if (s.n_active == 1) {
      screened = 1;
      break;
    }
  }
#undef SS_EVALUATE

  est = (datamunge_optim_SimulationEstimate*)datamunge_alloc(candidates * sizeof(*est));
  if (!est) {
    st = ss_oom();
    goto done;
  }
  for (i = 0; i < candidates; ++i) s.remove[i] = 0; /* reused as the alive flags */
  for (q = 0; q < s.n_active; ++q) s.remove[s.active[q]] = 1;
  for (i = 0; i < candidates; ++i) {
    const ss_Moments* m = &s.stats[i];
    est[i].evaluations = m->count;
    est[i].mean = m->count == 0 ? NAN : (double)m->mean;
    est[i].active = s.remove[i];
    if (s.remove[i] && m->count != 0 && (!has_selected || m->mean < s.stats[selected].mean)) has_selected = 1, selected = i;
  }
  out->estimates = est, out->n_estimates = candidates;
  out->has_selected = has_selected, out->selected = selected;
  out->evaluations = evaluations, out->screened_to_one = screened;
done:
  ss_state_free(&s);
  return st;
}
