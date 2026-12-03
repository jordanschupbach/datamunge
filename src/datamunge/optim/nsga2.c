/** @file nsga2.c
 *  @brief Original-order checked NSGA-II with shared ranking, crowding and finite-capacity
 *         survival, and optional complete histories. */
#include <datamunge/optim/nsga2.h>

#include <datamunge/base/alloc.h>
#include <datamunge/optim/multi_objective.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

typedef datamunge_optim_NSGA2Work Work;
typedef datamunge_optim_NSGA2Ranking Ranking;
typedef datamunge_optim_NSGA2RankingTrace RankingTrace;

/* ------------------------------------------------------------------ checked counts */

/** @brief Checked a + b ("NSGA-II: count overflow"). */
static datamunge_status ns_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NSGA-II: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked a * b ("NSGA-II: count geometry"). */
static datamunge_status ns_mul(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NSGA-II: count geometry");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Exact n (n - 1) / 2, divided before multiplying. */
static datamunge_status ns_pairs(size_t n, size_t* out) {
  if (n < 2) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  return n % 2 ? ns_mul(n, (n - 1) / 2, out) : ns_mul(n / 2, n - 1, out);
}

/** @brief Shared logical history accountant. */
typedef struct ns_capture {
  int enabled; /**< Capture requested. */
  size_t cap;  /**< Quota; zero disables. */
  size_t used; /**< Admitted units. */
} ns_capture;

/** @brief Admits @p count units before they are retained. */
static datamunge_status ns_charge(ns_capture* c, size_t count) {
  if (!c->enabled) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(ns_add(c->used, count, &next));
  if (c->cap && next > c->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NSGA-II: actual capture quota");
  c->used = next;
  return DATAMUNGE_OK;
}

/** @brief Adds every counter of @p from to @p to (checked). */
static datamunge_status ns_accumulate(Work* to, const Work* from) {
  DATAMUNGE_TRY(ns_add(to->evaluations, from->evaluations, &to->evaluations));
  DATAMUNGE_TRY(ns_add(to->ranking_passes, from->ranking_passes, &to->ranking_passes));
  DATAMUNGE_TRY(ns_add(to->ranking_pairs, from->ranking_pairs, &to->ranking_pairs));
  DATAMUNGE_TRY(ns_add(to->ranking_dominance_calls, from->ranking_dominance_calls, &to->ranking_dominance_calls));
  DATAMUNGE_TRY(ns_add(to->crowding_sorts, from->crowding_sorts, &to->crowding_sorts));
  DATAMUNGE_TRY(ns_add(to->crowding_gaps, from->crowding_gaps, &to->crowding_gaps));
  DATAMUNGE_TRY(ns_add(to->tournaments, from->tournaments, &to->tournaments));
  DATAMUNGE_TRY(ns_add(to->offspring_pairs, from->offspring_pairs, &to->offspring_pairs));
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ memory helpers */

/** @brief Allocation of @p count elements of @p size bytes (at least one element). */
static datamunge_status ns_array(void** p, size_t count, size_t size) {
  if (!count) count = 1;
  if (count > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "NSGA-II: out of memory");
  *p = datamunge_alloc(count * size);
  return *p ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "NSGA-II: out of memory");
}

/** @brief Grows a dynamic array to hold @p need elements of @p size bytes. */
static datamunge_status ns_grow(void** p, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t c = *capacity ? *capacity : 8;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "NSGA-II: out of memory");
  void* q = datamunge_realloc(*p, c * size);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "NSGA-II: out of memory");
  *p = q;
  *capacity = c;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ stable sort */

/** @brief Strict ordering of two indices. */
typedef int (*ns_less)(const void* ctx, size_t a, size_t b);

/** @brief Stable bottom-up merge sort of @p a (n indices) with scratch @p tmp. */
static void ns_sort(size_t* a, size_t* tmp, size_t n, ns_less less, const void* ctx) {
  for (size_t width = 1; width < n; width = width > n / 2 ? n : 2 * width) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = width < n - lo ? lo + width : n;
      const size_t hi = 2 * width < n - lo ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = less(ctx, a[j], a[i]) ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

/** @brief Objective-k comparison context. */
typedef struct ns_objective_less_ctx {
  const double* const* f; /**< Rows. */
  size_t k;               /**< Objective. */
} ns_objective_less_ctx;

static int ns_objective_less(const void* ctx, size_t a, size_t b) {
  const ns_objective_less_ctx* c = (const ns_objective_less_ctx*)ctx;
  return c->f[a][c->k] < c->f[b][c->k];
}

static int ns_crowding_greater(const void* ctx, size_t a, size_t b) {
  const double* crowding = (const double*)ctx;
  return crowding[a] > crowding[b];
}

/* ------------------------------------------------------------------ ranking */

/** @brief A cohort being ranked. */
typedef struct ns_cohort {
  size_t count;           /**< Points. */
  size_t m;               /**< Objectives per point. */
  const double* const* f; /**< Objective rows. */
  const size_t* xsizes;   /**< Coordinate counts, or NULL when each point has @c xn. */
  size_t xn;              /**< Coordinates per point when @c xsizes is NULL. */
  const double* x_flat;   /**< Optimizer cohorts: count x xn coordinates to snapshot (else NULL). */
  size_t* rank;           /**< Ranks (written). */
  double* crowding;       /**< Crowding (written for processed fronts). */
} ns_cohort;

/** @brief Partition result. */
typedef struct ns_partition {
  size_t* front_offsets;    /**< front_count + 1 offsets. */
  size_t* front_ids;        /**< count IDs. */
  size_t front_count;       /**< Fronts. */
  unsigned char* assigned;  /**< Processed flags. */
  size_t* selected;         /**< Survivors (keep mode). */
  size_t selected_count;    /**< Their number. */
  Work work;                /**< Ranking/crowding work. */
} ns_partition;

static void ns_partition_free(ns_partition* p) {
  datamunge_free(p->front_offsets);
  datamunge_free(p->front_ids);
  datamunge_free(p->assigned);
  datamunge_free(p->selected);
  memset(p, 0, sizeof *p);
}

/** @brief Trace builder over a RankingTrace. */
typedef struct ns_trace_builder {
  RankingTrace* t;   /**< Target. */
  size_t pair_cap;   /**< Allocated pairs. */
  size_t order_cap;  /**< Allocated orders. */
  size_t id_cap;     /**< Allocated order IDs. */
  size_t id_count;   /**< Used order IDs. */
} ns_trace_builder;

/** @brief Fast non-dominated sorting with the original pair schedule. */
static datamunge_status ns_sort_fronts(const ns_cohort* c, ns_partition* p, ns_trace_builder* out,
                                       ns_capture* capture) {
  const size_t n = c->count;
  datamunge_status s = DATAMUNGE_OK;
  size_t* count = NULL;   /* domination counters */
  size_t* edges = NULL;   /* (owner, target) pairs in discovery order */
  size_t edge_count = 0, edge_cap = 0;
  size_t* dom_off = NULL; /* CSR of dominated lists */
  size_t* dom_ids = NULL;
  if ((s = ns_array((void**)&count, n, sizeof *count))) goto done;
  memset(count, 0, (n ? n : 1) * sizeof *count);
  ++p->work.ranking_passes;
  for (size_t a = 0; a < n; ++a)
    for (size_t b = a + 1; b < n; ++b) {
      datamunge_optim_NSGA2DominancePair record;
      record.first = a;
      record.second = b;
      record.relation = 0;
      record.calls = 1;
      size_t owner = 0, target = 0;
      int edge = 0;
      if (datamunge_optim_dominates(c->f[a], c->f[b], c->m)) {
        record.relation = -1;
        owner = a, target = b, edge = 1;
        ++count[b];
      } else {
        ++record.calls;
        if (datamunge_optim_dominates(c->f[b], c->f[a], c->m)) {
          record.relation = 1;
          owner = b, target = a, edge = 1;
          ++count[a];
        }
      }
      if (edge) {
        if ((s = ns_grow((void**)&edges, &edge_cap, 2 * (edge_count + 1), sizeof *edges))) goto done;
        edges[2 * edge_count] = owner;
        edges[2 * edge_count + 1] = target;
        ++edge_count;
      }
      ++p->work.ranking_pairs;
      if ((s = ns_add(p->work.ranking_dominance_calls, record.calls, &p->work.ranking_dominance_calls))) goto done;
      if (out) {
        if ((s = ns_charge(capture, 1))) goto done;
        if ((s = ns_grow((void**)&out->t->pairs, &out->pair_cap, out->t->pair_count + 1, sizeof *out->t->pairs)))
          goto done;
        out->t->pairs[out->t->pair_count++] = record;
      }
    }
  /* Dominated lists keep discovery order (a stable placement by owner). */
  if ((s = ns_array((void**)&dom_off, n + 1, sizeof *dom_off))) goto done;
  if ((s = ns_array((void**)&dom_ids, edge_count, sizeof *dom_ids))) goto done;
  memset(dom_off, 0, (n + 1) * sizeof *dom_off);
  for (size_t e = 0; e < edge_count; ++e) ++dom_off[edges[2 * e] + 1];
  for (size_t i = 0; i < n; ++i) dom_off[i + 1] += dom_off[i];
  {
    size_t* next = NULL;
    if ((s = ns_array((void**)&next, n, sizeof *next))) goto done;
    for (size_t i = 0; i < n; ++i) next[i] = dom_off[i];
    for (size_t e = 0; e < edge_count; ++e) dom_ids[next[edges[2 * e]]++] = edges[2 * e + 1];
    datamunge_free(next);
  }
  if ((s = ns_array((void**)&p->front_offsets, n + 2, sizeof *p->front_offsets))) goto done;
  if ((s = ns_array((void**)&p->front_ids, n, sizeof *p->front_ids))) goto done;
  {
    size_t len = 0;
    for (size_t a = 0; a < n; ++a)
      if (!count[a]) {
        c->rank[a] = 0;
        p->front_ids[len++] = a;
      }
    p->front_offsets[0] = 0;
    p->front_offsets[1] = len;
    size_t index = 0;
    while (p->front_offsets[index + 1] > p->front_offsets[index]) {
      for (size_t r = p->front_offsets[index]; r < p->front_offsets[index + 1]; ++r) {
        const size_t a = p->front_ids[r];
        for (size_t e = dom_off[a]; e < dom_off[a + 1]; ++e) {
          const size_t q = dom_ids[e];
          if (--count[q] == 0) {
            c->rank[q] = index + 1;
            p->front_ids[len++] = q;
          }
        }
      }
      ++index;
      p->front_offsets[index + 1] = len;
    }
    p->front_count = index;
  }
done:
  datamunge_free(count);
  datamunge_free(edges);
  datamunge_free(dom_off);
  datamunge_free(dom_ids);
  return s;
}

/** @brief Crowding of one front (ids[0, size)), with stable objective orders. */
static datamunge_status ns_crowd(const ns_cohort* c, const size_t* ids, size_t size, size_t front_index,
                                 ns_partition* p, size_t* order, size_t* tmp, ns_trace_builder* out,
                                 ns_capture* capture) {
  for (size_t r = 0; r < size; ++r) {
    c->crowding[ids[r]] = 0;
    p->assigned[ids[r]] = 1;
  }
  if (!size) return DATAMUNGE_OK;
  for (size_t k = 0; k < c->m; ++k) {
    memcpy(order, ids, size * sizeof *order);
    const ns_objective_less_ctx ctx = {c->f, k};
    ns_sort(order, tmp, size, ns_objective_less, &ctx);
    ++p->work.crowding_sorts;
    c->crowding[order[0]] = INFINITY;
    c->crowding[order[size - 1]] = INFINITY;
    const double range = c->f[order[size - 1]][k] - c->f[order[0]][k];
    if (!isfinite(range)) return datamunge_error(DATAMUNGE_OVERFLOW, "NSGA-II: nonfinite crowding range");
    if (out) {
      size_t units = 0;
      DATAMUNGE_TRY(ns_add(1, size, &units));
      DATAMUNGE_TRY(ns_charge(capture, units));
      DATAMUNGE_TRY(ns_grow((void**)&out->t->orders, &out->order_cap, out->t->order_count + 1,
                            sizeof *out->t->orders));
      DATAMUNGE_TRY(ns_grow((void**)&out->t->order_ids, &out->id_cap, out->id_count + size,
                            sizeof *out->t->order_ids));
      datamunge_optim_NSGA2CrowdingOrder* o = &out->t->orders[out->t->order_count++];
      o->front = front_index;
      o->objective = k;
      o->offset = out->id_count;
      o->count = size;
      o->range = range;
      memcpy(out->t->order_ids + out->id_count, order, size * sizeof *order);
      out->id_count += size;
    }
    if (range <= 0) continue;
    for (size_t j = 1; j + 1 < size; ++j) {
      const size_t i = order[j];
      if (c->crowding[i] == INFINITY) continue;
      const double gap = (c->f[order[j + 1]][k] - c->f[order[j - 1]][k]) / range;
      const double distance = c->crowding[i] + gap;
      if (!isfinite(gap) || !isfinite(distance))
        return datamunge_error(DATAMUNGE_OVERFLOW, "NSGA-II: nonfinite crowding gap");
      c->crowding[i] = distance;
      ++p->work.crowding_gaps;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Owned ranking snapshot (charging point records, rank entries and fronts). */
static datamunge_status ns_snapshot(const ns_cohort* c, const ns_partition* p, ns_capture* capture, Ranking* r) {
  const size_t P = c->count;
  for (size_t i = 0; i < P; ++i) {
    size_t inner = 0, units = 0;
    DATAMUNGE_TRY(ns_add(c->xsizes ? c->xsizes[i] : c->xn, c->m, &inner));
    DATAMUNGE_TRY(ns_add(1, inner, &units));
    DATAMUNGE_TRY(ns_charge(capture, units));
  }
  if (c->x_flat) {
    r->n = c->xn;
    r->m = c->m;
    DATAMUNGE_TRY(ns_array((void**)&r->x, P * c->xn, sizeof *r->x));
    DATAMUNGE_TRY(ns_array((void**)&r->f, P * c->m, sizeof *r->f));
    if (P && c->xn) memcpy(r->x, c->x_flat, P * c->xn * sizeof *r->x);
    for (size_t i = 0; i < P; ++i) memcpy(r->f + i * c->m, c->f[i], c->m * sizeof *r->f);
  }
  size_t units = 0;
  DATAMUNGE_TRY(ns_mul(3, P, &units));
  DATAMUNGE_TRY(ns_charge(capture, units));
  r->count = P;
  DATAMUNGE_TRY(ns_array((void**)&r->ranks, P, sizeof *r->ranks));
  DATAMUNGE_TRY(ns_array((void**)&r->crowding, P, sizeof *r->crowding));
  DATAMUNGE_TRY(ns_array((void**)&r->crowding_assigned, P, sizeof *r->crowding_assigned));
  for (size_t i = 0; i < P; ++i) {
    r->ranks[i] = c->rank[i];
    r->crowding[i] = p->assigned[i] ? c->crowding[i] : 0;
    r->crowding_assigned[i] = p->assigned[i];
  }
  for (size_t f = 0; f < p->front_count; ++f) {
    DATAMUNGE_TRY(ns_add(1, p->front_offsets[f + 1] - p->front_offsets[f], &units));
    DATAMUNGE_TRY(ns_charge(capture, units));
  }
  DATAMUNGE_TRY(ns_array((void**)&r->front_offsets, p->front_count + 1, sizeof *r->front_offsets));
  DATAMUNGE_TRY(ns_array((void**)&r->front_ids, P, sizeof *r->front_ids));
  memcpy(r->front_offsets, p->front_offsets, (p->front_count + 1) * sizeof *r->front_offsets);
  if (P) memcpy(r->front_ids, p->front_ids, P * sizeof *r->front_ids);
  r->front_count = p->front_count;
  r->work = p->work;
  return DATAMUNGE_OK;
}

/** @brief Ranking plus all crowding (has_keep = 0) or the fronts survival needs. */
static datamunge_status ns_partition_run(const ns_cohort* c, int has_keep, size_t keep, RankingTrace* trace,
                                         ns_capture* capture, ns_partition* p) {
  const size_t begin = capture->used;
  const size_t P = c->count;
  datamunge_status s = DATAMUNGE_OK;
  size_t* order = NULL;
  size_t* tmp = NULL;
  ns_trace_builder builder = {trace, 0, 0, 0, 0};
  ns_trace_builder* out = trace ? &builder : NULL;
  memset(p, 0, sizeof *p);
  if ((s = ns_array((void**)&p->assigned, P, sizeof *p->assigned))) goto done;
  memset(p->assigned, 0, P ? P : 1);
  if (has_keep && (s = ns_array((void**)&p->selected, P, sizeof *p->selected))) goto done;
  if ((s = ns_array((void**)&order, P, sizeof *order))) goto done;
  if ((s = ns_array((void**)&tmp, P, sizeof *tmp))) goto done;
  if ((s = ns_sort_fronts(c, p, out, capture))) goto done;
  for (size_t index = 0; index < p->front_count; ++index) {
    if (has_keep && p->selected_count == keep) break;
    const size_t* ids = p->front_ids + p->front_offsets[index];
    const size_t size = p->front_offsets[index + 1] - p->front_offsets[index];
    if ((s = ns_crowd(c, ids, size, index, p, order, tmp, out, capture))) goto done;
    if (!has_keep) continue;
    if (size <= keep - p->selected_count) {
      memcpy(p->selected + p->selected_count, ids, size * sizeof *ids);
      p->selected_count += size;
    } else {
      memcpy(order, ids, size * sizeof *ids);
      ns_sort(order, tmp, size, ns_crowding_greater, c->crowding);
      for (size_t j = 0; p->selected_count < keep; ++j) p->selected[p->selected_count++] = order[j];
      break;
    }
  }
  if (trace) {
    if ((s = ns_snapshot(c, p, capture, &trace->ranking))) goto done;
    trace->captured_entries = capture->used - begin;
  }
done:
  datamunge_free(order);
  datamunge_free(tmp);
  if (s) ns_partition_free(p);
  return s;
}

/* ------------------------------------------------------------------ free functions */

void datamunge_optim_NSGA2Ranking_free(Ranking* r) {
  if (!r) return;
  datamunge_free(r->x);
  datamunge_free(r->f);
  datamunge_free(r->ranks);
  datamunge_free(r->crowding);
  datamunge_free(r->crowding_assigned);
  datamunge_free(r->front_offsets);
  datamunge_free(r->front_ids);
  memset(r, 0, sizeof *r);
}

void datamunge_optim_NSGA2RankingTrace_free(RankingTrace* t) {
  if (!t) return;
  datamunge_optim_NSGA2Ranking_free(&t->ranking);
  datamunge_free(t->pairs);
  datamunge_free(t->orders);
  datamunge_free(t->order_ids);
  memset(t, 0, sizeof *t);
}

void datamunge_optim_NSGA2SurvivalTrace_free(datamunge_optim_NSGA2SurvivalTrace* t) {
  if (!t) return;
  datamunge_optim_NSGA2RankingTrace_free(&t->combined);
  datamunge_free(t->selected);
  memset(t, 0, sizeof *t);
}

void datamunge_optim_NSGA2Run_free(datamunge_optim_NSGA2Run* r) {
  if (!r) return;
  datamunge_free(r->population_x);
  datamunge_free(r->population_f);
  datamunge_free(r->front);
  memset(r, 0, sizeof *r);
}

void datamunge_optim_NSGA2Trace_free(datamunge_optim_NSGA2Trace* t) {
  if (!t) return;
  datamunge_optim_NSGA2RankingTrace_free(&t->initial);
  for (size_t g = 0; g < t->generation_count; ++g) {
    datamunge_optim_NSGA2GenerationTrace* gen = &t->generations[g];
    datamunge_free(gen->tournaments);
    datamunge_free(gen->parents);
    datamunge_optim_NSGA2RankingTrace_free(&gen->combined);
    datamunge_free(gen->selected);
  }
  datamunge_free(t->generations);
  memset(t, 0, sizeof *t);
}

/* ------------------------------------------------------------------ cohort helpers */

/** @brief Validates a complete finite cohort with a fixed objective count. */
static datamunge_status ns_validate_points(const double* const* objectives, const size_t* objective_sizes,
                                           const double* const* coordinates, const size_t* coordinate_sizes,
                                           size_t count, size_t* m_out) {
  if (count > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NSGA-II ranking: complete cohort cap");
  size_t unused = 0;
  DATAMUNGE_TRY(ns_pairs(count, &unused));
  const size_t m = count ? objective_sizes[0] : 0;
  if (count && (m < 2 || m > 1000000))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II ranking: at least two fixed objectives required");
  for (size_t i = 0; i < count; ++i) {
    if (objective_sizes[i] != m)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II ranking: mismatched objective count");
    for (size_t k = 0; k < m; ++k)
      if (!isfinite(objectives[i][k]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II ranking: finite objectives required");
    const size_t xs = coordinates ? coordinate_sizes[i] : 0;
    for (size_t j = 0; j < xs; ++j)
      if (!isfinite(coordinates[i][j]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II ranking: finite coordinates required");
  }
  *m_out = m;
  return DATAMUNGE_OK;
}

/** @brief Zero coordinate counts for cohorts without coordinates. */
static datamunge_status ns_coordinate_sizes(const double* const* coordinates, const size_t* coordinate_sizes,
                                            size_t count, size_t** owned, const size_t** sizes) {
  *owned = NULL;
  if (coordinates) {
    *sizes = coordinate_sizes;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(ns_array((void**)owned, count, sizeof **owned));
  memset(*owned, 0, (count ? count : 1) * sizeof **owned);
  *sizes = *owned;
  return DATAMUNGE_OK;
}

/** @brief Shared body of the three ranking helpers. */
static datamunge_status ns_rank_common(const double* const* objectives, const size_t* objective_sizes,
                                       const double* const* coordinates, const size_t* coordinate_sizes,
                                       size_t count, int mode, size_t keep, size_t max_entries, Ranking* plain,
                                       RankingTrace* trace, datamunge_optim_NSGA2SurvivalTrace* survival) {
  size_t m = 0;
  DATAMUNGE_TRY(ns_validate_points(objectives, objective_sizes, coordinates, coordinate_sizes, count, &m));
  if (mode == 2 && keep > count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II survival: capacity exceeds input pool");
  datamunge_status s = DATAMUNGE_OK;
  size_t* owned_sizes = NULL;
  ns_partition p;
  memset(&p, 0, sizeof p);
  ns_cohort c;
  memset(&c, 0, sizeof c);
  c.count = count;
  c.m = m;
  c.f = objectives;
  if ((s = ns_coordinate_sizes(coordinates, coordinate_sizes, count, &owned_sizes, &c.xsizes))) goto done;
  if ((s = ns_array((void**)&c.rank, count, sizeof *c.rank))) goto done;
  if ((s = ns_array((void**)&c.crowding, count, sizeof *c.crowding))) goto done;
  for (size_t i = 0; i < count; ++i) c.rank[i] = 0, c.crowding[i] = 0;
  if (mode == 0) {
    ns_capture capture = {0, 0, 0};
    if ((s = ns_partition_run(&c, 0, 0, NULL, &capture, &p))) goto done;
    s = ns_snapshot(&c, &p, &capture, plain);
  } else if (mode == 1) {
    ns_capture capture = {1, max_entries, 0};
    s = ns_partition_run(&c, 0, 0, trace, &capture, &p);
  } else {
    ns_capture capture = {1, max_entries, 0};
    if ((s = ns_partition_run(&c, 1, keep, &survival->combined, &capture, &p))) goto done;
    if ((s = ns_charge(&capture, p.selected_count))) goto done;
    survival->selected = p.selected;
    survival->selected_count = p.selected_count;
    p.selected = NULL;
    survival->captured_entries = capture.used;
  }
done:
  ns_partition_free(&p);
  datamunge_free(owned_sizes);
  datamunge_free(c.rank);
  datamunge_free(c.crowding);
  return s;
}

datamunge_status datamunge_optim_nsga2_rank(const double* const* objectives, const size_t* objective_sizes,
                                            const double* const* coordinates, const size_t* coordinate_sizes,
                                            size_t count, Ranking* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s =
      ns_rank_common(objectives, objective_sizes, coordinates, coordinate_sizes, count, 0, 0, 0, out, NULL, NULL);
  if (s) datamunge_optim_NSGA2Ranking_free(out);
  return s;
}

datamunge_status datamunge_optim_nsga2_rank_trace(const double* const* objectives, const size_t* objective_sizes,
                                                  const double* const* coordinates, const size_t* coordinate_sizes,
                                                  size_t count, size_t max_entries, RankingTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s = ns_rank_common(objectives, objective_sizes, coordinates, coordinate_sizes, count, 1, 0,
                                            max_entries, NULL, out, NULL);
  if (s) datamunge_optim_NSGA2RankingTrace_free(out);
  return s;
}

datamunge_status datamunge_optim_nsga2_survival_trace(const double* const* objectives, const size_t* objective_sizes,
                                                      const double* const* coordinates,
                                                      const size_t* coordinate_sizes, size_t count, size_t keep,
                                                      size_t max_entries, datamunge_optim_NSGA2SurvivalTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s = ns_rank_common(objectives, objective_sizes, coordinates, coordinate_sizes, count, 2, keep,
                                            max_entries, NULL, NULL, out);
  if (s) datamunge_optim_NSGA2SurvivalTrace_free(out);
  return s;
}

/* ------------------------------------------------------------------ optimizer */

datamunge_optim_NSGA2Options datamunge_optim_NSGA2Options_default(void) {
  datamunge_optim_NSGA2Options o;
  o.population_size = 100;
  o.max_generations = 250;
  o.crossover_rate = .9;
  o.eta_crossover = 15;
  o.mutation_rate = -1;
  o.eta_mutation = 20;
  o.seed = 42;
  return o;
}

/** @brief Validates controls/bounds and projected geometry; returns the effective population. */
static datamunge_status ns_validate(const datamunge_optim_NSGA2Options* o, const double* lower, size_t n,
                                    const double* upper, size_t upper_size, size_t* N_out) {
  if (n == 0 || n != upper_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II: nonempty matching bounds required");
  for (size_t j = 0; j < n; ++j)
    if (!isfinite(lower[j]) || !isfinite(upper[j]) || lower[j] >= upper[j] || !isfinite(upper[j] - lower[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II: finite positive bound widths required");
  if (!isfinite(o->crossover_rate) || o->crossover_rate < 0 || o->crossover_rate > 1 || !isfinite(o->eta_crossover) ||
      o->eta_crossover < 0 || !isfinite(o->mutation_rate) || o->mutation_rate > 1 || !isfinite(o->eta_mutation) ||
      o->eta_mutation < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II: invalid rates/indices");
  if (o->population_size > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NSGA-II: effective population cap");
  size_t N = o->population_size < 2 ? 2 : o->population_size;
  if (N % 2) ++N;
  const size_t G = o->max_generations;
  size_t a = 0, b = 0, d = 0;
  DATAMUNGE_TRY(ns_mul(N, G, &a));
  DATAMUNGE_TRY(ns_add(N, a, &a));
  DATAMUNGE_TRY(ns_add(1, G, &a));
  DATAMUNGE_TRY(ns_pairs(N, &a));
  DATAMUNGE_TRY(ns_mul(2, N, &b));
  DATAMUNGE_TRY(ns_pairs(b, &b));
  DATAMUNGE_TRY(ns_mul(b, G, &b));
  DATAMUNGE_TRY(ns_add(a, b, &d));
  DATAMUNGE_TRY(ns_mul(2, d, &d));
  DATAMUNGE_TRY(ns_mul(N, n, &d));
  *N_out = N;
  return DATAMUNGE_OK;
}

/** @brief Optimizer state. */
typedef struct ns_state {
  const datamunge_optim_MultiObjectiveFunction* fn; /**< Objective. */
  const double* lower;                               /**< Lower bounds. */
  const double* upper;                               /**< Upper bounds. */
  size_t n;                                          /**< Dimension. */
  size_t N;                                          /**< Effective population. */
  size_t G;                                          /**< Generations. */
  datamunge_optim_NSGA2Run* run;                     /**< Result (objectives, work). */
  double* cf;                                        /**< 2N x m objectives (after the first call). */
} ns_state;

/** @brief Validates coordinates, evaluates once and stores the objectives in row @p slot. */
static datamunge_status ns_evaluate(ns_state* st, const double* x, size_t slot) {
  for (size_t j = 0; j < st->n; ++j)
    if (!isfinite(x[j]) || x[j] < st->lower[j] || x[j] > st->upper[j])
      return datamunge_error(DATAMUNGE_OVERFLOW, "NSGA-II: invalid variation coordinate");
  const double* values = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(st->fn->evaluate(st->fn->self, x, st->n, &values, &size));
  DATAMUNGE_TRY(ns_add(st->run->work.evaluations, 1, &st->run->work.evaluations));
  if (!st->run->objectives) {
    if (size < 2 || size > 1000000)
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "NSGA-II: objective count must be2..1000000");
    st->run->objectives = size;
    size_t a = 0, b = 0;
    DATAMUNGE_TRY(ns_mul(2, st->N, &a));
    DATAMUNGE_TRY(ns_mul(a, size, &a));
    DATAMUNGE_TRY(ns_add(1, st->G, &b));
    DATAMUNGE_TRY(ns_mul(a, b, &a));
    DATAMUNGE_TRY(ns_array((void**)&st->cf, 2 * st->N * size, sizeof *st->cf));
  }
  if (size != st->run->objectives) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "NSGA-II: objective count changed");
  for (size_t k = 0; k < size; ++k)
    if (!isfinite(values[k])) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "NSGA-II: finite objectives required");
  memcpy(st->cf + slot * size, values, size * sizeof *values);
  return DATAMUNGE_OK;
}

/** @brief Rank, then strictly larger crowding. */
static int ns_crowded_less(const size_t* rank, const double* crowding, size_t a, size_t b) {
  return rank[a] != rank[b] ? rank[a] < rank[b] : crowding[a] > crowding[b];
}

datamunge_status datamunge_optim_nsga2_run(const datamunge_optim_MultiObjectiveFunction* function,
                                           const double* lower, size_t n, const double* upper, size_t upper_size,
                                           const datamunge_optim_NSGA2Options* options, size_t max_entries,
                                           datamunge_optim_NSGA2Run* out, datamunge_optim_NSGA2Trace* trace) {
  memset(out, 0, sizeof *out);
  if (trace) memset(trace, 0, sizeof *trace);
  if (!function || !function->evaluate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II: objective callback required");
  const datamunge_optim_NSGA2Options o = options ? *options : datamunge_optim_NSGA2Options_default();
  size_t N = 0;
  DATAMUNGE_TRY(ns_validate(&o, lower, n, upper, upper_size, &N));
  const double mutation = o.mutation_rate < 0 ? 1. / (double)n : o.mutation_rate;
  ns_capture capture = {trace != NULL, max_entries, 0};
  datamunge_status s = DATAMUNGE_OK;
  double* cx = NULL;      /* 2N x n combined coordinates (parents first) */
  size_t* rank = NULL;    /* 2N */
  double* crowding = NULL;
  const double** rows = NULL; /* 2N objective row pointers */
  double* tx = NULL;      /* N x n gather scratch */
  double* tf = NULL;      /* N x m */
  size_t* trank = NULL;
  double* tcrowd = NULL;
  size_t* front_sizes = NULL;
  size_t gen_cap = 0;
  ns_partition part;
  memset(&part, 0, sizeof part);
  ns_state st = {function, lower, upper, n, N, o.max_generations, out, NULL};
  if (trace) {
    size_t units = 0;
    if ((s = ns_add(n, upper_size, &units)) || (s = ns_add(7, units, &units)) || (s = ns_charge(&capture, units)))
      goto done;
  }
  out->n = n;
  out->effective_population = N;
  if ((s = ns_array((void**)&cx, 2 * N * n, sizeof *cx))) goto done;
  if ((s = ns_array((void**)&rank, 2 * N, sizeof *rank))) goto done;
  if ((s = ns_array((void**)&crowding, 2 * N, sizeof *crowding))) goto done;
  if ((s = ns_array((void**)&rows, 2 * N, sizeof *rows))) goto done;
  for (size_t i = 0; i < 2 * N; ++i) rank[i] = 0, crowding[i] = 0;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t i = 0; i < N; ++i) {
    double* x = cx + i * n;
    for (size_t j = 0; j < n; ++j) {
      double u = 0;
      if ((s = datamunge_random_uniform01(&src, &u))) goto done;
      x[j] = lower[j] + u * (upper[j] - lower[j]);
    }
    if ((s = ns_evaluate(&st, x, i))) goto done;
  }
  const size_t m = out->objectives;
  for (size_t i = 0; i < 2 * N; ++i) rows[i] = st.cf + i * m;
  {
    ns_cohort c = {N, m, (const double* const*)rows, NULL, n, cx, rank, crowding};
    if ((s = ns_partition_run(&c, 0, 0, trace ? &trace->initial : NULL, &capture, &part))) goto done;
    if ((s = ns_accumulate(&out->work, &part.work))) goto done;
    ns_partition_free(&part);
  }
  if ((s = ns_array((void**)&tx, N * n, sizeof *tx))) goto done;
  if ((s = ns_array((void**)&tf, N * m, sizeof *tf))) goto done;
  if ((s = ns_array((void**)&trank, N, sizeof *trank))) goto done;
  if ((s = ns_array((void**)&tcrowd, N, sizeof *tcrowd))) goto done;
  for (size_t generation = 0; generation < o.max_generations; ++generation) {
    datamunge_optim_NSGA2GenerationTrace* g = NULL;
    size_t tournament_cap = 0, parent_cap = 0;
    if (trace) {
      if ((s = ns_charge(&capture, 1))) goto done;
      if ((s = ns_grow((void**)&trace->generations, &gen_cap, trace->generation_count + 1,
                       sizeof *trace->generations)))
        goto done;
      g = &trace->generations[trace->generation_count++];
      memset(g, 0, sizeof *g);
    }
    size_t offspring = 0;
    while (offspring < N) {
      size_t parent[2];
      for (int t = 0; t < 2; ++t) {
        uint64_t a = 0, b = 0;
        if ((s = datamunge_random_uniform_u64(&src, 0, (uint64_t)(N - 1), &a))) goto done;
        if ((s = datamunge_random_uniform_u64(&src, 0, (uint64_t)(N - 1), &b))) goto done;
        const size_t winner = ns_crowded_less(rank, crowding, (size_t)a, (size_t)b) ? (size_t)a : (size_t)b;
        ++out->work.tournaments;
        if (g) {
          if ((s = ns_charge(&capture, 1))) goto done;
          if ((s = ns_grow((void**)&g->tournaments, &tournament_cap, g->tournament_count + 1,
                           sizeof *g->tournaments)))
            goto done;
          datamunge_optim_NSGA2Tournament* r = &g->tournaments[g->tournament_count++];
          r->first = (size_t)a;
          r->second = (size_t)b;
          r->winner = winner;
          r->rank_first = rank[a];
          r->rank_second = rank[b];
          r->crowding_first = crowding[a];
          r->crowding_second = crowding[b];
        }
        parent[t] = winner;
      }
      ++out->work.offspring_pairs;
      if (g) {
        if ((s = ns_charge(&capture, 1))) goto done;
        if ((s = ns_grow((void**)&g->parents, &parent_cap, g->parent_count + 1, sizeof *g->parents))) goto done;
        datamunge_optim_NSGA2ParentPair* r = &g->parents[g->parent_count++];
        r->first_parent = parent[0];
        r->second_parent = parent[1];
        r->first_child = N + offspring;
        r->second_child = N + offspring + 1;
      }
      double* c1 = cx + (N + offspring) * n;
      double* c2 = c1 + n;
      if ((s = datamunge_optim_sbx_crossover(cx + parent[0] * n, cx + parent[1] * n, c1, c2, n, lower, upper,
                                             o.crossover_rate, o.eta_crossover, &src)))
        goto done;
      if ((s = datamunge_optim_polynomial_mutation(c1, n, lower, upper, mutation, o.eta_mutation, &src))) goto done;
      if ((s = datamunge_optim_polynomial_mutation(c2, n, lower, upper, mutation, o.eta_mutation, &src))) goto done;
      rank[N + offspring] = 0, crowding[N + offspring] = 0;
      if ((s = ns_evaluate(&st, c1, N + offspring))) goto done;
      ++offspring;
      rank[N + offspring] = 0, crowding[N + offspring] = 0;
      if ((s = ns_evaluate(&st, c2, N + offspring))) goto done;
      ++offspring;
    }
    ns_cohort c = {2 * N, m, (const double* const*)rows, NULL, n, cx, rank, crowding};
    if ((s = ns_partition_run(&c, 1, N, g ? &g->combined : NULL, &capture, &part))) goto done;
    if ((s = ns_accumulate(&out->work, &part.work))) goto done;
    if (g) {
      if ((s = ns_charge(&capture, part.selected_count))) goto done;
      if ((s = ns_array((void**)&g->selected, part.selected_count, sizeof *g->selected))) goto done;
      memcpy(g->selected, part.selected, part.selected_count * sizeof *g->selected);
      g->selected_count = part.selected_count;
    }
    for (size_t r = 0; r < N; ++r) {
      const size_t i = part.selected[r];
      memcpy(tx + r * n, cx + i * n, n * sizeof *tx);
      memcpy(tf + r * m, st.cf + i * m, m * sizeof *tf);
      trank[r] = rank[i];
      tcrowd[r] = crowding[i];
    }
    memcpy(cx, tx, N * n * sizeof *cx);
    memcpy(st.cf, tf, N * m * sizeof *tf);
    memcpy(rank, trank, N * sizeof *rank);
    memcpy(crowding, tcrowd, N * sizeof *crowding);
    ns_partition_free(&part);
  }
  if ((s = ns_array((void**)&out->population_x, N * n, sizeof *out->population_x))) goto done;
  if ((s = ns_array((void**)&out->population_f, N * m, sizeof *out->population_f))) goto done;
  memcpy(out->population_x, cx, N * n * sizeof *cx);
  memcpy(out->population_f, st.cf, N * m * sizeof *st.cf);
  if ((s = ns_array((void**)&out->front, N, sizeof *out->front))) goto done;
  if ((s = ns_array((void**)&front_sizes, N, sizeof *front_sizes))) goto done;
  for (size_t i = 0; i < N; ++i) front_sizes[i] = m;
  datamunge_optim_non_dominated_front((const double* const*)rows, front_sizes, N, out->front, &out->front_count);
  if (trace) {
    size_t units = 0;
    if ((s = ns_add(n, m, &units)) || (s = ns_add(1, units, &units))) goto done;
    for (size_t i = 0; i < N + out->front_count; ++i)
      if ((s = ns_charge(&capture, units))) goto done;
    trace->captured_entries = capture.used;
  }
done:
  ns_partition_free(&part);
  datamunge_free(cx);
  datamunge_free(rank);
  datamunge_free(crowding);
  datamunge_free((void*)rows);
  datamunge_free(tx);
  datamunge_free(tf);
  datamunge_free(trank);
  datamunge_free(tcrowd);
  datamunge_free(front_sizes);
  datamunge_free(st.cf);
  if (s) {
    datamunge_optim_NSGA2Run_free(out);
    datamunge_optim_NSGA2Trace_free(trace);
  }
  return s;
}

/* ------------------------------------------------------------------ demos and presentation */

void datamunge_optim_nsga2_demo_points(double objectives[12]) {
  static const double p[12] = {.1, .9, .3, .4, .6, .2, .9, .1, .5, .6, .8, .5};
  memcpy(objectives, p, sizeof p);
}

void datamunge_optim_nsga2_truncation_points(double objectives[12]) {
  static const double p[12] = {0, 1, .2, .8, .4, .6, .6, .4, .8, .2, 1, 0};
  memcpy(objectives, p, sizeof p);
}

static int ns_first_objective_less(const void* ctx, size_t a, size_t b) {
  const double* const* f = (const double* const*)ctx;
  return f[a][0] < f[b][0];
}

datamunge_status datamunge_optim_nsga2_sorted_front(const double* const* objectives, const size_t* objective_sizes,
                                                    const double* const* coordinates, const size_t* coordinate_sizes,
                                                    size_t count, size_t* order) {
  for (size_t i = 0; i < count; ++i) {
    if (!objective_sizes[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II presentation: missing objective");
    for (size_t k = 0; k < objective_sizes[i]; ++k)
      if (!isfinite(objectives[i][k]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II presentation: nonfinite objective");
    const size_t xs = coordinates ? coordinate_sizes[i] : 0;
    for (size_t j = 0; j < xs; ++j)
      if (!isfinite(coordinates[i][j]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NSGA-II presentation: nonfinite coordinates");
  }
  size_t* tmp = NULL;
  DATAMUNGE_TRY(ns_array((void**)&tmp, count, sizeof *tmp));
  for (size_t i = 0; i < count; ++i) order[i] = i;
  ns_sort(order, tmp, count, ns_first_objective_less, objectives);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}
