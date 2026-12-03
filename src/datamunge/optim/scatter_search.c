/** @file scatter_search.c
 *  @brief Scatter search over type-erased states (see scatter_search.h). The pool is ordered by a
 *         stable merge sort on loss (the C++ code used std::stable_sort; the order is the same). */
#include <datamunge/optim/scatter_search.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char k_nonfinite[] = "Neighborhood loss must be finite";

datamunge_optim_ScatterSearchOptions datamunge_optim_ScatterSearchOptions_default(void) {
  datamunge_optim_ScatterSearchOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.reference_size = 8;
  o.quality_size = 4;
  o.diversification_batch = 12;
  return o;
}

/** @brief A scored reference candidate (C++ detail::ScatterMember). */
typedef struct Member {
  void* point;  /**< Owned state. */
  double value; /**< Observed loss. */
} Member;

/** @brief A growable owned array of members. */
typedef struct Pool {
  Member* data;    /**< Members. */
  size_t size;     /**< Used. */
  size_t capacity; /**< Allocated. */
} Pool;

static datamunge_status pool_push(Pool* p, void* point, double value) {
  if (p->size == p->capacity) {
    size_t capacity = p->capacity ? 2 * p->capacity : 16;
    Member* data = NULL;
    if (capacity <= SIZE_MAX / sizeof(Member)) data = (Member*)datamunge_realloc(p->data, capacity * sizeof(Member));
    if (!data) return datamunge_optim_object_no_memory();
    p->data = data;
    p->capacity = capacity;
  }
  p->data[p->size].point = point;
  p->data[p->size].value = value;
  ++p->size;
  return DATAMUNGE_OK;
}

static void pool_clear(Pool* p, const datamunge_optim_ObjectType* type) {
  size_t i;
  for (i = 0; i < p->size; ++i) datamunge_optim_object_delete(type, p->data[i].point);
  p->size = 0;
}

/** @brief The tracking objective: the original loss, also remembering the lowest finite loss scored
 *         while capturing (the best state of the current path). */
typedef struct Tracker {
  const datamunge_optim_NeighborhoodObjective* inner; /**< Original objective. */
  const datamunge_optim_ObjectType* type;             /**< State type. */
  int capture;                                        /**< Nonzero while relinking. */
  void* best;                                         /**< Path best (owned), or NULL. */
  double value;                                       /**< Its loss. */
} Tracker;

static datamunge_status track_score(void* user, const void* state, double* loss) {
  Tracker* t = (Tracker*)user;
  double value = 0;
  DATAMUNGE_TRY(t->inner->score(t->inner->user, state, &value));
  if (t->capture && isfinite(value) && (!t->best || value < t->value)) {
    void* copy = NULL;
    DATAMUNGE_TRY(datamunge_optim_object_clone(t->type, state, &copy));
    datamunge_optim_object_delete(t->type, t->best);
    t->best = copy;
    t->value = value;
  }
  *loss = value;
  return DATAMUNGE_OK;
}

/** @brief Scores @p point, counts the call and updates the incumbent (C++ NeighborhoodBudget::evaluate). */
static datamunge_status budget_evaluate(const datamunge_optim_NeighborhoodObjective* objective,
                                        datamunge_optim_NeighborhoodResult* budget, const void* point, double* out) {
  double value = 0;
  DATAMUNGE_TRY(nb_score(objective, point, k_nonfinite, &value));
  ++budget->evaluations;
  if (value < budget->value) DATAMUNGE_TRY(nb_set_best(budget, point, value));
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Stable bottom-up merge sort of @p a by ascending value, using @p tmp (same size). */
static void stable_sort_members(Member* a, Member* tmp, size_t n) {
  size_t width;
  Member* src = a;
  Member* dst = tmp;
  for (width = 1; width < n; width = width > n / 2 ? n : 2 * width) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo < width ? n : lo + width;
      const size_t hi = n - mid < width ? n : mid + width;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = src[j].value < src[i].value ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    {
      Member* t = src;
      src = dst;
      dst = t;
    }
  }
  if (src != a) memcpy(a, src, n * sizeof(Member));
}

/** @brief Replaces the pool by the quality subset followed by farthest-first additions
 *         (C++ detail::choose_references); unselected members are destroyed. */
static datamunge_status choose_references(Pool* pool, const datamunge_optim_ObjectType* type,
                                          const datamunge_optim_PathRelinkDistance* distance, size_t capacity,
                                          size_t quality) {
  const size_t n = pool->size;
  Member* tmp = NULL;
  unsigned char* available = NULL;
  size_t* selected = NULL;
  size_t count = 0, i;
  datamunge_status st = DATAMUNGE_OK;
  if (n <= SIZE_MAX / sizeof(Member)) {
    tmp = (Member*)datamunge_alloc(n * sizeof(Member) + 1);
    available = (unsigned char*)datamunge_alloc(n + 1);
    selected = (size_t*)datamunge_alloc(n * sizeof(size_t) + 1);
  }
  if (!tmp || !available || !selected) {
    st = datamunge_optim_object_no_memory();
    goto done;
  }
  stable_sort_members(pool->data, tmp, n);
  memset(available, 1, n);
  while (count < capacity) {
    size_t next = n, max_separation = 0;
    for (i = 0; i < n; ++i) {
      size_t separation = SIZE_MAX, s;
      if (!available[i]) continue;
      for (s = 0; s < count; ++s) {
        uint64_t magnitude = 0;
        int negative = 0;
        size_t d;
        st = distance->distance(distance->user, pool->data[i].point, pool->data[selected[s]].point, &magnitude,
                                &negative);
        if (st != DATAMUNGE_OK) goto done;
        d = (size_t)magnitude;
        separation = d < separation ? d : separation;
      }
      if (separation == 0) continue;
      if (next == n || separation > max_separation) {
        next = i;
        max_separation = separation;
      }
      if (count < quality) break;
    }
    if (next == n) break;
    selected[count++] = next;
    available[next] = 0;
  }
  /* Keep the selected members, in selection order, and destroy the rest. */
  for (i = 0; i < count; ++i) tmp[i] = pool->data[selected[i]];
  for (i = 0; i < n; ++i)
    if (available[i]) datamunge_optim_object_delete(type, pool->data[i].point);
  memcpy(pool->data, tmp, count * sizeof(Member));
  pool->size = count;

done:
  datamunge_free(tmp);
  datamunge_free(available);
  datamunge_free(selected);
  return st;
}

/** @brief Generates a state into new storage; *state is NULL without one. */
static datamunge_status diversify_state(const datamunge_optim_ObjectType* type,
                                        const datamunge_optim_ScatterDiversify* diversify,
                                        datamunge_random_Source* rng, void** state) {
  int has_state = 0;
  datamunge_status st;
  void* storage = datamunge_optim_object_alloc(type);
  *state = NULL;
  if (!storage) return datamunge_optim_object_no_memory();
  st = diversify->diversify(diversify->user, rng, storage, &has_state);
  if (st != DATAMUNGE_OK || !has_state) {
    if (st != DATAMUNGE_OK && has_state && type->destroy) type->destroy(type->ctx, storage);
    datamunge_optim_object_release(storage);
    return st;
  }
  *state = storage;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_scatter_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_ScatterDiversify* diversify,
    const datamunge_optim_PathRelinkDistance* distance, const datamunge_optim_NeighborhoodScan* forward,
    void (*set_guide)(void* user, const void* guide), const datamunge_optim_ScatterSearchOptions* o,
    datamunge_random_Source* rng, datamunge_optim_NeighborhoodResult* out) {
  datamunge_optim_NeighborhoodResult result;
  datamunge_optim_NeighborhoodObjective tracking;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  Tracker tracker;
  Pool pool = {NULL, 0, 0};
  void* point = NULL;
  double value = 0;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  if (o->evaluations == 0 || o->reference_size == 0 || o->quality_size == 0 || o->quality_size > o->reference_size ||
      o->diversification_batch == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid scatter search budget or reference-set controls");
  tracker.inner = objective;
  tracker.type = state_type;
  tracker.capture = 0;
  tracker.best = NULL;
  tracker.value = 0;
  tracking.score = &track_score;
  tracking.user = &tracker;
  memset(&result, 0, sizeof result);
  result.type = *state_type;
  result.value = INFINITY;
  result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  st = datamunge_optim_object_clone(state_type, initial, &result.best);
  if (st == DATAMUNGE_OK) st = budget_evaluate(&tracking, &result, initial, &value);
  if (st == DATAMUNGE_OK) st = datamunge_optim_object_clone(state_type, initial, &point);
  if (st == DATAMUNGE_OK) {
    st = pool_push(&pool, point, value);
    if (st != DATAMUNGE_OK) datamunge_optim_object_delete(state_type, point);
  }
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);

  while (result.evaluations < o->evaluations) {
    const size_t before = result.evaluations;
    size_t i, j, refs;
    for (i = 0; i < o->diversification_batch && result.evaluations < o->evaluations; ++i) {
      st = diversify_state(state_type, diversify, rng, &point);
      if (st != DATAMUNGE_OK) goto done;
      if (!point) break;
      st = budget_evaluate(&tracking, &result, point, &value);
      if (st == DATAMUNGE_OK) st = pool_push(&pool, point, value);
      if (st != DATAMUNGE_OK) {
        datamunge_optim_object_delete(state_type, point);
        goto done;
      }
    }
    st = choose_references(&pool, state_type, distance, o->reference_size, o->quality_size);
    if (st != DATAMUNGE_OK) goto done;
    refs = pool.size;
    tracker.capture = 1;
    for (i = 0; i < refs && result.evaluations < o->evaluations; ++i) {
      for (j = i + 1; j < refs && result.evaluations < o->evaluations; ++j) {
        const int i_better = pool.data[i].value <= pool.data[j].value;
        const void* guide = pool.data[i_better ? i : j].point;
        void* current = NULL;
        int reached = 0;
        st = datamunge_optim_object_clone(state_type, pool.data[i_better ? j : i].point, &current);
        if (st != DATAMUNGE_OK) goto done;
        datamunge_optim_object_delete(state_type, tracker.best);
        tracker.best = NULL;
        if (set_guide) set_guide(forward->user, guide);
        st = datamunge_optim_relink(&current, guide, &tracking, distance, forward, o->evaluations, rng, &result,
                                    &reached);
        datamunge_optim_object_delete(state_type, current);
        if (st != DATAMUNGE_OK) goto done;
        if (tracker.best) {
          st = pool_push(&pool, tracker.best, tracker.value);
          if (st != DATAMUNGE_OK) goto done;
          tracker.best = NULL;
        }
      }
    }
    tracker.capture = 0;
    if (result.evaluations == before) {
      result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
      break;
    }
  }

done:
  datamunge_optim_object_delete(state_type, tracker.best);
  pool_clear(&pool, state_type);
  datamunge_free(pool.data);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}
