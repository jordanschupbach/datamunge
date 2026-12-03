/** @file tabu_search.c
 *  @brief Tabu and reactive tabu search over type-erased states (see tabu_search.h). Escape
 *         selection draws datamunge_random_uniform_u64() where the C++ code used
 *         std::uniform_int_distribution; visited-state identifiers live in a private hash table
 *         (the C++ code used std::unordered_map; only lookups are observable). */
#include <datamunge/optim/tabu_search.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char k_nonfinite[] = "Tabu search loss must be finite";

datamunge_optim_TabuOptions datamunge_optim_TabuOptions_default(void) {
  datamunge_optim_TabuOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.tenure = 5;
  return o;
}

datamunge_optim_ReactiveTabuOptions datamunge_optim_ReactiveTabuOptions_default(void) {
  datamunge_optim_ReactiveTabuOptions o;
  o.tabu = datamunge_optim_TabuOptions_default();
  o.minimum_tenure = 1;
  o.maximum_tenure = 20;
  o.quiet_period = 10;
  o.repeats_before_escape = 3;
  return o;
}

/* ---- Visited states (reactive tabu) ---------------------------------------------------------- */

/** @brief One visited state. */
typedef struct Visit {
  uint64_t hash;  /**< Identifier hash. */
  void* id;       /**< Owned identifier. */
  size_t last;    /**< Previous accepted-move index. */
  size_t repeats; /**< Repetitions since the last escape at this state. */
} Visit;

/** @brief Reactive tenure state and the visited-state table. */
typedef struct Reactive {
  const datamunge_optim_TabuStateKey* key;     /**< Identity callbacks. */
  const datamunge_optim_ReactiveTabuOptions* o; /**< Controls. */
  Visit* visits;      /**< Visits in insertion order. */
  size_t count;       /**< Their number. */
  size_t capacity;    /**< Allocated visits. */
  size_t* slots;      /**< Open-addressing table of visit index + 1 (0 = empty). */
  size_t slot_count;  /**< Table size (power of two, or 0). */
  size_t tenure;      /**< Current tenure. */
  size_t last_increase; /**< Turn of the last tenure change. */
  size_t walk;        /**< Remaining escape steps. */
  long double cycle_length; /**< Moving average of cycle lengths. */
} Reactive;

/** @brief Releases the table and its identifiers. */
static void reactive_free(Reactive* r) {
  size_t i;
  for (i = 0; i < r->count; ++i) datamunge_optim_object_delete(&r->key->type, r->visits[i].id);
  datamunge_free(r->visits);
  datamunge_free(r->slots);
}

/** @brief Rebuilds the slot table with @p size slots. */
static datamunge_status reactive_rehash(Reactive* r, size_t size) {
  size_t* slots = (size_t*)datamunge_calloc(size, sizeof(size_t));
  size_t i;
  if (!slots) return datamunge_optim_object_no_memory();
  for (i = 0; i < r->count; ++i) {
    size_t s = (size_t)r->visits[i].hash & (size - 1);
    while (slots[s]) s = (s + 1) & (size - 1);
    slots[s] = i + 1;
  }
  datamunge_free(r->slots);
  r->slots = slots;
  r->slot_count = size;
  return DATAMUNGE_OK;
}

/** @brief Finds or inserts the visit of @p current's identifier (try_emplace with Visit{turn, 0}). */
static datamunge_status reactive_visit(Reactive* r, const void* current, size_t turn, Visit** visit, int* inserted) {
  const datamunge_optim_TabuStateKey* k = r->key;
  void* id = datamunge_optim_object_alloc(&k->type);
  uint64_t h = 0;
  size_t s;
  datamunge_status st;
  if (!id) return datamunge_optim_object_no_memory();
  st = k->key(k->user, current, id);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_object_release(id);
    return st;
  }
  st = k->hash(k->user, id, &h);
  if (st != DATAMUNGE_OK) goto fail;
  if (r->slot_count) {
    for (s = (size_t)h & (r->slot_count - 1); r->slots[s]; s = (s + 1) & (r->slot_count - 1)) {
      Visit* v = &r->visits[r->slots[s] - 1];
      int eq = 0;
      if (v->hash != h) continue;
      st = k->equal(k->user, id, v->id, &eq);
      if (st != DATAMUNGE_OK) goto fail;
      if (eq) {
        datamunge_optim_object_delete(&k->type, id);
        *visit = v;
        *inserted = 0;
        return DATAMUNGE_OK;
      }
    }
  }
  if (r->count == r->capacity) {
    const size_t cap = r->capacity ? 2 * r->capacity : 16;
    Visit* grown = (Visit*)datamunge_realloc(r->visits, cap * sizeof(Visit));
    if (!grown) {
      st = datamunge_optim_object_no_memory();
      goto fail;
    }
    r->visits = grown;
    r->capacity = cap;
  }
  if (2 * (r->count + 1) > r->slot_count) {
    st = reactive_rehash(r, r->slot_count ? 2 * r->slot_count : 32);
    if (st != DATAMUNGE_OK) goto fail;
  }
  r->visits[r->count].hash = h;
  r->visits[r->count].id = id;
  r->visits[r->count].last = turn;
  r->visits[r->count].repeats = 0;
  s = (size_t)h & (r->slot_count - 1);
  while (r->slots[s]) s = (s + 1) & (r->slot_count - 1);
  r->slots[s] = ++r->count;
  *visit = &r->visits[r->count - 1];
  *inserted = 1;
  return DATAMUNGE_OK;
fail:
  datamunge_optim_object_delete(&k->type, id);
  return st;
}

/** @brief Observes recurrence, learns the tenure and requests an escape if needed. */
static datamunge_status reactive_step(Reactive* r, const void* current, size_t turn, size_t* tenure, int* escape) {
  const datamunge_optim_ReactiveTabuOptions* o = r->o;
  Visit* visit = NULL;
  int inserted = 0;
  DATAMUNGE_TRY(reactive_visit(r, current, turn, &visit, &inserted));
  if (!inserted) {
    r->cycle_length = nb_lerpl(r->cycle_length, (long double)(turn - visit->last), 0.1L);
    visit->last = turn;
    if (r->tenure < o->maximum_tenure) {
      const size_t step = 1 < r->tenure / 10 ? r->tenure / 10 : 1;
      const size_t room = o->maximum_tenure - r->tenure;
      r->tenure += step < room ? step : room;
    }
    r->last_increase = turn;
    if (++visit->repeats >= o->repeats_before_escape) {
      const long double rounded = roundl(r->cycle_length);
      const long double cap = (long double)o->tabu.evaluations;
      const long double length = cap < rounded ? cap : rounded;
      const size_t steps = (size_t)length;
      r->walk = r->walk < steps ? steps : r->walk;
      visit->repeats = 0;
    }
  } else if (turn - r->last_increase >= o->quiet_period && r->tenure > o->minimum_tenure) {
    --r->tenure;
    r->last_increase = turn;
  }
  *escape = r->walk != 0;
  if (*escape) --r->walk;
  *tenure = r->tenure;
  return DATAMUNGE_OK;
}

/* ---- The common tabu loop -------------------------------------------------------------------- */

/** @brief Remembered inverse keys, oldest first (a ring of at most @c cap keys). */
typedef struct Memory {
  void** keys;  /**< Ring storage. */
  size_t cap;   /**< Capacity (history limit). */
  size_t head;  /**< Index of the oldest key. */
  size_t size;  /**< Keys held. */
} Memory;

/** @brief The @p k-th oldest key. */
static void* memory_at(const Memory* m, size_t k) { return m->keys[(m->head + k) % m->cap]; }

/** @brief Runs a scan per accepted move with a fixed (reactive == NULL) or reactive tenure. */
static datamunge_status tabu_loop(const datamunge_optim_ObjectType* state_type, const void* initial,
                                  const datamunge_optim_NeighborhoodObjective* objective,
                                  const datamunge_optim_NeighborhoodScan* scan, const datamunge_optim_TabuKeys* keys,
                                  Reactive* reactive, size_t history_limit, const datamunge_optim_TabuOptions* o,
                                  datamunge_random_Source* rng, datamunge_optim_NeighborhoodResult* out) {
  datamunge_optim_NeighborhoodResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  Memory memory = {NULL, history_limit, 0, 0};
  void* current = NULL;
  void* forward = NULL; /* raw storage for forward keys */
  datamunge_status st = DATAMUNGE_OK;
  size_t k;
  if (o->evaluations == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tabu search budget must be positive");
  memset(&result, 0, sizeof result);
  result.type = *state_type;
  result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  /* The C++ result copies the start before scoring it. */
  DATAMUNGE_TRY(datamunge_optim_object_clone(state_type, initial, &result.best));
  st = nb_score(objective, initial, k_nonfinite, &result.value);
  if (st != DATAMUNGE_OK) goto done;
  result.evaluations = 1;
  st = datamunge_optim_object_clone(state_type, initial, &current);
  if (st != DATAMUNGE_OK) goto done;
  if (history_limit) {
    memory.keys = (void**)datamunge_calloc(history_limit, sizeof(void*));
    if (!memory.keys) {
      st = datamunge_optim_object_no_memory();
      goto done;
    }
  }
  forward = datamunge_optim_object_alloc(&keys->forward);
  if (!forward) {
    st = datamunge_optim_object_no_memory();
    goto done;
  }
  rng = nb_stream(rng, o->seed, &engine, &own);

  while (result.evaluations < o->evaluations) {
    size_t tenure = o->tenure, timed_out, eligible = 0;
    int escape = 0;
    const double record = result.value;
    void* cursor = NULL;
    void* selected = NULL;
    void* selected_inverse = NULL;
    double selected_value = 0;
    if (reactive) {
      st = reactive_step(reactive, current, result.accepted, &tenure, &escape);
      if (st != DATAMUNGE_OK) goto done;
    }
    timed_out = (memory.size < tenure ? tenure : memory.size) - tenure;
    st = scan->open(scan->user, current, 0, rng, &cursor);
    if (st != DATAMUNGE_OK) goto done;
    for (;;) {
      const void* move = NULL;
      void* inverse = NULL;
      void* candidate = NULL;
      double value = 0;
      int tabu = 0, take;
      st = scan->next(scan->user, cursor, &move);
      if (st != DATAMUNGE_OK || !move) break;
      if (result.evaluations == o->evaluations) break;
      inverse = datamunge_optim_object_alloc(&keys->inverse);
      if (!inverse) {
        st = datamunge_optim_object_no_memory();
        break;
      }
      st = keys->keys(keys->user, current, move, forward, inverse);
      if (st != DATAMUNGE_OK) {
        datamunge_optim_object_release(inverse);
        break;
      }
      st = datamunge_optim_object_clone(state_type, current, &candidate);
      if (st == DATAMUNGE_OK) st = scan->apply(scan->user, candidate, move);
      if (st == DATAMUNGE_OK) st = nb_score(objective, candidate, k_nonfinite, &value);
      if (st == DATAMUNGE_OK) {
        ++result.evaluations;
        if (value < result.value) st = nb_set_best(&result, candidate, value);
      }
      if (st == DATAMUNGE_OK && !escape && value >= record) {
        for (k = timed_out; k < memory.size; ++k) {
          st = keys->equal(keys->user, memory_at(&memory, k), forward, &tabu);
          if (st != DATAMUNGE_OK || tabu) break;
        }
      }
      take = 0;
      if (st == DATAMUNGE_OK && !tabu) {
        ++eligible;
        if (!selected) {
          take = 1;
        } else if (escape) {
          uint64_t pick = 0;
          st = datamunge_random_uniform_u64(rng, 1, (uint64_t)eligible, &pick);
          take = st == DATAMUNGE_OK && pick == 1;
        } else {
          take = value < selected_value;
        }
      }
      if (take) {
        datamunge_optim_object_delete(state_type, selected);
        datamunge_optim_object_delete(&keys->inverse, selected_inverse);
        selected = candidate;
        selected_inverse = inverse;
        selected_value = value;
      } else {
        datamunge_optim_object_delete(state_type, candidate);
        datamunge_optim_object_delete(&keys->inverse, inverse);
      }
      if (keys->forward.destroy) keys->forward.destroy(keys->forward.ctx, forward);
      if (st != DATAMUNGE_OK) break;
    }
    scan->close(scan->user, cursor);
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_delete(state_type, selected);
      datamunge_optim_object_delete(&keys->inverse, selected_inverse);
      goto done;
    }
    if (!selected) {
      if (result.evaluations < o->evaluations) result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
      break;
    }
    datamunge_optim_object_delete(state_type, current);
    current = selected;
    if (history_limit != 0) {
      if (memory.size == history_limit) {
        datamunge_optim_object_delete(&keys->inverse, memory.keys[memory.head]);
        memory.head = (memory.head + 1) % memory.cap;
        --memory.size;
      }
      memory.keys[(memory.head + memory.size) % memory.cap] = selected_inverse;
      ++memory.size;
    } else {
      datamunge_optim_object_delete(&keys->inverse, selected_inverse);
    }
    ++result.accepted;
  }

done:
  for (k = 0; k < memory.size; ++k) datamunge_optim_object_delete(&keys->inverse, memory_at(&memory, k));
  datamunge_free((void*)memory.keys);
  datamunge_optim_object_release(forward);
  datamunge_optim_object_delete(state_type, current);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_tabu_search(const datamunge_optim_ObjectType* state_type, const void* initial,
                                             const datamunge_optim_NeighborhoodObjective* objective,
                                             const datamunge_optim_NeighborhoodScan* scan,
                                             const datamunge_optim_TabuKeys* keys,
                                             const datamunge_optim_TabuOptions* options, datamunge_random_Source* rng,
                                             datamunge_optim_NeighborhoodResult* out) {
  memset(out, 0, sizeof *out);
  return tabu_loop(state_type, initial, objective, scan, keys, NULL, options->tenure, options, rng, out);
}

datamunge_status datamunge_optim_reactive_tabu_search(const datamunge_optim_ObjectType* state_type,
                                                      const void* initial,
                                                      const datamunge_optim_NeighborhoodObjective* objective,
                                                      const datamunge_optim_NeighborhoodScan* scan,
                                                      const datamunge_optim_TabuKeys* keys,
                                                      const datamunge_optim_TabuStateKey* state_key,
                                                      const datamunge_optim_ReactiveTabuOptions* o,
                                                      datamunge_random_Source* rng,
                                                      datamunge_optim_NeighborhoodResult* out) {
  Reactive reactive;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  if (o->minimum_tenure > o->tabu.tenure || o->tabu.tenure > o->maximum_tenure || o->quiet_period == 0 ||
      o->repeats_before_escape == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid reactive tabu controls");
  memset(&reactive, 0, sizeof reactive);
  reactive.key = state_key;
  reactive.o = o;
  reactive.tenure = o->tabu.tenure;
  reactive.cycle_length = 1;
  st = tabu_loop(state_type, initial, objective, scan, keys, &reactive, o->maximum_tenure, &o->tabu, rng, out);
  reactive_free(&reactive);
  return st;
}
