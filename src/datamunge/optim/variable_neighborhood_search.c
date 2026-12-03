/** @file variable_neighborhood_search.c
 *  @brief Variable-neighborhood descent, basic and reduced VNS and iterated local search over
 *         type-erased states (see variable_neighborhood_search.h). A shuffled descent order is a
 *         Fisher-Yates pass over datamunge_random_uniform_u64() (replaces std::shuffle). */
#include <datamunge/optim/variable_neighborhood_search.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char k_nonfinite[] = "Neighborhood loss must be finite";

datamunge_optim_VariableNeighborhoodOptions datamunge_optim_VariableNeighborhoodOptions_default(void) {
  datamunge_optim_VariableNeighborhoodOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.neighborhoods = 1;
  o.shuffle_order = 0;
  return o;
}

/** @brief One shared evaluator, budget and incumbent (C++ detail::NeighborhoodBudget). */
typedef struct Budget {
  const datamunge_optim_NeighborhoodObjective* objective; /**< Loss. */
  size_t cap;                                             /**< Maximum evaluations. */
  datamunge_optim_NeighborhoodResult result;              /**< Incumbent and work. */
} Budget;

/** @brief Scores @p point, counts the call and updates the incumbent. */
static datamunge_status budget_evaluate(Budget* b, const void* point, double* out) {
  double value = 0;
  DATAMUNGE_TRY(nb_score(b->objective, point, k_nonfinite, &value));
  ++b->result.evaluations;
  if (value < b->result.value) DATAMUNGE_TRY(nb_set_best(&b->result, point, value));
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Exhausts first-improvement scans of the neighborhoods in @p order, restarting at the first
 *         after an improvement; *current and *current_value are updated in place. */
static datamunge_status descend(Budget* b, void** current, double* current_value,
                                const datamunge_optim_NeighborhoodScan* scan, const size_t* order, size_t n,
                                datamunge_random_Source* rng) {
  const datamunge_optim_ObjectType* type = &b->result.type;
  size_t k = 0;
  while (k < n && b->result.evaluations < b->cap) {
    int improved = 0;
    void* cursor = NULL;
    void* replaced = NULL;
    datamunge_status st = scan->open(scan->user, *current, order[k], rng, &cursor);
    if (st != DATAMUNGE_OK) return st;
    for (;;) {
      const void* move = NULL;
      void* candidate = NULL;
      double value = 0;
      st = scan->next(scan->user, cursor, &move);
      if (st != DATAMUNGE_OK || !move) break;
      if (b->result.evaluations == b->cap) break;
      st = datamunge_optim_object_clone(type, *current, &candidate);
      if (st == DATAMUNGE_OK) st = scan->apply(scan->user, candidate, move);
      if (st == DATAMUNGE_OK) st = budget_evaluate(b, candidate, &value);
      if (st == DATAMUNGE_OK && value < *current_value) {
        replaced = *current; /* destroyed after the scan closes */
        *current = candidate;
        *current_value = value;
        ++b->result.accepted;
        improved = 1;
        break;
      }
      datamunge_optim_object_delete(type, candidate);
      if (st != DATAMUNGE_OK) break;
    }
    scan->close(scan->user, cursor);
    datamunge_optim_object_delete(type, replaced);
    if (st != DATAMUNGE_OK) return st;
    k = improved ? 0 : k + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Starts a search: the incumbent copy, the scored start and its owned copy. */
static datamunge_status start(Budget* b, const datamunge_optim_ObjectType* state_type, const void* initial,
                              void** current, double* current_value) {
  memset(&b->result, 0, sizeof b->result);
  b->result.type = *state_type;
  b->result.value = INFINITY;
  b->result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  DATAMUNGE_TRY(datamunge_optim_object_clone(state_type, initial, &b->result.best));
  DATAMUNGE_TRY(budget_evaluate(b, initial, current_value));
  return datamunge_optim_object_clone(state_type, initial, current);
}

/** @brief Proposes, copies, applies and scores one outer move; *candidate is NULL without a move. */
static datamunge_status outer_move(Budget* b, const void* current, const datamunge_optim_NeighborhoodProposal* p,
                                   size_t index, datamunge_random_Source* rng, void* move, int* has_move,
                                   void** candidate, double* value) {
  datamunge_status st;
  *candidate = NULL;
  DATAMUNGE_TRY(p->propose(p->user, current, index, rng, move, has_move));
  if (!*has_move) return DATAMUNGE_OK;
  st = datamunge_optim_object_clone(&b->result.type, current, candidate);
  if (st == DATAMUNGE_OK) st = p->apply(p->user, *candidate, move);
  if (st == DATAMUNGE_OK) st = budget_evaluate(b, *candidate, value);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_object_delete(&b->result.type, *candidate);
    *candidate = NULL;
  }
  return st;
}

datamunge_status datamunge_optim_variable_neighborhood_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_NeighborhoodProposal* shake, datamunge_optim_VariableNeighborhoodMethod method,
    const datamunge_optim_VariableNeighborhoodOptions* o, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out) {
  Budget b;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  void* current = NULL;
  void* move = NULL;
  size_t* order = NULL;
  double current_value = 0;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  if (o->evaluations == 0 || o->neighborhoods == 0 ||
      (method != DATAMUNGE_OPTIM_VNS_DESCENT && method != DATAMUNGE_OPTIM_VNS_BASIC &&
       method != DATAMUNGE_OPTIM_VNS_REDUCED))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid variable-neighborhood search controls");
  b.objective = objective;
  b.cap = o->evaluations;
  st = start(&b, state_type, initial, &current, &current_value);
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);
  if (method != DATAMUNGE_OPTIM_VNS_REDUCED) {
    if (o->neighborhoods <= SIZE_MAX / sizeof(size_t))
      order = (size_t*)datamunge_alloc(o->neighborhoods * sizeof(size_t));
    if (!order) {
      st = datamunge_optim_object_no_memory();
      goto done;
    }
  }

  if (method == DATAMUNGE_OPTIM_VNS_DESCENT) {
    st = nb_descent_order(order, o->neighborhoods, o->shuffle_order, rng);
    if (st == DATAMUNGE_OK) st = descend(&b, &current, &current_value, scan, order, o->neighborhoods, rng);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    size_t k = 0, consecutive_empty = 0;
    move = datamunge_optim_object_alloc(&shake->move);
    if (!move) {
      st = datamunge_optim_object_no_memory();
      goto done;
    }
    while (b.result.evaluations < b.cap && consecutive_empty < o->neighborhoods) {
      int has_move = 0;
      void* candidate = NULL;
      double value = 0;
      st = outer_move(&b, current, shake, k, rng, move, &has_move, &candidate, &value);
      if (st != DATAMUNGE_OK) {
        if (has_move && shake->move.destroy) shake->move.destroy(shake->move.ctx, move);
        goto done;
      }
      k = (k + 1) % o->neighborhoods;
      if (!has_move) {
        ++consecutive_empty;
        continue;
      }
      consecutive_empty = 0;
      if (method == DATAMUNGE_OPTIM_VNS_BASIC && b.result.evaluations < b.cap) {
        st = nb_descent_order(order, o->neighborhoods, o->shuffle_order, rng);
        if (st == DATAMUNGE_OK) st = descend(&b, &candidate, &value, scan, order, o->neighborhoods, rng);
      }
      if (st == DATAMUNGE_OK && value < current_value) {
        datamunge_optim_object_delete(state_type, current);
        current = candidate;
        candidate = NULL;
        current_value = value;
        ++b.result.accepted;
        k = 0;
      }
      datamunge_optim_object_delete(state_type, candidate);
      if (shake->move.destroy) shake->move.destroy(shake->move.ctx, move);
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  if (b.result.evaluations < b.cap) b.result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;

done:
  datamunge_optim_object_release(move);
  datamunge_free(order);
  datamunge_optim_object_delete(state_type, current);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&b.result);
    return st;
  }
  *out = b.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_iterated_local_search(const datamunge_optim_ObjectType* state_type,
                                                       const void* initial,
                                                       const datamunge_optim_NeighborhoodObjective* objective,
                                                       const datamunge_optim_NeighborhoodScan* scan,
                                                       const datamunge_optim_NeighborhoodProposal* perturb,
                                                       const datamunge_optim_VariableNeighborhoodOptions* o,
                                                       datamunge_random_Source* rng,
                                                       datamunge_optim_NeighborhoodResult* out) {
  Budget b;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  void* current = NULL;
  void* move = NULL;
  size_t* order = NULL;
  double current_value = 0;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  if (o->evaluations == 0 || o->neighborhoods == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Local search budget and neighborhood count must be positive");
  b.objective = objective;
  b.cap = o->evaluations;
  st = start(&b, state_type, initial, &current, &current_value);
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);
  if (o->neighborhoods <= SIZE_MAX / sizeof(size_t))
    order = (size_t*)datamunge_alloc(o->neighborhoods * sizeof(size_t));
  move = datamunge_optim_object_alloc(&perturb->move);
  if (!order || !move) {
    st = datamunge_optim_object_no_memory();
    goto done;
  }
  st = nb_descent_order(order, o->neighborhoods, o->shuffle_order, rng);
  if (st == DATAMUNGE_OK) st = descend(&b, &current, &current_value, scan, order, o->neighborhoods, rng);
  if (st != DATAMUNGE_OK) goto done;
  while (b.result.evaluations < b.cap) {
    int has_move = 0;
    void* candidate = NULL;
    double value = 0;
    st = outer_move(&b, current, perturb, 0, rng, move, &has_move, &candidate, &value);
    if (st != DATAMUNGE_OK) {
      if (has_move && perturb->move.destroy) perturb->move.destroy(perturb->move.ctx, move);
      goto done;
    }
    if (!has_move) {
      b.result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
      break;
    }
    if (b.result.evaluations < b.cap) {
      st = nb_descent_order(order, o->neighborhoods, o->shuffle_order, rng);
      if (st == DATAMUNGE_OK) st = descend(&b, &candidate, &value, scan, order, o->neighborhoods, rng);
    }
    if (st == DATAMUNGE_OK && value < current_value) {
      datamunge_optim_object_delete(state_type, current);
      current = candidate;
      candidate = NULL;
      current_value = value;
      ++b.result.accepted;
    }
    datamunge_optim_object_delete(state_type, candidate);
    if (perturb->move.destroy) perturb->move.destroy(perturb->move.ctx, move);
    if (st != DATAMUNGE_OK) goto done;
  }

done:
  datamunge_optim_object_release(move);
  datamunge_free(order);
  datamunge_optim_object_delete(state_type, current);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&b.result);
    return st;
  }
  *out = b.result;
  return DATAMUNGE_OK;
}
