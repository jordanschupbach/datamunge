/** @file path_relink.c
 *  @brief Greedy path relinking over type-erased states (see path_relink.h). */
#include <datamunge/optim/path_relink.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char k_nonfinite[] = "Neighborhood loss must be finite";

/** @brief A signed distance: all negative values compare alike. */
typedef struct Distance {
  uint64_t magnitude; /**< Absolute value (meaningless when negative). */
  int negative;       /**< Nonzero below zero. */
} Distance;

static datamunge_status measure(const datamunge_optim_PathRelinkDistance* d, const void* from, const void* to,
                                Distance* out) {
  uint64_t magnitude = 0;
  int negative = 0;
  DATAMUNGE_TRY(d->distance(d->user, from, to, &magnitude, &negative));
  out->magnitude = magnitude;
  out->negative = negative != 0;
  return DATAMUNGE_OK;
}

static int positive(Distance d) { return !d.negative && d.magnitude > 0; }

/** @brief a >= b where b is positive. */
static int not_below(Distance a, Distance b) { return !a.negative && a.magnitude >= b.magnitude; }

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

datamunge_status datamunge_optim_relink(void** current, const void* guide,
                                        const datamunge_optim_NeighborhoodObjective* objective,
                                        const datamunge_optim_PathRelinkDistance* distance,
                                        const datamunge_optim_NeighborhoodScan* scan, size_t cap,
                                        datamunge_random_Source* rng, datamunge_optim_NeighborhoodResult* budget,
                                        int* reached) {
  const datamunge_optim_ObjectType* type = &budget->type;
  Distance remaining;
  datamunge_status st;
  *reached = 0;
  DATAMUNGE_TRY(measure(distance, *current, guide, &remaining));
  while (positive(remaining) && budget->evaluations < cap) {
    void* chosen = NULL;
    Distance chosen_distance = remaining;
    double chosen_value = INFINITY;
    void* cursor = NULL;
    DATAMUNGE_TRY(scan->open(scan->user, *current, 0, rng, &cursor));
    for (;;) {
      const void* move = NULL;
      void* trial = NULL;
      Distance next = {0, 0};
      double value = 0;
      st = scan->next(scan->user, cursor, &move);
      if (st != DATAMUNGE_OK || !move) break;
      if (budget->evaluations == cap) break;
      st = datamunge_optim_object_clone(type, *current, &trial);
      if (st == DATAMUNGE_OK) st = scan->apply(scan->user, trial, move);
      if (st == DATAMUNGE_OK) st = measure(distance, trial, guide, &next);
      if (st == DATAMUNGE_OK && not_below(next, remaining)) {
        datamunge_optim_object_delete(type, trial);
        continue;
      }
      if (st == DATAMUNGE_OK) st = budget_evaluate(objective, budget, trial, &value);
      if (st == DATAMUNGE_OK && value < chosen_value) {
        datamunge_optim_object_delete(type, chosen);
        chosen = trial;
        trial = NULL;
        chosen_distance = next;
        chosen_value = value;
      }
      datamunge_optim_object_delete(type, trial);
      if (st != DATAMUNGE_OK) break;
    }
    scan->close(scan->user, cursor);
    if (st != DATAMUNGE_OK) {
      datamunge_optim_object_delete(type, chosen);
      return st;
    }
    if (!chosen) break;
    datamunge_optim_object_delete(type, *current);
    *current = chosen;
    remaining = chosen_distance;
    ++budget->accepted;
  }
  *reached = !remaining.negative && remaining.magnitude == 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_path_relink(
    const datamunge_optim_ObjectType* state_type, const void* initial, const void* guide,
    const datamunge_optim_NeighborhoodObjective* objective, const datamunge_optim_PathRelinkDistance* distance,
    const datamunge_optim_NeighborhoodScan* scan, size_t evaluations, uint64_t seed, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out, int* reached_guide) {
  datamunge_optim_NeighborhoodResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  void* current = NULL;
  double value = 0;
  int reached = 0;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  *reached_guide = 0;
  if (evaluations == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Path relinking requires a positive budget");
  memset(&result, 0, sizeof result);
  result.type = *state_type;
  result.value = INFINITY;
  result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  st = datamunge_optim_object_clone(state_type, initial, &result.best);
  if (st == DATAMUNGE_OK) st = budget_evaluate(objective, &result, initial, &value);
  if (st == DATAMUNGE_OK) st = datamunge_optim_object_clone(state_type, initial, &current);
  if (st == DATAMUNGE_OK) {
    rng = nb_stream(rng, seed, &engine, &own);
    st = datamunge_optim_relink(&current, guide, objective, distance, scan, evaluations, rng, &result, &reached);
  }
  datamunge_optim_object_delete(state_type, current);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&result);
    return st;
  }
  if (result.evaluations < evaluations) result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
  *out = result;
  *reached_guide = reached;
  return DATAMUNGE_OK;
}
