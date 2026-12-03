/** @file guided_local_search.c
 *  @brief Guided local search with feature penalties over type-erased states (see guided_local_search.h). */
#include <datamunge/optim/guided_local_search.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const char k_nonfinite[] = "Neighborhood loss must be finite";

datamunge_optim_GuidedLocalOptions datamunge_optim_GuidedLocalOptions_default(void) {
  datamunge_optim_GuidedLocalOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.penalty_strength = 1;
  return o;
}

/** @brief Shared evaluator, budget and incumbent (C++ detail::NeighborhoodBudget). */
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

/** @brief Active feature set of one state. */
typedef struct Features {
  size_t* data; /**< Sorted unique indices (library allocation, may be NULL). */
  size_t n;     /**< Count. */
} Features;

/** @brief qsort order of size_t. */
static int compare_index(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return x < y ? -1 : (y < x ? 1 : 0);
}

/** @brief Calls the features callback, sorts the indices and validates them. */
static datamunge_status active(const datamunge_optim_GuidedLocalFeatures* f, const void* state, size_t n_costs,
                               Features* out) {
  size_t* data = NULL;
  size_t n = 0, i;
  out->data = NULL;
  out->n = 0;
  DATAMUNGE_TRY(f->features(f->user, state, &data, &n));
  if (n > 1) qsort(data, n, sizeof *data, compare_index);
  if (n > 0 && data[n - 1] >= n_costs) goto invalid;
  for (i = 1; i < n; ++i)
    if (data[i - 1] == data[i]) goto invalid;
  out->data = data;
  out->n = n;
  return DATAMUNGE_OK;
invalid:
  datamunge_free(data);
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Active features must contain unique valid indices");
}

/** @brief The augmented loss value + strength * (sum of active penalties), in long double. */
static long double augmented(double value, const Features* f, const size_t* penalties, double strength) {
  long double sum = 0;
  size_t i;
  for (i = 0; i < f->n; ++i) sum += (long double)penalties[f->data[i]];
  return value + (long double)strength * sum;
}

/** @brief Feature utility cost / (1 + penalty), in long double. */
static long double utility(const double* costs, const size_t* penalties, size_t index) {
  return costs[index] / (1 + (long double)penalties[index]);
}

datamunge_status datamunge_optim_guided_local_search(
    const datamunge_optim_ObjectType* state_type, const void* initial,
    const datamunge_optim_NeighborhoodObjective* objective, const double* costs, size_t n_costs,
    const datamunge_optim_GuidedLocalFeatures* features, const datamunge_optim_NeighborhoodScan* scan,
    const datamunge_optim_GuidedLocalOptions* o, datamunge_random_Source* rng,
    datamunge_optim_NeighborhoodResult* out, size_t* penalties) {
  Budget b;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  Features here = {NULL, 0};
  void* current = NULL;
  double value = 0;
  size_t i;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  {
    int bad = o->evaluations == 0 || n_costs == 0 || !(isfinite(o->penalty_strength) && o->penalty_strength > 0);
    for (i = 0; !bad && i < n_costs; ++i) bad = !(isfinite(costs[i]) && costs[i] >= 0);
    if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid guided local search controls or feature costs");
  }
  for (i = 0; i < n_costs; ++i) penalties[i] = 0;
  b.objective = objective;
  b.cap = o->evaluations;
  memset(&b.result, 0, sizeof b.result);
  b.result.type = *state_type;
  b.result.value = INFINITY;
  b.result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  st = datamunge_optim_object_clone(state_type, initial, &b.result.best);
  if (st == DATAMUNGE_OK) st = active(features, initial, n_costs, &here);
  if (st == DATAMUNGE_OK) st = budget_evaluate(&b, initial, &value);
  if (st == DATAMUNGE_OK) st = datamunge_optim_object_clone(state_type, initial, &current);
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);

  while (b.result.evaluations < b.cap) {
    const long double old_augmented = augmented(value, &here, penalties, o->penalty_strength);
    const size_t before = b.result.evaluations;
    int accepted = 0;
    void* cursor = NULL;
    void* replaced = NULL;
    long double maximum = 0;
    st = scan->open(scan->user, current, 0, rng, &cursor);
    if (st != DATAMUNGE_OK) goto done;
    for (;;) {
      const void* move = NULL;
      void* trial = NULL;
      Features trial_features = {NULL, 0};
      double trial_value = 0;
      st = scan->next(scan->user, cursor, &move);
      if (st != DATAMUNGE_OK || !move) break;
      if (b.result.evaluations == b.cap) break;
      st = datamunge_optim_object_clone(state_type, current, &trial);
      if (st == DATAMUNGE_OK) st = scan->apply(scan->user, trial, move);
      if (st == DATAMUNGE_OK) st = active(features, trial, n_costs, &trial_features);
      if (st == DATAMUNGE_OK) st = budget_evaluate(&b, trial, &trial_value);
      if (st == DATAMUNGE_OK &&
          augmented(trial_value, &trial_features, penalties, o->penalty_strength) < old_augmented) {
        replaced = current; /* destroyed after the scan closes */
        current = trial;
        datamunge_free(here.data);
        here = trial_features;
        value = trial_value;
        ++b.result.accepted;
        accepted = 1;
        break;
      }
      datamunge_free(trial_features.data);
      datamunge_optim_object_delete(state_type, trial);
      if (st != DATAMUNGE_OK) break;
    }
    scan->close(scan->user, cursor);
    datamunge_optim_object_delete(state_type, replaced);
    if (st != DATAMUNGE_OK) goto done;
    if (accepted) continue;
    if (before == b.result.evaluations) break;
    for (i = 0; i < here.n; ++i) {
      const long double u = utility(costs, penalties, here.data[i]);
      if (maximum < u) maximum = u;
    }
    if (maximum == 0) break;
    for (i = 0; i < here.n; ++i) {
      if (utility(costs, penalties, here.data[i]) == maximum) ++penalties[here.data[i]];
    }
  }
  if (b.result.evaluations < b.cap) b.result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;

done:
  datamunge_free(here.data);
  datamunge_optim_object_delete(state_type, current);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&b.result);
    return st;
  }
  *out = b.result;
  return DATAMUNGE_OK;
}
