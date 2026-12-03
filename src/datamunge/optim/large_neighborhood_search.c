/** @file large_neighborhood_search.c
 *  @brief Destroy-and-repair search over type-erased states (see large_neighborhood_search.h).
 *         Operator choice is a cumulative-weight roulette over datamunge_random_uniform01() (replaces
 *         std::discrete_distribution) and annealing draws uniform01() (replaces
 *         std::uniform_real_distribution). */
#include <datamunge/optim/large_neighborhood_search.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char k_nonfinite[] = "Large neighborhood loss must be finite";

datamunge_optim_LargeNeighborhoodOptions datamunge_optim_LargeNeighborhoodOptions_default(void) {
  datamunge_optim_LargeNeighborhoodOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.destroy_operators = 1;
  o.repair_operators = 1;
  o.temperature = 0;
  o.cooling = 1;
  o.reaction = 0;
  o.reaction_interval = 32;
  o.empty_attempt_limit = 32;
  return o;
}

void datamunge_optim_LargeNeighborhoodResult_free(datamunge_optim_LargeNeighborhoodResult* result) {
  if (!result) return;
  datamunge_optim_NeighborhoodResult_free(&result->search);
  datamunge_free(result->destroy_weights);
  datamunge_free(result->repair_weights);
  memset(result, 0, sizeof *result);
}

/** @brief Index drawn with probability proportional to @p weights: the first i whose running sum
 *         exceeds uniform01() * total (the last index if none does). */
static datamunge_status roulette(datamunge_random_Source* rng, const double* weights, size_t size, size_t* out) {
  double total = 0, u = 0, acc = 0;
  size_t i;
  for (i = 0; i < size; ++i) total += weights[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (i = 0; i < size; ++i) {
    acc += weights[i];
    if (u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = size - 1;
  return DATAMUNGE_OK;
}

/** @brief Smooths used operators' weights toward their mean reward and clears the period. */
static void update_weights(double* weights, double* total, size_t* uses, size_t count, double reaction) {
  size_t i;
  for (i = 0; i < count; ++i) {
    if (uses[i] != 0) {
      weights[i] = nb_lerp(weights[i], total[i] / (double)uses[i], reaction);
      total[i] = 0;
      uses[i] = 0;
    }
  }
}

datamunge_status datamunge_optim_large_neighborhood_search(const datamunge_optim_ObjectType* state_type,
                                                           const void* initial,
                                                           const datamunge_optim_NeighborhoodObjective* objective,
                                                           const datamunge_optim_LargeNeighborhoodOperators* ops,
                                                           const datamunge_optim_LargeNeighborhoodOptions* o,
                                                           datamunge_random_Source* rng,
                                                           datamunge_optim_LargeNeighborhoodResult* out) {
  datamunge_optim_LargeNeighborhoodResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  void* current = NULL;
  void* partial = NULL; /* raw storage for partial solutions */
  double *destroy_total = NULL, *repair_total = NULL;
  size_t *destroy_uses = NULL, *repair_uses = NULL;
  size_t empty = 0, period = 0, i;
  double current_value = 0, temperature;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  if (o->evaluations == 0 || o->destroy_operators == 0 || o->repair_operators == 0 || o->empty_attempt_limit == 0 ||
      o->reaction_interval == 0 ||
      !(isfinite(o->temperature) && o->temperature >= 0 && o->cooling > 0 && o->cooling <= 1 && o->reaction >= 0 &&
        o->reaction <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid large neighborhood search controls");
  DATAMUNGE_TRY(nb_score(objective, initial, k_nonfinite, &current_value));
  memset(&result, 0, sizeof result);
  result.search.type = *state_type;
  result.search.value = current_value;
  result.search.evaluations = 1;
  result.search.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  st = datamunge_optim_object_clone(state_type, initial, &result.search.best);
  if (st != DATAMUNGE_OK) return st;
  result.destroy_count = o->destroy_operators;
  result.repair_count = o->repair_operators;
  result.destroy_weights = (double*)datamunge_calloc(o->destroy_operators, sizeof(double));
  result.repair_weights = (double*)datamunge_calloc(o->repair_operators, sizeof(double));
  destroy_total = (double*)datamunge_calloc(o->destroy_operators, sizeof(double));
  repair_total = (double*)datamunge_calloc(o->repair_operators, sizeof(double));
  destroy_uses = (size_t*)datamunge_calloc(o->destroy_operators, sizeof(size_t));
  repair_uses = (size_t*)datamunge_calloc(o->repair_operators, sizeof(size_t));
  partial = datamunge_optim_object_alloc(&ops->partial);
  if (!result.destroy_weights || !result.repair_weights || !destroy_total || !repair_total || !destroy_uses ||
      !repair_uses || !partial) {
    st = datamunge_optim_object_no_memory();
    goto done;
  }
  for (i = 0; i < o->destroy_operators; ++i) result.destroy_weights[i] = 1;
  for (i = 0; i < o->repair_operators; ++i) result.repair_weights[i] = 1;
  st = datamunge_optim_object_clone(state_type, initial, &current);
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);
  temperature = o->temperature;

  while (result.search.evaluations < o->evaluations && empty < o->empty_attempt_limit) {
    size_t d = 0, r = 0;
    int has_partial = 0, has_candidate = 0;
    void* candidate = NULL;
    double reward = 1;
    if (result.attempts == SIZE_MAX) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "Large neighborhood attempt count exhausted");
      goto done;
    }
    ++result.attempts;
    st = roulette(rng, result.destroy_weights, o->destroy_operators, &d);
    if (st == DATAMUNGE_OK) st = roulette(rng, result.repair_weights, o->repair_operators, &r);
    if (st == DATAMUNGE_OK) st = ops->destroy(ops->user, current, d, rng, partial, &has_partial);
    if (st != DATAMUNGE_OK) goto done;
    if (has_partial) {
      candidate = datamunge_optim_object_alloc(state_type);
      if (!candidate) st = datamunge_optim_object_no_memory();
      if (st == DATAMUNGE_OK) st = ops->repair(ops->user, partial, r, rng, candidate, &has_candidate);
      if (ops->partial.destroy) ops->partial.destroy(ops->partial.ctx, partial);
      if (st != DATAMUNGE_OK || !has_candidate) {
        datamunge_optim_object_release(candidate);
        candidate = NULL;
      }
      if (st != DATAMUNGE_OK) goto done;
    }
    if (candidate) {
      double value = 0;
      int improved, accept;
      empty = 0;
      st = nb_score(objective, candidate, k_nonfinite, &value);
      if (st != DATAMUNGE_OK) {
        datamunge_optim_object_delete(state_type, candidate);
        goto done;
      }
      ++result.search.evaluations;
      improved = value < current_value;
      accept = improved;
      if (!accept && temperature > 0) {
        double u = 0;
        st = datamunge_random_uniform01(rng, &u);
        if (st != DATAMUNGE_OK) {
          datamunge_optim_object_delete(state_type, candidate);
          goto done;
        }
        accept = u < exp((current_value - value) / temperature);
      }
      if (accept) {
        datamunge_optim_object_delete(state_type, current);
        current = candidate;
        candidate = NULL;
        current_value = value;
        reward = improved ? 4 : 2;
        ++result.search.accepted;
        if (value < result.search.value) {
          st = nb_set_best(&result.search, current, value);
          if (st != DATAMUNGE_OK) goto done;
          reward = 8;
        }
      }
      datamunge_optim_object_delete(state_type, candidate);
    } else {
      ++empty;
    }
    temperature *= o->cooling;
    if (o->reaction > 0) {
      destroy_total[d] += reward;
      repair_total[r] += reward;
      ++destroy_uses[d];
      ++repair_uses[r];
      if (++period == o->reaction_interval) {
        update_weights(result.destroy_weights, destroy_total, destroy_uses, o->destroy_operators, o->reaction);
        update_weights(result.repair_weights, repair_total, repair_uses, o->repair_operators, o->reaction);
        period = 0;
      }
    }
  }
  if (result.search.evaluations < o->evaluations) result.search.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;

done:
  datamunge_optim_object_release(partial);
  datamunge_optim_object_delete(state_type, current);
  datamunge_free(destroy_total);
  datamunge_free(repair_total);
  datamunge_free(destroy_uses);
  datamunge_free(repair_uses);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_LargeNeighborhoodResult_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}
