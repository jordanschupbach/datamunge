/** @file discrete_replica_exchange.c
 *  @brief Parallel tempering over type-erased discrete states (see discrete_replica_exchange.h).
 *         Acceptance tests draw datamunge_random_uniform01() where the C++ code used
 *         std::uniform_real_distribution. */
#include <datamunge/optim/discrete_replica_exchange.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const double k_default_ladder[3] = {0.25, 1, 4};
static const char k_nonfinite[] = "Replica loss must be finite";

datamunge_optim_DiscreteReplicaOptions datamunge_optim_DiscreteReplicaOptions_default(void) {
  datamunge_optim_DiscreteReplicaOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.temperatures = k_default_ladder;
  o.temperature_count = 3;
  return o;
}

/** @brief Counts an evaluated replica or trial, keeping the earliest best point. */
static datamunge_status observe(datamunge_optim_NeighborhoodResult* result, const void* state, double value) {
  ++result->evaluations;
  if (value < result->value) return nb_set_best(result, state, value);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_discrete_replica_exchange(const datamunge_optim_ObjectType* state_type,
                                                           const void* const* initial, size_t n,
                                                           const datamunge_optim_NeighborhoodObjective* objective,
                                                           const datamunge_optim_NeighborhoodProposal* proposal,
                                                           const datamunge_optim_DiscreteReplicaOptions* o,
                                                           datamunge_random_Source* rng,
                                                           datamunge_optim_DiscreteReplicaResult* out) {
  datamunge_optim_DiscreteReplicaResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  const double* temperatures = o->temperatures;
  void** replicas = NULL;
  double* losses = NULL;
  void* move = NULL;
  size_t count = 0, i, first_pair = 0;
  double previous = 0;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  if (n < 2 || n != o->temperature_count || o->evaluations == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Replica exchange requires a matching ladder and positive budget");
  for (i = 0; i < n; ++i) {
    if (!(isfinite(temperatures[i]) && temperatures[i] > previous))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "Replica temperatures must be positive and strictly increasing");
    previous = temperatures[i];
  }
  memset(&result, 0, sizeof result);
  result.search.type = *state_type;
  result.search.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  /* The C++ result copies the cold state before scoring it. */
  DATAMUNGE_TRY(datamunge_optim_object_clone(state_type, initial[0], &result.search.best));
  st = nb_score(objective, initial[0], k_nonfinite, &result.search.value);
  if (st != DATAMUNGE_OK) goto done;
  result.search.evaluations = 1;
  count = n < o->evaluations ? n : o->evaluations;
  replicas = (void**)datamunge_calloc(count, sizeof(void*));
  losses = (double*)datamunge_calloc(count, sizeof(double));
  if (!replicas || !losses) {
    st = datamunge_optim_object_no_memory();
    goto done;
  }
  losses[0] = result.search.value;
  st = datamunge_optim_object_clone(state_type, initial[0], &replicas[0]);
  for (i = 1; i < count && st == DATAMUNGE_OK; ++i) {
    st = nb_score(objective, initial[i], k_nonfinite, &losses[i]);
    if (st == DATAMUNGE_OK) st = observe(&result.search, initial[i], losses[i]);
    if (st == DATAMUNGE_OK) st = datamunge_optim_object_clone(state_type, initial[i], &replicas[i]);
  }
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);
  if (result.search.evaluations < o->evaluations) {
    move = datamunge_optim_object_alloc(&proposal->move);
    if (!move) {
      st = datamunge_optim_object_no_memory();
      goto done;
    }
  }

  while (result.search.evaluations < o->evaluations) {
    const size_t before = result.search.evaluations;
    for (i = 0; i < count && result.search.evaluations < o->evaluations; ++i) {
      int has_move = 0;
      void* candidate = NULL;
      double value = 0;
      st = proposal->propose(proposal->user, replicas[i], 0, rng, move, &has_move);
      if (st != DATAMUNGE_OK) goto done;
      if (!has_move) continue;
      st = datamunge_optim_object_clone(state_type, replicas[i], &candidate);
      if (st == DATAMUNGE_OK) st = proposal->apply(proposal->user, candidate, move);
      if (st == DATAMUNGE_OK) st = nb_score(objective, candidate, k_nonfinite, &value);
      if (st == DATAMUNGE_OK) st = observe(&result.search, candidate, value);
      if (st == DATAMUNGE_OK) {
        int accept = value <= losses[i];
        if (!accept) {
          double u = 0;
          st = datamunge_random_uniform01(rng, &u);
          accept = st == DATAMUNGE_OK && u < exp((losses[i] - value) / temperatures[i]);
        }
        if (accept) {
          datamunge_optim_object_delete(state_type, replicas[i]);
          replicas[i] = candidate;
          candidate = NULL;
          losses[i] = value;
          ++result.search.accepted;
        }
      }
      datamunge_optim_object_delete(state_type, candidate);
      if (proposal->move.destroy) proposal->move.destroy(proposal->move.ctx, move);
      if (st != DATAMUNGE_OK) goto done;
    }
    if (result.search.evaluations == before) {
      result.search.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
      break;
    }
    if (result.search.evaluations == o->evaluations) break;
    for (i = first_pair; i + 1 < count; i += 2) {
      const size_t j = i + 1;
      const long double inverse_gap =
          (1 - (long double)temperatures[i] / temperatures[j]) / temperatures[i];
      int accept;
      ++result.exchanges;
      accept = losses[j] <= losses[i];
      if (!accept) {
        double u = 0;
        st = datamunge_random_uniform01(rng, &u);
        if (st != DATAMUNGE_OK) goto done;
        accept = u < expl(inverse_gap * ((long double)losses[i] - losses[j]));
      }
      if (accept) {
        void* t = replicas[i];
        const double l = losses[i];
        replicas[i] = replicas[j];
        replicas[j] = t;
        losses[i] = losses[j];
        losses[j] = l;
        ++result.accepted_exchanges;
      }
    }
    if (count > 2) first_pair = 1 - first_pair;
  }

done:
  datamunge_optim_object_release(move);
  if (replicas)
    for (i = 0; i < count; ++i) datamunge_optim_object_delete(state_type, replicas[i]);
  datamunge_free((void*)replicas);
  datamunge_free(losses);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&result.search);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}
