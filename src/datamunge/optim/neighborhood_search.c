/** @file neighborhood_search.c
 *  @brief Single-trajectory discrete neighborhood search over type-erased states (see
 *         neighborhood_search.h). Annealing draws datamunge_random_uniform01() where the C++ code
 *         used std::uniform_real_distribution. */
#include <datamunge/optim/neighborhood_search.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

datamunge_optim_NeighborhoodSearchOptions datamunge_optim_NeighborhoodSearchOptions_default(void) {
  datamunge_optim_NeighborhoodSearchOptions o;
  o.evaluations = 1000;
  o.seed = 42;
  o.acceptance = DATAMUNGE_OPTIM_NEIGHBORHOOD_IMPROVING;
  o.initial_temperature = 1;
  o.cooling = 0.99;
  o.tolerance = 0;
  o.initial_level = 0;
  o.target_level = 0;
  o.rain_speed = 0.01;
  o.history_length = 16;
  return o;
}

void datamunge_optim_NeighborhoodResult_free(datamunge_optim_NeighborhoodResult* result) {
  if (!result) return;
  datamunge_optim_object_delete(&result->type, result->best);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_optim_neighborhood_validate(const datamunge_optim_NeighborhoodSearchOptions* o) {
  int valid_cooling, valid_tolerance, valid = 0;
  if (o->evaluations == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Neighborhood budget must be positive");
  valid_cooling = o->cooling > 0 && o->cooling <= 1;
  valid_tolerance = isfinite(o->tolerance) && o->tolerance >= 0;
  switch (o->acceptance) {
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_IMPROVING:
      valid = 1;
      break;
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_ANNEALING:
      valid = valid_cooling && isfinite(o->initial_temperature) && o->initial_temperature > 0;
      break;
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_THRESHOLD:
      valid = valid_cooling && valid_tolerance;
      break;
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_RECORD:
      valid = valid_tolerance;
      break;
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_DELUGE:
      valid = isfinite(o->initial_level) && isfinite(o->rain_speed) && o->rain_speed >= 0;
      break;
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_EXTENDED_DELUGE:
      valid = isfinite(o->target_level);
      break;
    case DATAMUNGE_OPTIM_NEIGHBORHOOD_LATE:
      valid = o->history_length > 0;
      break;
    default:
      break;
  }
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid neighborhood acceptance controls");
  return DATAMUNGE_OK;
}

static const char k_nonfinite[] = "Neighborhood loss must be finite";

datamunge_status datamunge_optim_neighborhood_search(const datamunge_optim_ObjectType* state_type, const void* initial,
                                                     const datamunge_optim_NeighborhoodObjective* objective,
                                                     const datamunge_optim_NeighborhoodProposal* proposal,
                                                     const datamunge_optim_NeighborhoodSearchOptions* o,
                                                     datamunge_random_Source* rng,
                                                     datamunge_optim_NeighborhoodResult* out) {
  datamunge_optim_NeighborhoodResult result;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  void* current = NULL;
  void* move = NULL;   /* raw storage for the proposed move */
  double* history = NULL;
  size_t history_size = 0;
  double current_value = 0, initial_value, temperature, threshold, level;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_optim_neighborhood_validate(o));
  DATAMUNGE_TRY(nb_score(objective, initial, k_nonfinite, &current_value));
  initial_value = current_value;
  if (o->acceptance == DATAMUNGE_OPTIM_NEIGHBORHOOD_EXTENDED_DELUGE && o->target_level > initial_value)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Extended deluge target must not exceed the initial loss");
  memset(&result, 0, sizeof result);
  result.type = *state_type;
  result.value = current_value;
  result.evaluations = 1;
  result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  st = datamunge_optim_object_clone(state_type, initial, &result.best);
  if (st == DATAMUNGE_OK) st = datamunge_optim_object_clone(state_type, initial, &current);
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, o->seed, &engine, &own);
  temperature = o->initial_temperature;
  threshold = o->tolerance;
  level = o->initial_level;
  if (o->acceptance == DATAMUNGE_OPTIM_NEIGHBORHOOD_LATE) {
    const size_t cap = o->evaluations - 1;
    history_size = cap < o->history_length ? cap : o->history_length;
    if (history_size) {
      size_t i;
      history = (double*)datamunge_alloc(history_size * sizeof(double));
      if (!history) {
        st = datamunge_optim_object_no_memory();
        goto done;
      }
      for (i = 0; i < history_size; ++i) history[i] = current_value;
    }
  }
  if (result.evaluations < o->evaluations) {
    move = datamunge_optim_object_alloc(&proposal->move);
    if (!move) {
      st = datamunge_optim_object_no_memory();
      goto done;
    }
  }

  while (result.evaluations < o->evaluations) {
    int has_move = 0, accept;
    void* candidate = NULL;
    double value = 0;
    st = proposal->propose(proposal->user, current, 0, rng, move, &has_move);
    if (st != DATAMUNGE_OK) goto done;
    if (!has_move) {
      result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
      break;
    }
    st = datamunge_optim_object_clone(state_type, current, &candidate);
    if (st == DATAMUNGE_OK) st = proposal->apply(proposal->user, candidate, move);
    if (st == DATAMUNGE_OK) st = nb_score(objective, candidate, k_nonfinite, &value);
    if (st != DATAMUNGE_OK) goto fail_iteration;
    ++result.evaluations;
    accept = value < current_value;
    switch (o->acceptance) {
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_IMPROVING:
        break;
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_ANNEALING:
        if (!(accept || value == current_value) && temperature > 0) {
          double u = 0;
          st = datamunge_random_uniform01(rng, &u);
          if (st != DATAMUNGE_OK) goto fail_iteration;
          accept = u < exp((current_value - value) / temperature);
        } else {
          accept = accept || value == current_value;
        }
        temperature *= o->cooling;
        break;
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_THRESHOLD:
        accept = accept || value - current_value <= threshold;
        threshold *= o->cooling;
        break;
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_RECORD:
        accept = accept || value - result.value <= o->tolerance;
        break;
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_DELUGE:
        accept = value <= level;
        level -= o->rain_speed;
        break;
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_EXTENDED_DELUGE: {
        const double fraction = (double)(result.evaluations - 1) / (double)(o->evaluations - 1);
        accept = accept || value <= nb_lerp(initial_value, o->target_level, fraction);
        break;
      }
      case DATAMUNGE_OPTIM_NEIGHBORHOOD_LATE: {
        double* past = &history[(result.evaluations - 2) % history_size];
        accept = value <= current_value || value < *past;
        *past = accept ? value : current_value;
        break;
      }
      default:
        break;
    }
    if (value < result.value) {
      st = nb_set_best(&result, candidate, value);
      if (st != DATAMUNGE_OK) goto fail_iteration;
    }
    if (accept) {
      datamunge_optim_object_delete(state_type, current);
      current = candidate;
      candidate = NULL;
      current_value = value;
      ++result.accepted;
    }
    datamunge_optim_object_delete(state_type, candidate);
    if (proposal->move.destroy) proposal->move.destroy(proposal->move.ctx, move);
    continue;
  fail_iteration:
    datamunge_optim_object_delete(state_type, candidate);
    if (proposal->move.destroy) proposal->move.destroy(proposal->move.ctx, move);
    goto done;
  }

done:
  datamunge_optim_object_release(move);
  datamunge_free(history);
  datamunge_optim_object_delete(state_type, current);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}
