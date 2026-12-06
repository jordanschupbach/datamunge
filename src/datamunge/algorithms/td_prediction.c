/** @file td_prediction.c
 *  @brief Checked fixed-policy TD(0) kernel and the five-state random walk (see td_prediction.h).
 */
#include <datamunge/algorithms/td_prediction.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_TDPredictionRun_free(datamunge_algorithms_TDPredictionRun* r) {
  if (!r) return;
  datamunge_free(r->value);
  datamunge_free(r->episode_returns);
  datamunge_free(r->steps);
  datamunge_free(r->episodes);
  datamunge_free(r->episode_values);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "TD: out of memory"); }

static datamunge_status check_finite(double x, double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "TD arithmetic");
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 16;
  while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
  if (cap > SIZE_MAX / elem) return no_memory();
  void* grown = datamunge_realloc(*data, cap * elem);
  if (!grown) return no_memory();
  *data = grown;
  *capacity = cap;
  return DATAMUNGE_OK;
}

typedef struct history {
  size_t retained, steps_capacity, episodes_capacity, values_capacity;
  datamunge_algorithms_TDPredictionOptions o;
} history;

static datamunge_status retain(history* h, size_t n) {
  if (h->retained > SIZE_MAX - n ||
      (h->o.max_history_values && (h->retained > h->o.max_history_values || n > h->o.max_history_values - h->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "TD history");
  h->retained += n;
  return DATAMUNGE_OK;
}

static datamunge_status snapshot(history* h, datamunge_algorithms_TDPredictionRun* r, size_t episode,
                                 size_t transitions, double total, bool terminated, bool truncated) {
  const size_t k = r->snapshot_count, s = r->num_states;
  DATAMUNGE_TRY(grow((void**)&r->episodes, &h->episodes_capacity, k + 1, sizeof *r->episodes));
  if (k + 1 > SIZE_MAX / s) return no_memory();
  DATAMUNGE_TRY(grow((void**)&r->episode_values, &h->values_capacity, (k + 1) * s, sizeof *r->episode_values));
  datamunge_algorithms_TDPredictionEpisode* e = &r->episodes[k];
  e->episode = episode;
  e->transitions = transitions;
  e->return_value = total;
  e->terminated = terminated;
  e->truncated = truncated;
  memcpy(r->episode_values + k * s, r->value, s * sizeof(double));
  ++r->snapshot_count;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const datamunge_algorithms_TabularEnvironment* env, const size_t* policy,
                                size_t policy_size, datamunge_algorithms_RLParameters p,
                                datamunge_algorithms_TDPredictionOptions o, bool capture,
                                datamunge_algorithms_TDPredictionRun* r) {
  memset(r, 0, sizeof *r);
  if (!env || !env->num_states || !env->num_actions || !env->reset || !env->step || policy_size != env->num_states ||
      !isfinite(p.learning_rate) || p.learning_rate <= 0 || p.learning_rate > 1 || !isfinite(p.discount) ||
      p.discount < 0 || p.discount > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TD geometry/controls");
  for (size_t i = 0; i < policy_size; ++i)
    if (policy[i] >= env->num_actions) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TD policy action");
  if ((o.max_states && env->num_states > o.max_states) || (o.max_episodes && p.episodes > o.max_episodes) ||
      p.episodes == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "TD complete geometry");
  const size_t ns = env->num_states;
  datamunge_status st = DATAMUNGE_OK;
  history h = {0, 0, 0, 0, o};
  if (ns > SIZE_MAX / sizeof(double) || p.episodes > SIZE_MAX / sizeof(double)) return no_memory();
  r->value = datamunge_calloc(ns, sizeof(double));
  r->episode_returns = datamunge_alloc((p.episodes ? p.episodes : 1) * sizeof(double));
  if (!r->value || !r->episode_returns) {
    st = no_memory();
    goto fail;
  }
  r->num_states = ns;
  if (capture) {
    if (ns == SIZE_MAX) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "TD initial history");
      goto fail;
    }
    if ((st = retain(&h, ns + 1)) != DATAMUNGE_OK || (st = snapshot(&h, r, 0, 0, 0, false, false)) != DATAMUNGE_OK)
      goto fail;
  }
  for (size_t ep = 0; ep < p.episodes; ++ep) {
    size_t state = 0;
    if ((st = env->reset(&state, env->user)) != DATAMUNGE_OK) goto fail;
    ++r->resets;
    if (state >= ns) {
      st = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "TD reset state");
      goto fail;
    }
    double total = 0;
    bool terminal = false;
    size_t taken = 0;
    for (size_t t = 0; t < p.max_steps; ++t) {
      if (r->transitions == SIZE_MAX || (o.max_transitions && r->transitions >= o.max_transitions)) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "TD transitions");
        goto fail;
      }
      const size_t action = policy[state];
      datamunge_algorithms_StepResult sr = {0, 0, false};
      if ((st = env->step(state, action, &sr, env->user)) != DATAMUNGE_OK) goto fail;
      ++r->transitions;
      if (sr.next_state >= ns) {
        st = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "TD successor state");
        goto fail;
      }
      if (!isfinite(sr.reward)) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "TD finite reward");
        goto fail;
      }
      double before = 0, successor = 0, target = 0, error = 0, after = 0, tmp = 0;
      if ((st = check_finite(total + sr.reward, &total)) != DATAMUNGE_OK) goto fail;
      before = r->value[state];
      successor = sr.terminal ? 0 : r->value[sr.next_state];
      if ((st = check_finite(p.discount * successor, &tmp)) != DATAMUNGE_OK ||
          (st = check_finite(sr.reward + tmp, &target)) != DATAMUNGE_OK ||
          (st = check_finite(target - before, &error)) != DATAMUNGE_OK ||
          (st = check_finite(p.learning_rate * error, &tmp)) != DATAMUNGE_OK ||
          (st = check_finite(before + tmp, &after)) != DATAMUNGE_OK)
        goto fail;
      r->value[state] = after;
      ++taken;
      if (capture) {
        if ((st = retain(&h, 1)) != DATAMUNGE_OK ||
            (st = grow((void**)&r->steps, &h.steps_capacity, r->step_count + 1, sizeof *r->steps)) != DATAMUNGE_OK)
          goto fail;
        datamunge_algorithms_TDPredictionStep* s = &r->steps[r->step_count++];
        s->episode = ep;
        s->step = t;
        s->state = state;
        s->action = action;
        s->next_state = sr.next_state;
        s->reward = sr.reward;
        s->terminal = sr.terminal;
        s->before = before;
        s->successor = successor;
        s->target = target;
        s->error = error;
        s->after = after;
      }
      state = sr.next_state;
      if (sr.terminal) {
        terminal = true;
        break;
      }
    }
    r->episode_returns[r->episode_count++] = total;
    if (terminal)
      ++r->terminated;
    else
      ++r->truncated;
    if (capture && ((st = retain(&h, ns + 1)) != DATAMUNGE_OK ||
                    (st = snapshot(&h, r, ep + 1, taken, total, terminal, !terminal)) != DATAMUNGE_OK))
      goto fail;
  }
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_TDPredictionRun_free(r);
  return st;
}

datamunge_status datamunge_algorithms_td_prediction_run(const datamunge_algorithms_TabularEnvironment* env,
                                                        const size_t* policy, size_t policy_size,
                                                        datamunge_algorithms_RLParameters params,
                                                        datamunge_algorithms_TDPredictionOptions options,
                                                        datamunge_algorithms_TDPredictionRun* out) {
  return execute(env, policy, policy_size, params, options, false, out);
}

datamunge_status datamunge_algorithms_td_prediction_trace(const datamunge_algorithms_TabularEnvironment* env,
                                                          const size_t* policy, size_t policy_size,
                                                          datamunge_algorithms_RLParameters params,
                                                          datamunge_algorithms_TDPredictionOptions options,
                                                          datamunge_algorithms_TDPredictionRun* out) {
  return execute(env, policy, policy_size, params, options, true, out);
}

void datamunge_algorithms_TDRandomWalk_init(datamunge_algorithms_TDRandomWalk* walk, uint64_t seed) {
  datamunge_random_MersenneTwister64_seed(&walk->engine, seed);
}

static datamunge_status walk_reset(size_t* state, void* user) {
  (void)user;
  *state = 3;
  return DATAMUNGE_OK;
}

static datamunge_status walk_step(size_t s, size_t a, datamunge_algorithms_StepResult* out, void* user) {
  if (s < 1 || s > 5 || a != 0) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "random walk active state/action");
  datamunge_algorithms_TDRandomWalk* walk = user;
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&walk->engine);
  uint64_t coin = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&source, 0, 1, &coin));
  const size_t next = coin ? s + 1 : s - 1;
  out->next_state = next;
  out->reward = next == 6 ? 1. : 0.;
  out->terminal = next == 0 || next == 6;
  return DATAMUNGE_OK;
}

datamunge_algorithms_TabularEnvironment datamunge_algorithms_td_random_walk_environment(
    datamunge_algorithms_TDRandomWalk* walk) {
  datamunge_algorithms_TabularEnvironment env = {7, 1, walk_reset, walk_step, walk};
  return env;
}

void datamunge_algorithms_td_random_walk_truth(double out[7]) {
  const double truth[7] = {0, 1. / 6, 2. / 6, 3. / 6, 4. / 6, 5. / 6, 0};
  memcpy(out, truth, sizeof truth);
}

datamunge_status datamunge_algorithms_td_random_walk_rmse(const double* values, size_t n, double* out) {
  if (n != 7) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "walk RMSE geometry");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "walk RMSE finite values");
  double norm = 0;
  for (size_t i = 1; i <= 5; ++i) DATAMUNGE_TRY(check_finite(hypot(norm, values[i] - (double)i / 6), &norm));
  *out = norm / sqrt(5.);
  return DATAMUNGE_OK;
}
