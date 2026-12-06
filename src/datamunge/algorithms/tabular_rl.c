/** @file tabular_rl.c
 *  @brief Shared checked temporal-difference training and tabular environments. */
#include <datamunge/algorithms/tabular_rl.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>

size_t datamunge_algorithms_tabular_argmax(const double* row, size_t count) {
  size_t best    = 0;
  double largest = -INFINITY;
  for (size_t i = 0; i < count; ++i)
    if (row[i] > largest) {
      largest = row[i];
      best    = i;
    }
  return best;
}

void datamunge_algorithms_TabularRun_free(datamunge_algorithms_TabularRun* run) {
  if (!run)
    return;
  datamunge_free(run->q);
  datamunge_free(run->greedy_policy);
  datamunge_free(run->episode_returns);
  datamunge_free(run->episode_steps);
  datamunge_free(run->terminated);
  *run = (datamunge_algorithms_TabularRun){0};
}

/** @brief Stateful execution and capture policy shared by both control algorithms. */
typedef struct {
  datamunge_algorithms_TabularEnvironment     env;
  datamunge_algorithms_RLParameters           p;
  datamunge_algorithms_TabularLimits          limits;
  const datamunge_algorithms_TabularDraws*    draws;
  const datamunge_algorithms_TabularObserver* observer;
  datamunge_algorithms_TabularRun*            run;
  bool                                        on_policy;
  size_t                                      retained;
} Trainer;

/** @brief Test one producing scalar, preserving the selected method's error. */
static datamunge_status finite_arithmetic(Trainer* t, double value, double* out) {
  if (!isfinite(value))
    return datamunge_error(
        DATAMUNGE_OVERFLOW,
        t->on_policy ? "SARSA: nonfinite arithmetic" : "Q-learning nonfinite arithmetic");
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Validate both callbacks and complete training geometry before sampling. */
static datamunge_status validate(const Trainer* t, size_t* entries) {
  const datamunge_algorithms_TabularEnvironment e = t->env;
  const datamunge_algorithms_RLParameters       p = t->p;
  if (!e.num_states || !e.num_actions || !e.reset || !e.step || !isfinite(p.learning_rate) ||
      p.learning_rate <= 0 || p.learning_rate > 1 || !isfinite(p.discount) || p.discount < 0 ||
      p.discount > 1 || !isfinite(p.epsilon) || p.epsilon < 0 || p.epsilon > 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        t->on_policy ? "SARSA: geometry/callbacks/parameters"
                     : "Q-learning geometry or parameters");
  if (e.num_states > SIZE_MAX / e.num_actions)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR,
        t->on_policy ? "SARSA: table capacity" : "Q-learning table geometry");
  *entries = e.num_states * e.num_actions;
  if ((t->limits.max_table_entries && *entries > t->limits.max_table_entries) ||
      (t->limits.max_episodes && p.episodes > t->limits.max_episodes) ||
      (!t->on_policy && t->observer && t->limits.max_trace_entries &&
       *entries > t->limits.max_trace_entries))
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR,
        t->on_policy ? "SARSA: complete input policy" : "Q-learning admission cap");
  if (t->draws && (!t->draws->unit || !t->draws->action))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tabular RL: incomplete draw callbacks");
  return DATAMUNGE_OK;
}

/** @brief Admit actual optional history without overflowing its counter. */
static datamunge_status capture(Trainer* t, size_t entries) {
  if (!t->observer)
    return DATAMUNGE_OK;
  const size_t cap = t->limits.max_trace_entries;
  if (entries > SIZE_MAX - t->retained || (cap && entries > cap - t->retained))
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, t->on_policy ? "SARSA: capture policy" : "Q-learning history cap");
  t->retained += entries;
  return DATAMUNGE_OK;
}

/** @brief Draw a default branch uniform through the native random source. */
static datamunge_status unit(void* source, double* out) {
  return datamunge_random_uniform01(source, out);
}

/** @brief Draw a default uniform action through the native random source. */
static datamunge_status sample_action(void* source, size_t count, size_t* out) {
  uint64_t value = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 0, count - 1, &value));
  *out = (size_t)value;
  return DATAMUNGE_OK;
}

/** @brief Return the mutable row for an already validated state. */
static double* row(Trainer* t, size_t state) {
  return t->run->q + state * t->env.num_actions;
}

/** @brief Choose one action using the actual branch draw and earliest greedy tie. */
static datamunge_status
select_action(Trainer* t, size_t episode, size_t state, datamunge_algorithms_TabularAction* out) {
  if (t->on_policy) {
    if (t->run->action_selections == SIZE_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SARSA: selection capacity");
    DATAMUNGE_TRY(capture(t, 1));
  }
  datamunge_algorithms_TabularAction choice = {.episode = episode, .state = state};
  DATAMUNGE_TRY(t->draws->unit(t->draws->user, &choice.draw));
  if (!(choice.draw >= 0 && choice.draw < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tabular RL: branch draw outside [0,1)");
  choice.explored = choice.draw < t->p.epsilon;
  if (choice.explored) {
    DATAMUNGE_TRY(t->draws->action(t->draws->user, t->env.num_actions, &choice.action));
    if (choice.action >= t->env.num_actions)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "tabular RL: sampled action outside table");
    ++t->run->exploratory_actions;
  } else {
    choice.action = datamunge_algorithms_tabular_argmax(row(t, state), t->env.num_actions);
    ++t->run->greedy_actions;
  }
  ++t->run->action_selections;
  if (t->on_policy && t->observer && t->observer->selection)
    DATAMUNGE_TRY(t->observer->selection(t->observer->user, &choice));
  *out = choice;
  return DATAMUNGE_OK;
}

/** @brief Validate one transition and perform its actual additive update. */
static datamunge_status transition(
    Trainer*                            t,
    size_t                              episode,
    size_t                              time,
    double*                             reward_sum,
    datamunge_algorithms_TabularAction* choice,
    datamunge_algorithms_StepResult*    step) {
  const size_t cap = t->limits.max_transitions;
  if (t->run->transitions == SIZE_MAX || (cap && t->run->transitions >= cap))
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR,
        t->on_policy ? "SARSA: transition policy" : "Q-learning transition cap");
  DATAMUNGE_TRY(capture(t, 1));
  if (!t->on_policy)
    DATAMUNGE_TRY(select_action(t, episode, choice->state, choice));
  DATAMUNGE_TRY(t->env.step(choice->state, choice->action, step, t->env.user));
  if (step->next_state >= t->env.num_states || !isfinite(step->reward))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        t->on_policy ? "SARSA: returned state/reward" : "Q-learning transition output");
  ++t->run->transitions;
  DATAMUNGE_TRY(finite_arithmetic(t, *reward_sum + step->reward, reward_sum));
  datamunge_algorithms_TabularAction next   = {.state = step->next_state};
  datamunge_algorithms_TabularUpdate update = {
      .choice = *choice, .time = time, .step = *step, .episode_return = *reward_sum};
  if (!step->terminal) {
    if (t->on_policy)
      DATAMUNGE_TRY(select_action(t, episode, step->next_state, &next));
    else
      next.action =
          datamunge_algorithms_tabular_argmax(row(t, step->next_state), t->env.num_actions);
    update.bootstrap_action = next.action;
    update.bootstrap        = row(t, step->next_state)[next.action];
  }
  double* cell  = &row(t, choice->state)[choice->action];
  update.before = *cell;
  DATAMUNGE_TRY(
      finite_arithmetic(t, step->reward + t->p.discount * update.bootstrap, &update.target));
  double error = update.target - update.before;
  if (!t->on_policy)
    DATAMUNGE_TRY(finite_arithmetic(t, error, &error));
  DATAMUNGE_TRY(finite_arithmetic(t, update.before + t->p.learning_rate * error, &update.after));
  *cell = update.after;
  if (t->observer && t->observer->update)
    DATAMUNGE_TRY(t->observer->update(t->observer->user, &update));
  *choice = next;
  return DATAMUNGE_OK;
}

/** @brief Execute the actual episodes and choose the final greedy policy. */
static datamunge_status episodes(Trainer* t) {
  datamunge_algorithms_TabularRun* run = t->run;
  for (size_t episode = 0; episode < t->p.episodes; ++episode) {
    size_t state = 0, completed = 0;
    double reward   = 0;
    bool   terminal = false;
    DATAMUNGE_TRY(t->env.reset(&state, t->env.user));
    ++run->reset_calls;
    if (state >= t->env.num_states)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          t->on_policy ? "SARSA: reset state" : "Q-learning reset state");
    datamunge_algorithms_TabularAction choice = {.state = state};
    if (t->on_policy)
      DATAMUNGE_TRY(select_action(t, episode, state, &choice));
    while (completed < t->p.max_steps && !terminal) {
      datamunge_algorithms_StepResult step = {0};
      DATAMUNGE_TRY(transition(t, episode, completed, &reward, &choice, &step));
      ++completed;
      terminal = step.terminal;
    }
    run->episode_returns[episode] = reward;
    run->episode_steps[episode]   = completed;
    run->terminated[episode]      = terminal;
  }
  for (size_t state = 0; state < run->num_states; ++state)
    run->greedy_policy[state] =
        datamunge_algorithms_tabular_argmax(row(t, state), run->num_actions);
  return DATAMUNGE_OK;
}

/** @brief Allocate result buffers after complete admission. */
static datamunge_status allocate(datamunge_algorithms_TabularRun* run, size_t entries) {
  const size_t capacity = (size_t)PTRDIFF_MAX;
  if (entries > capacity / sizeof *run->q ||
      run->num_states > capacity / sizeof *run->greedy_policy ||
      run->episodes > capacity / sizeof *run->episode_returns ||
      run->episodes > capacity / sizeof *run->episode_steps)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tabular RL: output capacity");
  run->q             = datamunge_calloc(entries, sizeof *run->q);
  run->greedy_policy = datamunge_alloc(run->num_states * sizeof *run->greedy_policy);
  if (run->episodes) {
    run->episode_returns = datamunge_alloc(run->episodes * sizeof *run->episode_returns);
    run->episode_steps   = datamunge_alloc(run->episodes * sizeof *run->episode_steps);
    run->terminated      = datamunge_alloc(run->episodes * sizeof *run->terminated);
  }
  if (!run->q || !run->greedy_policy ||
      (run->episodes && (!run->episode_returns || !run->episode_steps || !run->terminated)))
    return DATAMUNGE_NO_MEMORY;
  return DATAMUNGE_OK;
}

/** @brief Own invocation-local RNG and Q buffers throughout one complete training run. */
static datamunge_status learn(Trainer t, datamunge_algorithms_TabularRun* out) {
  size_t entries = 0;
  DATAMUNGE_TRY(validate(&t, &entries));
  DATAMUNGE_TRY(capture(&t, entries));
  datamunge_algorithms_TabularRun run = {
      .num_states = t.env.num_states, .num_actions = t.env.num_actions, .episodes = t.p.episodes};
  datamunge_random_MersenneTwister64      rng;
  datamunge_random_Source                 source;
  const datamunge_algorithms_TabularDraws draws = {unit, sample_action, &source};
  if (!t.draws) {
    datamunge_random_MersenneTwister64_seed(&rng, t.p.seed);
    source  = datamunge_random_MersenneTwister64_source(&rng);
    t.draws = &draws;
  }
  t.run                   = &run;
  datamunge_status status = allocate(&run, entries);
  if (status == DATAMUNGE_OK && t.observer && t.observer->initial)
    status = t.observer->initial(t.observer->user, run.q, run.num_states, run.num_actions);
  if (status == DATAMUNGE_OK)
    status = episodes(&t);
  if (status == DATAMUNGE_OK)
    *out = run;
  else
    datamunge_algorithms_TabularRun_free(&run);
  return status;
}

datamunge_status datamunge_algorithms_q_learning_run(
    datamunge_algorithms_TabularEnvironment     env,
    datamunge_algorithms_RLParameters           params,
    datamunge_algorithms_TabularLimits          limits,
    const datamunge_algorithms_TabularDraws*    draws,
    const datamunge_algorithms_TabularObserver* observer,
    datamunge_algorithms_TabularRun*            out) {
  return learn(
      (Trainer){.env = env, .p = params, .limits = limits, .draws = draws, .observer = observer},
      out);
}

datamunge_status datamunge_algorithms_sarsa_run(
    datamunge_algorithms_TabularEnvironment     env,
    datamunge_algorithms_RLParameters           params,
    datamunge_algorithms_TabularLimits          limits,
    const datamunge_algorithms_TabularDraws*    draws,
    const datamunge_algorithms_TabularObserver* observer,
    datamunge_algorithms_TabularRun*            out) {
  return learn(
      (Trainer){.env       = env,
                .p         = params,
                .limits    = limits,
                .draws     = draws,
                .observer  = observer,
                .on_policy = true},
      out);
}

datamunge_status datamunge_algorithms_tabular_fixture(
    datamunge_algorithms_TabularFixtureKind kind,
    size_t                                  rows,
    size_t                                  columns,
    double                                  reward,
    double                                  cliff_reward,
    datamunge_algorithms_TabularFixture*    out) {
  if (kind == DATAMUNGE_TABULAR_CORRIDOR) {
    if (columns < 2 || !isfinite(reward))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "corridor geometry or reward");
    *out = (datamunge_algorithms_TabularFixture){kind, 1, columns, columns, 2, 0, reward, 0};
    return DATAMUNGE_OK;
  }
  const bool cliff = kind == DATAMUNGE_TABULAR_CLIFF;
  if (!cliff && kind != DATAMUNGE_TABULAR_GRID)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tabular RL: invalid fixture kind");
  if (!cliff)
    rows = columns;
  if (rows < 2 || columns < (cliff ? 3u : 2u) || !isfinite(reward) ||
      (cliff && !isfinite(cliff_reward)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, cliff ? "cliff: geometry/rewards" : "grid side/reward");
  if (rows > SIZE_MAX / columns)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, cliff ? "cliff: state capacity" : "grid state geometry");
  *out = (datamunge_algorithms_TabularFixture){kind,
                                               rows,
                                               columns,
                                               rows * columns,
                                               4,
                                               cliff ? (rows - 1) * columns : 0,
                                               reward,
                                               cliff_reward};
  return DATAMUNGE_OK;
}

/** @brief Reset to the fixture's start state. */
static datamunge_status fixture_reset(size_t* state, void* user) {
  const datamunge_algorithms_TabularFixture* fixture = user;
  *state                                             = fixture->start;
  return DATAMUNGE_OK;
}

/** @brief Apply a clamped corridor/grid move and handle cliff resets. */
static datamunge_status
fixture_step(size_t state, size_t action, datamunge_algorithms_StepResult* out, void* user) {
  const datamunge_algorithms_TabularFixture* f        = user;
  const bool                                 corridor = f->kind == DATAMUNGE_TABULAR_CORRIDOR,
             cliff                                    = f->kind == DATAMUNGE_TABULAR_CLIFF;
  if (state >= f->states || action >= f->actions)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        corridor ? "corridor state/action"
        : cliff  ? "cliff: state/action"
                 : "grid state/action");
  size_t next = state;
  if (corridor) {
    if (action && state < f->states - 1)
      ++next;
    else if (!action && state)
      --next;
  } else {
    size_t r = state / f->columns, c = state % f->columns;
    if (action == 0 && r)
      --r;
    else if (action == 1 && c < f->columns - 1)
      ++c;
    else if (action == 2 && r < f->rows - 1)
      ++r;
    else if (action == 3 && c)
      --c;
    if (cliff && r == f->rows - 1 && c > 0 && c < f->columns - 1) {
      *out = (datamunge_algorithms_StepResult){f->start, f->cliff_reward, false};
      return DATAMUNGE_OK;
    }
    next = r * f->columns + c;
  }
  *out = (datamunge_algorithms_StepResult){next, f->reward, next == f->states - 1};
  return DATAMUNGE_OK;
}

datamunge_algorithms_TabularEnvironment datamunge_algorithms_tabular_fixture_environment(
    datamunge_algorithms_TabularFixture* fixture) {
  return (datamunge_algorithms_TabularEnvironment){
      fixture->states, fixture->actions, fixture_reset, fixture_step, fixture};
}

datamunge_status datamunge_algorithms_tabular_policy_rollout(
    datamunge_algorithms_TabularEnvironment     env,
    const size_t*                               policy,
    size_t                                      count,
    size_t                                      max_steps,
    size_t                                      cap,
    datamunge_algorithms_TabularRolloutObserver observe,
    void*                                       user,
    double*                                     reward,
    bool*                                       terminal) {
  if (!env.num_states || !env.num_actions || !env.reset || !env.step || count != env.num_states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "policy rollout geometry");
  for (size_t i = 0; i < count; ++i)
    if (policy[i] >= env.num_actions)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "policy rollout action");
  size_t state = 0;
  DATAMUNGE_TRY(env.reset(&state, env.user));
  if (state >= env.num_states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "policy reset state");
  if (observe)
    DATAMUNGE_TRY(observe(user, true, state, 0, 0));
  double total    = 0;
  bool   finished = false;
  size_t entries  = 1;
  for (size_t i = 0; i < max_steps; ++i) {
    if (entries > SIZE_MAX - 3 || (cap && (entries > cap || 3 > cap - entries)))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "policy rollout history cap");
    const size_t                    action = policy[state];
    datamunge_algorithms_StepResult step   = {0};
    DATAMUNGE_TRY(env.step(state, action, &step, env.user));
    if (step.next_state >= env.num_states || !isfinite(step.reward))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "policy transition output");
    total += step.reward;
    if (!isfinite(total))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Q-learning nonfinite arithmetic");
    if (observe)
      DATAMUNGE_TRY(observe(user, false, step.next_state, action, step.reward));
    entries += 3;
    state = step.next_state;
    if (step.terminal) {
      finished = true;
      break;
    }
  }
  *reward   = total;
  *terminal = finished;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_trailing_return_mean(
    const double* returns,
    size_t        count,
    size_t        window,
    double*       out) {
  if (!window)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "return smoothing window");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(returns[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "return smoothing finite input");
  long double sum = 0;
  for (size_t i = 0; i < count; ++i) {
    if (i >= window)
      sum -= returns[i - window];
    sum += returns[i];
    if (!isfinite(sum))
      return datamunge_error(DATAMUNGE_OVERFLOW, "return smoothing sum");
    out[i] = (double)(sum / (i + 1 < window ? i + 1 : window));
    if (!isfinite(out[i]))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Q-learning nonfinite arithmetic");
  }
  return DATAMUNGE_OK;
}
