/** @file interface.c
 *  @brief Native environment dispatch, model queries and random actions. */
#include <datamunge/rl/environments/interface.h>

datamunge_status datamunge_rl_Env_reset(datamunge_rl_Env env, datamunge_cvec_f32* obs) {
  if (!env.ops || !env.ops->reset || !obs)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment reset");
  return datamunge_rl_env_reset_impl(env, obs);
}

datamunge_status
datamunge_rl_Env_reset_seeded(datamunge_rl_Env env, uint64_t seed, datamunge_cvec_f32* obs) {
  if (!env.ops || !env.ops->seed || !env.ops->reset || !obs)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment seeded reset");
  return datamunge_rl_env_reset_seeded_impl(env, seed, obs);
}

datamunge_status datamunge_rl_Env_step(
    datamunge_rl_Env         env,
    datamunge_rl_Action      action,
    datamunge_rl_StepResult* result) {
  if (!env.ops || !env.ops->step || !result)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment step");
  datamunge_rl_StepResult next = {0};
  DATAMUNGE_TRY(env.ops->step(env.self, action, &next));
  *result = next;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Env_seed(datamunge_rl_Env env, uint64_t seed) {
  if (!env.ops || !env.ops->seed)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing environment seed operation");
  return env.ops->seed(env.self, seed);
}

datamunge_status datamunge_rl_Env_action_space(
    datamunge_rl_Env          env,
    datamunge_rl_ActionSpace* space) {
  if (!env.ops || !env.ops->action_space || !space)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment action-space query");
  datamunge_rl_ActionSpace value = {0};
  DATAMUNGE_TRY(env.ops->action_space(env.self, &value));
  *space = value;
  return DATAMUNGE_OK;
}

/** @brief Read optional scalar metadata, publishing the fallback for an absent operation. */
static datamunge_status
read_int(const void* self, datamunge_status (*read)(const void*, int*), int* out) {
  int value = 0;
  if (read)
    DATAMUNGE_TRY(read(self, &value));
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Env_obs_size(datamunge_rl_Env env, int* size) {
  if (!env.ops || !env.ops->obs_size || !size)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "invalid environment observation-width query");
  return read_int(env.self, env.ops->obs_size, size);
}

datamunge_status datamunge_rl_Env_max_steps(datamunge_rl_Env env, int* limit) {
  if (!env.ops || !limit)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment time-limit query");
  return read_int(env.self, env.ops->max_steps, limit);
}

/** @brief Read optional text metadata, rejecting malformed views before publishing them. */
static datamunge_status read_text(
    const void* self,
    datamunge_status (*read)(const void*, datamunge_text*),
    datamunge_text* out) {
  datamunge_text value = {0};
  if (read)
    DATAMUNGE_TRY(read(self, &value));
  if (value.size && !value.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment text");
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Env_name(datamunge_rl_Env env, datamunge_text* text) {
  if (!env.ops || !env.ops->name || !text)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment name query");
  return read_text(env.self, env.ops->name, text);
}

datamunge_status datamunge_rl_Env_render(datamunge_rl_Env env, datamunge_text* text) {
  if (!env.ops || !text)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment rendering query");
  return read_text(env.self, env.ops->render, text);
}

datamunge_status datamunge_rl_Env_action_names(
    datamunge_rl_Env          env,
    datamunge_rl_ActionNames* names) {
  if (!env.ops || !names)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment label query");
  datamunge_rl_ActionNames value = {0};
  if (env.ops->action_names)
    DATAMUNGE_TRY(env.ops->action_names(env.self, &value));
  if (value.size && !value.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment labels");
  for (size_t i = 0; i < value.size; ++i)
    if (value.data[i].size && !value.data[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment label");
  *names = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_TabularEnv_num_states(datamunge_rl_TabularEnv env, int* count) {
  if (!env.model || !env.model->num_states || !count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment state-count query");
  return read_int(env.env.self, env.model->num_states, count);
}

datamunge_status datamunge_rl_TabularEnv_state(datamunge_rl_TabularEnv env, int* state) {
  if (!env.model || !env.model->state || !state)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment state query");
  return read_int(env.env.self, env.model->state, state);
}

datamunge_status datamunge_rl_TabularEnv_transitions(
    datamunge_rl_TabularEnv     env,
    int                         state,
    int                         action,
    datamunge_rl_TransitionRow* row) {
  if (!env.model || !env.model->transitions || !row)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment transition query");
  datamunge_rl_TransitionRow value = {0};
  DATAMUNGE_TRY(env.model->transitions(env.env.self, state, action, &value));
  if (value.size && !value.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid environment transition row");
  *row = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_env_validate_action(
    datamunge_rl_ActionSpace space,
    datamunge_rl_Action      action) {
  if (space.kind != DATAMUNGE_RL_ACTION_DISCRETE &&
      (space.dim < 0 || (action.continuous.size && !action.continuous.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "continuous action dimension");
  return datamunge_rl_env_validate_action_impl(space, action);
}

datamunge_status datamunge_rl_env_sample_action(
    datamunge_rl_ActionSpace        space,
    const datamunge_rl_ActionDraws* draws,
    int*                            discrete,
    datamunge_vec_f32               continuous) {
  DATAMUNGE_TRY(datamunge_rl_env_check_sampling_impl(space));
  const bool is_discrete = space.kind == DATAMUNGE_RL_ACTION_DISCRETE;
  if (!draws || !discrete || (is_discrete && (!draws->raw || continuous.size)) ||
      (!is_discrete && (!draws->uniform || continuous.size != (size_t)space.dim ||
                        !continuous.data || (continuous.size > 1 && !continuous.stride))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid action sampling output or draws");
  if (is_discrete) {
    *discrete = datamunge_rl_env_discrete_action_impl(space.n, draws->raw(draws->user));
  } else {
    datamunge_rl_env_sample_continuous_impl(space, draws->user, draws->uniform, continuous);
    *discrete = -1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_env_check_limit(int limit) {
  if (limit < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonnegative time limit required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_env_checked_count(int count, int maximum, size_t* size) {
  if (count < 1 || count > maximum || !size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulation dimension outside bounds");
  *size = (size_t)count;
  return DATAMUNGE_OK;
}
