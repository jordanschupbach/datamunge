/** @file classic_control.c
 *  @brief Own native classic-control environments and publish the common environment interface. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/rl/environments/classic_control.h>

/** @brief Immutable metadata shared by every instance of one variant. */
typedef struct ClassicTraits {
  datamunge_text name;        /**< Stable environment name. */
  int            state_width; /**< Number of physical coordinates. */
  int            obs_width;   /**< Number of observation coordinates. */
  int            discrete;    /**< Action count, or zero for a continuous action. */
  float          bound[2];    /**< Continuous action endpoints. */
  datamunge_text actions[3];  /**< Labels in source action order. */
} ClassicTraits;

/** @brief Initialize a borrowed text view from a string literal. */
#define CLASSIC_LABEL(label) {label, sizeof(label) - 1}
/** @brief Metadata indexed by the validated environment kind. */
static const ClassicTraits traits[] = {
    {CLASSIC_LABEL("CartPole"),
     4,
     4,
     2,
     {0, 0},
     {CLASSIC_LABEL("push left"), CLASSIC_LABEL("push right")}},
    {CLASSIC_LABEL("MountainCar"),
     2,
     2,
     3,
     {0, 0},
     {CLASSIC_LABEL("push left"), CLASSIC_LABEL("coast"), CLASSIC_LABEL("push right")}},
    {CLASSIC_LABEL("MountainCarContinuous"), 2, 2, 0, {-1, 1}, {CLASSIC_LABEL("throttle")}},
    {CLASSIC_LABEL("Pendulum"), 2, 3, 0, {-2, 2}, {CLASSIC_LABEL("torque")}},
    {CLASSIC_LABEL("Acrobot"),
     4,
     6,
     3,
     {0, 0},
     {CLASSIC_LABEL("torque -1"), CLASSIC_LABEL("torque 0"), CLASSIC_LABEL("torque +1")}}};
#undef CLASSIC_LABEL

/** @brief Per-instance simulation state and backing stores for borrowed outputs. */
struct datamunge_rl_ClassicControl {
  datamunge_rl_ClassicKind kind;           /**< Dynamics and metadata selector. */
  int                      max_steps;      /**< Configured time limit. */
  int                      steps;          /**< Nonterminal steps counted in this episode. */
  float                    state[4];       /**< Physical coordinates in source order. */
  float                    transformed[6]; /**< Transformed Pendulum or Acrobot observation. */
  char rendering[DATAMUNGE_RL_PENDULUM_RENDER_SIZE]; /**< Backing bytes for the ASCII rendering. */
  datamunge_random_MersenneTwister64 rng;            /**< Independent MT19937-64 stream. */
};

datamunge_status datamunge_rl_ClassicControl_create(
    datamunge_rl_ClassicKind      kind,
    int                           max_steps,
    datamunge_rl_ClassicControl** out) {
  DATAMUNGE_TRY(datamunge_rl_env_check_limit(max_steps));
  if ((unsigned)kind >= sizeof traits / sizeof *traits || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid classic-control options");
  datamunge_rl_ClassicControl* env = datamunge_calloc(1, sizeof *env);
  if (!env)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate classic-control environment");
  env->kind      = kind;
  env->max_steps = max_steps;
  datamunge_random_MersenneTwister64_seed(&env->rng, 0);
  *out = env;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_ClassicControl_clone(
    const datamunge_rl_ClassicControl* source,
    datamunge_rl_ClassicControl**      out) {
  if (!source || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid classic-control copy");
  datamunge_rl_ClassicControl* copy = datamunge_alloc(sizeof *copy);
  if (!copy)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate classic-control copy");
  *copy = *source;
  *out  = copy;
  return DATAMUNGE_OK;
}

void datamunge_rl_ClassicControl_free(datamunge_rl_ClassicControl* env) {
  datamunge_free(env);
}

datamunge_cvec_f32 datamunge_rl_ClassicControl_state(const datamunge_rl_ClassicControl* env) {
  return env ? datamunge_cvec_f32_of(env->state, (size_t)traits[env->kind].state_width)
             : datamunge_cvec_f32_of(NULL, 0);
}

/** @brief Return the action-space view for an initialized variant. */
static datamunge_rl_ActionSpace space(const datamunge_rl_ClassicControl* env) {
  const ClassicTraits*     definition = &traits[env->kind];
  datamunge_rl_ActionSpace result     = {0};
  if (definition->discrete) {
    result.kind = DATAMUNGE_RL_ACTION_DISCRETE;
    result.n    = definition->discrete;
  } else {
    result.kind = DATAMUNGE_RL_ACTION_CONTINUOUS;
    result.dim  = 1;
    result.low  = datamunge_cvec_f32_of(&definition->bound[0], 1);
    result.high = datamunge_cvec_f32_of(&definition->bound[1], 1);
  }
  return result;
}

/** @brief Refresh transformed coordinates if the model observes link directions. */
static datamunge_cvec_f32 observe(datamunge_rl_ClassicControl* env) {
  if (env->kind == DATAMUNGE_RL_PENDULUM)
    datamunge_rl_pendulum_observe_impl(env->state[0], env->state[1], env->transformed);
  else if (env->kind == DATAMUNGE_RL_ACROBOT)
    datamunge_rl_acrobot_observe_impl(env->state, env->transformed);
  else
    return datamunge_rl_ClassicControl_state(env);
  return datamunge_cvec_f32_of(env->transformed, (size_t)traits[env->kind].obs_width);
}

/** @brief Reseed the local stream without resetting the physical state. */
static datamunge_status seed(void* self, uint64_t value) {
  datamunge_rl_ClassicControl* env = self;
  datamunge_random_MersenneTwister64_seed(&env->rng, value);
  return DATAMUNGE_OK;
}

/** @brief Draw a Float32 sample with the native classic-control engine. */
static float uniform(void* self, float low, float high) {
  datamunge_rl_ClassicControl* env = self;
  const float                  unit =
      datamunge_rl_env_unit_f32_impl(datamunge_random_MersenneTwister64_next(&env->rng));
  return unit * (high - low) + low;
}

/** @brief Reset the episode clock and physical coordinates and publish the observation. */
static datamunge_status reset(void* self, datamunge_cvec_f32* out) {
  datamunge_rl_ClassicControl* env = self;
  env->steps                       = 0;
  datamunge_rl_classic_reset_impl(env->kind, env->state, &env->state[1], uniform, env);
  *out = observe(env);
  return DATAMUNGE_OK;
}

/** @brief Validate once and advance the selected physics kernel. */
static datamunge_status step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* out) {
  datamunge_rl_ClassicControl* env = self;
  DATAMUNGE_TRY(datamunge_rl_env_validate_action(space(env), action));
  float*                      s      = env->state;
  datamunge_rl_ClassicOutcome result = {0};
  switch (env->kind) {
    case DATAMUNGE_RL_CARTPOLE:
      result.reward     = 1.f;
      result.terminated = datamunge_rl_cartpole_step_impl(s, action.discrete);
      break;
    case DATAMUNGE_RL_MOUNTAIN_CAR:
      result = datamunge_rl_mountain_car_step_impl(&s[0], &s[1], action.discrete);
      break;
    case DATAMUNGE_RL_MOUNTAIN_CAR_CONTINUOUS:
      result = datamunge_rl_mountain_car_continuous_step_impl(
          &s[0], &s[1], datamunge_cvec_f32_get(action.continuous, 0));
      break;
    case DATAMUNGE_RL_PENDULUM:
      result.reward = datamunge_rl_pendulum_step_impl(
          &s[0], &s[1], datamunge_cvec_f32_get(action.continuous, 0));
      break;
    case DATAMUNGE_RL_ACROBOT:
      result.terminated = datamunge_rl_acrobot_step_impl(s, action.discrete);
      result.reward     = result.terminated ? 0.f : -1.f;
      break;
  }
  const bool truncated =
      !result.terminated && datamunge_rl_env_count_step(env->max_steps, &env->steps);
  *out = (datamunge_rl_StepResult){observe(env), result.reward, result.terminated, truncated};
  return DATAMUNGE_OK;
}

/** @brief Return the variant's action descriptor. */
static datamunge_status action_space(const void* self, datamunge_rl_ActionSpace* out) {
  *out = space(self);
  return DATAMUNGE_OK;
}

/** @brief Return the transformed observation width. */
static datamunge_status obs_size(const void* self, int* out) {
  const datamunge_rl_ClassicControl* env = self;
  *out                                   = traits[env->kind].obs_width;
  return DATAMUNGE_OK;
}

/** @brief Return the configured episode limit. */
static datamunge_status max_steps(const void* self, int* out) {
  *out = ((const datamunge_rl_ClassicControl*)self)->max_steps;
  return DATAMUNGE_OK;
}

/** @brief Return the selected variant's stable name. */
static datamunge_status name(const void* self, datamunge_text* out) {
  const datamunge_rl_ClassicControl* env = self;
  *out                                   = traits[env->kind].name;
  return DATAMUNGE_OK;
}

/** @brief Return the action labels in index or coordinate order. */
static datamunge_status action_names(const void* self, datamunge_rl_ActionNames* out) {
  const datamunge_rl_ClassicControl* env        = self;
  const ClassicTraits*               definition = &traits[env->kind];
  const size_t count = definition->discrete ? (size_t)definition->discrete : 1;
  *out               = (datamunge_rl_ActionNames){definition->actions, count};
  return DATAMUNGE_OK;
}

/** @brief Refresh the borrowed ASCII rendering for the variants that provide one. */
static datamunge_status render(const void* self, datamunge_text* out) {
  datamunge_rl_ClassicControl* env = (datamunge_rl_ClassicControl*)self;
  *out                             = datamunge_text_n(NULL, 0);
  if (env->kind == DATAMUNGE_RL_CARTPOLE) {
    datamunge_rl_cartpole_render_impl(env->state, env->rendering);
    *out = datamunge_text_n(env->rendering, DATAMUNGE_RL_CARTPOLE_RENDER_SIZE);
  } else if (env->kind == DATAMUNGE_RL_PENDULUM) {
    datamunge_rl_pendulum_render_impl(env->state[0], env->rendering);
    *out = datamunge_text_n(env->rendering, DATAMUNGE_RL_PENDULUM_RENDER_SIZE);
  }
  return DATAMUNGE_OK;
}

datamunge_rl_Env datamunge_rl_ClassicControl_env(datamunge_rl_ClassicControl* env) {
  static const datamunge_rl_EnvOps ops = {
      .seed         = seed,
      .reset        = reset,
      .step         = step,
      .action_space = action_space,
      .obs_size     = obs_size,
      .max_steps    = max_steps,
      .name         = name,
      .render       = render,
      .action_names = action_names};
  return (datamunge_rl_Env){env, env ? &ops : NULL};
}
