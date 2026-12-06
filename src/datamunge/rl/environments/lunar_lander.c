/** @file lunar_lander.c
 *  @brief Native lunar lander ownership, random draws and environment operations. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/rl/environments/lunar_lander.h>

/** @brief Native lander and buffers for borrowed observation and rendering views. */
struct datamunge_rl_LunarLander {
  datamunge_rl_LunarLanderState      state;     /**< Current physical state. */
  datamunge_random_MersenneTwister64 rng;       /**< Independent random stream. */
  int                                max_steps; /**< Configured time limit. */
  int   steps;            /**< Nonterminal steps counted in the current episode. */
  int   last_action;      /**< Most recently applied thruster. */
  float previous_shaping; /**< Previous potential for the shaping reward. */
  float observation[DATAMUNGE_RL_LUNAR_OBS_SIZE];  /**< Borrowed observation backing storage. */
  char  rendering[DATAMUNGE_RL_LUNAR_RENDER_SIZE]; /**< Borrowed ASCII backing storage. */
};

datamunge_status datamunge_rl_LunarLander_create(int max_steps, datamunge_rl_LunarLander** out) {
  DATAMUNGE_TRY(datamunge_rl_env_check_limit(max_steps));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing lunar lander output");
  datamunge_rl_LunarLander* lander = datamunge_calloc(1, sizeof *lander);
  if (!lander)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate lunar lander");
  lander->max_steps = max_steps;
  datamunge_random_MersenneTwister64_seed(&lander->rng, 0);
  *out = lander;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_LunarLander_clone(
    const datamunge_rl_LunarLander* source,
    datamunge_rl_LunarLander**      out) {
  if (!source || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid lander copy");
  datamunge_rl_LunarLander* copy = datamunge_alloc(sizeof *copy);
  if (!copy)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate lander copy");
  *copy = *source;
  *out  = copy;
  return DATAMUNGE_OK;
}

void datamunge_rl_LunarLander_free(datamunge_rl_LunarLander* lander) {
  datamunge_free(lander);
}

datamunge_status datamunge_rl_LunarLander_state(
    const datamunge_rl_LunarLander* lander,
    datamunge_rl_LunarLanderState*  state,
    int*                            last_action) {
  if (!lander || !state)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid lunar lander state query");
  *state = lander->state;
  if (last_action)
    *last_action = lander->last_action;
  return DATAMUNGE_OK;
}

/** @brief Reseed the engine without moving the lander. */
static datamunge_status seed(void* self, uint64_t value) {
  datamunge_rl_LunarLander* lander = self;
  datamunge_random_MersenneTwister64_seed(&lander->rng, value);
  return DATAMUNGE_OK;
}

/** @brief Draw one Float32 uniform variate from the native engine. */
static float uniform(void* self, float low, float high) {
  datamunge_rl_LunarLander* lander = self;
  const float               unit =
      datamunge_rl_env_unit_f32_impl(datamunge_random_MersenneTwister64_next(&lander->rng));
  return unit * (high - low) + low;
}

/** @brief Refresh the borrowed observation. */
static datamunge_cvec_f32 observe(datamunge_rl_LunarLander* lander) {
  datamunge_rl_lunar_observe_impl(&lander->state, lander->observation);
  return datamunge_cvec_f32_of(lander->observation, DATAMUNGE_RL_LUNAR_OBS_SIZE);
}

/** @brief Start a flight and initialize the initial reward potential. */
static datamunge_status reset(void* self, datamunge_cvec_f32* out) {
  datamunge_rl_LunarLander* lander = self;
  lander->steps                    = 0;
  datamunge_rl_lunar_reset_impl(&lander->state, lander, uniform);
  lander->last_action      = 0;
  lander->previous_shaping = datamunge_rl_lunar_shaping_impl(&lander->state);
  *out                     = observe(lander);
  return DATAMUNGE_OK;
}

/** @brief Apply a thruster action and report reward and episode flags. */
static datamunge_status step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* out) {
  datamunge_rl_LunarLander* lander = self;
  DATAMUNGE_TRY(datamunge_rl_env_validate_action_impl(datamunge_rl_lunar_actions_impl(), action));
  lander->last_action = action.discrete;
  const datamunge_rl_LunarOutcome result =
      datamunge_rl_lunar_step_impl(&lander->state, action.discrete, &lander->previous_shaping);
  const bool truncated =
      !result.terminated && datamunge_rl_env_count_step(lander->max_steps, &lander->steps);
  *out = (datamunge_rl_StepResult){observe(lander), result.reward, result.terminated, truncated};
  return DATAMUNGE_OK;
}

/** @brief Return the four discrete actions. */
static datamunge_status action_space(const void* self, datamunge_rl_ActionSpace* out) {
  (void)self;
  *out = datamunge_rl_lunar_actions_impl();
  return DATAMUNGE_OK;
}

/** @brief Return the observation width. */
static datamunge_status obs_size(const void* self, int* out) {
  (void)self;
  *out = DATAMUNGE_RL_LUNAR_OBS_SIZE;
  return DATAMUNGE_OK;
}

/** @brief Return the configured time limit. */
static datamunge_status max_steps(const void* self, int* out) {
  *out = ((const datamunge_rl_LunarLander*)self)->max_steps;
  return DATAMUNGE_OK;
}

/** @brief Return the stable environment name. */
static datamunge_status name(const void* self, datamunge_text* out) {
  (void)self;
  *out = datamunge_text_n("LunarLander", sizeof "LunarLander" - 1);
  return DATAMUNGE_OK;
}

/** @brief Return the thruster names in action order. */
static datamunge_status action_names(const void* self, datamunge_rl_ActionNames* out) {
  (void)self;
  static const datamunge_text labels[] = {
      {"no-op", sizeof "no-op" - 1},
      {"left thruster", sizeof "left thruster" - 1},
      {"main engine", sizeof "main engine" - 1},
      {"right thruster", sizeof "right thruster" - 1}};
  *out = (datamunge_rl_ActionNames){labels, sizeof labels / sizeof *labels};
  return DATAMUNGE_OK;
}

/** @brief Refresh the borrowed rendering cache without changing physical state. */
static datamunge_status render(const void* self, datamunge_text* out) {
  datamunge_rl_LunarLander* lander = (datamunge_rl_LunarLander*)self;
  datamunge_rl_lunar_render_impl(&lander->state, lander->rendering);
  *out = datamunge_text_n(lander->rendering, DATAMUNGE_RL_LUNAR_RENDER_SIZE);
  return DATAMUNGE_OK;
}

datamunge_rl_Env datamunge_rl_LunarLander_env(datamunge_rl_LunarLander* lander) {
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
  return (datamunge_rl_Env){lander, lander ? &ops : NULL};
}
