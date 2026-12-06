/** @file corridor.c
 *  @brief Own native corridor state and expose it through the environment interface. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/rl/environments/corridor.h>
#include <string.h>

/** @brief Native corridor storage, including borrowed-output buffers. */
struct datamunge_rl_Corridor {
  int   length;      /**< Number of cells. */
  int   max_steps;   /**< Configured time limit. */
  int   steps;       /**< Nonterminal checks in the current episode. */
  int   position;    /**< Current cell. */
  float observation; /**< Backing storage for the one-coordinate borrowed observation. */
  char* rendering;   /**< Lazily allocated ASCII buffer. */
  datamunge_random_MersenneTwister64 rng; /**< Per-instance random stream. */
};

datamunge_status
datamunge_rl_Corridor_create(int length, int max_steps, datamunge_rl_Corridor** out) {
  DATAMUNGE_TRY(datamunge_rl_env_check_limit(max_steps));
  DATAMUNGE_TRY(datamunge_rl_corridor_check_length_impl(length));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing corridor output");
  datamunge_rl_Corridor* corridor = datamunge_alloc(sizeof *corridor);
  if (!corridor)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate corridor");
  corridor->length      = length;
  corridor->max_steps   = max_steps;
  corridor->steps       = 0;
  corridor->position    = 0;
  corridor->observation = 0;
  corridor->rendering   = NULL;
  datamunge_random_MersenneTwister64_seed(&corridor->rng, 0);
  *out = corridor;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Corridor_clone(
    const datamunge_rl_Corridor* source,
    datamunge_rl_Corridor**      out) {
  if (!source || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid corridor copy");
  datamunge_rl_Corridor* copy = datamunge_alloc(sizeof *copy);
  if (!copy)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate corridor copy");
  *copy           = *source;
  copy->rendering = NULL;
  *out            = copy;
  return DATAMUNGE_OK;
}

void datamunge_rl_Corridor_free(datamunge_rl_Corridor* corridor) {
  if (corridor)
    datamunge_free(corridor->rendering);
  datamunge_free(corridor);
}

/** @brief Reseed the independent corridor engine without changing its position. */
static datamunge_status seed(void* self, uint64_t seed_value) {
  datamunge_rl_Corridor* corridor = self;
  datamunge_random_MersenneTwister64_seed(&corridor->rng, seed_value);
  return DATAMUNGE_OK;
}

/** @brief Refresh the borrowed one-coordinate observation. */
static datamunge_cvec_f32 observation(datamunge_rl_Corridor* corridor) {
  corridor->observation = (float)corridor->position;
  return datamunge_cvec_f32_of(&corridor->observation, 1);
}

/** @brief Reset the cell and episode clock, retaining the active engine. */
static datamunge_status reset(void* self, datamunge_cvec_f32* out) {
  datamunge_rl_Corridor* corridor = self;
  corridor->steps                 = 0;
  corridor->position              = datamunge_rl_corridor_start_impl(corridor->length);
  *out                            = observation(corridor);
  return DATAMUNGE_OK;
}

/** @brief Step once and publish the observation and source flags. */
static datamunge_status step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* out) {
  datamunge_rl_Corridor* corridor = self;
  DATAMUNGE_TRY(
      datamunge_rl_corridor_check_step_impl(corridor->length, corridor->position, action));
  const uint64_t word = datamunge_random_MersenneTwister64_next(&corridor->rng);
  const datamunge_rl_CorridorTransition next = datamunge_rl_corridor_step_impl(
      corridor->length, corridor->position, action.discrete, datamunge_rl_env_unit_f32_impl(word));
  corridor->position = next.position;
  const bool truncated =
      !next.terminated && datamunge_rl_env_count_step(corridor->max_steps, &corridor->steps);
  *out = (datamunge_rl_StepResult){observation(corridor), next.reward, next.terminated, truncated};
  return DATAMUNGE_OK;
}

/** @brief Return the left/right action descriptor. */
static datamunge_status action_space(const void* self, datamunge_rl_ActionSpace* out) {
  (void)self;
  *out = datamunge_rl_corridor_actions_impl();
  return DATAMUNGE_OK;
}

/** @brief Return the one-coordinate observation width. */
static datamunge_status obs_size(const void* self, int* out) {
  (void)self;
  *out = 1;
  return DATAMUNGE_OK;
}

/** @brief Return the configured time limit. */
static datamunge_status max_steps(const void* self, int* out) {
  *out = ((const datamunge_rl_Corridor*)self)->max_steps;
  return DATAMUNGE_OK;
}

/** @brief Return the stable environment name. */
static datamunge_status name(const void* self, datamunge_text* out) {
  (void)self;
  *out = datamunge_text_n("Corridor", sizeof "Corridor" - 1);
  return DATAMUNGE_OK;
}

/** @brief Refresh the borrowed rendering, allocating its fixed buffer on first use. */
static datamunge_status render(const void* self, datamunge_text* out) {
  // The handle borrows a mutable corridor. Only its rendering cache changes in this query.
  datamunge_rl_Corridor* corridor = (datamunge_rl_Corridor*)self;
  if (!corridor->rendering) {
    corridor->rendering = datamunge_alloc((size_t)corridor->length);
    if (!corridor->rendering)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate corridor rendering");
  }
  memset(corridor->rendering, '.', (size_t)corridor->length);
  datamunge_rl_corridor_mark_impl(corridor->length, corridor->position, corridor->rendering);
  *out = datamunge_text_n(corridor->rendering, (size_t)corridor->length);
  return DATAMUNGE_OK;
}

datamunge_rl_Env datamunge_rl_Corridor_env(datamunge_rl_Corridor* corridor) {
  static const datamunge_rl_EnvOps ops = {
      .seed         = seed,
      .reset        = reset,
      .step         = step,
      .action_space = action_space,
      .obs_size     = obs_size,
      .max_steps    = max_steps,
      .name         = name,
      .render       = render};
  return (datamunge_rl_Env){corridor, corridor ? &ops : NULL};
}
