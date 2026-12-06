/** @file classic_observation_adapter.h
 *  @brief Share native Env dispatch for two-coordinate classic-control adapters. */
#ifndef DATAMUNGE_RL_CLASSIC_OBSERVATION_ADAPTER_H
#define DATAMUNGE_RL_CLASSIC_OBSERVATION_ADAPTER_H

#include <datamunge/base/alloc.h>
#include <datamunge/rl/environments/classic_control.h>

/** @brief Backing storage for one owning classic-control observation adapter. */
typedef struct ClassicObservationAdapter {
  datamunge_rl_ClassicControl* inner;            /**< Owned classic dynamics and random stream. */
  datamunge_text               name;             /**< Adapter name in static storage. */
  void (*observe)(datamunge_cvec_f32, float[2]); /**< Fixed-width observation transform. */
  float row[2]; /**< Backing storage for the borrowed projected row. */
} ClassicObservationAdapter;

/** @brief Clone the owned dynamics and share immutable transform metadata. */
static inline datamunge_status classic_observation_clone(
    const ClassicObservationAdapter* source,
    ClassicObservationAdapter*       out) {
  DATAMUNGE_TRY(datamunge_rl_ClassicControl_clone(source->inner, &out->inner));
  out->name    = source->name;
  out->observe = source->observe;
  return DATAMUNGE_OK;
}

/** @brief Borrow the unprojected environment for a forwarded operation. */
static inline datamunge_rl_Env classic_observation_inner(const ClassicObservationAdapter* adapter) {
  return datamunge_rl_ClassicControl_env(adapter->inner);
}

/** @brief Forward reseeding to the classic dynamics. */
static inline datamunge_status classic_observation_seed(void* self, uint64_t seed) {
  return datamunge_rl_Env_seed(classic_observation_inner(self), seed);
}

/** @brief Publish the projection of the new initial state. */
static inline datamunge_status classic_observation_reset(void* self, datamunge_cvec_f32* out) {
  ClassicObservationAdapter* adapter = self;
  datamunge_cvec_f32         row;
  DATAMUNGE_TRY(datamunge_rl_Env_reset(classic_observation_inner(adapter), &row));
  adapter->observe(row, adapter->row);
  *out = datamunge_cvec_f32_of(adapter->row, 2);
  return DATAMUNGE_OK;
}

/** @brief Forward the action and replace just the returned observation. */
static inline datamunge_status
classic_observation_step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* out) {
  ClassicObservationAdapter* adapter = self;
  datamunge_rl_StepResult    result;
  DATAMUNGE_TRY(datamunge_rl_Env_step(classic_observation_inner(adapter), action, &result));
  adapter->observe(result.obs, adapter->row);
  result.obs = datamunge_cvec_f32_of(adapter->row, 2);
  *out       = result;
  return DATAMUNGE_OK;
}

/** @brief Return the inner action space. */
static inline datamunge_status classic_observation_action_space(
    const void*               self,
    datamunge_rl_ActionSpace* out) {
  return datamunge_rl_Env_action_space(classic_observation_inner(self), out);
}

/** @brief Return the inner time limit. */
static inline datamunge_status classic_observation_max_steps(const void* self, int* out) {
  return datamunge_rl_Env_max_steps(classic_observation_inner(self), out);
}

/** @brief Return the inner action labels. */
static inline datamunge_status classic_observation_action_names(
    const void*               self,
    datamunge_rl_ActionNames* out) {
  return datamunge_rl_Env_action_names(classic_observation_inner(self), out);
}

/** @brief Return the adapter name. */
static inline datamunge_status classic_observation_name(const void* self, datamunge_text* out) {
  const ClassicObservationAdapter* adapter = self;
  *out                                     = adapter->name;
  return DATAMUNGE_OK;
}

/** @brief Return the projected observation width. */
static inline datamunge_status classic_observation_size(const void* self, int* out) {
  (void)self;
  *out = 2;
  return DATAMUNGE_OK;
}

/** @brief Borrow native adapter operations, with the empty source adapter render. */
static inline datamunge_rl_Env classic_observation_env(ClassicObservationAdapter* adapter) {
  static const datamunge_rl_EnvOps ops = {
      .seed         = classic_observation_seed,
      .reset        = classic_observation_reset,
      .step         = classic_observation_step,
      .action_space = classic_observation_action_space,
      .obs_size     = classic_observation_size,
      .max_steps    = classic_observation_max_steps,
      .name         = classic_observation_name,
      .action_names = classic_observation_action_names};
  return (datamunge_rl_Env){adapter, adapter ? &ops : NULL};
}

#endif
