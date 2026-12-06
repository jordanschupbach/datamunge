/** @file normalized_mountain_car.c
 *  @brief Own the native NormalizedMountainCar observation adapter. */
#include <datamunge/rl/environments/normalized_mountain_car.h>

#include "detail/classic_observation_adapter.h"

/** @brief Own this adapter's classic dynamics and projected observation. */
struct datamunge_rl_NormalizedMountainCar {
  ClassicObservationAdapter adapter; /**< Backing context for all Env operations. */
};

datamunge_status datamunge_rl_NormalizedMountainCar_create(
    datamunge_rl_NormalizedMountainCar** out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing NormalizedMountainCar output");
  datamunge_rl_NormalizedMountainCar* env = datamunge_alloc(sizeof *env);
  if (!env)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NormalizedMountainCar");
  const datamunge_status status =
      datamunge_rl_ClassicControl_create(DATAMUNGE_RL_MOUNTAIN_CAR, 200, &env->adapter.inner);
  if (status != DATAMUNGE_OK) {
    datamunge_free(env);
    return status;
  }
  env->adapter.name =
      datamunge_text_n("NormalizedMountainCar", sizeof("NormalizedMountainCar") - 1);
  env->adapter.observe = datamunge_rl_normalized_mountain_car_observe_impl;
  *out                 = env;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_NormalizedMountainCar_clone(
    const datamunge_rl_NormalizedMountainCar* source,
    datamunge_rl_NormalizedMountainCar**      out) {
  if (!source || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NormalizedMountainCar clone");
  datamunge_rl_NormalizedMountainCar* env = datamunge_alloc(sizeof *env);
  if (!env)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate NormalizedMountainCar clone");
  const datamunge_status status = classic_observation_clone(&source->adapter, &env->adapter);
  if (status != DATAMUNGE_OK) {
    datamunge_free(env);
    return status;
  }
  *out = env;
  return DATAMUNGE_OK;
}

void datamunge_rl_NormalizedMountainCar_free(datamunge_rl_NormalizedMountainCar* env) {
  if (env) {
    datamunge_rl_ClassicControl_free(env->adapter.inner);
    datamunge_free(env);
  }
}

datamunge_rl_Env datamunge_rl_NormalizedMountainCar_env(datamunge_rl_NormalizedMountainCar* env) {
  return classic_observation_env(env ? &env->adapter : NULL);
}

datamunge_status datamunge_rl_normalized_mountain_car_observe(
    datamunge_cvec_f32 source,
    float              out[2]) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing observation output");
  if (!datamunge_rl_normalized_mountain_car_valid_impl(source))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "finite mountain-car observation width2 required");
  datamunge_rl_normalized_mountain_car_observe_impl(source, out);
  return DATAMUNGE_OK;
}
