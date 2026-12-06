/** @file masked_cartpole.c
 *  @brief Own the native MaskedCartPole observation adapter. */
#include <datamunge/rl/environments/masked_cartpole.h>

#include "detail/classic_observation_adapter.h"

/** @brief Own this adapter's classic dynamics and projected observation. */
struct datamunge_rl_MaskedCartPole {
  ClassicObservationAdapter adapter; /**< Backing context for all Env operations. */
};

datamunge_status datamunge_rl_MaskedCartPole_create(datamunge_rl_MaskedCartPole** out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing MaskedCartPole output");
  datamunge_rl_MaskedCartPole* env = datamunge_alloc(sizeof *env);
  if (!env)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate MaskedCartPole");
  const datamunge_status status =
      datamunge_rl_ClassicControl_create(DATAMUNGE_RL_CARTPOLE, 500, &env->adapter.inner);
  if (status != DATAMUNGE_OK) {
    datamunge_free(env);
    return status;
  }
  env->adapter.name    = datamunge_text_n("MaskedCartPole", sizeof("MaskedCartPole") - 1);
  env->adapter.observe = datamunge_rl_masked_cartpole_observe_impl;
  *out                 = env;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_MaskedCartPole_clone(
    const datamunge_rl_MaskedCartPole* source,
    datamunge_rl_MaskedCartPole**      out) {
  if (!source || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid MaskedCartPole clone");
  datamunge_rl_MaskedCartPole* env = datamunge_alloc(sizeof *env);
  if (!env)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate MaskedCartPole clone");
  const datamunge_status status = classic_observation_clone(&source->adapter, &env->adapter);
  if (status != DATAMUNGE_OK) {
    datamunge_free(env);
    return status;
  }
  *out = env;
  return DATAMUNGE_OK;
}

void datamunge_rl_MaskedCartPole_free(datamunge_rl_MaskedCartPole* env) {
  if (env) {
    datamunge_rl_ClassicControl_free(env->adapter.inner);
    datamunge_free(env);
  }
}

datamunge_rl_Env datamunge_rl_MaskedCartPole_env(datamunge_rl_MaskedCartPole* env) {
  return classic_observation_env(env ? &env->adapter : NULL);
}

datamunge_status datamunge_rl_masked_cartpole_observe(datamunge_cvec_f32 source, float out[2]) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing observation output");
  if (source.size != 4 || !source.data || !source.stride)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CartPole observation width4 required");
  datamunge_rl_masked_cartpole_observe_impl(source, out);
  return DATAMUNGE_OK;
}
