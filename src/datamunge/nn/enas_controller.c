/** @file enas_controller.c
 *  @brief Bernoulli policy and its path-specific update. */
#include <datamunge/nn/enas_controller.h>
#include <stddef.h>

double datamunge_nn_enas_probability(double logit) {
  return datamunge_nn_enas_probability_inline(logit);
}

datamunge_status datamunge_nn_enas_policy_update(
    datamunge_nn_EnasController* state, const int choice[2], double reward, double rate, double decay) {
  return datamunge_nn_enas_policy_update_inline(
      state ? state->logits : NULL, state ? &state->baseline : NULL, choice, reward, rate, decay);
}
