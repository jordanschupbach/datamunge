/** @file enas_controller.h
 *  @brief Two-decision autoregressive policy for architecture search.
 *  C++: enas_controller.hpp. */
#ifndef DATAMUNGE_NN_ENAS_CONTROLLER_H
#define DATAMUNGE_NN_ENAS_CONTROLLER_H
#include <datamunge/base/status.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief Bernoulli logits and the moving reward baseline.
 *  Zero-initialize to start with uniform decisions and a zero baseline.
 *  @par Example
 *  @code
 *  datamunge_nn_EnasController controller = {0};
 *  @endcode */
typedef struct datamunge_nn_EnasController {
  double logits[3]; /**< First logit, then one second-decision logit per first choice. */
  double baseline;  /**< Exponential moving reward average. */
} datamunge_nn_EnasController;

/** @brief Convert a logit to the probability of choosing operation one.
 *  @param logit Bernoulli logit.
 *  @return Probability between zero and one, or NaN for a NaN logit.
 *  @par Example
 *  @code
 *  double p = datamunge_nn_enas_probability(0); // 0.5
 *  @endcode */
DATAMUNGE_C_API double datamunge_nn_enas_probability(double logit);

/** @brief Apply one REINFORCE update to the selected autoregressive path.
 *  @param state Logits and baseline updated in place on success.
 *  @param choice Two binary operation indices.
 *  @param reward Finite validation reward, with larger values preferred.
 *  @param rate Finite nonnegative learning rate.
 *  @param decay Baseline decay in [0, 1].
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  datamunge_nn_EnasController state = {0};
 *  datamunge_nn_enas_policy_update(&state, (int[]){0, 1}, 2, 1, 0.5);
 *  // state.logits = {-1, 1, 0}, state.baseline = 1
 *  @endcode
 *  @par References
 *  - Pham et al. (2018), Efficient Neural Architecture Search via Parameters Sharing.
 *    https://proceedings.mlr.press/v80/pham18a.html */
DATAMUNGE_C_API datamunge_status datamunge_nn_enas_policy_update(
    datamunge_nn_EnasController* state, const int choice[2], double reward, double rate, double decay);

/** @brief Inline form of datamunge_nn_enas_probability() for callers updating a policy.
 *  @param logit Bernoulli logit.
 *  @return Probability between zero and one, or NaN for a NaN logit. */
static inline double datamunge_nn_enas_probability_inline(double logit) {
  return 1 / (1 + exp(-logit));
}

/** @brief Inline form of datamunge_nn_enas_policy_update() over separate fields.
 *  @param logits Three logits, updated in place on success.
 *  @param baseline Moving reward baseline, updated in place on success.
 *  @param choice Two binary operation indices.
 *  @param reward Finite validation reward.
 *  @param rate Finite nonnegative learning rate.
 *  @param decay Baseline decay in [0, 1].
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static inline datamunge_status datamunge_nn_enas_policy_update_inline(
    double logits[3], double* baseline, const int choice[2], double reward, double rate, double decay) {
  if (!logits || !baseline || !choice || choice[0] < 0 || choice[0] > 1 || choice[1] < 0 || choice[1] > 1 ||
      !isfinite(reward) || !isfinite(rate) || rate < 0 || !(decay >= 0 && decay <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid ENAS policy update");
  const double scale = rate * (reward - *baseline);
  const int branch = 1 + choice[0];
  logits[0] += scale * (choice[0] - datamunge_nn_enas_probability_inline(logits[0]));
  logits[branch] += scale * (choice[1] - datamunge_nn_enas_probability_inline(logits[branch]));
  *baseline = decay * *baseline + (1 - decay) * reward;
  return DATAMUNGE_OK;
}

DATAMUNGE_C_END
#endif
