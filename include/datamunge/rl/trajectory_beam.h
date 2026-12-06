/** @file trajectory_beam.h
 *  @brief Reward-ranked autoregressive beam planning over trajectory tokens. */
#ifndef DATAMUNGE_RL_TRAJECTORY_BEAM_H
#define DATAMUNGE_RL_TRAJECTORY_BEAM_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Predict logits for the supplied token prefix.
 *  @param user Caller-owned predictor context.
 *  @param tokens Borrowed contiguous prefix, valid for the duration of this call.
 *  @param count Number of tokens in the prefix.
 *  @param logits Receives a borrowed Float32 view, valid until the next call to the predictor.
 *  @return DATAMUNGE_OK, or a caller status to stop planning.
 */
typedef datamunge_status (*datamunge_rl_TrajectoryPredict)(
    void*               user,
    const int32_t*      tokens,
    size_t              count,
    datamunge_cvec_f32* logits);

/** @brief Plan a reward-ranked suffix of action, reward and successor tokens.
 *  @param history Nonempty observed token prefix.
 *  @param actions Allowed action token IDs in expansion order.
 *  @param states Allowed successor token IDs; the first maximal logit wins ties.
 *  @param rewards Nonempty array of finite reward values, in token order.
 *  @param reward_offset Token ID for the first reward value.
 *  @param predict Borrowed next-token logit callback.
 *  @param user Context passed to the callback.
 *  @param horizon Positive number of planned transitions.
 *  @param width Positive number of candidates retained between transitions.
 *  @param discount Finite reward discount in [0,1].
 *  @param out Receives an owned contiguous suffix of 3*horizon tokens on success.
 *             Release with datamunge_free().
 *  @return DATAMUNGE_OK, or the first validation, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  const int32_t history[] = {0}, actions[] = {1, 2}, states[] = {0};
 *  const double rewards[] = {0, 1};
 *  int32_t* suffix = NULL;
 *  datamunge_rl_trajectory_beam_plan(datamunge_cvec_i32_of(history, 1),
 *      datamunge_cvec_i32_of(actions, 2), datamunge_cvec_i32_of(states, 1),
 *      datamunge_cvec_f64_of(rewards, 2), 3, predict, user, 1, 2, .95, &suffix);
 *  datamunge_free(suffix);
 *  @endcode
 *  @par References
 *  Janner, Li and Levine (2021), Offline Reinforcement Learning as One Big Sequence Modeling
 *  Problem. https://arxiv.org/abs/2106.02039
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_trajectory_beam_plan(
    datamunge_cvec_i32             history,
    datamunge_cvec_i32             actions,
    datamunge_cvec_i32             states,
    datamunge_cvec_f64             rewards,
    int32_t                        reward_offset,
    datamunge_rl_TrajectoryPredict predict,
    void*                          user,
    int32_t                        horizon,
    size_t                         width,
    double                         discount,
    int32_t**                      out);

DATAMUNGE_C_END
#endif
