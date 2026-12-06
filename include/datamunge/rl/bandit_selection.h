/** @file bandit_selection.h
 *  @brief Native epsilon-greedy, UCB and Thompson arm selection. */
#ifndef DATAMUNGE_RL_BANDIT_SELECTION_H
#define DATAMUNGE_RL_BANDIT_SELECTION_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief A draw from a caller-owned stream. */
typedef struct datamunge_rl_BanditDraws {
  void* user;                   /**< Caller context supplied to each callback. */
  float (*uniform)(void* user); /**< Uniform Float32 draw in [0,1). */
  uint64_t (*raw)(void* user);  /**< Raw unsigned draw for modulo selection. */
  float (*normal)(void* user, float mean, float sd); /**< One normal draw. */
  float (*gamma)(void* user, float shape);           /**< One Gamma(shape,1) draw. */
} datamunge_rl_BanditDraws;

/** @brief Choose an arm with one uniform decision draw and a raw draw only on exploration.
 *  @param q Finite nonempty arm estimates.
 *  @param epsilon Finite probability in [0,1].
 *  @param draws Borrowed stream with uniform and raw callbacks.
 *  @param arm Receives the selected zero-based arm; the first maximizer wins ties.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid inputs.
 *  @par Example
 *  @code{.c}
 *  const float estimates[] = {0, 1};
 *  int32_t arm;
 *  datamunge_rl_bandit_epsilon_greedy(datamunge_cvec_f32_of(estimates, 2), 0, &draws, &arm);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_bandit_epsilon_greedy(
    datamunge_cvec_f32              q,
    float                           epsilon,
    const datamunge_rl_BanditDraws* draws,
    int32_t*                        arm);

/** @brief Choose the first maximal UCB score, with infinity for unvisited arms.
 *  @param visits Aligned, nonnegative counts below INT32_MAX.
 *  @param q Finite nonempty arm estimates.
 *  @param time Nonnegative step index below INT32_MAX.
 *  @param scale Finite nonnegative confidence multiplier.
 *  @param arm Receives the selected zero-based arm.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid statistics.
 *  @par Example
 *  @code{.c}
 *  const int32_t visits[] = {0, 1};
 *  const float estimates[] = {0, 1};
 *  int32_t arm;
 *  datamunge_rl_bandit_ucb(datamunge_cvec_i32_of(visits, 2),
 *      datamunge_cvec_f32_of(estimates, 2), 1, 2, &arm); // 0
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_bandit_ucb(
    datamunge_cvec_i32 visits,
    datamunge_cvec_f32 q,
    int32_t            time,
    float              scale,
    int32_t*           arm);

/** @brief Choose a Thompson arm from independent Gaussian posteriors.
 *  @param visits Aligned, nonnegative counts below INT32_MAX.
 *  @param sums Finite nonempty reward sums.
 *  @param draws Borrowed stream with a normal callback, invoked in arm order.
 *  @param arm Receives the first maximizing zero-based arm.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid statistics or callbacks.
 *  @par Example
 *  @code{.c}
 *  const float sums[] = {0, 1};
 *  const int32_t visits[] = {0, 1};
 *  int32_t arm;
 *  datamunge_rl_bandit_thompson_gaussian(datamunge_cvec_i32_of(visits, 2),
 *      datamunge_cvec_f32_of(sums, 2), &draws, &arm);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_bandit_thompson_gaussian(
    datamunge_cvec_i32              visits,
    datamunge_cvec_f32              sums,
    const datamunge_rl_BanditDraws* draws,
    int32_t*                        arm);

/** @brief Choose a Thompson arm using a pair of Gamma draws per Beta posterior.
 *  @param wins Finite nonempty nonnegative success counts, with fractional values permitted.
 *  @param losses Aligned finite nonnegative failure counts.
 *  @param draws Borrowed stream with a gamma callback; success is drawn before failure.
 *  @param arm Receives the first maximizing zero-based arm.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid statistics or callbacks.
 *  @par Example
 *  @code{.c}
 *  const float wins[] = {0, 1}, losses[] = {1, 0};
 *  int32_t arm;
 *  datamunge_rl_bandit_thompson_beta(datamunge_cvec_f32_of(wins, 2),
 *      datamunge_cvec_f32_of(losses, 2), &draws, &arm);
 *  @endcode
 *  @par References
 *  Sutton and Barto (2018), Reinforcement Learning, second edition, Chapter 2.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_bandit_thompson_beta(
    datamunge_cvec_f32              wins,
    datamunge_cvec_f32              losses,
    const datamunge_rl_BanditDraws* draws,
    int32_t*                        arm);

/** @brief Shared finite check for arm statistics. */
static inline bool datamunge_rl_bandit_finite(float value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Describe the first invalid statistic in a well-formed view, or return NULL. */
static inline const char* datamunge_rl_bandit_values_error(
    datamunge_cvec_f32 values,
    bool               nonnegative) {
  if (!values.size)
    return "nonempty arm statistics required";
  for (size_t a = 0; a < values.size; ++a) {
    const float v = datamunge_cvec_f32_get(values, a);
    if (!datamunge_rl_bandit_finite(v) || (nonnegative && v < 0))
      return "finite arm statistics required";
  }
  return NULL;
}

/** @brief Describe invalid counts in a well-formed view, or return NULL. */
static inline const char* datamunge_rl_bandit_counts_error(datamunge_cvec_i32 counts, size_t size) {
  if (counts.size != size)
    return "aligned arm counts required";
  for (size_t a = 0; a < size; ++a) {
    const int32_t n = datamunge_cvec_i32_get(counts, a);
    if (n < 0 || n == INT32_MAX)
      return "valid nonnegative arm count required";
  }
  return NULL;
}

/** @brief Validate finite estimates and their aligned counts in source order. */
static inline const char* datamunge_rl_bandit_statistics_error(
    datamunge_cvec_i32 counts,
    datamunge_cvec_f32 values) {
  const char* error = datamunge_rl_bandit_values_error(values, false);
  return error ? error : datamunge_rl_bandit_counts_error(counts, values.size);
}

/** @brief Validate Beta counts in original success, failure and shape order. */
static inline const char* datamunge_rl_bandit_beta_error(
    datamunge_cvec_f32 wins,
    datamunge_cvec_f32 losses) {
  const char* error = datamunge_rl_bandit_values_error(wins, true);
  if (error)
    return error;
  error = datamunge_rl_bandit_values_error(losses, true);
  if (error)
    return error;
  return wins.size == losses.size ? NULL : "aligned beta counts required";
}

/** @brief Describe invalid epsilon settings. */
#define DATAMUNGE_RL_BANDIT_EPSILON_ERROR "epsilon outside[0,1]"
/** @brief Describe invalid time or confidence scale. */
#define DATAMUNGE_RL_BANDIT_UCB_ERROR "UCB time/scale"

/** @brief Decide whether the required initial uniform draw starts an exploration step. */
static inline bool datamunge_rl_bandit_explores(float uniform, float epsilon) {
  return uniform < epsilon;
}

/** @brief Convert one raw exploration draw into its arm index. */
static inline int32_t datamunge_rl_bandit_exploration_arm(uint64_t draw, size_t arms) {
  return (int32_t)(draw % arms);
}

/** @brief Choose the first maximal estimate in a validated array. */
static inline int32_t datamunge_rl_bandit_greedy_arm(datamunge_cvec_f32 estimates) {
  int32_t best = 0;
  for (size_t a = 1; a < estimates.size; ++a)
    if (datamunge_cvec_f32_get(estimates, a) > datamunge_cvec_f32_get(estimates, (size_t)best))
      best = (int32_t)a;
  return best;
}

/** @brief Validate the UCB step and confidence multiplier. */
static inline bool datamunge_rl_bandit_ucb_valid(int32_t time, float scale) {
  return time >= 0 && time != INT32_MAX && datamunge_rl_bandit_finite(scale) && scale >= 0;
}

/** @brief Choose a UCB arm given validated inputs. */
static inline int32_t datamunge_rl_bandit_ucb_arm(
    datamunge_cvec_i32 visits,
    datamunge_cvec_f32 q,
    int32_t            time,
    float              scale) {
  const float weight     = logf((float)(time + 1));
  int32_t     best       = 0;
  float       best_score = -INFINITY;
  for (size_t a = 0; a < q.size; ++a) {
    const int32_t n = datamunge_cvec_i32_get(visits, a);
    const float   score =
        n == 0 ? INFINITY : datamunge_cvec_f32_get(q, a) + scale * sqrtf(weight / n);
    if (score > best_score) {
      best_score = score;
      best       = (int32_t)a;
    }
  }
  return best;
}

/** @brief Draw and select a Gaussian posterior using validated statistics. */
static inline int32_t datamunge_rl_bandit_gaussian_arm(
    datamunge_cvec_i32              visits,
    datamunge_cvec_f32              sums,
    const datamunge_rl_BanditDraws* draws) {
  int32_t best      = 0;
  float   best_draw = -INFINITY;
  for (size_t a = 0; a < sums.size; ++a) {
    const int32_t n    = datamunge_cvec_i32_get(visits, a);
    const float   mean = datamunge_cvec_f32_get(sums, a) / (n + 1);
    const float   sd   = 1.f / sqrtf(n + 1.f);
    const float   draw = draws->normal(draws->user, mean, sd);
    if (draw > best_draw) {
      best_draw = draw;
      best      = (int32_t)a;
    }
  }
  return best;
}

/** @brief Draw and select a Beta posterior using validated statistics. */
static inline int32_t datamunge_rl_bandit_beta_arm(
    datamunge_cvec_f32              wins,
    datamunge_cvec_f32              losses,
    const datamunge_rl_BanditDraws* draws) {
  int32_t best      = 0;
  float   best_draw = -1.f;
  for (size_t a = 0; a < wins.size; ++a) {
    const float x    = draws->gamma(draws->user, datamunge_cvec_f32_get(wins, a) + 1);
    const float y    = draws->gamma(draws->user, datamunge_cvec_f32_get(losses, a) + 1);
    const float draw = x / (x + y);
    if (draw > best_draw) {
      best_draw = draw;
      best      = (int32_t)a;
    }
  }
  return best;
}

DATAMUNGE_C_END
#endif
