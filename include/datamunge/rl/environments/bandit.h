/** @file bandit.h
 *  @brief Seeded stationary and contextual bandit environments. */
#ifndef DATAMUNGE_RL_ENVIRONMENTS_BANDIT_H
#define DATAMUNGE_RL_ENVIRONMENTS_BANDIT_H

#include <datamunge/rl/environments/interface.h>

DATAMUNGE_C_BEGIN

/** @brief Owned bandit parameters, reward stream and optional current context.
 *  @par Example
 *  See datamunge_rl_Bandit_create().
 */
typedef struct datamunge_rl_Bandit datamunge_rl_Bandit;

/** @brief Reward family or contextual model used by a bandit. */
typedef enum datamunge_rl_BanditKind {
  DATAMUNGE_RL_BANDIT_GAUSSIAN,  /**< Gaussian rewards with per-arm means. */
  DATAMUNGE_RL_BANDIT_BERNOULLI, /**< Binary rewards with fixed per-arm probabilities. */
  DATAMUNGE_RL_BANDIT_CONTEXTUAL /**< Binary rewards with logistic contextual probabilities. */
} datamunge_rl_BanditKind;

/** @brief Construct a stationary bandit with the parameters copied and the reward RNG seeded zero.
 *  @param kind Gaussian or Bernoulli.
 *  @param means From one to one million finite values. Bernoulli values must be in [0, 1].
 *  @param deviation Finite nonnegative Gaussian deviation. For Bernoulli, pass zero.
 *  @param out Receives the owned bandit on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const float p[] = {.1f, .8f};
 *  datamunge_rl_Bandit* bandit = NULL;
 *  if (datamunge_rl_Bandit_create(DATAMUNGE_RL_BANDIT_BERNOULLI,
 *        datamunge_cvec_f32_of(p, 2), 0, &bandit) == DATAMUNGE_OK) {
 *    datamunge_rl_StepResult result;
 *    datamunge_rl_Env_step(datamunge_rl_Bandit_env(bandit),
 *                         (datamunge_rl_Action){.discrete = 1}, &result);
 *    datamunge_rl_Bandit_free(bandit);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_Bandit_create(
    datamunge_rl_BanditKind kind,
    datamunge_cvec_f32      means,
    float                   deviation,
    datamunge_rl_Bandit**   out);

/** @brief Construct a Gaussian testbed with independently seeded standard-normal means.
 *  @param arms From one to one million arms with unit reward deviation.
 *  @param seed Seed for initialization; the reward stream starts at seed zero.
 *  @param out Receives the owned bandit on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  Call datamunge_rl_Bandit_testbed(10, 42, &bandit) for ten seeded arm means.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Bandit_testbed(int arms, uint64_t seed, datamunge_rl_Bandit** out);

/** @brief Construct logistic arm models with seeded normal weights and half-scale biases.
 *  @param dimension Context size in [1, 4096].
 *  @param arms Arm count in [1, 4096].
 *  @param seed Model seed. The independent context and reward stream starts at seed zero.
 *  @param out Receives the owned bandit on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  After datamunge_rl_Bandit_contextual(3, 4, 19, &bandit), reset its Env to draw a context.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Bandit_contextual(int dimension, int arms, uint64_t seed, datamunge_rl_Bandit** out);

/** @brief Copy the model, current context and reward stream into an independent bandit.
 *  @param source Bandit to copy.
 *  @param out Receives the owned copy on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  Clone a contextual bandit after reset to compare reward samples from two arms.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Bandit_clone(const datamunge_rl_Bandit* source, datamunge_rl_Bandit** out);

/** @brief Release the model, context and any lazily allocated action labels.
 *  @param bandit Bandit to release, or NULL.
 *  @par Example
 *  See datamunge_rl_Bandit_create().
 */
DATAMUNGE_C_API void datamunge_rl_Bandit_free(datamunge_rl_Bandit* bandit);

/** @brief Borrow an Env. Every successful action returns an empty terminal observation.
 *  The native stream uses MT19937-64 and Float32 polar normal draws. Serialize operations on an
 *  instance, including action-label queries. A contextual reset returns a borrowed context.
 *  A valid contextual action before reset consumes its reward draw and returns
 * DATAMUNGE_LOGIC_ERROR.
 *  @param bandit Bandit to borrow, or NULL for an empty handle.
 *  @return Env valid while its owner lives.
 *  @par Example
 *  See datamunge_rl_Bandit_create().
 */
DATAMUNGE_C_API datamunge_rl_Env datamunge_rl_Bandit_env(datamunge_rl_Bandit* bandit);

/** @brief Borrow the current contextual observation without drawing random values.
 *  @param bandit Bandit to inspect, or NULL.
 *  @return Context valid until the next reset or destruction, or an empty view for a
 *  stationary or uninitialized bandit.
 *  @par Example
 *  After resetting a contextual bandit, inspect its coordinates with
 *  datamunge_rl_Bandit_context(bandit).
 */
DATAMUNGE_C_API datamunge_cvec_f32 datamunge_rl_Bandit_context(const datamunge_rl_Bandit* bandit);

/** @brief Return the fixed arm mean or its probability conditioned on the current context.
 *  @param bandit Bandit to inspect.
 *  @param arm Zero-based arm index.
 *  @param out Receives the expected reward on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE or
 *  DATAMUNGE_LOGIC_ERROR if a contextual bandit requires reset.
 *  @par Example
 *  Call datamunge_rl_Bandit_expected_reward(bandit, 0, &mean) to inspect arm zero.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Bandit_expected_reward(const datamunge_rl_Bandit* bandit, int arm, float* out);

/** @brief Return the first arm with maximal expected reward, including when probabilities tie.
 *  @param bandit Bandit to inspect. A contextual model with multiple arms must have been reset.
 *  @param out Receives the arm index on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LOGIC_ERROR.
 *  @par Example
 *  Call datamunge_rl_Bandit_best_arm(bandit, &best) before selecting a greedy action.
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_Bandit_best_arm(const datamunge_rl_Bandit* bandit, int* out);

DATAMUNGE_C_END

/** @brief Check source count, Gaussian deviation and finiteness in source order. */
static inline datamunge_status datamunge_rl_bandit_check_means_impl(
    datamunge_cvec_f32 means,
    float              deviation) {
  if (means.size < 1 || means.size > 1000000 || !means.data || !means.stride)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulation dimension outside bounds");
  if (!isfinite(deviation) || deviation < 0.f)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite nonnegative reward deviation");
  for (size_t i = 0; i < means.size; ++i)
    if (!isfinite(datamunge_cvec_f32_get(means, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite arm means required");
  return DATAMUNGE_OK;
}

/** @brief Check the range of an already validated finite Bernoulli parameter row. */
static inline datamunge_status datamunge_rl_bandit_check_probabilities_impl(
    datamunge_cvec_f32 probabilities) {
  for (size_t i = 0; i < probabilities.size; ++i) {
    const float p = datamunge_cvec_f32_get(probabilities, i);
    if (p < 0.f || p > 1.f)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bernoulli probabilities outside[0,1]");
  }
  return DATAMUNGE_OK;
}

/** @brief Test a zero-based index against the configured arm count. */
static inline bool datamunge_rl_bandit_valid_arm_impl(int arm, int count) {
  return arm >= 0 && arm < count;
}

/** @brief Return the first arm with maximal mean in a nonempty contiguous row. */
static inline int datamunge_rl_bandit_best_mean_impl(const float* means, int count) {
  int best = 0;
  for (int arm = 1; arm < count; ++arm)
    if (means[arm] > means[best])
      best = arm;
  return best;
}

/** @brief Compute the logistic expectation in source Float32 accumulation order. */
static inline float datamunge_rl_bandit_probability_impl(
    float        bias,
    const float* weights,
    const float* context,
    int          dimension) {
  float logit = bias;
  for (int i = 0; i < dimension; ++i)
    logit += weights[i] * context[i];
  return 1.f / (1.f + expf(-logit));
}

/** @brief Compare a Float32 draw in [0, 1) to the arm probability. */
static inline float datamunge_rl_bandit_binary_impl(float draw, float probability) {
  return draw < probability ? 1.f : 0.f;
}

/** @brief One standard-normal sample from a borrowed stream. */
typedef float (*datamunge_rl_BanditDraw)(void* user);

/** @brief Fill a parameter or context row in draw order, with the requested sample scale. */
static inline void datamunge_rl_bandit_fill_impl(
    float*                  out,
    size_t                  count,
    float                   scale,
    datamunge_rl_BanditDraw draw,
    void*                   user) {
  for (size_t i = 0; i < count; ++i)
    out[i] = scale * draw(user);
}

/** @brief Read an arm's contextual expectation after the caller validates the model state. */
typedef float (*datamunge_rl_BanditExpectation)(const void* model, int arm);

/** @brief Select the first maximum in arm order, using the source reward comparison. */
static inline int datamunge_rl_bandit_best_contextual_impl(
    int                            count,
    datamunge_rl_BanditExpectation expectation,
    const void*                    model) {
  int best = 0;
  for (int arm = 1; arm < count; ++arm)
    if (expectation(model, arm) > expectation(model, best))
      best = arm;
  return best;
}

#endif
