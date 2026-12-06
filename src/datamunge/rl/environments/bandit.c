/** @file bandit.c
 *  @brief Own seeded native Gaussian, Bernoulli and logistic bandit environments. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/rl/environments/bandit.h>
#include <stdio.h>
#include <string.h>

/** @brief Native bandit parameters, independent trial RNG and metadata. */
struct datamunge_rl_Bandit {
  datamunge_rl_BanditKind kind;      /**< Stationary reward family or contextual model. */
  int                     arms;      /**< Number of selectable arms. */
  int                     dim;       /**< Context width, zero for stationary bandits. */
  float                   deviation; /**< Gaussian reward deviation. */
  float*                  values;    /**< Stationary means or packed weights, biases and context. */
  bool has_context; /**< Whether reset has initialized the contextual observation. */
  datamunge_random_MersenneTwister64 rng;      /**< Independent context and reward generator. */
  char                               name[48]; /**< Terminated environment name. */
  datamunge_text* labels; /**< Cached action metadata, allocated on first query. */
  char (*label_text)[16]; /**< Backing store for arm names. */
};

/** @brief A Float32 polar normal generator with an optional saved second sample. */
typedef struct BanditNormal {
  datamunge_random_MersenneTwister64* engine; /**< Borrowed MT19937-64 stream. */
  float                               spare;  /**< Other coordinate from the last accepted pair. */
  bool                                has_spare; /**< Whether spare is available. */
} BanditNormal;

/** @brief One full-word Float32 uniform sample from the source native engine. */
static float uniform(datamunge_random_MersenneTwister64* engine) {
  return datamunge_rl_env_unit_f32_impl(datamunge_random_MersenneTwister64_next(engine));
}

/** @brief Draw a normal using Marsaglia's polar method and the source sample order. */
static float normal(void* user) {
  BanditNormal* draw = user;
  if (draw->has_spare) {
    draw->has_spare = false;
    return draw->spare;
  }
  float x, y, radius_squared;
  do {
    x              = 2.f * uniform(draw->engine) - 1.f;
    y              = 2.f * uniform(draw->engine) - 1.f;
    radius_squared = x * x + y * y;
  } while (radius_squared > 1.f || radius_squared == 0.f);
  const float scale = sqrtf(-2.f * logf(radius_squared) / radius_squared);
  draw->spare       = x * scale;
  draw->has_spare   = true;
  return y * scale;
}

/** @brief Draw from a persistent standard-normal stream, including its saved coordinate. */
static float standard_normal(void* user) {
  return normal(user) + 0.f;
}

/** @brief Consume a fresh normal pair for each episode context coordinate. */
static float fresh_normal(void* user) {
  BanditNormal draw = {.engine = user};
  return normal(&draw) + 0.f;
}

/** @brief Compute the number of floats in the native allocation. */
static size_t value_count(int arms, int dim) {
  return (size_t)arms * ((size_t)dim + 1) + (size_t)dim;
}

/** @brief Allocate validated model geometry and initialize its metadata and episode RNG. */
static datamunge_status allocate(
    datamunge_rl_BanditKind kind,
    int                     arms,
    int                     dim,
    float                   deviation,
    datamunge_rl_Bandit**   out) {
  datamunge_rl_Bandit* bandit = datamunge_calloc(1, sizeof *bandit);
  if (!bandit)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate bandit");
  bandit->values = datamunge_alloc(value_count(arms, dim) * sizeof *bandit->values);
  if (!bandit->values) {
    datamunge_free(bandit);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate bandit parameters");
  }
  bandit->kind      = kind;
  bandit->arms      = arms;
  bandit->dim       = dim;
  bandit->deviation = deviation;
  datamunge_random_MersenneTwister64_seed(&bandit->rng, 0);
  if (dim)
    memcpy(bandit->name, "ContextualBandit", sizeof "ContextualBandit");
  else
    snprintf(
        bandit->name,
        sizeof bandit->name,
        "%sBandit(%d)",
        kind == DATAMUNGE_RL_BANDIT_GAUSSIAN ? "Gaussian" : "Bernoulli",
        arms);
  *out = bandit;
  return DATAMUNGE_OK;
}

/** @brief Borrow the first bias in a contextual parameter block. */
static float* biases(const datamunge_rl_Bandit* bandit) {
  return bandit->values + (size_t)bandit->arms * (size_t)bandit->dim;
}

/** @brief Borrow the contextual observation backing store. */
static float* context(const datamunge_rl_Bandit* bandit) {
  return biases(bandit) + bandit->arms;
}

datamunge_cvec_f32 datamunge_rl_Bandit_context(const datamunge_rl_Bandit* bandit) {
  return bandit && bandit->has_context ? datamunge_cvec_f32_of(context(bandit), (size_t)bandit->dim)
                                       : datamunge_cvec_f32_of(NULL, 0);
}

datamunge_status datamunge_rl_Bandit_create(
    datamunge_rl_BanditKind kind,
    datamunge_cvec_f32      means,
    float                   deviation,
    datamunge_rl_Bandit**   out) {
  if (!out || (kind != DATAMUNGE_RL_BANDIT_GAUSSIAN && kind != DATAMUNGE_RL_BANDIT_BERNOULLI))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid stationary bandit options");
  DATAMUNGE_TRY(datamunge_rl_bandit_check_means_impl(means, deviation));
  if (kind == DATAMUNGE_RL_BANDIT_BERNOULLI) {
    if (deviation != 0.f)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bernoulli deviation must be zero");
    DATAMUNGE_TRY(datamunge_rl_bandit_check_probabilities_impl(means));
  }
  datamunge_rl_Bandit* bandit;
  DATAMUNGE_TRY(allocate(kind, (int)means.size, 0, deviation, &bandit));
  for (size_t arm = 0; arm < means.size; ++arm)
    bandit->values[arm] = datamunge_cvec_f32_get(means, arm);
  *out = bandit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Bandit_testbed(int arms, uint64_t seed, datamunge_rl_Bandit** out) {
  size_t count;
  DATAMUNGE_TRY(datamunge_rl_env_checked_count(arms, 1000000, &count));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing bandit output");
  datamunge_rl_Bandit* bandit;
  DATAMUNGE_TRY(allocate(DATAMUNGE_RL_BANDIT_GAUSSIAN, arms, 0, 1.f, &bandit));
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  BanditNormal draw = {.engine = &engine};
  datamunge_rl_bandit_fill_impl(bandit->values, count, 1.f, standard_normal, &draw);
  *out = bandit;
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_rl_Bandit_contextual(int dimension, int arms, uint64_t seed, datamunge_rl_Bandit** out) {
  size_t rows, cols;
  DATAMUNGE_TRY(datamunge_rl_env_checked_count(arms, 4096, &rows));
  DATAMUNGE_TRY(datamunge_rl_env_checked_count(dimension, 4096, &cols));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing bandit output");
  datamunge_rl_Bandit* bandit;
  DATAMUNGE_TRY(allocate(DATAMUNGE_RL_BANDIT_CONTEXTUAL, arms, dimension, 0.f, &bandit));
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  BanditNormal draw = {.engine = &engine};
  datamunge_rl_bandit_fill_impl(bandit->values, rows * cols, 1.f, standard_normal, &draw);
  datamunge_rl_bandit_fill_impl(biases(bandit), rows, .5f, standard_normal, &draw);
  *out = bandit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Bandit_clone(
    const datamunge_rl_Bandit* source,
    datamunge_rl_Bandit**      out) {
  if (!source || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid bandit clone");
  datamunge_rl_Bandit* bandit;
  DATAMUNGE_TRY(allocate(source->kind, source->arms, source->dim, source->deviation, &bandit));
  size_t count = value_count(source->arms, source->dim);
  if (!source->has_context)
    count -= (size_t)source->dim;
  memcpy(bandit->values, source->values, count * sizeof *source->values);
  bandit->has_context = source->has_context;
  bandit->rng         = source->rng;
  *out                = bandit;
  return DATAMUNGE_OK;
}

void datamunge_rl_Bandit_free(datamunge_rl_Bandit* bandit) {
  if (bandit) {
    datamunge_free(bandit->labels);
    datamunge_free(bandit->label_text);
    datamunge_free(bandit->values);
    datamunge_free(bandit);
  }
}

/** @brief Evaluate a validated arm against the current contextual row. */
static float expected_contextual(const void* self, int arm) {
  const datamunge_rl_Bandit* bandit = self;
  return datamunge_rl_bandit_probability_impl(
      biases(bandit)[arm],
      bandit->values + (size_t)arm * (size_t)bandit->dim,
      context(bandit),
      bandit->dim);
}

datamunge_status
datamunge_rl_Bandit_expected_reward(const datamunge_rl_Bandit* bandit, int arm, float* out) {
  if (!bandit || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid bandit reward query");
  if (!datamunge_rl_bandit_valid_arm_impl(arm, bandit->arms))
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, bandit->dim ? "contextual arm" : "bandit arm");
  if (bandit->dim && !bandit->has_context)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "reset contextual bandit before reward query");
  *out = bandit->dim ? expected_contextual(bandit, arm) : bandit->values[arm];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_Bandit_best_arm(const datamunge_rl_Bandit* bandit, int* out) {
  if (!bandit || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid best arm query");
  if (bandit->dim && bandit->arms > 1 && !bandit->has_context)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "reset contextual bandit before reward query");
  *out = bandit->dim
             ? datamunge_rl_bandit_best_contextual_impl(bandit->arms, expected_contextual, bandit)
             : datamunge_rl_bandit_best_mean_impl(bandit->values, bandit->arms);
  return DATAMUNGE_OK;
}

/** @brief Describe the discrete arm choices. */
static datamunge_rl_ActionSpace space(const datamunge_rl_Bandit* bandit) {
  return (datamunge_rl_ActionSpace){.kind = DATAMUNGE_RL_ACTION_DISCRETE, .n = bandit->arms};
}

/** @brief Reset the contextual episode or return the stationary empty observation. */
static datamunge_status reset(void* self, datamunge_cvec_f32* out) {
  datamunge_rl_Bandit* bandit = self;
  if (bandit->dim) {
    float* row = context(bandit);
    datamunge_rl_bandit_fill_impl(row, (size_t)bandit->dim, 1.f, fresh_normal, &bandit->rng);
    bandit->has_context = true;
    *out                = datamunge_cvec_f32_of(row, (size_t)bandit->dim);
  } else {
    *out = datamunge_cvec_f32_of(NULL, 0);
  }
  return DATAMUNGE_OK;
}

/** @brief Apply one valid arm choice and return a terminal transition. */
static datamunge_status step(void* self, datamunge_rl_Action action, datamunge_rl_StepResult* out) {
  datamunge_rl_Bandit* bandit = self;
  DATAMUNGE_TRY(datamunge_rl_env_validate_action(space(bandit), action));
  float reward;
  if (bandit->kind == DATAMUNGE_RL_BANDIT_GAUSSIAN) {
    BanditNormal draw = {.engine = &bandit->rng};
    const float  mean = bandit->values[action.discrete];
    reward            = bandit->deviation == 0.f ? standard_normal(&draw) * 0.f + mean
                                                 : normal(&draw) * bandit->deviation + mean;
  } else {
    const float sample = uniform(&bandit->rng);
    float       expectation;
    DATAMUNGE_TRY(datamunge_rl_Bandit_expected_reward(bandit, action.discrete, &expectation));
    reward = datamunge_rl_bandit_binary_impl(sample, expectation);
  }
  *out = (datamunge_rl_StepResult){datamunge_cvec_f32_of(NULL, 0), reward, true, false};
  return DATAMUNGE_OK;
}

/** @brief Reseed draws without replacing the model or current context. */
static datamunge_status reseed(void* self, uint64_t seed) {
  datamunge_rl_Bandit* bandit = self;
  datamunge_random_MersenneTwister64_seed(&bandit->rng, seed);
  return DATAMUNGE_OK;
}

/** @brief Publish the discrete descriptor for this model. */
static datamunge_status action_space(const void* self, datamunge_rl_ActionSpace* out) {
  *out = space(self);
  return DATAMUNGE_OK;
}

/** @brief Publish the context width, zero for a stationary model. */
static datamunge_status observation_size(const void* self, int* out) {
  *out = ((const datamunge_rl_Bandit*)self)->dim;
  return DATAMUNGE_OK;
}

/** @brief Borrow the stored environment name. */
static datamunge_status name(const void* self, datamunge_text* out) {
  const datamunge_rl_Bandit* bandit = self;
  *out                              = datamunge_text_n(bandit->name, strlen(bandit->name));
  return DATAMUNGE_OK;
}

/** @brief Lazily materialize the source arm labels, retaining them until destruction. */
static datamunge_status action_names(const void* self, datamunge_rl_ActionNames* out) {
  datamunge_rl_Bandit* bandit = (datamunge_rl_Bandit*)self;
  if (!bandit->labels) {
    const size_t    count  = (size_t)bandit->arms;
    datamunge_text* labels = datamunge_alloc(count * sizeof *labels);
    char (*text)[16]       = datamunge_alloc(count * sizeof *text);
    if (!labels || !text) {
      datamunge_free(labels);
      datamunge_free(text);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate bandit arm labels");
    }
    for (int arm = 0; arm < bandit->arms; ++arm) {
      const int length = snprintf(text[arm], sizeof text[arm], "arm %d", arm);
      labels[arm]      = datamunge_text_n(text[arm], (size_t)length);
    }
    bandit->labels     = labels;
    bandit->label_text = text;
  }
  *out = (datamunge_rl_ActionNames){bandit->labels, (size_t)bandit->arms};
  return DATAMUNGE_OK;
}

datamunge_rl_Env datamunge_rl_Bandit_env(datamunge_rl_Bandit* bandit) {
  static const datamunge_rl_EnvOps ops = {
      .seed         = reseed,
      .reset        = reset,
      .step         = step,
      .action_space = action_space,
      .obs_size     = observation_size,
      .name         = name,
      .action_names = action_names};
  return (datamunge_rl_Env){bandit, bandit ? &ops : NULL};
}
