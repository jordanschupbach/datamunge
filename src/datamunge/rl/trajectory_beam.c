/** @file trajectory_beam.c
 *  @brief Native trajectory beam expansion, scoring, stable ranking and ownership. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <datamunge/rl/trajectory_beam.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/** @brief One borrowed prefix and its ranking information. */
typedef struct Candidate {
  int32_t* tokens;     /**< Observed and generated prefix with room for the current triple. */
  double   value;      /**< Discounted predicted return. */
  double   likelihood; /**< Sum of type-normalized token log likelihoods. */
  size_t   order;      /**< Expansion order, used as the final sorting key. */
} Candidate;

/** @brief Borrow the predictor and carry the current child prefix length. */
typedef struct Prediction {
  datamunge_rl_TrajectoryPredict predict; /**< Predict next-token logits for one prefix. */
  void*                          user;    /**< Caller-owned predictor state. */
  size_t                         length;  /**< Number of populated tokens in the child prefix. */
} Prediction;

/** @brief Allocate enough checked storage to hold a new child prefix. */
static datamunge_status candidate_allocate(Candidate* candidate, size_t capacity) {
  if (capacity > PTRDIFF_MAX / sizeof(int32_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trajectory_beam_plan: token capacity");
  candidate->tokens = datamunge_alloc(capacity * sizeof(int32_t));
  if (!candidate->tokens)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "trajectory_beam_plan: cannot allocate tokens");
  return DATAMUNGE_OK;
}

/** @brief A ranked level and its contiguous, owned prefix storage. */
typedef struct Frontier {
  Candidate* entries; /**< Ranked retained candidates. */
  int32_t*   tokens;  /**< Backing storage for the candidate prefixes. */
  size_t     count;   /**< Number of retained candidates. */
} Frontier;

/** @brief Release both arrays of a frontier. */
static void release(Frontier frontier) {
  datamunge_free(frontier.entries);
  datamunge_free(frontier.tokens);
}

/** @brief Select the first maximal logit, then normalize the chosen token within its type. */
static inline datamunge_status score_token(
    Candidate*         child,
    size_t             position,
    datamunge_cvec_i32 allowed,
    datamunge_cvec_f32 logits,
    int32_t            selected) {
  if (!logits.data)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "trajectory_beam_plan: invalid candidate logit");
  int32_t best       = 0;
  float   best_logit = -INFINITY;
  for (size_t i = 0; i < allowed.size; ++i) {
    const int32_t token = datamunge_cvec_i32_get(allowed, i);
    if (token < 0 || (size_t)token >= logits.size)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "trajectory_beam_plan: invalid candidate logit");
    const float logit = datamunge_cvec_f32_get(logits, (size_t)token);
    if (!isfinite(logit))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "trajectory_beam_plan: invalid candidate logit");
    if (logit > best_logit) {
      best       = token;
      best_logit = logit;
    }
  }
  double mass = 0;
  for (size_t i = 0; i < allowed.size; ++i) {
    const int32_t token = datamunge_cvec_i32_get(allowed, i);
    const float   logit = datamunge_cvec_f32_get(logits, (size_t)token);
    mass += logit == best_logit ? 1.0 : expf(logit - best_logit);
  }
  const int32_t chosen = selected < 0 ? best : selected;
  const float   chosen_logit =
      selected < 0 ? best_logit : datamunge_cvec_f32_get(logits, (size_t)selected);
  child->likelihood += chosen_logit - best_logit - (mass == 1 ? 0 : log(mass));
  child->tokens[position] = chosen;
  return DATAMUNGE_OK;
}

/** @brief Borrow predictions and specialize scoring when both arrays are contiguous. */
static datamunge_status
append(Candidate* child, Prediction* stream, datamunge_cvec_i32 allowed, int32_t selected) {
  datamunge_cvec_f32 logits = {0};
  DATAMUNGE_TRY(stream->predict(stream->user, child->tokens, stream->length, &logits));
  const size_t position = stream->length++;
  if (allowed.stride == 1 && logits.stride == 1)
    return score_token(
        child,
        position,
        datamunge_cvec_i32_of(allowed.data, allowed.size),
        datamunge_cvec_f32_of(logits.data, logits.size),
        selected);
  return score_token(child, position, allowed, logits, selected);
}

/** @brief Sort descending by return, then likelihood, then ascending expansion index. */
static int rank_candidate(const void* a, const void* b) {
  const Candidate* left  = a;
  const Candidate* right = b;
  if (left->value != right->value)
    return left->value > right->value ? -1 : 1;
  if (left->likelihood != right->likelihood)
    return left->likelihood > right->likelihood ? -1 : 1;
  return (left->order > right->order) - (left->order < right->order);
}

/** @brief Keep trajectory traversal inputs together while expanding one beam level. */
typedef struct Planner {
  datamunge_cvec_i32 actions;    /**< Allowed action IDs in expansion order. */
  datamunge_cvec_i32 states;     /**< Allowed successor IDs. */
  datamunge_cvec_i32 reward_ids; /**< Allowed reward IDs. */
  datamunge_cvec_f64 rewards;    /**< Reward value for each reward ID. */
  double             discount;   /**< Reward discount per planned transition. */
  Prediction         stream;     /**< Predictor and current prefix position. */
} Planner;

/** @brief Expand one parent-action candidate in the original callback order. */
static datamunge_status expand(
    Planner*         planner,
    const Candidate* parent,
    size_t           length,
    int32_t          action,
    int32_t          step,
    Candidate*       child) {
  memcpy(child->tokens, parent->tokens, length * sizeof(int32_t));
  child->value       = parent->value;
  child->likelihood  = parent->likelihood;
  Prediction* stream = &planner->stream;
  stream->length     = length;
  DATAMUNGE_TRY(append(child, stream, planner->actions, action));
  DATAMUNGE_TRY(append(child, stream, planner->reward_ids, -1));
  const size_t reward = (size_t)(child->tokens[length + 1] - planner->reward_ids.data[0]);
  const double weight = step == 0   ? 1
                        : step == 1 ? planner->discount
                                    : pow(planner->discount, (double)step);
  child->value += weight * datamunge_cvec_f64_get(planner->rewards, reward);
  return append(child, stream, planner->states, -1);
}

/** @brief Keep the best small frontier and return one displaced prefix for reuse. */
static int32_t* retain(Candidate* frontier, size_t* count, size_t capacity, Candidate child) {
  size_t   position = *count;
  int32_t* spare    = NULL;
  if (position == capacity) {
    if (rank_candidate(&child, &frontier[position - 1]) >= 0)
      return child.tokens;
    spare = frontier[--position].tokens;
  } else {
    ++*count;
  }
  while (position && rank_candidate(&child, &frontier[position - 1]) < 0) {
    frontier[position] = frontier[position - 1];
    --position;
  }
  frontier[position] = child;
  return spare;
}

/** @brief Evaluate the next level and retain the highest-ranked prefixes. */
static datamunge_status advance(
    Planner*         planner,
    size_t           length,
    int32_t          step,
    size_t           width,
    const Candidate* parents,
    size_t           count,
    Frontier*        out) {
  if (count > SIZE_MAX / planner->actions.size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trajectory_beam_plan: beam capacity");
  const size_t total       = count * planner->actions.size;
  const size_t keep        = width < total ? width : total;
  const bool   incremental = keep <= 16;
  const size_t capacity    = incremental ? keep : total;
  const size_t buffers     = incremental && keep < total ? keep + 1 : capacity;
  const size_t stride      = length + 3;
  if (capacity > PTRDIFF_MAX / sizeof(Candidate) ||
      buffers > (PTRDIFF_MAX / sizeof(int32_t)) / stride)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trajectory_beam_plan: beam capacity");
  Frontier next = {
      .entries = datamunge_alloc(capacity * sizeof(Candidate)),
      .tokens  = datamunge_alloc(buffers * stride * sizeof(int32_t))};
  if (!next.entries || !next.tokens) {
    release(next);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "trajectory_beam_plan: cannot allocate beam");
  }
  size_t   i = 0, buffers_used = 0;
  int32_t* spare = NULL;
  for (size_t row = 0; row < count; ++row)
    for (size_t a = 0; a < planner->actions.size; ++a, ++i) {
      if (!spare)
        spare = next.tokens + buffers_used++ * stride;
      Candidate              child  = {.tokens = spare, .order = i};
      const datamunge_status status = expand(
          planner,
          &parents[row],
          length,
          datamunge_cvec_i32_get(planner->actions, a),
          step,
          &child);
      if (status != DATAMUNGE_OK) {
        release(next);
        return status;
      }
      if (incremental)
        spare = retain(next.entries, &next.count, keep, child);
      else {
        next.entries[next.count++] = child;
        spare                      = NULL;
      }
    }
  if (!incremental) {
    qsort(next.entries, total, sizeof *next.entries, rank_candidate);
    if (keep < total) {
      int32_t* tokens = datamunge_alloc(keep * stride * sizeof *tokens);
      if (!tokens) {
        release(next);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "trajectory_beam_plan: cannot retain beam");
      }
      for (size_t j = 0; j < keep; ++j) {
        int32_t* prefix = tokens + j * stride;
        memcpy(prefix, next.entries[j].tokens, stride * sizeof *prefix);
        next.entries[j].tokens = prefix;
      }
      datamunge_free(next.tokens);
      next.tokens = tokens;
    }
  }
  next.count = keep;
  *out       = next;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_trajectory_beam_plan(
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
    int32_t**                      out) {
  if (!history.size || !actions.size || !states.size || !rewards.size || !history.data ||
      !actions.data || !states.data || !rewards.data || !predict || !out || horizon < 1 ||
      width == 0 || !(discount >= 0 && discount <= 1) || reward_offset < 0 ||
      rewards.size - 1 > (size_t)(INT32_MAX - reward_offset))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "trajectory_beam_plan: invalid planner options");
  for (size_t i = 0; i < rewards.size; ++i)
    if (!isfinite(datamunge_cvec_f64_get(rewards, i)))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "trajectory_beam_plan: invalid planner options");
  const size_t max_tokens = PTRDIFF_MAX / sizeof(int32_t);
  if (history.size > max_tokens || (size_t)horizon > (max_tokens - history.size) / 3 ||
      rewards.size > max_tokens)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trajectory_beam_plan: token capacity");

  int32_t    local_history[32], local_rewards[16];
  Candidate  root          = {0};
  const bool small_history = history.size <= sizeof local_history / sizeof *local_history;
  if (small_history)
    root.tokens = local_history;
  else
    DATAMUNGE_TRY(candidate_allocate(&root, history.size));
  const bool small_rewards = rewards.size <= sizeof local_rewards / sizeof *local_rewards;
  int32_t*   reward_ids =
      small_rewards ? local_rewards : datamunge_alloc(rewards.size * sizeof(int32_t));
  if (!reward_ids) {
    if (!small_history)
      datamunge_free(root.tokens);
    return datamunge_error(
        DATAMUNGE_NO_MEMORY, "trajectory_beam_plan: cannot allocate reward tokens");
  }
  for (size_t i = 0; i < history.size; ++i)
    root.tokens[i] = datamunge_cvec_i32_get(history, i);
  for (size_t i = 0; i < rewards.size; ++i)
    reward_ids[i] = reward_offset + (int32_t)i;
  Planner planner = {
      actions,
      states,
      datamunge_cvec_i32_of(reward_ids, rewards.size),
      rewards,
      discount,
      {predict, user, 0}};
  Frontier         beam   = {0};
  size_t           length = history.size;
  datamunge_status status = DATAMUNGE_OK;
  for (int32_t step = 0; status == DATAMUNGE_OK && step < horizon; ++step) {
    Frontier         next    = {0};
    const Candidate* parents = beam.entries ? beam.entries : &root;
    const size_t     count   = beam.entries ? beam.count : 1;
    status                   = advance(&planner, length, step, width, parents, count, &next);
    release(beam);
    beam = next;
    length += 3;
  }
  if (status == DATAMUNGE_OK) {
    const size_t bytes  = (length - history.size) * sizeof(int32_t);
    int32_t*     result = datamunge_alloc(bytes);
    if (!result)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "trajectory_beam_plan: cannot allocate output");
    else {
      memcpy(result, beam.entries[0].tokens + history.size, bytes);
      *out = result;
    }
  }
  release(beam);
  if (!small_rewards)
    datamunge_free(reward_ids);
  if (!small_history)
    datamunge_free(root.tokens);
  return status;
}
