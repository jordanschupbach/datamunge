/** @file token_distribution.c
 *  @brief Vocabulary ranking, filtering and categorical draws. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/token_distribution.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Validate logits and find the first finite maximum. */
static datamunge_status maximum_token(const double* logits, size_t count, int* token) {
  double maximum = -INFINITY;
  int best = -1;
  for (size_t i = 0; i < count; ++i) {
    const double x = logits[i];
    if (isnan(x) || x == INFINITY)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite or negative-infinity logits required");
    if (maximum < x) {
      maximum = x;
      best = (int)i;
    }
  }
  if (best < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "at least one finite logit required");
  *token = best;
  return DATAMUNGE_OK;
}

/** @brief Merge-sort token IDs by decreasing score and ascending ID on ties. */
static void sort_tokens(const double* logits, int* order, int* scratch, size_t count) {
  if (count <= 16) {
    for (size_t i = 1; i < count; ++i) {
      const int id = order[i];
      const double score = logits[id];
      size_t j = i;
      while (j && logits[order[j - 1]] < score) {
        order[j] = order[j - 1];
        --j;
      }
      order[j] = id;
    }
    return;
  }
  const size_t mid = count / 2;
  sort_tokens(logits, order, scratch, mid);
  sort_tokens(logits, order + mid, scratch, count - mid);
  if (logits[order[mid - 1]] >= logits[order[mid]])
    return;
  memcpy(scratch, order, mid * sizeof *scratch);
  size_t a = 0, b = mid, pos = 0;
  while (a < mid && b < count)
    order[pos++] = logits[scratch[a]] >= logits[order[b]] ? scratch[a++] : order[b++];
  if (a < mid)
    memcpy(order + pos, scratch + a, (mid - a) * sizeof *scratch);
}

datamunge_status datamunge_nn_filter_tokens(
    const double* logits, size_t count, double temperature, int top_k, double top_p,
    double* probability, int* retained, size_t* kept, double* retained_mass) {
  if (!logits || !count || count > INT_MAX || !isfinite(temperature) || temperature <= 0 || top_k < 0 ||
      !isfinite(top_p) || top_p <= 0 || top_p > 1 || !probability || !retained || !kept || !retained_mass)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "valid logits/temperature/top-k/top-p required");

  int best = 0;
  DATAMUNGE_TRY(maximum_token(logits, count, &best));
  int local[64];
  int* scratch = count / 2 <= sizeof local / sizeof *local ? local :
      datamunge_calloc(count / 2, sizeof *scratch);
  if (!scratch)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "token sort workspace");

  const double max_logit = logits[best];
  double mass = 0;
  for (size_t i = 0; i < count; ++i) {
    probability[i] = exp((logits[i] - max_logit) / temperature);
    mass += probability[i];
    retained[i] = (int)i;
  }
  for (size_t i = 0; i < count; ++i)
    probability[i] /= mass;

  sort_tokens(logits, retained, scratch, count);
  if (scratch != local)
    datamunge_free(scratch);

  const size_t limit = top_k > 0 && (size_t)top_k < count ? (size_t)top_k : count;
  double available = 0;
  for (size_t i = 0; i < limit; ++i)
    available += probability[retained[i]];

  size_t keep = 0;
  double cumulative = 0;
  while (keep < limit) {
    const double p = probability[retained[keep]];
    if (p == 0)
      break;
    cumulative += p;
    ++keep;
    if (top_p < 1 && cumulative >= top_p * available)
      break;
  }
  for (size_t i = 0; i < keep; ++i)
    probability[retained[i]] /= cumulative;
  for (size_t i = keep; i < count; ++i)
    probability[retained[i]] = 0;

  *kept = keep;
  *retained_mass = cumulative;
  return DATAMUNGE_OK;
}

/** @brief Validate normalization and sample in identity or supplied order. */
static datamunge_status draw(
    const double* probability, const int* order, size_t count, double uniform, int* token) {
  if (!isfinite(uniform) || uniform < 0 || uniform >= 1 || !count || !probability || !token)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform in [0,1) and nonempty probability vector required");
  double mass = 0;
  int last = -1;
  for (size_t i = 0; i < count; ++i) {
    const int id = order ? order[i] : (int)i;
    const double p = probability[id];
    if (!isfinite(p) || p < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonnegative finite probabilities required");
    mass += p;
    if (p > 0)
      last = id;
  }
  if (fabs(mass - 1) > 1e-9 || last < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized probability vector required");
  double cumulative = 0;
  for (size_t i = 0; i < count; ++i) {
    const int id = order ? order[i] : (int)i;
    cumulative += probability[id];
    if (uniform < cumulative) {
      *token = id;
      return DATAMUNGE_OK;
    }
  }
  *token = last;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_draw_token(
    const double* probability, size_t count, double uniform, int* token) {
  if (count > INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform in [0,1) and nonempty probability vector required");
  return draw(probability, NULL, count, uniform, token);
}

datamunge_status datamunge_nn_draw_ranked_token(
    const double* probability, size_t count, const int* retained, size_t kept, double uniform, int* token) {
  if (count > INT_MAX || (count && !probability) || (kept && !retained))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid ranked token IDs");
  uint8_t local[128] = {0};
  uint8_t* seen = count <= sizeof local ? local : datamunge_calloc(count, sizeof *seen);
  if (!seen)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ranked token workspace");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < kept; ++i) {
    const int id = retained[i];
    if (id < 0 || (size_t)id >= count || seen[id]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid ranked token IDs");
      break;
    }
    seen[id] = 1;
  }
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < count; ++i)
      if (!seen[i] && probability[i] != 0.0) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranked distribution omits a positive-mass token");
        break;
      }
  }
  if (seen != local)
    datamunge_free(seen);
  return status == DATAMUNGE_OK ? draw(probability, retained, kept, uniform, token) : status;
}

datamunge_status datamunge_nn_greedy_token(const double* logits, size_t count, int* token) {
  if (!logits || !count || count > INT_MAX || !token)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "valid logits/temperature/top-k/top-p required");
  return maximum_token(logits, count, token);
}
