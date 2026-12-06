/** @file count_exploration.c
 *  @brief Native density pseudo-counts and compact factorized category storage. */
#include <datamunge/base/alloc.h>
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <datamunge/rl/count_exploration.h>
#include <math.h>
#include <string.h>

/** @brief Translate shared density arithmetic into the C result contract. */
static datamunge_status checked_pseudo_count(double before, double after, double* count) {
  const char* error = datamunge_rl_pseudo_count_error(before, after);
  if (error)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  *count = datamunge_rl_pseudo_count_value(before, after);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_pseudo_count(double before, double after, double* count) {
  if (!count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pseudo-count needs an output");
  return checked_pseudo_count(before, after, count);
}

datamunge_status datamunge_rl_count_bonus(double count, double beta, double* bonus) {
  if (!bonus || !datamunge_rl_count_bonus_valid(count, beta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_COUNT_BONUS_ERROR);
  *bonus = datamunge_rl_count_bonus_value(count, beta);
  return DATAMUNGE_OK;
}

void datamunge_rl_FactorizedDensity_free(datamunge_rl_FactorizedDensity* density) {
  if (!density)
    return;
  datamunge_free(density->factors);
  datamunge_free(density->counts);
  *density = (datamunge_rl_FactorizedDensity){0};
}

/** @brief Allocate checked metadata and counts, leaving the destination untouched on failure. */
static datamunge_status
allocate(datamunge_rl_FactorizedDensity* density, size_t factors, size_t counts, double prior) {
  if (factors > SIZE_MAX / sizeof *density->factors || counts > SIZE_MAX / sizeof *density->counts)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "density storage exceeds capacity");
  datamunge_rl_FactorizedDensity fresh = {.size = factors, .prior = prior};
  if (factors) {
    fresh.factors = datamunge_alloc(factors * sizeof *density->factors);
    fresh.counts  = datamunge_calloc(counts, sizeof *density->counts);
    if (!fresh.factors || !fresh.counts) {
      datamunge_rl_FactorizedDensity_free(&fresh);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate density factors");
    }
  }
  *density = fresh;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_FactorizedDensity_init(
    datamunge_rl_FactorizedDensity* out,
    datamunge_cvec_i32              sizes,
    double                          prior) {
  if (!out || !sizes.size || !sizes.data || !isfinite(prior) || prior <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "density needs features and a positive prior");
  size_t count = 0;
  for (size_t i = 0; i < sizes.size; ++i) {
    const int32_t size = datamunge_cvec_i32_get(sizes, i);
    if (size < 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "feature cardinality must be positive");
    if (size > 1000000 || !isfinite(prior * size))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "density alphabet/prior normalization overflow");
    if ((size_t)size > SIZE_MAX - count)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "density storage exceeds capacity");
    count += (size_t)size;
  }
  DATAMUNGE_TRY(allocate(out, sizes.size, count, prior));
  size_t offset = 0;
  for (size_t i = 0; i < sizes.size; ++i) {
    const size_t size = (size_t)datamunge_cvec_i32_get(sizes, i);
    out->factors[i]   = (struct datamunge_rl_DensityFactor){size, offset};
    offset += size;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_FactorizedDensity_copy(
    datamunge_rl_FactorizedDensity*       out,
    const datamunge_rl_FactorizedDensity* source) {
  if (!out || !source || out == source)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density copy needs distinct storage");
  size_t count = 0;
  if (source->size) {
    const struct datamunge_rl_DensityFactor last = source->factors[source->size - 1];
    count                                        = last.offset + last.size;
  }
  DATAMUNGE_TRY(allocate(out, source->size, count, source->prior));
  out->total = source->total;
  if (source->size) {
    memcpy(out->factors, source->factors, source->size * sizeof *source->factors);
    memcpy(out->counts, source->counts, count * sizeof *source->counts);
  }
  return DATAMUNGE_OK;
}

/** @brief Translate density feature validation into the native diagnostic. */
static datamunge_status validate(
    const datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32                    features) {
  const datamunge_status status = datamunge_rl_density_validate(density, features);
  if (status == DATAMUNGE_OUT_OF_RANGE)
    return datamunge_error(status, DATAMUNGE_RL_DENSITY_CATEGORY_ERROR);
  if (status == DATAMUNGE_INVALID_ARGUMENT)
    return datamunge_error(status, DATAMUNGE_RL_DENSITY_SHAPE_ERROR);
  return status;
}

datamunge_status datamunge_rl_FactorizedDensity_probability(
    const datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32                    features,
    double*                               out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density probability needs an output");
  DATAMUNGE_TRY(validate(density, features));
  *out = datamunge_rl_density_probability(density, features);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_FactorizedDensity_observe(
    datamunge_rl_FactorizedDensity* density,
    datamunge_cvec_i32              features,
    double*                         count) {
  if (!density || !count)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "density observation needs state and an output");
  if (density->total == UINT64_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, DATAMUNGE_RL_DENSITY_OVERFLOW_ERROR);
  DATAMUNGE_TRY(validate(density, features));
  const datamunge_rl_DensityUpdate update = datamunge_rl_density_update(density, features);
  return checked_pseudo_count(update.before, update.after, count);
}
