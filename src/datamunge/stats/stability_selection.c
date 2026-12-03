/** @file stability_selection.c
 *  @brief Paired subsampling across a grid of regularization levels.
 */
#include <datamunge/stats/stability_selection.h>

#include "subsample_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Ascending order of doubles for qsort. */
static int stability_compare_f64(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Ascending order of size_t values for qsort. */
static int stability_compare_sz(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

void datamunge_stats_StabilitySelectionResult_free(datamunge_stats_StabilitySelectionResult* result) {
  if (!result) return;
  datamunge_free(result->levels);
  datamunge_free(result->counts);
  datamunge_free(result->frequencies);
  datamunge_free(result->maximum_frequency);
  datamunge_free(result->stable_features);
  memset(result, 0, sizeof *result);
}

/** @brief Message of the general validation failure. */
static const char stability_invalid[] = "stability selection: invalid data, grid or sampling controls";

datamunge_status datamunge_stats_stability_selection(
    datamunge_cmat_f64 predictors, const double* response, size_t response_size, const double* levels,
    size_t level_count, datamunge_stats_StabilitySelector select, void* userdata,
    const datamunge_stats_StabilitySelectionOptions* options, datamunge_stats_StabilitySelectionResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = predictors.rows, p = predictors.cols;
  if (n == 0 || p == 0 || n != response_size || level_count == 0 || !select || options->subsamples == 0 ||
      !(options->sample_fraction > 0 && options->sample_fraction <= 1) ||
      !(options->selection_threshold > .5 && options->selection_threshold <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, stability_invalid);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(datamunge_cmat_f64_get(predictors, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, stability_invalid);
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(response[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, stability_invalid);
  for (size_t k = 0; k < level_count; ++k)
    if (!(levels[k] >= 0 && isfinite(levels[k]))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, stability_invalid);

  datamunge_status status = DATAMUNGE_OK;
  datamunge_stats_StabilitySelectionResult r;
  memset(&r, 0, sizeof r);
  size_t *indices = NULL, *selected = NULL;
  double *x = NULL, *y = NULL;
  double* distinct = (double*)datamunge_alloc(level_count * sizeof(double));
  if (!distinct) return datamunge_error(DATAMUNGE_NO_MEMORY, "stability selection: out of memory");
  memcpy(distinct, levels, level_count * sizeof(double));
  qsort(distinct, level_count, sizeof(double), stability_compare_f64);
  for (size_t k = 1; k < level_count; ++k)
    if (distinct[k - 1] == distinct[k]) {
      datamunge_free(distinct);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stability selection: regularization levels must be distinct");
    }
  datamunge_free(distinct);

  const size_t size =
      options->sample_fraction == 1 ? n : (size_t)((double)n * options->sample_fraction);
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stability selection: sample fraction retains no rows");
  if (level_count > ((size_t)PTRDIFF_MAX / sizeof(uint64_t)) / p ||
      level_count > ((size_t)PTRDIFF_MAX / sizeof(double)) / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stability selection: grid matrices exceed storage capacity");

  const size_t cells = level_count * p;
  r.levels = (double*)datamunge_alloc(level_count * sizeof(double));
  r.counts = (uint64_t*)datamunge_alloc(cells * sizeof(uint64_t));
  r.frequencies = (double*)datamunge_alloc(cells * sizeof(double));
  r.maximum_frequency = (double*)datamunge_alloc(p * sizeof(double));
  indices = (size_t*)datamunge_alloc(n * sizeof(size_t));
  x = (double*)datamunge_alloc(size * p * sizeof(double));
  y = (double*)datamunge_alloc(size * sizeof(double));
  if (!r.levels || !r.counts || !r.frequencies || !r.maximum_frequency || !indices || !x || !y) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "stability selection: out of memory");
    goto done;
  }
  memcpy(r.levels, levels, level_count * sizeof(double));
  memset(r.counts, 0, cells * sizeof(uint64_t));
  r.level_count = level_count;
  r.features = p;
  r.sample_size = size;
  memset(x, 0, size * p * sizeof(double));
  memset(y, 0, size * sizeof(double));

  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  const datamunge_cmat_f64 sample = datamunge_cmat_f64_of(x, size, p);
  for (size_t b = 0; b < options->subsamples; ++b) {
    if ((status = datamunge_stats_subsample_draw_rows(indices, n, size, &source)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < size; ++i) {
      const size_t row = indices[i];
      y[i] = response[row];
      for (size_t j = 0; j < p; ++j) x[i * p + j] = datamunge_cmat_f64_get(predictors, row, j);
    }
    for (size_t k = 0; k < level_count; ++k) {
      size_t count = 0;
      selected = NULL;
      if ((status = select(sample, y, levels[k], &selected, &count, userdata)) != DATAMUNGE_OK) goto done;
      if (count) qsort(selected, count, sizeof(size_t), stability_compare_sz);
      int bad = count != 0 && selected[count - 1] >= p;
      for (size_t i = 1; i < count && !bad; ++i) bad = selected[i - 1] == selected[i];
      if (bad) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stability selection: invalid or repeated selected feature");
        goto done;
      }
      for (size_t i = 0; i < count; ++i) ++r.counts[k * p + selected[i]];
      datamunge_free(selected);
      selected = NULL;
    }
  }
  for (size_t j = 0; j < p; ++j) {
    double maximum = 0;
    for (size_t k = 0; k < level_count; ++k) {
      const double frequency = (double)((long double)r.counts[k * p + j] / options->subsamples);
      r.frequencies[k * p + j] = frequency;
      maximum = maximum < frequency ? frequency : maximum;
    }
    r.maximum_frequency[j] = maximum;
    if (maximum >= options->selection_threshold) ++r.stable_count;
  }
  if (r.stable_count) {
    r.stable_features = (size_t*)datamunge_alloc(r.stable_count * sizeof(size_t));
    if (!r.stable_features) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "stability selection: out of memory");
      goto done;
    }
    size_t m = 0;
    for (size_t j = 0; j < p; ++j)
      if (r.maximum_frequency[j] >= options->selection_threshold) r.stable_features[m++] = j;
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_free(selected);
  datamunge_free(indices);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_stats_StabilitySelectionResult_free(&r);
  return status;
}
