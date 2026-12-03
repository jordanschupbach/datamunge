/** @file learned_index.c
 *  @brief Interval least-squares rank models with certified residual bounds (see learned_index.h). */
#include <datamunge/algorithms/learned_index.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

/** @brief First index in [lo, hi) whose key exceeds @p value. */
static size_t li_upper_bound(const int32_t* keys, size_t lo, size_t hi, int64_t value) {
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (value < (int64_t)keys[mid]) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

int64_t datamunge_algorithms_learned_index_estimate(const datamunge_algorithms_LearnedIndex* index,
                                                    const datamunge_algorithms_LearnedIndexSegment* model,
                                                    int64_t offset) {
  const double predicted = model->intercept + model->slope * ((double)offset / (double)index->width);
  const double f = floor(predicted), hi = (double)index->size;
  return (int64_t)(f < 0.0 ? 0.0 : (hi < f ? hi : f));
}

/** @brief Widens the model's residual range with the error at query @p q of true rank @p rank. */
static void li_include(const datamunge_algorithms_LearnedIndex* index, datamunge_algorithms_LearnedIndexSegment* model,
                       int64_t start, int64_t q, int64_t rank) {
  const int64_t error = rank - datamunge_algorithms_learned_index_estimate(index, model, q - start);
  if (error < model->min_error) model->min_error = error;
  if (model->max_error < error) model->max_error = error;
}

datamunge_status datamunge_algorithms_learned_index_fit(const int32_t* keys, size_t n, int64_t width,
                                                        datamunge_algorithms_LearnedIndexSegment** segments,
                                                        size_t* count_out) {
  *segments = NULL;
  *count_out = 0;
  int sorted = 1;
  for (size_t i = 1; i < n && sorted; ++i) sorted = !(keys[i] < keys[i - 1]);
  if (n == 0 || width <= 0 || !sorted)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LearnedIndex requires sorted keys and positive width");
  if (n > (size_t)INT32_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LearnedIndex rank exceeds supported range");
  const int64_t count = ((int64_t)keys[n - 1] - keys[0]) / width + 1;
  if (count > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LearnedIndex interval count exceeds one million");
  datamunge_algorithms_LearnedIndexSegment* segs = datamunge_alloc((size_t)count * sizeof *segs);
  if (!segs) return DATAMUNGE_NO_MEMORY;
  const datamunge_algorithms_LearnedIndex view = {keys, n, width, segs, (size_t)count};
  const int64_t limit = keys[n - 1];
  size_t first = 0;
  for (int64_t i = 0; i < count; ++i) {
    const int64_t start = keys[0] + i * width;
    const int64_t span = limit - start < width - 1 ? limit - start : width - 1;
    const int64_t end = start + span;
    const size_t last = li_upper_bound(keys, first, n, end);
    datamunge_algorithms_LearnedIndexSegment model = {0, 0, 0, 0};
    double mean_x = 0, mean_y = 0, covariance = 0, variance = 0;
    int64_t m = 0;
    for (size_t run = first; run != last;) {
      const size_t next = li_upper_bound(keys, run, last, keys[run]);
      const int64_t weight = (int64_t)(next - run);
      const double x = (double)(keys[run] - start) / (double)width;
      const double y = (double)run;
      const double dx = x - mean_x, dy = y - mean_y;
      const double factor = (double)m * (double)weight / (double)(m + weight);
      covariance += factor * dx * dy;
      variance += factor * dx * dx;
      m += weight;
      mean_x += dx * (double)weight / (double)m;
      mean_y += dy * (double)weight / (double)m;
      run = next;
    }
    model.slope = variance > 0 ? covariance / variance : 0;
    model.intercept = m ? mean_y - model.slope * mean_x : (double)first;
    size_t run = first;
    int64_t cursor = start;
    while (run != last) {
      const int64_t key = keys[run];
      const int64_t rank = (int64_t)run;
      li_include(&view, &model, start, cursor, rank);
      li_include(&view, &model, start, key, rank);
      cursor = key + 1;
      run = li_upper_bound(keys, run, last, keys[run]);
    }
    if (cursor <= end) {
      li_include(&view, &model, start, cursor, (int64_t)last);
      li_include(&view, &model, start, end, (int64_t)last);
    }
    segs[i] = model;
    first = last;
  }
  *segments = segs;
  *count_out = (size_t)count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_LearnedIndex_create(const int32_t* keys, size_t n, int64_t width,
                                                          datamunge_algorithms_LearnedIndex* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_LearnedIndexSegment* segs;
  size_t count;
  DATAMUNGE_TRY(datamunge_algorithms_learned_index_fit(keys, n, width, &segs, &count));
  int32_t* copy = datamunge_alloc(n * sizeof *copy);
  if (!copy) {
    datamunge_free(segs);
    return DATAMUNGE_NO_MEMORY;
  }
  memcpy(copy, keys, n * sizeof *copy);
  out->keys = copy;
  out->size = n;
  out->width = width;
  out->segments = segs;
  out->segment_count = count;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LearnedIndex_free(datamunge_algorithms_LearnedIndex* index) {
  if (!index) return;
  datamunge_free((void*)index->keys);
  datamunge_free((void*)index->segments);
  memset(index, 0, sizeof *index);
}

/** @brief Clamps a rank to [0, size]. */
static size_t li_clamp(int64_t value, size_t size) {
  const int64_t hi = (int64_t)size;
  return (size_t)(value < 0 ? 0 : (hi < value ? hi : value));
}

void datamunge_algorithms_learned_index_rank_bounds(const datamunge_algorithms_LearnedIndex* index, int32_t key,
                                                    size_t* lo, size_t* hi) {
  const size_t n = index->size;
  if (key < index->keys[0]) {
    *lo = *hi = 0;
    return;
  }
  if (key > index->keys[n - 1]) {
    *lo = *hi = n;
    return;
  }
  const int64_t delta = (int64_t)key - index->keys[0];
  const datamunge_algorithms_LearnedIndexSegment* model = &index->segments[(size_t)(delta / index->width)];
  const int64_t rank = datamunge_algorithms_learned_index_estimate(index, model, delta % index->width);
  *lo = li_clamp(rank + model->min_error, n);
  *hi = li_clamp(rank + model->max_error, n);
}

size_t datamunge_algorithms_learned_index_lower_bound(const datamunge_algorithms_LearnedIndex* index, int32_t key) {
  size_t lo, hi;
  datamunge_algorithms_learned_index_rank_bounds(index, key, &lo, &hi);
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (index->keys[mid] < key) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
