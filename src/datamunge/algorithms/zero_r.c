/** @file zero_r.c
 *  @brief ZeroR column adapters behind datamunge/algorithms/zero_r.h. */
#include <datamunge/algorithms/zero_r.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <string.h>

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "ZeroR: out of memory"); }

void datamunge_algorithms_ZeroRCounts_free(datamunge_algorithms_ZeroRCounts* c) {
  if (!c) return;
  datamunge_free(c->class_values);
  datamunge_free(c->count);
  datamunge_free(c->proportion);
  memset(c, 0, sizeof *c);
}

void datamunge_algorithms_ZeroRConfusion_free(datamunge_algorithms_ZeroRConfusion* c) {
  if (!c) return;
  datamunge_free(c->class_values);
  datamunge_free(c->support);
  datamunge_free(c->predicted);
  datamunge_free(c->true_positive);
  datamunge_free(c->recall);
  datamunge_free(c->precision);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_algorithms_zero_r_labels(const double* values, const uint8_t* valid, size_t n, int* out) {
  for (size_t r = 0; r < n; ++r) {
    if (valid && valid[r] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    const double value = values[r];
    if (!isfinite(value) || value != floor(value) || value < (double)INT_MIN || value > (double)INT_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ZeroR: expected finite integer labels in int range");
    out[r] = (int)value;
  }
  return DATAMUNGE_OK;
}

/** @brief Validated labels (library array of max(n, 1)). */
static datamunge_status labels_of(const double* values, const uint8_t* valid, size_t n, int** out) {
  int* labels = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!labels) return oom();
  const datamunge_status st = datamunge_algorithms_zero_r_labels(values, valid, n, labels);
  if (st != DATAMUNGE_OK) {
    datamunge_free(labels);
    return st;
  }
  *out = labels;
  return DATAMUNGE_OK;
}

/** @brief Sorts @p a (n ints) ascending by bottom-up merge sort through @p tmp. */
static void sort_ints(int* a, int* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof(int));
  }
}

/** @brief Distinct sorted classes and their counts (std::map tally). */
static datamunge_status tally(const int* labels, size_t n, int** classes, size_t** counts, size_t* k) {
  int* sorted = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  int* tmp = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  int* cls = (int*)datamunge_alloc((n + 1) * sizeof(int));
  size_t* cnt = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!sorted || !tmp || !cls || !cnt) {
    datamunge_free(sorted);
    datamunge_free(tmp);
    datamunge_free(cls);
    datamunge_free(cnt);
    return oom();
  }
  if (n) memcpy(sorted, labels, n * sizeof(int));
  sort_ints(sorted, tmp, n);
  size_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    if (m == 0 || cls[m - 1] != sorted[i]) {
      cls[m] = sorted[i];
      cnt[m] = 0;
      ++m;
    }
    ++cnt[m - 1];
  }
  datamunge_free(sorted);
  datamunge_free(tmp);
  *classes = cls;
  *counts = cnt;
  *k = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_zero_r_train_column(const double* values, const uint8_t* valid, size_t n,
                                                          datamunge_algorithms_ZeroRModel* out) {
  int* labels = NULL;
  DATAMUNGE_TRY(labels_of(values, valid, n, &labels));
  const datamunge_status st = datamunge_algorithms_zero_r_train(labels, n, out);
  datamunge_free(labels);
  return st;
}

static double* dbuf(size_t n) { return (double*)datamunge_alloc((n ? n : 1) * sizeof(double)); }

datamunge_status datamunge_algorithms_zero_r_counts(const double* values, const uint8_t* valid, size_t n,
                                                    datamunge_algorithms_ZeroRCounts* out) {
  int* labels = NULL;
  int* cls = NULL;
  size_t* cnt = NULL;
  size_t k = 0;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(labels_of(values, valid, n, &labels));
  datamunge_status st = tally(labels, n, &cls, &cnt, &k);
  datamunge_free(labels);
  if (st != DATAMUNGE_OK) return st;
  datamunge_algorithms_ZeroRCounts c = {dbuf(k), dbuf(k), dbuf(k), k};
  if (!c.class_values || !c.count || !c.proportion) {
    st = oom();
    datamunge_algorithms_ZeroRCounts_free(&c);
  } else {
    for (size_t i = 0; i < k; ++i) {
      c.class_values[i] = cls[i];
      c.count[i] = (double)cnt[i];
      c.proportion[i] = (double)cnt[i] / (double)n;
    }
    *out = c;
  }
  datamunge_free(cls);
  datamunge_free(cnt);
  return st;
}

datamunge_status datamunge_algorithms_zero_r_confusion(const datamunge_algorithms_ZeroRModel* model,
                                                       const double* values, const uint8_t* valid, size_t n,
                                                       datamunge_algorithms_ZeroRConfusion* out) {
  int* labels = NULL;
  int* cls = NULL;
  size_t* cnt = NULL;
  size_t k = 0;
  memset(out, 0, sizeof *out);
  if (model->total == 0 || n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zero_r_confusion: empty model or evaluation data");
  DATAMUNGE_TRY(labels_of(values, valid, n, &labels));
  datamunge_status st = tally(labels, n, &cls, &cnt, &k);
  datamunge_free(labels);
  if (st != DATAMUNGE_OK) return st;
  {
    /* counts.emplace(model.prediction, 0): insert the prediction in order when absent. */
    size_t pos = 0;
    while (pos < k && cls[pos] < model->prediction) ++pos;
    if (pos == k || cls[pos] != model->prediction) {
      memmove(cls + pos + 1, cls + pos, (k - pos) * sizeof(int));
      memmove(cnt + pos + 1, cnt + pos, (k - pos) * sizeof(size_t));
      cls[pos] = model->prediction;
      cnt[pos] = 0;
      ++k;
    }
  }
  datamunge_algorithms_ZeroRConfusion c = {dbuf(k), dbuf(k), dbuf(k), dbuf(k), dbuf(k), dbuf(k), k};
  if (!c.class_values || !c.support || !c.predicted || !c.true_positive || !c.recall || !c.precision) {
    st = oom();
    datamunge_algorithms_ZeroRConfusion_free(&c);
  } else {
    for (size_t i = 0; i < k; ++i) {
      const int selected = cls[i] == model->prediction;
      c.class_values[i] = cls[i];
      c.support[i] = (double)cnt[i];
      c.predicted[i] = selected ? (double)n : 0;
      c.true_positive[i] = selected ? (double)cnt[i] : 0;
      c.recall[i] = selected && cnt[i] > 0 ? 1 : 0;
      c.precision[i] = selected ? (double)cnt[i] / (double)n : 0;
    }
    *out = c;
  }
  datamunge_free(cls);
  datamunge_free(cnt);
  return st;
}

datamunge_status datamunge_algorithms_zero_r_evaluate(const datamunge_algorithms_ZeroRModel* model,
                                                      const double* values, const uint8_t* valid, size_t n,
                                                      datamunge_algorithms_ZeroREvaluation* out) {
  datamunge_algorithms_ZeroRConfusion c;
  DATAMUNGE_TRY(datamunge_algorithms_zero_r_confusion(model, values, valid, n, &c));
  double correct = 0, classes = 0, recalls = 0;
  for (size_t r = 0; r < c.rows; ++r) {
    correct += c.true_positive[r];
    if (c.support[r] > 0) {
      ++classes;
      recalls += c.recall[r];
    }
  }
  out->prediction = (double)model->prediction;
  out->training_rows = (double)model->total;
  out->training_accuracy = datamunge_algorithms_ZeroRModel_accuracy(model);
  out->evaluated_rows = (double)n;
  out->observed_classes = classes;
  out->accuracy = correct / (double)n;
  out->balanced_accuracy = recalls / classes;
  datamunge_algorithms_ZeroRConfusion_free(&c);
  return DATAMUNGE_OK;
}
