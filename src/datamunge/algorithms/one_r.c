/** @file one_r.c
 *  @brief Checked OneR training, bucket histories and fixed-model evaluation behind
 *         datamunge/algorithms/one_r.h. */
#include <datamunge/algorithms/one_r.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "OneR: out of memory"); }

/** @brief Checked size_t addition. */
static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OneR: count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Validates matching, rectangular rows; returns the dimension in *d. */
static datamunge_status validate(const size_t* row_sizes, size_t nrows, size_t nlabels, size_t* d) {
  if (nrows != nlabels) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: matching rows and labels required");
  *d = nrows == 0 ? 0 : row_sizes[0];
  if (nrows && !*d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: nonempty rows need a feature");
  for (size_t i = 0; i < nrows; ++i)
    if (row_sizes[i] != *d)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: complete rectangular features required");
  if (*d && nrows > SIZE_MAX / *d) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OneR: complete matrix geometry");
  return DATAMUNGE_OK;
}

static datamunge_status validate_model(const datamunge_algorithms_OneRModel* m) {
  if (!m->total || m->errors > m->total || m->rule_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: nonempty consistent fitted model required");
  return DATAMUNGE_OK;
}

void datamunge_algorithms_OneRModel_free(datamunge_algorithms_OneRModel* model) {
  if (!model) return;
  datamunge_free(model->values);
  datamunge_free(model->classes);
  memset(model, 0, sizeof *model);
}

void datamunge_algorithms_OneRTrace_free(datamunge_algorithms_OneRTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->candidates);
  datamunge_free(trace->buckets);
  datamunge_free(trace->counts);
  datamunge_algorithms_OneRModel_free(&trace->model);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_OneREvaluation_free(datamunge_algorithms_OneREvaluation* evaluation) {
  if (!evaluation) return;
  datamunge_free(evaluation->predictions);
  datamunge_free(evaluation->classes);
  datamunge_free(evaluation->confusion);
  memset(evaluation, 0, sizeof *evaluation);
}

/** @brief A (value, label) pair for one feature. */
typedef struct pair_vl {
  int value;
  int label;
} pair_vl;

static int pair_less(pair_vl a, pair_vl b) { return a.value < b.value || (a.value == b.value && a.label < b.label); }

/** @brief Merge sort of pairs (lexicographic). */
static void sort_pairs(pair_vl* a, pair_vl* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_pairs(a, tmp, h);
  sort_pairs(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = pair_less(a[j], a[i]) ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Merge sort of ints. */
static void sort_ints(int* a, int* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_ints(a, tmp, h);
  sort_ints(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Quota accounting of the trace (no-op without a trace). */
typedef struct charger {
  datamunge_algorithms_OneRTrace* trace;
  size_t cap;
} charger;

static datamunge_status charge(charger* c, size_t units) {
  if (!c->trace) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(add(c->trace->captured_entries, units, &next));
  if (c->cap && next > c->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OneR: actual capture quota");
  c->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief The shared training path; @p trace may be NULL. */
static datamunge_status run(const int* const* x, const size_t* row_sizes, size_t nrows, const int* y, size_t nlabels,
                            datamunge_algorithms_OneRTrace* trace, size_t cap, datamunge_algorithms_OneRModel* best) {
  size_t d = 0;
  memset(best, 0, sizeof *best);
  DATAMUNGE_TRY(validate(row_sizes, nrows, nlabels, &d));
  const size_t n = nlabels;
  charger ch = {trace, cap};
  if (trace) {
    size_t units = 0;
    DATAMUNGE_TRY(add(n * d, n, &units));
    DATAMUNGE_TRY(charge(&ch, units));
  }
  if (!n) return DATAMUNGE_OK;
  datamunge_status st = DATAMUNGE_OK;
  pair_vl* pairs = (pair_vl*)datamunge_alloc(n * sizeof(pair_vl));
  pair_vl* tmp = (pair_vl*)datamunge_alloc(n * sizeof(pair_vl));
  int* labels = (int*)datamunge_alloc(n * sizeof(int));
  int* itmp = (int*)datamunge_alloc(n * sizeof(int));
  int* rule_values = (int*)datamunge_alloc(n * sizeof(int));
  int* rule_classes = (int*)datamunge_alloc(n * sizeof(int));
  best->values = (int*)datamunge_alloc(n * sizeof(int));
  best->classes = (int*)datamunge_alloc(n * sizeof(int));
  if (!pairs || !tmp || !labels || !itmp || !rule_values || !rule_classes || !best->values || !best->classes) {
    st = no_memory();
    goto done;
  }
  if (trace) {
    /* Upper bounds: one bucket and one tally per row and feature (n * d fits size_t). */
    trace->candidates = (datamunge_algorithms_OneRFeature*)datamunge_alloc(d * sizeof(datamunge_algorithms_OneRFeature));
    if (n * d > SIZE_MAX / sizeof(datamunge_algorithms_OneRBucket)) {
      st = no_memory();
      goto done;
    }
    trace->buckets = (datamunge_algorithms_OneRBucket*)datamunge_alloc(n * d * sizeof(datamunge_algorithms_OneRBucket));
    trace->counts =
        (datamunge_algorithms_OneRClassCount*)datamunge_alloc(n * d * sizeof(datamunge_algorithms_OneRClassCount));
    if (!trace->candidates || !trace->buckets || !trace->counts) {
      st = no_memory();
      goto done;
    }
  }
  best->total = n;
  best->errors = SIZE_MAX;
  memcpy(labels, y, n * sizeof(int));
  sort_ints(labels, itmp, n);
  {
    size_t largest = 0;
    for (size_t i = 0; i < n;) {
      size_t k = i + 1;
      while (k < n && labels[k] == labels[i]) ++k;
      if (k - i > largest) {
        largest = k - i;
        best->default_class = labels[i];
      }
      i = k;
    }
  }
  for (size_t f = 0; f < d; ++f) {
    for (size_t i = 0; i < n; ++i) {
      pairs[i].value = x[i][f];
      pairs[i].label = y[i];
    }
    sort_pairs(pairs, tmp, n);
    size_t cand_errors = 0, rule_size = 0, first_bucket = trace ? trace->bucket_count : 0, nbuckets = 0;
    if ((st = charge(&ch, 1)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n;) {
      size_t e = i;
      while (e < n && pairs[e].value == pairs[i].value) ++e;
      size_t total = 0, majority = 0, nclasses = 0;
      int prediction = 0;
      for (size_t a = i; a < e;) {
        size_t b = a;
        while (b < e && pairs[b].label == pairs[a].label) ++b;
        total += b - a;
        if (b - a > majority) {
          majority = b - a;
          prediction = pairs[a].label;
        }
        ++nclasses;
        a = b;
      }
      const size_t errors = total - majority;
      cand_errors += errors;
      rule_values[rule_size] = pairs[i].value;
      rule_classes[rule_size] = prediction;
      ++rule_size;
      if (trace) {
        size_t twice = 0, units = 0;
        if ((st = add(nclasses, nclasses, &twice)) != DATAMUNGE_OK) goto done;
        if ((st = add(1, twice, &units)) != DATAMUNGE_OK) goto done;
        if ((st = charge(&ch, units)) != DATAMUNGE_OK) goto done;
        datamunge_algorithms_OneRBucket* bk = &trace->buckets[trace->bucket_count++];
        bk->value = pairs[i].value;
        bk->prediction = prediction;
        bk->total = total;
        bk->errors = errors;
        bk->first_count = trace->count_size;
        bk->count_size = nclasses;
        for (size_t a = i; a < e;) {
          size_t b = a;
          while (b < e && pairs[b].label == pairs[a].label) ++b;
          trace->counts[trace->count_size].label = pairs[a].label;
          trace->counts[trace->count_size].count = b - a;
          ++trace->count_size;
          a = b;
        }
        ++nbuckets;
      }
      i = e;
    }
    if (cand_errors < best->errors) {
      best->errors = cand_errors;
      best->feature = f;
      memcpy(best->values, rule_values, rule_size * sizeof(int));
      memcpy(best->classes, rule_classes, rule_size * sizeof(int));
      best->rule_size = rule_size;
    }
    if (trace) {
      datamunge_algorithms_OneRFeature* c = &trace->candidates[trace->candidate_count++];
      c->feature = f;
      c->errors = cand_errors;
      c->first_bucket = first_bucket;
      c->bucket_count = nbuckets;
    }
  }
  if (trace) {
    size_t units = 0;
    if ((st = add(best->rule_size, best->rule_size, &units)) != DATAMUNGE_OK) goto done;
    if ((st = charge(&ch, units)) != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(pairs);
  datamunge_free(tmp);
  datamunge_free(labels);
  datamunge_free(itmp);
  datamunge_free(rule_values);
  datamunge_free(rule_classes);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OneRModel_free(best);
  return st;
}

datamunge_status datamunge_algorithms_one_r_train(const int* const* rows, const size_t* row_sizes, size_t nrows,
                                                  const int* labels, size_t nlabels,
                                                  datamunge_algorithms_OneRModel* out) {
  return run(rows, row_sizes, nrows, labels, nlabels, NULL, 0, out);
}

datamunge_status datamunge_algorithms_one_r_train_trace(const int* const* rows, const size_t* row_sizes, size_t nrows,
                                                        const int* labels, size_t nlabels, size_t max_entries,
                                                        datamunge_algorithms_OneRTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = run(rows, row_sizes, nrows, labels, nlabels, out, max_entries, &out->model);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OneRTrace_free(out);
  return st;
}

/** @brief Rule lookup by binary search; returns 1 and the class when found. */
static int lookup(const datamunge_algorithms_OneRModel* m, int value, int* cls) {
  size_t lo = 0, hi = m->rule_size;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (m->values[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  if (lo < m->rule_size && m->values[lo] == value) {
    *cls = m->classes[lo];
    return 1;
  }
  return 0;
}

datamunge_status datamunge_algorithms_one_r_predict(const datamunge_algorithms_OneRModel* model, const int* x,
                                                    size_t size, int* out) {
  DATAMUNGE_TRY(validate_model(model));
  if (model->feature >= size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: selected feature absent");
  if (!lookup(model, x[model->feature], out)) *out = model->default_class;
  return DATAMUNGE_OK;
}

/** @brief Index of @p v in sorted distinct @p a (lower_bound). */
static size_t lower_bound_int(const int* a, size_t n, int v) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (a[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

datamunge_status datamunge_algorithms_one_r_evaluate(const datamunge_algorithms_OneRModel* model,
                                                     const int* const* rows, const size_t* row_sizes, size_t nrows,
                                                     const int* labels, size_t nlabels,
                                                     datamunge_algorithms_OneREvaluation* out) {
  size_t d = 0;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(row_sizes, nrows, nlabels, &d));
  DATAMUNGE_TRY(validate_model(model));
  if (nrows && model->feature >= d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: evaluation selected feature absent");
  const size_t n = nrows;
  datamunge_status st = DATAMUNGE_OK;
  int* all = (int*)datamunge_alloc((2 * n + 1) * sizeof(int));
  int* tmp = (int*)datamunge_alloc((2 * n + 1) * sizeof(int));
  out->predictions = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!all || !tmp || !out->predictions) {
    st = no_memory();
    goto done;
  }
  out->rows = n;
  for (size_t i = 0; i < n; ++i) {
    int prediction = 0, cls = 0;
    if ((st = datamunge_algorithms_one_r_predict(model, rows[i], row_sizes[i], &prediction)) != DATAMUNGE_OK) goto done;
    out->predictions[i] = prediction;
    out->correct += prediction == labels[i];
    out->fallbacks += !lookup(model, rows[i][model->feature], &cls);
    all[i] = labels[i];
    all[n + i] = prediction;
  }
  sort_ints(all, tmp, 2 * n);
  size_t k = 0;
  for (size_t i = 0; i < 2 * n; ++i)
    if (k == 0 || all[k - 1] != all[i]) all[k++] = all[i];
  if (k && k > SIZE_MAX / k) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "OneR: complete confusion geometry");
    goto done;
  }
  out->classes = (int*)datamunge_alloc((k ? k : 1) * sizeof(int));
  out->confusion = (size_t*)datamunge_calloc(k ? k * k : 1, sizeof(size_t));
  if (!out->classes || !out->confusion) {
    st = no_memory();
    goto done;
  }
  memcpy(out->classes, all, k * sizeof(int));
  out->class_count = k;
  for (size_t i = 0; i < n; ++i) {
    const size_t t = lower_bound_int(out->classes, k, labels[i]);
    const size_t p = lower_bound_int(out->classes, k, out->predictions[i]);
    ++out->confusion[t * k + p];
  }
done:
  datamunge_free(all);
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OneREvaluation_free(out);
  return st;
}

datamunge_status datamunge_algorithms_one_r_check_names(const datamunge_text* predictors, size_t npredictors,
                                                        datamunge_text response, size_t nrows) {
  if (npredictors == 0 || response.size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: nonempty predictor/response names required");
  for (size_t i = 0; i < npredictors; ++i) {
    const datamunge_text a = predictors[i];
    int bad = a.size == 0 || (a.size == response.size && memcmp(a.data, response.data, a.size) == 0);
    for (size_t j = 0; !bad && j < i; ++j)
      bad = predictors[j].size == a.size && memcmp(predictors[j].data, a.data, a.size) == 0;
    if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: distinct nonresponse predictor names required");
  }
  if (nrows && npredictors > SIZE_MAX / nrows)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OneR: complete DataFrame matrix geometry");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_one_r_categories(const double* values, const uint8_t* valid, size_t n,
                                                       int* out) {
  for (size_t i = 0; i < n; ++i) {
    if (valid && !valid[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    const double v = values[i];
    if (!isfinite(v) || v != floor(v) || v < INT_MIN || v > INT_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "OneR: finite integral int-range categories required");
    if (out) out[i] = (int)v;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_one_r_weather_data(const int** features, const int** labels, const char* const** names) {
  static const int f[14 * 4] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 2, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 1, 1, 2, 1, 1,
                                0, 1, 0, 0, 0, 2, 1, 0, 2, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 2, 1, 0, 1};
  static const int y[14] = {0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0};
  static const char* const n[4] = {"outlook", "temperature", "humidity", "windy"};
  *features = f;
  *labels = y;
  *names = n;
}
