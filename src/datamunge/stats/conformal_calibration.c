/** @file conformal_calibration.c
 *  @brief Cross-fitted prediction ranks and weighted score calibration. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/conformal_calibration.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char invalid_input[] = "CV+: invalid outcomes, fold labels, level or learner";
static const char invalid_predictions[] = "CV+: learner returned invalid predictions";

/* ------------------------------------------------------------------ folds */

typedef struct {
  size_t label;
  size_t row;
} labelled_row;

static int by_label_then_row(const void* pa, const void* pb) {
  const labelled_row *a = (const labelled_row*)pa, *b = (const labelled_row*)pb;
  if (a->label != b->label) return a->label < b->label ? -1 : 1;
  return a->row < b->row ? -1 : a->row > b->row;
}

typedef struct {
  size_t first_row; /* first occurrence, which orders the groups */
  size_t begin;     /* range in the sorted rows */
  size_t size;
} fold_group;

static int by_first_row(const void* pa, const void* pb) {
  const fold_group *a = (const fold_group*)pa, *b = (const fold_group*)pb;
  return a->first_row < b->first_row ? -1 : a->first_row > b->first_row;
}

/* ------------------------------------------------------------------ order statistics */

static void swap_ld(long double* a, long double* b) {
  const long double t = *a;
  *a = *b;
  *b = t;
}

/* The k-th smallest of v[0..n) (0-based), reordering v; the value std::nth_element selects. */
static long double select_kth(long double* v, size_t n, size_t k) {
  size_t lo = 0, hi = n - 1;
  while (lo < hi) {
    /* median-of-three pivot, then a three-way partition (robust to repeated values) */
    const size_t mid = lo + (hi - lo) / 2;
    if (v[mid] < v[lo]) swap_ld(&v[mid], &v[lo]);
    if (v[hi] < v[lo]) swap_ld(&v[hi], &v[lo]);
    if (v[hi] < v[mid]) swap_ld(&v[hi], &v[mid]);
    const long double pivot = v[mid];
    size_t lt = lo, i = lo, gt = hi;
    while (i <= gt) {
      if (v[i] < pivot) {
        swap_ld(&v[lt++], &v[i++]);
      } else if (v[i] > pivot) {
        swap_ld(&v[i], &v[gt]);
        if (gt == 0) break;
        --gt;
      } else {
        ++i;
      }
    }
    if (k < lt) {
      hi = lt - 1;
    } else if (k > gt) {
      lo = gt + 1;
    } else {
      return v[k];
    }
  }
  return v[k];
}

static double interval_endpoint(long double value) {
  if (value > (long double)DBL_MAX) return HUGE_VAL;
  if (value < -(long double)DBL_MAX) return -HUGE_VAL;
  return (double)value;
}

/* ------------------------------------------------------------------ CV+ */

typedef struct {
  long double* errors; /* absolute errors, held-out order */
  size_t error_count;
  double* test_points; /* owned (from the learner) */
} fold_fit;

static int all_finite(const double* x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return 0;
  return 1;
}

datamunge_status datamunge_stats_cv_plus_intervals(datamunge_cvec_f64 truth, datamunge_cvec_sz fold,
                                                   datamunge_stats_ConformalFoldPredict fit_predict, void* userdata,
                                                   double alpha, datamunge_stats_PredictionInterval** intervals,
                                                   size_t* count) {
  *intervals = NULL;
  *count = 0;
  const size_t n = truth.size;
  int valid = n == fold.size && fit_predict != NULL && alpha > 0 && alpha < .5;
  for (size_t i = 0; valid && i < n; ++i) valid = isfinite(datamunge_cvec_f64_get(truth, i));
  if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, invalid_input);

  datamunge_status status = DATAMUNGE_OK;
  labelled_row* rows = (labelled_row*)datamunge_calloc(n ? n : 1, sizeof *rows);
  fold_group* groups = (fold_group*)datamunge_calloc(n ? n : 1, sizeof *groups);
  size_t* training = (size_t*)datamunge_calloc(n ? n : 1, sizeof *training);
  size_t* held = (size_t*)datamunge_calloc(n ? n : 1, sizeof *held);
  unsigned char* is_held = (unsigned char*)datamunge_calloc(n ? n : 1, 1);
  long double* errors = (long double*)datamunge_calloc(n ? n : 1, sizeof *errors);
  fold_fit* fits = (fold_fit*)datamunge_calloc(n ? n : 1, sizeof *fits);
  long double *lower = NULL, *upper = NULL;
  datamunge_stats_PredictionInterval* result = NULL;
  size_t group_count = 0, fit_count = 0, targets = 0;
  if (!rows || !groups || !training || !held || !is_held || !errors || !fits) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "CV+: cannot allocate workspace for %zu rows", n);
    goto done;
  }

  /* Groups in first-occurrence label order, each group's rows ascending. */
  for (size_t i = 0; i < n; ++i) {
    rows[i].label = datamunge_cvec_sz_get(fold, i);
    rows[i].row = i;
  }
  if (n) qsort(rows, n, sizeof *rows, by_label_then_row);
  for (size_t i = 0; i < n; ++i) {
    if (i == 0 || rows[i].label != rows[i - 1].label) {
      groups[group_count].first_row = rows[i].row;
      groups[group_count].begin = i;
      groups[group_count].size = 0;
      ++group_count;
    }
    ++groups[group_count - 1].size;
  }
  if (group_count < 2) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CV+: at least two nonempty folds required");
    goto done;
  }
  qsort(groups, group_count, sizeof *groups, by_first_row);

  /* One fit per fold; errors are stored in fold order, then held-out order. */
  size_t error_offset = 0;
  for (size_t g = 0; g < group_count; ++g) {
    const fold_group* grp = &groups[g];
    for (size_t i = 0; i < grp->size; ++i) {
      held[i] = rows[grp->begin + i].row;
      is_held[held[i]] = 1;
    }
    size_t training_count = 0;
    for (size_t i = 0; i < n; ++i)
      if (!is_held[i]) training[training_count++] = i;
    for (size_t i = 0; i < grp->size; ++i) is_held[held[i]] = 0;

    datamunge_stats_ConformalFoldPredictions p;
    memset(&p, 0, sizeof p);
    status = fit_predict(datamunge_cvec_sz_of(training, training_count), datamunge_cvec_sz_of(held, grp->size), &p,
                         userdata);
    if (status != DATAMUNGE_OK) {
      datamunge_free(p.held_out);
      datamunge_free(p.test_points);
      goto done;
    }
    if (fit_count == 0) targets = p.test_points_size;
    if (p.held_out_size != grp->size || targets == 0 || p.test_points_size != targets ||
        (p.held_out_size && !p.held_out) || !p.test_points || !all_finite(p.held_out, p.held_out_size) ||
        !all_finite(p.test_points, p.test_points_size)) {
      datamunge_free(p.held_out);
      datamunge_free(p.test_points);
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, invalid_predictions);
      goto done;
    }
    fold_fit* fit = &fits[fit_count++];
    fit->test_points = p.test_points;
    fit->errors = errors + error_offset;
    fit->error_count = grp->size;
    for (size_t i = 0; i < grp->size; ++i)
      fit->errors[i] = fabsl((long double)datamunge_cvec_f64_get(truth, held[i]) - p.held_out[i]);
    error_offset += grp->size;
    datamunge_free(p.held_out);
  }

  {
    const size_t rank = (size_t)floorl(((long double)n + 1) * alpha);
    result = (datamunge_stats_PredictionInterval*)datamunge_calloc(targets, sizeof *result);
    if (!result) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "CV+: cannot allocate %zu intervals", targets);
      goto done;
    }
    if (rank == 0) {
      for (size_t t = 0; t < targets; ++t) {
        result[t].lower = -HUGE_VAL;
        result[t].upper = HUGE_VAL;
      }
    } else {
      lower = (long double*)datamunge_calloc(n, sizeof *lower);
      upper = (long double*)datamunge_calloc(n, sizeof *upper);
      if (!lower || !upper) {
        datamunge_free(result);
        result = NULL;
        status = datamunge_error(DATAMUNGE_NO_MEMORY, "CV+: cannot allocate workspace for %zu rows", n);
        goto done;
      }
      for (size_t t = 0; t < targets; ++t) {
        size_t row = 0;
        for (size_t f = 0; f < fit_count; ++f)
          for (size_t e = 0; e < fits[f].error_count; ++e) {
            lower[row] = (long double)fits[f].test_points[t] - fits[f].errors[e];
            upper[row] = (long double)fits[f].test_points[t] + fits[f].errors[e];
            ++row;
          }
        result[t].lower = interval_endpoint(select_kth(lower, n, rank - 1));
        result[t].upper = interval_endpoint(select_kth(upper, n, n - rank));
      }
    }
    *intervals = result;
    *count = targets;
  }

done:
  for (size_t f = 0; f < fit_count; ++f) datamunge_free(fits[f].test_points);
  datamunge_free(rows);
  datamunge_free(groups);
  datamunge_free(training);
  datamunge_free(held);
  datamunge_free(is_held);
  datamunge_free(errors);
  datamunge_free(fits);
  datamunge_free(lower);
  datamunge_free(upper);
  return status;
}

datamunge_status datamunge_stats_jackknife_plus_intervals(datamunge_cvec_f64 truth,
                                                          datamunge_stats_ConformalFoldPredict fit_predict,
                                                          void* userdata, double alpha,
                                                          datamunge_stats_PredictionInterval** intervals,
                                                          size_t* count) {
  *intervals = NULL;
  *count = 0;
  size_t* folds = (size_t*)datamunge_calloc(truth.size ? truth.size : 1, sizeof *folds);
  if (!folds) return datamunge_error(DATAMUNGE_NO_MEMORY, "jackknife+: cannot allocate %zu fold labels", truth.size);
  for (size_t i = 0; i < truth.size; ++i) folds[i] = i;
  const datamunge_status status = datamunge_stats_cv_plus_intervals(
      truth, datamunge_cvec_sz_of(folds, truth.size), fit_predict, userdata, alpha, intervals, count);
  datamunge_free(folds);
  return status;
}

/* ------------------------------------------------------------------ weighted split conformal */

struct datamunge_stats_WeightedConformalCalibration {
  double weight_scale;     /* positive common scale for the weight sums */
  size_t size;             /* scores with positive weight */
  double* descending;      /* those scores, descending */
  long double* upper_mass; /* inclusive upper weight sums on the common scale */
};

typedef struct {
  double score;
  double weight;
  size_t row;
} weighted_score;

/* Descending score; ties keep row order, so the result is deterministic. */
static int by_score_descending(const void* pa, const void* pb) {
  const weighted_score *a = (const weighted_score*)pa, *b = (const weighted_score*)pb;
  if (a->score != b->score) return a->score > b->score ? -1 : 1;
  return a->row < b->row ? -1 : a->row > b->row;
}

static datamunge_stats_WeightedConformalCalibration* allocate_calibration(size_t size) {
  datamunge_stats_WeightedConformalCalibration* c =
      (datamunge_stats_WeightedConformalCalibration*)datamunge_calloc(1, sizeof *c);
  if (!c) return NULL;
  c->weight_scale = 1;
  c->size = size;
  if (size) {
    c->descending = (double*)datamunge_calloc(size, sizeof *c->descending);
    c->upper_mass = (long double*)datamunge_calloc(size, sizeof *c->upper_mass);
    if (!c->descending || !c->upper_mass) {
      datamunge_stats_WeightedConformalCalibration_free(c);
      return NULL;
    }
  }
  return c;
}

datamunge_status datamunge_stats_WeightedConformalCalibration_create(datamunge_cvec_f64 scores,
                                                                     datamunge_cvec_f64 calibration_weights,
                                                                     datamunge_stats_WeightedConformalCalibration** out) {
  *out = NULL;
  if (scores.size == 0 || scores.size != calibration_weights.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted conformal: invalid calibration size");
  weighted_score* ordered = (weighted_score*)datamunge_calloc(scores.size, sizeof *ordered);
  if (!ordered) return datamunge_error(DATAMUNGE_NO_MEMORY, "weighted conformal: cannot allocate %zu scores", scores.size);
  size_t positive = 0;
  double largest_weight = 0;
  for (size_t i = 0; i < scores.size; ++i) {
    const double s = datamunge_cvec_f64_get(scores, i), w = datamunge_cvec_f64_get(calibration_weights, i);
    if (!isfinite(s) || !(w >= 0 && isfinite(w))) {
      datamunge_free(ordered);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted conformal: invalid score or calibration weight");
    }
    if (w > 0) {
      ordered[positive].score = s;
      ordered[positive].weight = w;
      ordered[positive].row = i;
      ++positive;
    }
    if (w > largest_weight) largest_weight = w;
  }
  datamunge_stats_WeightedConformalCalibration* c = allocate_calibration(positive);
  if (!c) {
    datamunge_free(ordered);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "weighted conformal: cannot allocate %zu scores", positive);
  }
  if (positive) {
    c->weight_scale = largest_weight;
    qsort(ordered, positive, sizeof *ordered, by_score_descending);
    long double total = 0;
    for (size_t i = 0; i < positive; ++i) {
      total += (long double)ordered[i].weight / c->weight_scale;
      c->descending[i] = ordered[i].score;
      c->upper_mass[i] = total;
    }
  }
  datamunge_free(ordered);
  *out = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_WeightedConformalCalibration_clone(
    const datamunge_stats_WeightedConformalCalibration* calibration, datamunge_stats_WeightedConformalCalibration** out) {
  *out = NULL;
  datamunge_stats_WeightedConformalCalibration* c = allocate_calibration(calibration->size);
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "weighted conformal: cannot copy a calibration");
  c->weight_scale = calibration->weight_scale;
  if (c->size) {
    memcpy(c->descending, calibration->descending, c->size * sizeof *c->descending);
    memcpy(c->upper_mass, calibration->upper_mass, c->size * sizeof *c->upper_mass);
  }
  *out = c;
  return DATAMUNGE_OK;
}

void datamunge_stats_WeightedConformalCalibration_free(datamunge_stats_WeightedConformalCalibration* c) {
  if (!c) return;
  datamunge_free(c->descending);
  datamunge_free(c->upper_mass);
  datamunge_free(c);
}

datamunge_status datamunge_stats_WeightedConformalCalibration_threshold(
    const datamunge_stats_WeightedConformalCalibration* c, double test_weight, double alpha, double* threshold) {
  *threshold = HUGE_VAL;
  if (!(alpha > 0 && alpha < 1) || !(test_weight >= 0 && isfinite(test_weight)) || (c->size == 0 && test_weight == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "weighted conformal: invalid level, test weight or combined mass");
  if (c->size == 0) return DATAMUNGE_OK;
  const long double test_mass = (long double)test_weight / c->weight_scale;
  const long double budget = alpha * c->upper_mass[c->size - 1] - (1 - (long double)alpha) * test_mass;
  if (budget < 0) return DATAMUNGE_OK;
  /* First mass strictly greater than the budget (std::upper_bound). */
  size_t lo = 0, hi = c->size;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (budget < c->upper_mass[mid]) hi = mid;
    else lo = mid + 1;
  }
  *threshold = lo == c->size ? c->descending[c->size - 1] : c->descending[lo];
  return DATAMUNGE_OK;
}
