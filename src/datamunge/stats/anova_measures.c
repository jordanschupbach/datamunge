/** @file anova_measures.c
 *  @brief ANOVA variance ratios and mean-square reliability estimates (anova_measures.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/anova_measures.h>
#include <float.h>
#include <math.h>

/** @brief Converts a long double estimate to double, rejecting values outside the finite range. */
static datamunge_status am_checked(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > (long double)DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "ANOVA measure: estimate exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_anova_effect_sizes(double term_ss, double residual_ss, double total_ss,
                                                    double term_df, double residual_df,
                                                    datamunge_stats_AnovaEffectSizes* out) {
  long double                      total, term, residual, mean_error, corrected_term;
  datamunge_stats_AnovaEffectSizes r;
  if (!isfinite(total_ss) || !(total_ss > 0) ||
      !(term_ss >= 0 && term_ss <= total_ss && residual_ss >= 0 && residual_ss <= total_ss) ||
      (term_ss == 0 && residual_ss == 0) ||
      !(term_df > 0 && isfinite(term_df) && residual_df > 0 && isfinite(residual_df)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ANOVA effect sizes: invalid sum of squares or degrees of freedom");
  total          = (long double)total_ss;
  term           = term_ss / total;
  residual       = residual_ss / total;
  mean_error     = residual / residual_df;
  corrected_term = term - term_df * mean_error;
  DATAMUNGE_TRY(am_checked(term, &r.eta_squared));
  DATAMUNGE_TRY(am_checked(term / (term + residual), &r.partial_eta_squared));
  DATAMUNGE_TRY(am_checked(corrected_term / (1 + mean_error), &r.omega_squared));
  DATAMUNGE_TRY(am_checked(corrected_term / (term + residual + mean_error), &r.partial_omega_squared));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_intraclass_correlation(datamunge_cmat_f64 ratings, datamunge_stats_IccModel model,
                                                        datamunge_stats_IccDefinition definition,
                                                        datamunge_stats_IccUnit unit,
                                                        datamunge_stats_IntraclassCorrelation* out) {
  const int    one_way   = model == DATAMUNGE_STATS_ICC_ONE_WAY_RANDOM;
  const int    agreement = definition == DATAMUNGE_STATS_ICC_ABSOLUTE_AGREEMENT;
  const size_t rows = ratings.rows, cols = ratings.cols;
  long double  origin, scale = 0, n, k, grand_baseline = 0, grand_rater = 0, grand = 0, target_ss = 0, rater_ss = 0,
              error_ss = 0, ms_target, ms_rater, ms_error, correction, denominator;
  long double *    target = NULL, *rater = NULL, *baseline = NULL;
  datamunge_status status = DATAMUNGE_OK;
  size_t           i, j;
  double           estimate = 0;

  if ((!one_way && model != DATAMUNGE_STATS_ICC_TWO_WAY_RANDOM && model != DATAMUNGE_STATS_ICC_TWO_WAY_MIXED) ||
      (definition != DATAMUNGE_STATS_ICC_ABSOLUTE_AGREEMENT && definition != DATAMUNGE_STATS_ICC_CONSISTENCY) ||
      (unit != DATAMUNGE_STATS_ICC_SINGLE && unit != DATAMUNGE_STATS_ICC_AVERAGE) ||
      (one_way && definition == DATAMUNGE_STATS_ICC_CONSISTENCY) || rows < 2 || cols < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICC: invalid model, definition, unit or dimensions");

#define AM_AT(i_, j_) datamunge_cmat_f64_get(ratings, (i_), (j_))
  origin = AM_AT(0, 0);
  for (j = 0; j < cols; ++j) {
    if (agreement) {
      const long double d = fabsl((long double)AM_AT(0, j) - origin);
      if (scale < d) scale = d;
    }
    for (i = 0; i < rows; ++i) {
      const double      value = AM_AT(i, j);
      long double       d;
      if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICC: ratings must be finite");
      d = fabsl((long double)value - AM_AT(0, j));
      if (scale < d) scale = d;
    }
  }
  if (scale == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICC: no variation for the selected definition");

  n        = (long double)rows;
  k        = (long double)cols;
  target   = (long double*)datamunge_alloc(rows * sizeof(long double));
  rater    = (long double*)datamunge_alloc(cols * sizeof(long double));
  baseline = (long double*)datamunge_alloc(cols * sizeof(long double));
  if (!target || !rater || !baseline) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "ICC: out of memory");
    goto done;
  }
  for (i = 0; i < rows; ++i) target[i] = 0;
  for (j = 0; j < cols; ++j) rater[j] = baseline[j] = 0;
#define AM_VALUE(i_, j_) (((long double)AM_AT((i_), (j_)) - AM_AT(0, (j_))) / scale)
  for (j = 0; j < cols; ++j) {
    if (agreement) baseline[j] = ((long double)AM_AT(0, j) - origin) / scale;
    for (i = 0; i < rows; ++i) rater[j] += AM_VALUE(i, j) / n;
    for (i = 0; i < rows; ++i) target[i] += (AM_VALUE(i, j) - rater[j]) / k;
  }
  for (j = 0; j < cols; ++j) grand_baseline += baseline[j];
  grand_baseline /= k;
  for (j = 0; j < cols; ++j) grand_rater += rater[j];
  grand_rater /= k;
  for (i = 0; i < rows; ++i) grand += target[i];
  grand /= n;
  for (i = 0; i < rows; ++i) target_ss += (target[i] - grand) * (target[i] - grand);
  for (j = 0; j < cols; ++j) {
    const long double rater_shift = (baseline[j] - grand_baseline) + (rater[j] - grand_rater);
    rater_ss += rater_shift * rater_shift;
    for (i = 0; i < rows; ++i) {
      const long double two_way_error = (AM_VALUE(i, j) - rater[j]) - (target[i] - grand);
      const long double residual      = two_way_error + (one_way ? rater_shift : 0);
      error_ss += residual * residual;
    }
  }
#undef AM_VALUE
#undef AM_AT
  ms_target   = k * target_ss / (n - 1);
  ms_rater    = n * rater_ss / (k - 1);
  ms_error    = error_ss / ((one_way ? n : n - 1) * (k - 1));
  correction  = !one_way && agreement ? (ms_rater - ms_error) / n : 0;
  denominator = unit == DATAMUNGE_STATS_ICC_SINGLE ? ms_target + (k - 1) * ms_error + k * correction
                                                   : ms_target + correction;
  if (denominator == 0) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICC: zero coefficient denominator");
    goto done;
  }
  status = am_checked((ms_target - ms_error) / denominator, &estimate);
  if (status == DATAMUNGE_OK) {
    out->estimate   = estimate;
    out->model      = model;
    out->definition = definition;
    out->unit       = unit;
    out->targets    = rows;
    out->raters     = cols;
  }
done:
  datamunge_free(target);
  datamunge_free(rater);
  datamunge_free(baseline);
  return status;
}
