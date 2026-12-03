/** @file hypothesis_diagnostics.c
 *  @brief Pooled rank tables, deterministic finite-support calibration and the Student null plot.
 */
#include <datamunge/stats/hypothesis_diagnostics.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/fisher_exact_test.h>
#include <datamunge/stats/proportion_test.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_status datamunge_stats_rank_sum_table(const double* x, size_t nx, const double* y, size_t ny,
                                                double* values, double* ranks) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  memcpy(values, x, nx * sizeof(double));
  memcpy(values + nx, y, ny * sizeof(double));
  return datamunge_stats_rank_with_ties(values, nx + ny, ranks);
}

/** @brief Allocates @p columns columns of @p rows doubles, or fails with DATAMUNGE_NO_MEMORY. */
static datamunge_status hd_alloc_columns(size_t rows, size_t columns, const char* what, double** out) {
  if (rows > SIZE_MAX / columns / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", what);
  *out = (double*)datamunge_alloc(rows * columns * sizeof(double));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", what);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_binomial_rejection_table(size_t n, double p, double alpha,
                                                          datamunge_stats_Alternative alternative, int correct,
                                                          double** out) {
  double* t = NULL;
  size_t x, rows;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_HypothesisTestResult score = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(alpha));
  if (n == 0 || n == SIZE_MAX || !isfinite(p) || p <= 0 || p >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binomial_rejection_table: positive n and 0<p<1 required");
  rows = n + 1;
  DATAMUNGE_TRY(hd_alloc_columns(rows, DATAMUNGE_STATS_BINOMIAL_REJECTION_COLUMNS, "binomial_rejection_table", &t));
  for (x = 0; x <= n; ++x) {
    double pe = 0, ps, mass = 0;
    if ((st = datamunge_stats_detail_binomial_test_p(x, n, p, alternative, &pe)) != DATAMUNGE_OK) break;
    if ((st = datamunge_stats_proportion_test_one_sample(x, n, p, alternative, correct, 0.95, &score)) !=
        DATAMUNGE_OK)
      break;
    ps = score.p_value;
    if ((st = datamunge_random_binomial_pdf(x, n, p, &mass)) != DATAMUNGE_OK) break;
    t[x] = (double)x;
    t[rows + x] = mass;
    t[2 * rows + x] = pe;
    t[3 * rows + x] = ps;
    t[4 * rows + x] = pe <= alpha;
    t[5 * rows + x] = ps <= alpha;
  }
  datamunge_stats_HypothesisTestResult_clear(&score);
  if (st != DATAMUNGE_OK) {
    datamunge_free(t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_binomial_operating_characteristics(const size_t* sizes, size_t m, double p_null,
                                                                    double p_true, double alpha,
                                                                    datamunge_stats_Alternative alternative,
                                                                    int correct, double* out) {
  size_t k;
  if (m == 0 || !isfinite(p_true) || p_true < 0 || p_true > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "binomial_operating_characteristics: nonempty sizes and 0<=p_true<=1 required");
  for (k = 0; k < m; ++k) {
    const size_t size = sizes[k];
    double* region = NULL;
    long double exact_size = 0, score_size = 0, exact_power = 0, score_power = 0;
    size_t x, rows;
    DATAMUNGE_TRY(datamunge_stats_binomial_rejection_table(size, p_null, alpha, alternative, correct, &region));
    rows = size + 1;
    for (x = 0; x <= size; ++x) {
      const double null_mass = region[rows + x];
      double true_mass = 0;
      const datamunge_status st = datamunge_random_binomial_pdf(x, size, p_true, &true_mass);
      if (st != DATAMUNGE_OK) {
        datamunge_free(region);
        return st;
      }
      if (region[4 * rows + x] != 0) {
        exact_size += null_mass;
        exact_power += true_mass;
      }
      if (region[5 * rows + x] != 0) {
        score_size += null_mass;
        score_power += true_mass;
      }
    }
    datamunge_free(region);
    out[k] = (double)size;
    out[m + k] = (double)exact_size;
    out[2 * m + k] = (double)score_size;
    out[3 * m + k] = (double)exact_power;
    out[4 * m + k] = (double)score_power;
  }
  return DATAMUNGE_OK;
}

/** @brief Conditional fixed-margin log probability of top-left count @p k. */
static long double hd_log_pmf(size_t total, size_t row1, size_t col1, size_t k) {
  return datamunge_stats_detail_test_log_choose(col1, k) + datamunge_stats_detail_test_log_choose(total - col1, row1 - k) -
         datamunge_stats_detail_test_log_choose(total, row1);
}

datamunge_status datamunge_stats_fisher_exact_support(size_t a, size_t b, size_t c, size_t d,
                                                      datamunge_stats_Alternative alternative, double** out,
                                                      size_t* count) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  size_t total, row1, col1, lo, hi, rows, k, i;
  long double threshold;
  double* t = NULL;
  /* Validates the total and the alternative. */
  DATAMUNGE_TRY(datamunge_stats_fisher_exact_test_2x2(a, b, c, d, alternative, &r));
  datamunge_stats_HypothesisTestResult_clear(&r);
  total = a + b + c + d;
  row1 = a + b;
  col1 = a + c;
  lo = row1 > total - col1 ? row1 - (total - col1) : 0;
  hi = col1 < row1 ? col1 : row1;
  rows = hi - lo + 1;
  DATAMUNGE_TRY(hd_alloc_columns(rows, DATAMUNGE_STATS_FISHER_SUPPORT_COLUMNS, "fisher_exact_support", &t));
  threshold = hd_log_pmf(total, row1, col1, a) + log1pl(1e-7L);
  for (k = lo, i = 0;; ++k, ++i) {
    const long double lp = hd_log_pmf(total, row1, col1, k);
    t[i] = (double)k;
    t[rows + i] = (double)expl(lp);
    t[2 * rows + i] = alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS      ? k <= a
                      : alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? k >= a
                                                                           : lp <= threshold;
    if (k == hi) break;
  }
  *out = t;
  *count = rows;
  return DATAMUNGE_OK;
}

/** @brief Adds one truncated shaded tail under the Student density. */
static datamunge_status hd_shade(datamunge_plot_PlotBuilder* p, double left, double right, double df) {
  static const datamunge_plot_RGB red = {220, 38, 38, 1.0};
  double xx[131], yy[131];
  int i;
  xx[0] = left;
  yy[0] = 0;
  for (i = 0; i <= 128; ++i) {
    const double v = left + (right - left) * i / 128;
    xx[i + 1] = v;
    DATAMUNGE_TRY(datamunge_random_student_t_pdf(v, df, &yy[i + 1]));
  }
  xx[130] = right;
  yy[130] = 0;
  return datamunge_plot_polygon(p, xx, 131, yy, 131, red, true);
}

datamunge_status datamunge_stats_t_test_reference_plot(datamunge_plot_PlotBuilder* p, double statistic, double df,
                                                       datamunge_stats_Alternative alternative) {
  static const char label[] = "Student null", title[] = "Observed statistic and null tails",
                    xlab[] = "t statistic", ylab[] = "density";
  static const datamunge_plot_RGB blue = {37, 99, 235, 1.0}, black = {0, 0, 0, 1.0};
  double x[513], y[513], t, limit, scaled, zero = 0, top = 0, peak = 0;
  datamunge_text text;
  int i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!isfinite(statistic) || !isfinite(df) || df <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "t_test_reference_plot: finite statistic and positive finite df required");
  t = statistic;
  scaled = fabs(t) * 1.3;
  limit = 5.0 < scaled ? scaled : 5.0;
  for (i = 0; i <= 512; ++i) {
    const double v = -limit + 2 * limit * i / 512;
    x[i] = v;
    DATAMUNGE_TRY(datamunge_random_student_t_pdf(v, df, &y[i]));
  }
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    DATAMUNGE_TRY(hd_shade(p, -limit, -fabs(t), df));
    DATAMUNGE_TRY(hd_shade(p, fabs(t), limit, df));
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    DATAMUNGE_TRY(hd_shade(p, -limit, t, df));
  } else {
    DATAMUNGE_TRY(hd_shade(p, t, limit, df));
  }
  text.data = label;
  text.size = sizeof label - 1;
  DATAMUNGE_TRY(datamunge_plot_line(p, x, 513, y, 513, text, blue, 2.0));
  DATAMUNGE_TRY(datamunge_random_student_t_pdf(t, df, &top));
  DATAMUNGE_TRY(datamunge_plot_segments(p, &t, 1, &zero, 1, &t, 1, &top, 1, black, 2));
  text.data = title;
  text.size = sizeof title - 1;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, text));
  text.data = xlab;
  text.size = sizeof xlab - 1;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, text));
  text.data = ylab;
  text.size = sizeof ylab - 1;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, text));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -limit, limit));
  DATAMUNGE_TRY(datamunge_random_student_t_pdf(0, df, &peak));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, peak * 1.3);
}
