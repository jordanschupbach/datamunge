/** @file tukey_hsd.h
 *  @brief Studentized range distribution (after R's ptukey.c) and Tukey's honestly significant
 *         difference comparisons of group means.
 *
 *  C++: datamunge/stats/tukey_hsd.hpp wraps this API (it groups values by label, keeps the
 *  level names and builds the DataFrame table).
 *
 *  Reference: Copenhaver & Holland (1988), Computation of the distribution of the maximum
 *  studentized range statistic with application to multiple significance testing of simple
 *  effects, J. Stat. Comput. Simul. 30, 1-15.
 */
#ifndef DATAMUNGE_STATS_TUKEY_HSD_H
#define DATAMUNGE_STATS_TUKEY_HSD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One pairwise comparison by level index (later level @p group1 minus earlier @p group2). */
typedef struct datamunge_stats_TukeyComparison {
  size_t group1;     /**< Index of the later level; its mean is the minuend. */
  size_t group2;     /**< Index of the earlier level; its mean is the subtrahend. */
  double diff;       /**< mean(group1) - mean(group2). */
  double lower;      /**< Lower family-wise confidence bound for diff. */
  double upper;      /**< Upper family-wise confidence bound for diff. */
  double p_adjusted; /**< Tukey-adjusted p-value for diff == 0. */
} datamunge_stats_TukeyComparison;

/** @brief A comparison with its level names, as drawn by datamunge_stats_tukey_hsd_plot(). */
typedef struct datamunge_stats_TukeyComparisonView {
  datamunge_text group1; /**< Later level name. */
  datamunge_text group2; /**< Earlier level name. */
  double diff;           /**< mean(group1) - mean(group2). */
  double lower;          /**< Lower family-wise bound. */
  double upper;          /**< Upper family-wise bound. */
  double p_adjusted;     /**< Tukey-adjusted p-value. */
} datamunge_stats_TukeyComparisonView;

/** @brief CDF of the studentized range of @p nmeans means with @p df error degrees of freedom.
 *  @param q Quantile.  @param nmeans Number of means (>= 2).  @param df Degrees of freedom (>= 1).
 *  @param lower_tail Nonzero for P(Q <= q), zero for P(Q > q).  @param out Receives the probability.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("studentized range: nmeans must be at least 2",
 *          "studentized range: df must be at least 1", "studentized range: q is NaN"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_studentized_range_cdf(double q, size_t nmeans, double df,
                                                                       int lower_tail, double* out);

/** @brief Quantile of the studentized range by doubling then bisection on the CDF.
 *  @param p Probability in (0, 1).  @param nmeans Number of means (>= 2).  @param df Degrees of freedom (>= 1).
 *  @param out Receives the quantile.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (the parameter checks of the CDF,
 *          "studentized range: p must be in (0, 1)", "studentized range: quantile out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_studentized_range_quantile(double p, size_t nmeans, double df,
                                                                            double* out);

/** @brief Tukey HSD over @p k groups given in level order: pooled within-group variance, the
 *         studentized range critical value and every pair (j > i) in R's order.
 *  @param groups One sample per level.  @param k Number of levels.  @param conf_level Family-wise level.
 *  @param out Receives k (k - 1) / 2 comparisons (caller buffer).
 *  @param df Receives the residual degrees of freedom.  @param mse Receives the pooled mean square.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (the shared confidence and sample checks,
 *          "TukeyHSD: need at least two groups", "TukeyHSD: need at least two residual degrees of
 *          freedom", "TukeyHSD: within-group variance must be positive and finite", the quantile errors). */
DATAMUNGE_C_API datamunge_status datamunge_stats_tukey_hsd_fit(const datamunge_cvec_f64* groups, size_t k,
                                                               double conf_level,
                                                               datamunge_stats_TukeyComparison* out, double* df,
                                                               double* mse);

/** @brief Draws the comparisons as R's plot.TukeyHSD: one interval per row, first on top, a zero
 *         line, coloured by significance at 1 - conf_level, with level-pair tick labels and a legend.
 *  @param p Builder (normally an empty plot).  @param c Comparisons.  @param n Count.
 *  @param conf_level Family-wise level (title and significance).
 *  @param significant Colour of significant pairs.  @param not_significant Colour of the others.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tukey_hsd_plot(datamunge_plot_PlotBuilder* p,
                                                                const datamunge_stats_TukeyComparisonView* c,
                                                                size_t n, double conf_level,
                                                                datamunge_plot_RGB significant,
                                                                datamunge_plot_RGB not_significant);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TUKEY_HSD_H */
