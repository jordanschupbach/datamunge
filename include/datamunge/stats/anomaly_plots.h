/** @file anomaly_plots.h
 *  @brief Anomaly-score graphics for any detector in C: scores over the data order with the
 *         threshold and flagged cases, and the score distribution split by known labels, written
 *         into two plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, plot verb
 *  errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/anomaly_plots.hpp (plot_anomaly_scores(), which lays the two panels out
 *  side by side in an RLayout) wraps this API.
 */
#ifndef DATAMUNGE_STATS_ANOMALY_PLOTS_H
#define DATAMUNGE_STATS_ANOMALY_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of datamunge_stats_plot_anomaly_scores() (C++ `AnomalyPlotOptions`); arrays
 *         are borrowed. */
typedef struct datamunge_stats_AnomalyPlotOptions {
  const int* labels;          /**< Known labels (nonzero = anomalous), one per score; NULL / 0 for none. */
  size_t n_labels;            /**< Number of labels. */
  const double* x;            /**< Position of each case; NULL / 0 uses 0, 1, .... */
  size_t n_x;                 /**< Number of positions. */
  datamunge_text x_label;     /**< Left-panel x label. */
  datamunge_text score_label; /**< Score axis label. */
  size_t bins;                /**< Histogram bins (shared by both groups). */
  datamunge_text title;       /**< Left-panel title. */
} datamunge_stats_AnomalyPlotOptions;

/** @brief The C++ defaults: no labels or positions, "case", "anomaly score", 30 bins,
 *         "Anomaly scores".
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_AnomalyPlotOptions datamunge_stats_AnomalyPlotOptions_default(void);

/** @brief Draws the two panels of the C++ plot_anomaly_scores() figure: scores over the data
 *         order with the threshold (a case is flagged when its score is strictly greater), and
 *         the score histogram with the threshold, split into normal and known anomalous cases
 *         when labels are given (each group's bars are densities).
 *  @param left Builder of the score panel (normally an empty plot).
 *  @param right Builder of the distribution panel (normally an empty plot).
 *  @param scores One score per case (higher = more anomalous).
 *  @param n Number of scores.
 *  @param threshold Flagging threshold.
 *  @param options Labels, positions and texts (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_anomaly_scores: no scores", "...: labels
 *          and x need one entry per score", "...: bins must be positive", "...: threshold must be
 *          finite", "...: scores must be finite"), verb errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_anomaly_scores(datamunge_plot_PlotBuilder* left,
                                                                    datamunge_plot_PlotBuilder* right,
                                                                    const double* scores, size_t n, double threshold,
                                                                    const datamunge_stats_AnomalyPlotOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ANOMALY_PLOTS_H */
