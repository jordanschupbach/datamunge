/** @file training_plots.h
 *  @brief Training monitors in C: the selected epoch of a validation curve, training-history
 *         panels, learning-rate schedules and the learning-rate range test, written into plot
 *         builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY; plot verb and log-axis errors pass through.
 *
 *  C++: datamunge/stats/training_plots.hpp (`best_epoch()`, `plot_training_history()` (its
 *  RLayout is assembled in C++), `plot_lr_schedules()`, `lr_range_test()`,
 *  `plot_lr_range_test()`).
 */
#ifndef DATAMUNGE_STATS_TRAINING_PLOTS_H
#define DATAMUNGE_STATS_TRAINING_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One metric recorded per epoch (C++ `MetricHistory`), borrowed. */
typedef struct datamunge_stats_MetricHistory {
  datamunge_text name;      /**< Metric name. */
  const double* train;      /**< Training value per epoch (may be empty). */
  size_t n_train;           /**< Number of training values. */
  const double* validation; /**< Validation value per epoch (may be empty). */
  size_t n_validation;      /**< Number of validation values. */
  bool higher_is_better;    /**< True for accuracy-like metrics. */
} datamunge_stats_MetricHistory;

/** @brief The selected epoch (C++ `BestEpoch`). */
typedef struct datamunge_stats_BestEpoch {
  size_t index; /**< 0-based position in the history. */
  double epoch; /**< Epoch label at that position. */
  double value; /**< Validation value there. */
} datamunge_stats_BestEpoch;

/** @brief Position of the best non-NaN validation value, first of ties (C++ best_epoch()).
 *  @param epochs Epoch labels (one per validation value), or NULL / 0 for 1, 2, ....
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("best_epoch: no validation series",
 *          "training history: one epoch label per value", "best_epoch: every validation value is
 *          NaN"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_best_epoch(const datamunge_stats_MetricHistory* metric,
                                                            const double* epochs, size_t n_epochs,
                                                            datamunge_stats_BestEpoch* out);

/** @brief One panel per metric with training and validation curves and the epoch selected on
 *         metric @p select_by (C++ plot_training_history()); validated before any panel is written.
 *  @param panels @p n_metrics builders.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_training_history: no metrics",
 *          "plot_training_history: select_by out of range", "plot_training_history: series
 *          differ in length", best_epoch() errors); DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_training_history(datamunge_plot_PlotBuilder* const* panels,
                                                                       const datamunge_stats_MetricHistory* metrics,
                                                                       size_t n_metrics, const double* epochs,
                                                                       size_t n_epochs, size_t select_by);

/** @brief A named learning-rate schedule (C++ `NamedSchedule`), borrowed. */
typedef struct datamunge_stats_NamedSchedule {
  datamunge_text name; /**< Schedule name. */
  const double* rates; /**< Learning rate for update 0, 1, .... */
  size_t n_rates;      /**< Number of rates. */
} datamunge_stats_NamedSchedule;

/** @brief Learning-rate schedules against the update with their summed rates (C++
 *         plot_lr_schedules()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_lr_schedules: need nonempty
 *          schedules", "plot_lr_schedules: schedules differ in length"); DATAMUNGE_NO_MEMORY;
 *          verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_lr_schedules(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_stats_NamedSchedule* schedules,
                                                                   size_t n);

/** @brief Summary of a learning-rate range test (C++ `LrRangeTest` without the smoothed curve). */
typedef struct datamunge_stats_LrRangeTest {
  size_t steepest;    /**< Index of the steepest smoothed descent per decade, before the minimum. */
  size_t minimum;     /**< Index of the smallest smoothed loss. */
  double steepest_lr; /**< Learning rate at the steepest descent. */
  double minimum_lr;  /**< Learning rate at the minimum. */
} datamunge_stats_LrRangeTest;

/** @brief Smooths the losses of a learning-rate sweep and finds the steepest descent and the
 *         minimum (C++ lr_range_test()).
 *  @param smoothed Receives n bias-corrected moving averages.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("lr_range_test: need at least three paired
 *          points", "lr_range_test: beta must be in [0, 1)", "lr_range_test: skip_start must be in
 *          [0, 1)", "lr_range_test: rates must be positive and increasing, losses finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_lr_range_test(const double* lrs, size_t n, const double* losses,
                                                               size_t n_losses, double beta, double skip_start,
                                                               double* smoothed, datamunge_stats_LrRangeTest* out);

/** @brief Raw and smoothed loss against log10 learning rate with the suggestions marked (C++
 *         plot_lr_range_test()).
 *  @return DATAMUNGE_OK; lr_range_test() errors; DATAMUNGE_NO_MEMORY; verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_lr_range_test(datamunge_plot_PlotBuilder* p, const double* lrs,
                                                                    size_t n, const double* losses, size_t n_losses,
                                                                    double beta, double skip_start);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TRAINING_PLOTS_H */
