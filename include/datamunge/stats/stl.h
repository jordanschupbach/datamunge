/** @file stl.h
 *  @brief Seasonal-trend decomposition by loess (STL) with optional robustness iterations.
 *
 *  C++: datamunge/stats/stl.hpp wraps this API.
 *
 *  Reference: Cleveland, Cleveland, McRae and Terpenning (1990), STL: A seasonal-trend
 *  decomposition procedure based on loess, J. Official Statistics 6, 3-73.
 */
#ifndef DATAMUNGE_STATS_STL_H
#define DATAMUNGE_STATS_STL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options; each `has_` flag marks a set optional (unset values take R's stats::stl defaults). */
typedef struct datamunge_stats_StlOptions {
  size_t period;              /**< Observations per seasonal cycle (at least 2). */
  int has_seasonal_window;    /**< Unset means periodic. */
  size_t seasonal_window;     /**< Cycle-subseries loess span. */
  int seasonal_degree;        /**< 0 or 1 (forced to 0 when periodic). */
  int has_trend_window;       /**< Whether trend_window is set. */
  size_t trend_window;        /**< Trend loess span. */
  int trend_degree;           /**< 0 or 1. */
  int has_lowpass_window;     /**< Whether lowpass_window is set. */
  size_t lowpass_window;      /**< Low-pass loess span. */
  int has_lowpass_degree;     /**< Whether lowpass_degree is set (default trend_degree). */
  int lowpass_degree;         /**< 0 or 1. */
  int has_seasonal_jump;      /**< Whether seasonal_jump is set. */
  size_t seasonal_jump;       /**< Seasonal loess stride (default ceil(ns/10)). */
  int has_trend_jump;         /**< Whether trend_jump is set. */
  size_t trend_jump;          /**< Trend loess stride (default ceil(nt/10)). */
  int has_lowpass_jump;       /**< Whether lowpass_jump is set. */
  size_t lowpass_jump;        /**< Low-pass loess stride (default ceil(nl/10)). */
  int robust;                 /**< Downweight outliers with bisquare weights. */
  int has_inner;              /**< Whether inner is set. */
  size_t inner;               /**< Inner passes (default 1 if robust, else 2). */
  int has_outer;              /**< Whether outer is set. */
  size_t outer;               /**< Robustness iterations (default 15 if robust, else 0). */
} datamunge_stats_StlOptions;

/** @brief Spans used by a decomposition. */
typedef struct datamunge_stats_StlWindows {
  size_t seasonal_window; /**< Seasonal span (10n + 1 when periodic). */
  size_t trend_window;    /**< Trend span. */
  size_t lowpass_window;  /**< Low-pass span. */
} datamunge_stats_StlWindows;

/** @brief Options with every optional unset (period 0, trend degree 1, not robust). */
DATAMUNGE_C_API datamunge_stats_StlOptions datamunge_stats_stl_options_default(void);

/** @brief STL decomposition y = seasonal + trend + remainder.
 *  @param y Finite series of more than two periods.  @param n Its length.
 *  @param seasonal,trend,remainder,weights Caller buffers of @p n values each (weights: final
 *         robustness weights, all 1 without outer iterations).
 *  @param windows Receives the spans used.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_stl_decomposition(const double* y, size_t n,
                                                                   const datamunge_stats_StlOptions* options,
                                                                   double* seasonal, double* trend, double* remainder,
                                                                   double* weights, datamunge_stats_StlWindows* windows);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_STL_H */
