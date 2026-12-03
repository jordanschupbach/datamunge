/** @file extreme_plots.h
 *  @brief GEV and GPD diagnostic panels (probability, quantile, return level, density) and
 *         threshold-choice panels, written into plot builders.
 *
 *  C++: datamunge/stats/extreme_plots.hpp wraps this API (the layouts are assembled in C++).
 */
#ifndef DATAMUNGE_STATS_EXTREME_PLOTS_H
#define DATAMUNGE_STATS_EXTREME_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/gpd.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief GEV diagnostics of a maximum-likelihood fit (C++ plot_gev_diagnostics()): probability,
 *         quantile, return-level (profile intervals, Wald where the profile fails) and density
 *         panels.
 *  @param panels Four builders (normally empty plots).
 *  @param location Fitted location.
 *  @param scale Fitted scale.
 *  @param shape Fitted shape.
 *  @param log_likelihood Log likelihood at the fit.
 *  @param covariance Covariance of the estimates (as datamunge_stats_gev_return_level()).
 *  @param maxima The block maxima (at least 5).
 *  @param n Their number.
 *  @param periods Return periods (nonempty, each above 1).
 *  @param n_periods Their number.
 *  @param confidence Interval coverage in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_gev_diagnostics: need at least 5
 *          maxima", "...: need return periods", "...: return periods must exceed 1", "...:
 *          confidence must lie in (0, 1)", the GEV function errors), a builder error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_gev_diagnostics(datamunge_plot_PlotBuilder* const* panels,
                                                                     double location, double scale, double shape,
                                                                     double log_likelihood,
                                                                     datamunge_cmat_f64 covariance,
                                                                     const double* maxima, size_t n,
                                                                     const double* periods, size_t n_periods,
                                                                     double confidence);

/** @brief GPD diagnostics of the excesses over the fit's threshold (C++ plot_gpd_diagnostics()).
 *  @param panels Four builders (normally empty plots).
 *  @param fit The fit.
 *  @param data All observations.
 *  @param n Their number.
 *  @param per_period Observations per period (positive).
 *  @param periods Return periods (nonempty, positive).
 *  @param n_periods Their number.
 *  @param confidence Interval coverage in (0, 1).
 *  @param extremal_index Extremal index for the return levels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_gpd_diagnostics: per_period must be
 *          positive", "...: need return periods", "...: return periods must be positive", "...:
 *          confidence must lie in (0, 1)", "...: need at least 5 exceedances", the GPD function
 *          errors), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_gpd_diagnostics(datamunge_plot_PlotBuilder* const* panels,
                                                                     const datamunge_stats_GpdFit* fit,
                                                                     const double* data, size_t n, double per_period,
                                                                     const double* periods, size_t n_periods,
                                                                     double confidence, double extremal_index);

/** @brief Mean residual life, shape stability and modified-scale stability panels (C++
 *         plot_threshold_choice()).
 *  @param panels Three builders (normally empty plots).
 *  @param diagnostics Threshold diagnostics (at least two).
 *  @param n Their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_threshold_choice: need at least two
 *          thresholds"), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_threshold_choice(
    datamunge_plot_PlotBuilder* const* panels, const datamunge_stats_ThresholdDiagnostic* diagnostics, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EXTREME_PLOTS_H */
