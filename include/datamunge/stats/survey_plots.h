/** @file survey_plots.h
 *  @brief Survey displays: domain means with design-based and naive intervals, and the
 *         distribution of calibration factors.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_survey_domains: no domains", "plot_calibration_weights: no units", ...), the errors
 *  of datamunge_stats_survey_mean(), plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/survey_plots.hpp (plot_survey_domains(), plot_calibration_weights(),
 *  which lays its panels out in an RLayout) wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVEY_PLOTS_H
#define DATAMUNGE_STATS_SURVEY_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/survey.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Domain estimates plot (C++ plot_survey_domains()).
 *  @param p Builder (normally an empty plot).
 *  @param design The survey design.
 *  @param y The variable.  @param ny Its length.
 *  @param domains Membership flags per domain.  @param domain_sizes Length of each.
 *  @param n_domains Number of domains.
 *  @param names Domain names.  @param n_names Their number.
 *  @param truth Population value per domain, or none.  @param n_truth Their number (0 or n_domains).
 *  @param x_label Axis label (empty: "Weighted mean").
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_survey_domains(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_SurveyDesign* design, const double* y, size_t ny,
    const bool* const* domains, const size_t* domain_sizes, size_t n_domains, const datamunge_text* names,
    size_t n_names, const double* truth, size_t n_truth, datamunge_text x_label);

/** @brief Histogram panel of the calibration factors (first panel of C++
 *         plot_calibration_weights()).
 *  @param p Builder (normally an empty plot).
 *  @param base_weights Design weights.  @param n Number of units.
 *  @param g Calibration factors.  @param ng Their number.
 *  @param weights Calibrated weights.  @param nw Their number.
 *  @param lower Lower bound on g (-inf: none).  @param upper Upper bound (+inf: none).
 *  @param n_covariate Length of the covariate of the second panel (0 for none; checked here).
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_calibration_factors(
    datamunge_plot_PlotBuilder* p, const double* base_weights, size_t n, const double* g, size_t ng,
    const double* weights, size_t nw, double lower, double upper, size_t n_covariate);

/** @brief Scatter panel of the calibration factors against a covariate (second panel of C++
 *         plot_calibration_weights()); call after datamunge_stats_plot_calibration_factors().
 *  @param p Builder (normally an empty plot).
 *  @param g Calibration factors (n > 0).  @param covariate Covariate per unit.  @param n Units.
 *  @param lower Lower bound on g.  @param upper Upper bound.
 *  @param covariate_name Covariate name (empty: "covariate").
 *  @return DATAMUNGE_OK, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_calibration_scatter(datamunge_plot_PlotBuilder* p,
                                                                         const double* g, const double* covariate,
                                                                         size_t n, double lower, double upper,
                                                                         datamunge_text covariate_name);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVEY_PLOTS_H */
