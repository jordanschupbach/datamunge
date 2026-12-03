/** @file distribution_fit_plots.h
 *  @brief Goodness-of-fit panels for a fitted continuous law: density over a histogram, Q-Q,
 *         P-P and the ECDF against the fitted CDF, written into four plot builders.
 *
 *  C++: datamunge/stats/distribution_fit_plots.hpp wraps this API (`ContinuousLaw`'s
 *  `std::function`s become the callbacks below; the 2 x 2 layout is assembled in C++).
 */
#ifndef DATAMUNGE_STATS_DISTRIBUTION_FIT_PLOTS_H
#define DATAMUNGE_STATS_DISTRIBUTION_FIT_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A function of the law: writes its value at @p x to @p out.
 *  @return DATAMUNGE_OK, or a failure that stops the plot and is returned as is. */
typedef datamunge_status (*datamunge_stats_LawFunction)(double x, double* out, void* user);

/** @brief A continuous law given by its functions (C++ ContinuousLaw). */
typedef struct datamunge_stats_ContinuousLaw {
  datamunge_stats_LawFunction pdf;      /**< Density (NULL: missing). */
  datamunge_stats_LawFunction cdf;      /**< Distribution function (NULL: missing). */
  datamunge_stats_LawFunction quantile; /**< Quantile function on (0, 1) (NULL: missing). */
  void* user;                           /**< Passed to the three functions. */
} datamunge_stats_ContinuousLaw;

/** @brief The four goodness-of-fit panels (C++ plot_distribution_fit()).
 *
 *  The functions are called in this order: the density at 300 grid points, then for each sorted
 *  observation i the quantile at (i + 1/2)/n and the CDF at the observation, then the CDF at the
 *  grid points.
 *  @param panels Four builders (normally empty plots): density, Q-Q, P-P, distribution functions.
 *  @param data The observations (at least 5, finite).
 *  @param n Their number.
 *  @param law The fitted law.
 *  @param name Its name for the labels.
 *  @param bins Histogram bins (0: Sturges, ceil(log2 n) + 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_distribution_fit: need at least 5
 *          observations", "plot_distribution_fit: law needs pdf, cdf and quantile",
 *          "plot_distribution_fit: observations must be finite"), a callback's failure, a builder
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_distribution_fit(datamunge_plot_PlotBuilder* const* panels,
                                                                      const double* data, size_t n,
                                                                      const datamunge_stats_ContinuousLaw* law,
                                                                      datamunge_text name, size_t bins);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DISTRIBUTION_FIT_PLOTS_H */
