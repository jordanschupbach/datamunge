/** @file copula_plots.h
 *  @brief Copula figures: pseudo-observations with fitted density contours on normal scores, and
 *         empirical against fitted tail-dependence curves chi(q), written into plot builders.
 *
 *  C++: datamunge/stats/copula_plots.hpp wraps this API (the 1 x 2 layouts are assembled in C++).
 */
#ifndef DATAMUNGE_STATS_COPULA_PLOTS_H
#define DATAMUNGE_STATS_COPULA_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/copula.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The parts of a copula fit the figures read (borrowed views of a C++ CopulaFit). */
typedef struct datamunge_stats_CopulaPlotFit {
  datamunge_stats_CopulaFamily family;   /**< Family. */
  double df;                             /**< Degrees of freedom (t copula). */
  datamunge_cmat_f64 correlation;        /**< Correlation matrix (d x d). */
  datamunge_cmat_f64 tail_dependence;    /**< Pairwise tail-dependence coefficients (t copula). */
} datamunge_stats_CopulaPlotFit;

/** @brief Pseudo-observations of two columns (panels[0]) and their normal scores with contours of
 *         the fitted density (panels[1]) (C++ plot_copula_fit()).
 *  @param panels Two builders (normally empty plots).
 *  @param u Pseudo-observations, all in (0, 1).
 *  @param fit The fit (its correlation must be u.cols x u.cols).
 *  @param first First column.
 *  @param second Second column (distinct).
 *  @param first_name Name of the first column.
 *  @param second_name Name of the second column.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_copula_fit: need two distinct columns",
 *          "plot_copula_fit: pseudo-observations must lie in (0, 1)", "plot_copula_fit: the fit's
 *          dimension differs from the data", the copula density errors), a builder error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_copula_fit(datamunge_plot_PlotBuilder* const* panels,
                                                                datamunge_cmat_f64 u,
                                                                const datamunge_stats_CopulaPlotFit* fit, size_t first,
                                                                size_t second, datamunge_text first_name,
                                                                datamunge_text second_name);

/** @brief Lower (panels[0]) and upper (panels[1]) tail-dependence curves chi(q): empirical with a
 *         95% band, and one curve per fit (C++ plot_tail_dependence()). t-copula curves are
 *         estimated from @p simulations draws seeded with seed + fit index.
 *  @param panels Two builders (normally empty plots).
 *  @param u Pseudo-observations (at least 20 rows), all in (0, 1).
 *  @param fits The fits.
 *  @param n_fits Their number (at least one).
 *  @param first First column.
 *  @param second Second column.
 *  @param simulations Draws per t-copula curve.
 *  @param seed Simulation seed.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_tail_dependence: need two distinct
 *          columns", "...: pseudo-observations must lie in (0, 1)", "...: need at least one fitted
 *          copula", "...: the fit's dimension differs from the data", "...: need at least 20
 *          rows", the copula simulation errors), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tail_dependence(datamunge_plot_PlotBuilder* const* panels,
                                                                     datamunge_cmat_f64 u,
                                                                     const datamunge_stats_CopulaPlotFit* fits,
                                                                     size_t n_fits, size_t first, size_t second,
                                                                     size_t simulations, uint64_t seed);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_COPULA_PLOTS_H */
