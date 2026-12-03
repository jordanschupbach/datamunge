/** @file network_meta_plots.h
 *  @brief Network meta-analysis plots: treatment network, league table and cumulative ranking
 *         curves (C API).
 *
 *  The plot functions write onto a datamunge_plot_PlotBuilder (normally an empty plot).
 *  Treatment names are optional (n_names 0 gives "T1", "T2", ...).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_network: no studies", "plot_network: treatment index without a name",
 *  "<function>: one name per treatment"), matrices smaller than the treatment count (undefined
 *  behaviour in the former C++), plot verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/network_meta_plots.hpp (plot_network(), plot_league(),
 *  plot_network_ranking()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_NETWORK_META_PLOTS_H
#define DATAMUNGE_STATS_NETWORK_META_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/network_meta_analysis.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Treatment network (C++ plot_network()): treatments on a circle sized by the number of
 *         studies, edges for direct comparisons with width and label by their study count.
 *  @param p Builder (normally an empty plot).
 *  @param studies The studies; only their treatment lists are read.
 *  @param n_studies Number of studies (at least one).
 *  @param names Treatment names (one per treatment), or NULL / 0 for "T1", "T2", ...
 *  @param n_names Number of names.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for no studies or an index without a name, a
 *          plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_network(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_stats_NetworkStudy* studies,
                                                             size_t n_studies, const datamunge_text* names,
                                                             size_t n_names);

/** @brief League table of pairwise effects, rows and columns ordered by P-score when one is given
 *         per treatment (C++ plot_league()).
 *  @param p Builder (normally an empty plot).
 *  @param estimate estimate(i, j) = d_i - d_j; t = its row count.
 *  @param lower Lower confidence limits (at least t x t).
 *  @param upper Upper confidence limits (at least t x t).
 *  @param p_scores P-scores (used for the order only when @p n_p_scores is t).
 *  @param n_p_scores Number of P-scores.
 *  @param names Treatment names (t of them), or NULL / 0 for defaults.
 *  @param n_names Number of names.
 *  @param ratio_scale Show exp() of the estimates.
 *  @param larger_is_better Direction of the colouring.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a wrong name count, matrices smaller than
 *          t x t or no treatments (plot limits), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_league(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 estimate,
                                                            datamunge_cmat_f64 lower, datamunge_cmat_f64 upper,
                                                            const double* p_scores, size_t n_p_scores,
                                                            const datamunge_text* names, size_t n_names,
                                                            bool ratio_scale, bool larger_is_better);

/** @brief Cumulative ranking curves, one per treatment ordered by SUCRA (C++
 *         plot_network_ranking()).
 *  @param p Builder (normally an empty plot).
 *  @param cumulative cumulative(i, r): probability that treatment i is among the best r + 1;
 *         t = its row count (at least t columns).
 *  @param sucra SUCRA of each treatment (at least t).
 *  @param n_sucra Number of SUCRA values.
 *  @param draws Monte Carlo draws (for the subtitle).
 *  @param names Treatment names (t of them), or NULL / 0 for defaults.
 *  @param n_names Number of names.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a wrong name count, too few columns or
 *          SUCRA values, no treatments (plot limits), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_network_ranking(datamunge_plot_PlotBuilder* p,
                                                                     datamunge_cmat_f64 cumulative,
                                                                     const double* sucra, size_t n_sucra,
                                                                     size_t draws, const datamunge_text* names,
                                                                     size_t n_names);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NETWORK_META_PLOTS_H */
