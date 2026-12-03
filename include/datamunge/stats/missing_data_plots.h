/** @file missing_data_plots.h
 *  @brief Missingness pattern matrix and observed-against-imputed density plots, written into
 *         plot builders.
 *
 *  C++: datamunge/stats/missing_data_plots.hpp wraps this API (a `MiceResult` passes its
 *  completed datasets as matrix views).
 */
#ifndef DATAMUNGE_STATS_MISSING_DATA_PLOTS_H
#define DATAMUNGE_STATS_MISSING_DATA_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Missingness patterns as rows of tiles, most frequent first (C++ plot_missing_pattern()).
 *  @param p Builder (normally an empty plot).
 *  @param data The data, NaN marking a missing value.
 *  @param names Column names (0 of them: "V1", ...).
 *  @param n_names Number of names.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_missing_pattern: empty data",
 *          the datamunge_stats_missing_patterns() errors, "plot_missing_pattern: one name per
 *          column"), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_missing_pattern(datamunge_plot_PlotBuilder* p,
                                                                     datamunge_cmat_f64 data,
                                                                     const datamunge_text* names, size_t n_names);

/** @brief Kernel densities of the observed and the imputed values of one column, one imputed
 *         curve per completed dataset (C++ plot_imputed_distributions()).
 *  @param p Builder (normally an empty plot).
 *  @param data The incomplete data (NaN = missing).
 *  @param completed The completed datasets.
 *  @param m Their number.
 *  @param column The column to show.
 *  @param name Its name (empty: "column <column + 1>").
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_imputed_distributions: column out of
 *          range", "...: the column has no missing values", "...: need at least 2 observed
 *          values", "...: no completed datasets", "...: completed data of the wrong shape", the
 *          kernel-density errors), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_imputed_distributions(datamunge_plot_PlotBuilder* p,
                                                                           datamunge_cmat_f64 data,
                                                                           const datamunge_cmat_f64* completed,
                                                                           size_t m, size_t column,
                                                                           datamunge_text name);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MISSING_DATA_PLOTS_H */
