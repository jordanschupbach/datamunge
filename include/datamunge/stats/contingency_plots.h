/** @file contingency_plots.h
 *  @brief Contingency-table figures: Pearson residuals, mosaic and association plots, and fourfold
 *         displays of stratified 2 x 2 tables, written into plot builders.
 *
 *  C++: datamunge/stats/contingency_plots.hpp wraps this API (the fourfold layout is assembled in
 *  C++ from the panels written here).
 */
#ifndef DATAMUNGE_STATS_CONTINGENCY_PLOTS_H
#define DATAMUNGE_STATS_CONTINGENCY_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Pearson residuals (o - e) / sqrt(e) of an r x c table under independence, row-major.
 *  @param table Counts, row-major.
 *  @param n Number of counts (must be nrows * ncols).
 *  @param nrows Number of rows.
 *  @param ncols Number of columns.
 *  @param out Receives @p n residuals (0 for a cell with zero expected count).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("pearson_residuals: table size must be nrows ×
 *          ncols", "pearson_residuals: counts must be nonnegative", "pearson_residuals: empty
 *          table") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pearson_residuals(const double* table, size_t n, size_t nrows,
                                                                  size_t ncols, double* out);

/** @brief Mosaic plot shaded by Pearson residual (C++ plot_mosaic()).
 *  @param p Builder (normally an empty plot).
 *  @param table Counts, row-major.
 *  @param n Number of counts.
 *  @param nrows Number of rows.
 *  @param ncols Number of columns.
 *  @param row_names Row category names (0 of them: "R1", ...).
 *  @param n_row_names Number of row names.
 *  @param col_names Column category names (0 of them: "C1", ...).
 *  @param n_col_names Number of column names.
 *  @param row_label x-axis label.
 *  @param col_label y-axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the table errors with prefix "plot_mosaic",
 *          "plot_mosaic: wrong number of category names"), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mosaic(datamunge_plot_PlotBuilder* p, const double* table,
                                                            size_t n, size_t nrows, size_t ncols,
                                                            const datamunge_text* row_names, size_t n_row_names,
                                                            const datamunge_text* col_names, size_t n_col_names,
                                                            datamunge_text row_label, datamunge_text col_label);

/** @brief Association plot: bars of height equal to the Pearson residual and width proportional
 *         to sqrt(expected) (C++ plot_association()).
 *  @param p Builder (normally an empty plot).
 *  @param table Counts, row-major.
 *  @param n Number of counts.
 *  @param nrows Number of rows.
 *  @param ncols Number of columns.
 *  @param row_names Row category names (0 of them: "R1", ...).
 *  @param n_row_names Number of row names.
 *  @param col_names Column category names (0 of them: "C1", ...).
 *  @param n_col_names Number of column names.
 *  @param row_label y-axis label.
 *  @param col_label x-axis label.
 *  @return As datamunge_stats_plot_mosaic() with prefix "plot_association". */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_association(datamunge_plot_PlotBuilder* p,
                                                                 const double* table, size_t n, size_t nrows,
                                                                 size_t ncols, const datamunge_text* row_names,
                                                                 size_t n_row_names, const datamunge_text* col_names,
                                                                 size_t n_col_names, datamunge_text row_label,
                                                                 datamunge_text col_label);

/** @brief Fourfold displays of @p k 2 x 2 tables, one panel each (C++ plot_fourfold()).
 *
 *  Panels are written in table order; a later table's error leaves the earlier panels written.
 *  @param panels @p k builders (normally empty plots), one per table.
 *  @param tables k tables of four counts {n11, n12, n21, n22}, consecutive.
 *  @param k Number of tables.
 *  @param strata Stratum names (0 of them: "Stratum 1", ...).
 *  @param n_strata Number of stratum names.
 *  @param row_names The two row names.
 *  @param n_row_names Their number (must be 2).
 *  @param col_names The two column names.
 *  @param n_col_names Their number (must be 2).
 *  @param confidence Coverage of the odds-ratio rings, in (0, 1).
 *  @param columns Panels per layout row (positive).
 *  @param rows_out Receives the layout's row count (may be NULL).
 *  @param cols_out Receives the layout's column count, min(columns, k) (may be NULL).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_fourfold: no tables", "plot_fourfold:
 *          need two row and two column names", "plot_fourfold: confidence must lie in (0, 1)",
 *          "plot_fourfold: zero columns", "plot_fourfold: wrong number of category names",
 *          "plot_fourfold: counts must be nonnegative", "plot_fourfold: a row or column is
 *          empty"), a builder error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_fourfold(datamunge_plot_PlotBuilder* const* panels,
                                                              const double* tables, size_t k,
                                                              const datamunge_text* strata, size_t n_strata,
                                                              const datamunge_text* row_names, size_t n_row_names,
                                                              const datamunge_text* col_names, size_t n_col_names,
                                                              double confidence, size_t columns, size_t* rows_out,
                                                              size_t* cols_out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONTINGENCY_PLOTS_H */
