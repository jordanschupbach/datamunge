/** @file bart_plots.h
 *  @brief BART figure panels: posterior of the residual SD, tree sizes, variable inclusion
 *         proportions and partial dependence.
 *
 *  The panels take the fitted chain's outputs as plain arrays (datamunge_stats_BART_noise_sd_draws(),
 *  datamunge_stats_BART_tree_leaf_counts(), datamunge_stats_BART_variable_split_counts(),
 *  datamunge_stats_BART_posterior_draws() on the query of datamunge_stats_bart_dependence_query()).
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_bart: one name per predictor", "plot_bart: need at least 2 grid points", ...), plot
 *  verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/bart_plots.hpp (plot_bart(), which lays the panels out in an RLayout)
 *  wraps this API.
 */
#ifndef DATAMUNGE_STATS_BART_PLOTS_H
#define DATAMUNGE_STATS_BART_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validates the arguments of the BART figure.
 *  @param p Number of predictors (columns of x).  @param n_names Number of names.
 *  @param grid_points Partial-dependence grid size.
 *  @param dependence Predictors with a partial-dependence panel.  @param n_dependence Their number.
 *  @param split_features Predictors of the model (columns of its split counts).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("plot_bart: one name per predictor",
 *          "plot_bart: need at least 2 grid points", "plot_bart: predictor index out of range",
 *          "plot_bart: x does not match the model's predictors"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bart_check(size_t p, size_t n_names, size_t grid_points,
                                                                const size_t* dependence, size_t n_dependence,
                                                                size_t split_features);

/** @brief Residual-SD panel: histogram of the draws with their mean.
 *  @param sigma Draws of the residual SD (n > 0).  @param n Their number. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bart_noise_sd(datamunge_plot_PlotBuilder* p, const double* sigma,
                                                                   size_t n);

/** @brief Tree-size panel: share of trees by number of leaves.
 *  @param leaves Leaves of every tree in every draw (n > 0).  @param n Their number. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bart_tree_sizes(datamunge_plot_PlotBuilder* p,
                                                                     const size_t* leaves, size_t n);

/** @brief Variable-inclusion panel: share of splitting rules per predictor (mean and 95% interval).
 *  @param splits Split counts, draws x predictors.
 *  @param names One name per predictor.  @param n_names Their number (splits.cols). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bart_inclusion(datamunge_plot_PlotBuilder* p,
                                                                    datamunge_cmat_f64 splits,
                                                                    const datamunge_text* names, size_t n_names);

/** @brief Partial-dependence grid of predictor @p j: its distinct values, or @p grid_points
 *         evenly spaced values between the extremes when there are more.
 *  @param x Predictor rows.  @param j Predictor.  @param grid_points Maximum grid size (>= 2).
 *  @param grid Receives the grid (room for max(x.rows, grid_points) values).
 *  @param g Receives its size.
 *  @param banded Receives 1 when the grid is evenly spaced (more distinct values than
 *         @p grid_points), else 0.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_bart_dependence_grid(datamunge_cmat_f64 x, size_t j,
                                                                     size_t grid_points, double* grid, size_t* g,
                                                                     int* banded);

/** @brief Query rows for partial dependence: for each grid value k and row i, row k * rows + i
 *         is x's row i with predictor @p j set to grid[k].
 *  @param out Receives g * x.rows rows of x.cols values, row-major. */
DATAMUNGE_C_API void datamunge_stats_bart_dependence_query(datamunge_cmat_f64 x, size_t j, const double* grid, size_t g,
                                                          double* out);

/** @brief Partial-dependence panel from the posterior draws of the query.
 *  @param grid The grid.  @param g Its size.
 *  @param banded From datamunge_stats_bart_dependence_grid().
 *  @param draws Posterior draws, draws x (g * rows) columns.
 *  @param rows Rows of x.  @param name Predictor name.
 *  @return DATAMUNGE_OK, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bart_dependence(datamunge_plot_PlotBuilder* p, const double* grid,
                                                                     size_t g, int banded, datamunge_cmat_f64 draws,
                                                                     size_t rows, datamunge_text name);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BART_PLOTS_H */
