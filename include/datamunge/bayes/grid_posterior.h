/** @file grid_posterior.h
 *  @brief Deterministic posterior summaries of low-dimensional models by midpoint-rule
 *         tensor-grid quadrature, as ground truth for MCMC and importance sampling.
 *
 *  C++: datamunge/bayes/grid_posterior.hpp (grid_posterior(), GridPosterior) wraps this API.
 */
#ifndef DATAMUNGE_BAYES_GRID_POSTERIOR_H
#define DATAMUNGE_BAYES_GRID_POSTERIOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Posterior summaries computed on a grid (C++ GridPosterior).
 *
 *  The arrays are library-allocated; release them with datamunge_bayes_GridPosterior_free(). */
typedef struct datamunge_bayes_GridPosterior {
  size_t dim;                /**< Number of coordinates d. */
  size_t points;             /**< Cells per coordinate n. */
  double log_evidence;       /**< log of the integral of exp(log_density) over the box. */
  double* mean;              /**< Posterior mean of each coordinate (d values). */
  double* sd;                /**< Posterior standard deviation of each coordinate (d values). */
  double* covariance;        /**< Posterior covariance, row-major d x d. */
  double* marginal_grid;     /**< Cell centres, row-major d x n (row j for coordinate j). */
  double* marginal_density;  /**< Marginal densities at the cell centres, row-major d x n. */
  double* joint_density;     /**< Joint density of the first two coordinates, row-major n x n with [i][j] at
                                  (grid[0][i], grid[1][j]); NULL when d == 1. */
  double edge_mass;          /**< Posterior mass in the outermost layer of cells. */
} datamunge_bayes_GridPosterior;

/** @brief Integrates exp(log_density) over the box prod_j [lower_j, upper_j] with the midpoint
 *         rule on n^d equal cells, and summarises the normalised posterior.
 *  @param log_density Unnormalised log posterior; only evaluate is used.
 *  @param lower Lower corner (@p lower_size values).  @param lower_size d.
 *  @param upper Upper corner (@p upper_size values, each greater than the matching lower).
 *  @param upper_size Must equal d.  @param points Cells per coordinate (at least 3).
 *  @param out Receives the summaries (left untouched on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("grid_posterior: lower and upper must match
 *          and be non-empty", "grid_posterior: need at least 3 points per coordinate",
 *          "grid_posterior: upper must exceed lower", "grid_posterior: grid has more than 5e7
 *          cells", "grid_posterior: log density is not finite anywhere on the grid");
 *          DATAMUNGE_NO_MEMORY; or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_grid_posterior(const datamunge_optim_ArbitraryFunction* log_density,
                                                                const double* lower, size_t lower_size,
                                                                const double* upper, size_t upper_size, size_t points,
                                                                datamunge_bayes_GridPosterior* out);

/** @brief Releases the arrays of @p posterior and clears them (NULL is allowed). */
DATAMUNGE_C_API void datamunge_bayes_GridPosterior_free(datamunge_bayes_GridPosterior* posterior);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_GRID_POSTERIOR_H */
