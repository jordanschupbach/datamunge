/** @file alopex.h
 *  @brief ALOPEX (ALgorithm Of Pattern EXtraction): a correlation-based, gradient-free
 *         stochastic minimizer.
 *
 *  Each iteration computes C_i = dw_i(n-1) dE(n-1), moves every parameter by +step with
 *  probability 1 / (1 + exp(C_i / T)) (else -step) and evaluates the cost once. Coin flips use
 *  MT19937-64(seed) through datamunge_random_uniform01().
 *
 *  C++: datamunge/algorithms/alopex.hpp wraps this API.
 *
 *  References: Harth and Tzanakou (1974); Unnikrishnan and Venugopal (1994), Alopex: a
 *  correlation-based learning algorithm for feedforward and recurrent neural networks.
 */
#ifndef DATAMUNGE_ALGORITHMS_ALOPEX_H
#define DATAMUNGE_ALGORITHMS_ALOPEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Cost callback: writes E(w) to *out; a non-OK status stops the run and is returned.
 *  @param w The parameters.
 *  @param dim Their number.
 *  @param user The user pointer.
 *  @param out Receives the cost. */
typedef datamunge_status (*datamunge_algorithms_AlopexCost)(const double* w, size_t dim, void* user, double* out);

/** @brief Hyper-parameters (C++ defaults: 0.05, 1.0, 0.995, 2000, 0, false). */
typedef struct datamunge_algorithms_AlopexParameters {
  double step;        /**< Perturbation magnitude. */
  double temperature; /**< Initial temperature (auto-scaled from mean |C| when <= 0). */
  double cooling;     /**< Multiplicative anneal per iteration. */
  size_t iterations;  /**< Number of parallel moves. */
  uint64_t seed;      /**< Seed for the move coin flips. */
  bool record_path;   /**< Store every iterate in parameter_history. */
} datamunge_algorithms_AlopexParameters;

/** @brief Result of a run. Release with datamunge_algorithms_AlopexResult_free(). */
typedef struct datamunge_algorithms_AlopexResult {
  double* best_parameters;     /**< Lowest-cost parameters seen (dim). */
  size_t dim;                  /**< Number of parameters. */
  double best_cost;            /**< Lowest cost seen. */
  double* cost_history;        /**< Cost after each iteration. */
  double initial_cost;         /**< Cost at the starting point. */
  double* temperature_history; /**< Temperature used at each iteration. */
  size_t iterations;           /**< Length of cost_history and temperature_history. */
  double* parameter_history;   /**< iterations x dim row-major iterates (NULL unless record_path). */
  size_t path_rows;            /**< Rows of parameter_history (iterations or 0). */
} datamunge_algorithms_AlopexResult;

/** @brief Minimizes @p cost over @p dim parameters with ALOPEX.
 *  @param cost The objective.
 *  @param user Passed to @p cost.
 *  @param dim Number of parameters.
 *  @param init Starting point.
 *  @param init_size Its length; must equal dim.
 *  @param params Hyper-parameters.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("alopex_minimize: init must have length
 *          dim"); DATAMUNGE_LENGTH_ERROR / DATAMUNGE_NO_MEMORY for histories that cannot be
 *          allocated; or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_alopex_minimize(datamunge_algorithms_AlopexCost cost, void* user,
                                                                      size_t dim, const double* init, size_t init_size,
                                                                      const datamunge_algorithms_AlopexParameters* params,
                                                                      datamunge_algorithms_AlopexResult* out);

/** @brief Recovers the correlations C_i(n) = dw_i(n-1) dE(n-1) that drove a recorded run.
 *  Row n >= 1 holds the correlation used to choose move n; row 0 is zero.
 *  @param path Recorded iterates: path_rows row pointers, each with at least dim entries.
 *  @param path_rows Number of iterates.
 *  @param cost_history Cost after each iteration.
 *  @param cost_count Length of cost_history (at least path_rows - 1).
 *  @param initial_cost Cost at the starting point.
 *  @param init Starting point (dim entries).
 *  @param dim Number of parameters.
 *  @param out Receives path_rows x dim row-major correlations (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("alopex_correlations: run was made without
 *          record_path" when path_rows is 0 but cost_count is not; or a cost history shorter
 *          than the path). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_alopex_correlations(const double* const* path, size_t path_rows,
                                                                          const double* cost_history, size_t cost_count,
                                                                          double initial_cost, const double* init,
                                                                          size_t dim, double* out);

/** @brief Releases a result's arrays and zeroes it (NULL is accepted).  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_AlopexResult_free(datamunge_algorithms_AlopexResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ALOPEX_H */
