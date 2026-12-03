/** @file d_optimal.h
 *  @brief Exact D-optimal designs from a candidate set by Fedorov exchange, and the D, A and G
 *         criteria of a design (following AlgDesign::optFederov).
 *
 *  Matrices are model matrices (one row per run or candidate). Starting designs are drawn from
 *  MT19937-64(seed) with the library samplers (Fisher-Yates over uniform_u64 without repeats).
 *
 *  C++: datamunge/stats/d_optimal.hpp wraps this API.
 *
 *  Reference: V. V. Fedorov (1972), Theory of Optimal Experiments, Academic Press.
 */
#ifndef DATAMUNGE_STATS_D_OPTIMAL_H
#define DATAMUNGE_STATS_D_OPTIMAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Criteria of an exact design with information matrix M = X'X. */
typedef struct datamunge_stats_DesignCriteria {
  size_t runs;         /**< Runs n. */
  size_t parameters;   /**< Model columns p. */
  size_t rank;         /**< Numerical rank of M (eigenvalues above 1e-10 times the largest). */
  int estimable;       /**< Nonzero when rank == p. */
  double log_det;      /**< log|M|; -inf when not estimable. */
  double d_criterion;  /**< |M|^(1/p) / n; 0 when not estimable. */
  double a_criterion;  /**< tr((M/n)^-1) / p; inf when not estimable. */
  double g_efficiency; /**< p / max over candidates of n f'M^-1 f; 0 when not estimable. */
} datamunge_stats_DesignCriteria;

/** @brief Exchange settings. */
typedef struct datamunge_stats_DOptimalOptions {
  size_t starts;        /**< Random starts (default 20). */
  uint64_t seed;        /**< Seed of the starting designs (default 1). */
  size_t max_exchanges; /**< Exchange limit per start (default 10000). */
  int allow_repeats;    /**< Nonzero lets a candidate be used more than once (default 0). */
} datamunge_stats_DOptimalOptions;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_DOptimalOptions datamunge_stats_d_optimal_defaults(void);

/** @brief Criteria of @p design, with G taken over @p candidates.
 *  @param design n x p model matrix.
 *  @param candidates N x p candidate model matrix.
 *  @param out Receives the criteria.
 *  @return DATAMUNGE_INVALID_ARGUMENT for empty, nonfinite or mismatched matrices, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_design_criteria(datamunge_cmat_f64 design,
                                                                 datamunge_cmat_f64 candidates,
                                                                 datamunge_stats_DesignCriteria* out);

/** @brief D-optimal design of @p runs rows by Fedorov exchange from random starts.
 *  @param candidates N x p candidate model matrix.
 *  @param runs Design size (at least p; at most N without repeats).
 *  @param options Settings.
 *  @param rows Receives a library-allocated array of @p runs increasing candidate rows
 *              (release with datamunge_free()).
 *  @param criteria Receives the design's criteria.
 *  @param exchanges Receives the exchanges made by the winning start.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid input or a rank-deficient candidate set,
 *          DATAMUNGE_RUNTIME_ERROR when no start reaches a nonsingular design, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_d_optimal_design(datamunge_cmat_f64 candidates, size_t runs,
                                                                  const datamunge_stats_DOptimalOptions* options,
                                                                  size_t** rows,
                                                                  datamunge_stats_DesignCriteria* criteria,
                                                                  size_t* exchanges);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_D_OPTIMAL_H */
