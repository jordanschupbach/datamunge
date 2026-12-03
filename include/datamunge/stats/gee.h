/** @file gee.h
 *  @brief Generalized estimating equations: marginal Gaussian/binomial/Poisson/Gamma models with
 *         independence, exchangeable or AR(1) working correlation, model-based and cluster
 *         sandwich covariances (long double working precision).
 *
 *  C++: datamunge/stats/gee.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_GEE_H
#define DATAMUNGE_STATS_GEE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Marginal response family and link. */
typedef enum datamunge_stats_GEEFamily {
  DATAMUNGE_STATS_GEE_GAUSSIAN = 0, /**< Identity link, constant variance. */
  DATAMUNGE_STATS_GEE_BINOMIAL = 1, /**< Logit link, optional trial counts. */
  DATAMUNGE_STATS_GEE_POISSON = 2,  /**< Log link. */
  DATAMUNGE_STATS_GEE_GAMMA = 3     /**< Log link, squared-mean variance. */
} datamunge_stats_GEEFamily;

/** @brief Working correlation pattern. */
typedef enum datamunge_stats_GEECorrelation {
  DATAMUNGE_STATS_GEE_INDEPENDENCE = 0, /**< Zero across distinct rows. */
  DATAMUNGE_STATS_GEE_EXCHANGEABLE = 1, /**< Same pairwise correlation within each cluster. */
  DATAMUNGE_STATS_GEE_AR1 = 2           /**< Parameter raised to the integer visit gap. */
} datamunge_stats_GEECorrelation;

/** @brief Optimization outcome. */
typedef enum datamunge_stats_GEEStatus {
  DATAMUNGE_STATS_GEE_CONVERGED = 0,        /**< The working predictor update met tolerance. */
  DATAMUNGE_STATS_GEE_ITERATION_LIMIT = 1,  /**< The maximum number of accepted updates was reached. */
  DATAMUNGE_STATS_GEE_NUMERICAL_FAILURE = 2 /**< A finite fit was retained after a failed update or solve. */
} datamunge_stats_GEEStatus;

/** @brief Fitting controls (C++ defaults: Gaussian, independence, estimated correlation, 100, 1e-9). */
typedef struct datamunge_stats_GEEOptions {
  int family;                  /**< A datamunge_stats_GEEFamily value. */
  int correlation;             /**< A datamunge_stats_GEECorrelation value. */
  int has_fixed_correlation;   /**< Nonzero when fixed_correlation is known. */
  double fixed_correlation;    /**< Known working parameter. */
  const size_t* visit;         /**< visit_count (0 or n) distinct visit indices per cluster (AR(1) only). */
  size_t visit_count;          /**< Number of visits. */
  const size_t* trials;        /**< trials_count (0 or n) binomial trial counts. */
  size_t trials_count;         /**< Number of trial counts. */
  const double* offset;        /**< offset_count (0 or n) link-scale offsets. */
  size_t offset_count;         /**< Number of offsets. */
  size_t max_iterations;       /**< Maximum accepted mean updates. */
  double tolerance;            /**< Relative tolerance for the largest predictor update. */
} datamunge_stats_GEEOptions;

/** @brief Fitted GEE model; arrays are library-allocated (release with datamunge_stats_GEEFit_clear()). */
typedef struct datamunge_stats_GEEFit {
  int family;                   /**< Fitted family. */
  double* coefficients;         /**< p slopes in original design units. */
  size_t p;                     /**< Number of coefficients. */
  double* fitted;               /**< n fitted means (binomial: per-trial probabilities). */
  size_t n;                     /**< Number of rows. */
  double correlation_parameter; /**< Working correlation (0 for independence). */
  double dispersion;            /**< Pearson dispersion for Gaussian/Gamma, one otherwise. */
  double* model_covariance;     /**< covariance_size^2 model-based covariance (row-major). */
  double* sandwich_covariance;  /**< covariance_size^2 cluster-robust covariance. */
  size_t covariance_size;       /**< p, or 0 when the final information could not be inverted. */
  datamunge_stats_GEEStatus status; /**< Optimization outcome. */
  size_t iterations;            /**< Number of accepted mean updates. */
} datamunge_stats_GEEFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_GEEFit_clear(datamunge_stats_GEEFit* fit);

/** @brief Fits a GEE model of @p response on @p design (n x p) with cluster labels @p cluster.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GEE: invalid family, correlation, dimensions, or
 *          controls", "GEE: need two or more clusters", "GEE: AR(1) visits must be distinct within each
 *          cluster", "GEE: fixed correlation is outside the admissible interval", "GEE: counts outside
 *          their admissible domain", "GEE: Gamma responses must be positive", "GEE: zero fixed design
 *          column", "GEE: rank-deficient fixed design"); DATAMUNGE_LENGTH_ERROR ("GEE: working matrix
 *          exceeds storage capacity"); DATAMUNGE_RUNTIME_ERROR ("GEE: no usable initial mean");
 *          DATAMUNGE_OVERFLOW ("GEE: result exceeds finite reporting range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_gee(datamunge_cmat_f64 design, const double* response,
                                                        size_t response_size, const size_t* cluster,
                                                        size_t cluster_size, const datamunge_stats_GEEOptions* options,
                                                        datamunge_stats_GEEFit* out);

/** @brief Predicted means of @p design rows for @p coefficients (@p p values) under @p family.
 *  @param out  design.rows values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GEE: invalid prediction shape or values");
 *          DATAMUNGE_OVERFLOW ("GEE: result exceeds finite reporting range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gee_predict(int family, const double* coefficients, size_t p,
                                                            datamunge_cmat_f64 design, const double* offset,
                                                            size_t offset_count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GEE_H */
