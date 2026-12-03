/** @file copula.h
 *  @brief Gaussian and Student t copulas: pseudo-observations, densities, fitting by maximum
 *         pseudo-likelihood or Kendall inversion, tail dependence and simulation.
 *
 *  C++: datamunge/stats/copula.hpp wraps this API.
 *
 *  Reference: C. Genest, K. Ghoudi and L.-P. Rivest (1995), A semiparametric estimation procedure
 *  of dependence parameters in multivariate families of distributions, Biometrika 82, 543-552.
 */
#ifndef DATAMUNGE_STATS_COPULA_H
#define DATAMUNGE_STATS_COPULA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Copula family (C++ CopulaFamily). */
typedef enum datamunge_stats_CopulaFamily {
  DATAMUNGE_STATS_COPULA_GAUSSIAN = 0, /**< Gaussian copula. */
  DATAMUNGE_STATS_COPULA_STUDENT_T = 1 /**< Student t copula. */
} datamunge_stats_CopulaFamily;

/** @brief Estimator (C++ CopulaMethod). */
typedef enum datamunge_stats_CopulaMethod {
  DATAMUNGE_STATS_COPULA_MAXIMUM_PSEUDO_LIKELIHOOD = 0, /**< Maximize the pseudo-likelihood. */
  DATAMUNGE_STATS_COPULA_KENDALL_INVERSION = 1          /**< R = sin(pi tau / 2); t df then by MPL. */
} datamunge_stats_CopulaMethod;

/** @brief Fit options (C++ CopulaOptions). */
typedef struct datamunge_stats_CopulaOptions {
  datamunge_stats_CopulaFamily family; /**< Family (default Gaussian). */
  datamunge_stats_CopulaMethod method; /**< Estimator (default maximum pseudo-likelihood). */
  double df;                           /**< Fixed t degrees of freedom (NaN: estimate in [0.5, 1000]). */
  size_t max_iterations;               /**< L-BFGS iterations (default 1000). */
  double tolerance;                    /**< L-BFGS tolerance (default 1e-10). */
} datamunge_stats_CopulaOptions;

/** @brief Fit (C++ CopulaFit). The matrices are library-allocated d x d row-major; release them
 *         with datamunge_stats_CopulaFit_clear(). */
typedef struct datamunge_stats_CopulaFit {
  datamunge_stats_CopulaFamily family; /**< Family. */
  double* correlation;                 /**< Correlation matrix R. */
  size_t d;                            /**< Dimension. */
  double df;                           /**< Degrees of freedom (infinity for Gaussian). */
  double log_likelihood;               /**< Log pseudo-likelihood. */
  double aic;                          /**< -2 l + 2 k. */
  double bic;                          /**< -2 l + k log n. */
  size_t parameters;                   /**< Free parameters k. */
  size_t n;                            /**< Observations. */
  double* tail_dependence;             /**< Pairwise tail-dependence coefficients. */
  bool projected;                      /**< Whether a Kendall matrix was projected. */
} datamunge_stats_CopulaFit;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_CopulaOptions datamunge_stats_CopulaOptions_default(void);

/** @brief Releases the matrices of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_CopulaFit_clear(datamunge_stats_CopulaFit* fit);

/** @brief Column ranks (average ties) over n + 1 into @p out (x.rows x x.cols row-major).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pseudo_observations: need at least two rows",
 *          "pseudo_observations: values must be finite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pseudo_observations(datamunge_cmat_f64 x, double* out);

/** @brief Log copula density at @p u (@p n_u values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("copula_log_density: correlation must be
 *          square", "... df must be positive", "... point and matrix dimensions differ", "... u must
 *          lie in (0, 1)", "... correlation must be positive definite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_copula_log_density(const double* u, size_t n_u,
                                                                    datamunge_cmat_f64 correlation,
                                                                    datamunge_stats_CopulaFamily family, double df,
                                                                    double* out);

/** @brief Fits a copula to pseudo-observations @p u (n x d).
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_copula: need d >= 2 columns and n > d rows",
 *          "fit_copula: values must lie in (0, 1)", "fit_copula: fixed df must be positive",
 *          "fit_copula: estimated correlation is not positive definite"); DATAMUNGE_NO_MEMORY; or an
 *          error of a dependency. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_copula(datamunge_cmat_f64 u,
                                                            const datamunge_stats_CopulaOptions* options,
                                                            datamunge_stats_CopulaFit* out);

/** @brief Upper (= lower) tail dependence of a bivariate t copula.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("t_copula_tail_dependence: need rho in (-1, 1]
 *          and df > 0"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_t_copula_tail_dependence(double rho, double df, double* out);

/** @brief @p n draws from the copula into @p out (n x correlation.rows row-major), from a
 *         SplitMix64 stream seeded with @p seed.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulate_copula: correlation must be square",
 *          "... df must be positive", "... correlation must be positive definite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_simulate_copula(datamunge_cmat_f64 correlation,
                                                                 datamunge_stats_CopulaFamily family, double df,
                                                                 size_t n, uint64_t seed, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_COPULA_H */
