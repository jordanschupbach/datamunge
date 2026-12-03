/** @file lmm.h
 *  @brief Linear mixed models with one grouping factor: the profiled REML/ML criterion over the
 *         relative covariance factor theta, its minimisation (differential evolution plus a
 *         Nelder-Mead polish) and the estimates, standard errors and BLUPs at the optimum.
 *
 *  The C API works on a numeric design that is already built: the fixed-effect design X
 *  (n x p), the response y, the random-effect design Z (n x q) and the group of every row.
 *  Formula parsing, DataFrame access and group labelling stay in the C++ wrapper.
 *  The model is y = X beta + Z b + e with b_g ~ N(0, sigma^2 Lambda Lambda^T) per group;
 *  theta packs the lower triangle of Lambda row by row ((0,0), (1,0), (1,1), (2,0), ...).
 *
 *  C++: datamunge/stats/lmm.hpp (class LMM) wraps this API.
 */
#ifndef DATAMUNGE_STATS_LMM_H
#define DATAMUNGE_STATS_LMM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Criterion and theta-search settings (C++ LMMOptions). */
typedef struct datamunge_stats_LMMOptions {
  int reml;                  /**< Nonzero for REML (default), zero for maximum likelihood. */
  size_t de_population_size; /**< Differential-evolution population size (default 40). */
  size_t de_max_generations; /**< Differential-evolution generations (default 300). */
  double theta_bound;        /**< Search box: diagonal of Lambda in [0, b], off-diagonal in [-b, b] (default 5). */
  uint64_t seed;             /**< Differential-evolution seed (default 42). */
} datamunge_stats_LMMOptions;

/** @brief The C++ defaults of datamunge_stats_LMMOptions. */
DATAMUNGE_C_API datamunge_stats_LMMOptions datamunge_stats_LMMOptions_default(void);

/** @brief The numeric model (borrowed views; n = x.rows). */
typedef struct datamunge_stats_LMMData {
  datamunge_cmat_f64 x;      /**< Fixed-effect design, n x p. */
  const double* y;           /**< Response, n values. */
  datamunge_cmat_f64 z;      /**< Random-effect design, n x q (q >= 1). */
  const size_t* group_index; /**< Group of each row, n values in [0, num_groups). */
  size_t num_groups;         /**< Number of groups. */
  int reml;                  /**< Nonzero for the REML criterion, zero for ML. */
} datamunge_stats_LMMData;

/** @brief Everything a fit computes. All arrays live in one block owned by @c theta; release
 *         it with datamunge_stats_LMMFit_free(). Matrices are row-major. */
typedef struct datamunge_stats_LMMFit {
  size_t n;                         /**< Rows. */
  size_t p;                         /**< Fixed effects. */
  size_t q;                         /**< Random effects per group. */
  size_t num_groups;                /**< Groups. */
  double* theta;                    /**< q(q+1)/2 entries of Lambda, non-negative diagonal. */
  double* lambda;                   /**< Lambda, q x q lower triangular. */
  double* coefficients;             /**< GLS estimate of beta, p values. */
  double* standard_errors;          /**< p standard errors. */
  double* z_values;                 /**< p z statistics. */
  double* p_values;                 /**< p two-sided normal p-values. */
  double* fixed_effect_covariance;  /**< sigma^2 (X^T M^-1 X)^-1, p x p. */
  double* random_effect_covariance; /**< sigma^2 Lambda Lambda^T, q x q. */
  double* random_effects;           /**< BLUPs, num_groups x q. */
  double* conditional_variances;    /**< Conditional variances of the BLUPs, num_groups x q. */
  double* fitted;                   /**< Conditional fitted values, n. */
  double* residuals;                /**< Conditional residuals, n. */
  double sigma2;                    /**< Residual variance. */
  double sigma;                     /**< Residual standard deviation. */
  double deviance;                  /**< Minimised criterion (-2 (restricted) log-likelihood). */
} datamunge_stats_LMMFit;

/** @brief Releases the arrays of @p fit (NULL is allowed) and zeroes the struct. */
DATAMUNGE_C_API void datamunge_stats_LMMFit_free(datamunge_stats_LMMFit* fit);

/** @brief Fits the model: searches theta by differential evolution within the options' box,
 *         polishes the best point with Nelder-Mead (4000 iterations, tolerance 1e-12), flips
 *         Lambda's columns to a non-negative diagonal and computes the estimates at the optimum.
 *
 *  Points where the criterion cannot be evaluated count as DBL_MAX / 4 during the search.
 *  @param data Model.  @param options Search settings (the criterion comes from data->reml).
 *  @param out Receives the fit (release with datamunge_stats_LMMFit_free()); untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LMM: response, design, random-effect design
 *          and group sizes must agree", "LMM: random-effects term has no terms (no intercept, no
 *          slopes)", "LMM: group index out of range", "LMM: grouping factor must have at least 2
 *          distinct levels", "LMM: not enough complete observations to fit the fixed effects", or
 *          a DifferentialEvolution option error); DATAMUNGE_RUNTIME_ERROR ("LMM: variance-component
 *          matrix is not positive definite", "LMM: fixed-effects design is rank-deficient") at
 *          the optimum; DATAMUNGE_LENGTH_ERROR ("LMM: dimensions too large"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_fit(const datamunge_stats_LMMData* data,
                                                         const datamunge_stats_LMMOptions* options,
                                                         datamunge_stats_LMMFit* out);

/** @brief The profiled criterion at @p theta (C++ LMM::deviance_at).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LMM::deviance_at: theta must have q(q+1)/2
 *          entries", or a malformed @p data as in datamunge_stats_lmm_fit());
 *          DATAMUNGE_RUNTIME_ERROR (not positive definite / rank-deficient); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_deviance_at(const datamunge_stats_LMMData* data,
                                                                 const double* theta, size_t theta_size,
                                                                 double* out);

/** @brief The profiled residual variance at @p theta (divisor n - p for REML, n for ML; C++
 *         LMM::residual_variance_at).
 *  @return As datamunge_stats_lmm_deviance_at(), with the message "LMM::residual_variance_at:
 *          theta must have q(q+1)/2 entries". */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_residual_variance_at(const datamunge_stats_LMMData* data,
                                                                          const double* theta,
                                                                          size_t theta_size, double* out);

/** @brief Marginal fitted values X beta.
 *  @param x Design, n x p.  @param beta p coefficients (x.cols values).  @param out n values. */
DATAMUNGE_C_API void datamunge_stats_lmm_marginal_fitted_values(datamunge_cmat_f64 x, const double* beta,
                                                                double* out);

/** @brief Per-group least squares of the marginal residuals y - X beta on Z_g.
 *  @param data Model.  @param beta x.cols coefficients.
 *  @param out num_groups x q row-major; NaN for groups with fewer than q rows or a rank
 *         deficient (or ill-conditioned) Z_g^T Z_g.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (malformed @p data) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_group_least_squares_effects(const datamunge_stats_LMMData* data,
                                                                                 const double* beta, double* out);

/** @brief Standard deviations sqrt(max(0, Sigma_kk)) of a q x q random-effect covariance.
 *  @param covariance Sigma.  @param out covariance.rows values. */
DATAMUNGE_C_API void datamunge_stats_lmm_random_effect_std_devs(datamunge_cmat_f64 covariance, double* out);

/** @brief Correlation Sigma_ij / sqrt(Sigma_ii Sigma_jj), or 0 if either variance is not positive.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("LMM::random_effect_correlation: index out of
 *          range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_random_effect_correlation(datamunge_cmat_f64 covariance,
                                                                               size_t i, size_t j, double* out);

/** @brief AIC: deviance + 2k with k = p + q(q+1)/2 + 1. */
DATAMUNGE_C_API double datamunge_stats_lmm_aic(double deviance, size_t p, size_t q);

/** @brief BIC: deviance + k log(n) with k = p + q(q+1)/2 + 1. */
DATAMUNGE_C_API double datamunge_stats_lmm_bic(double deviance, size_t p, size_t q, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LMM_H */
