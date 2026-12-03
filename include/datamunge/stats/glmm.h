/** @file glmm.h
 *  @brief Generalized linear mixed models with one grouping factor fitted by penalized
 *         quasi-likelihood (PQL): working-response relinearization, a bounded search of the
 *         relative covariance factor theta on each frozen working model (differential evolution
 *         plus a Nelder-Mead polish) and Woodbury solves per group.
 *
 *  The C API works on a numeric design that is already built: the fixed-effect design X
 *  (n x p), the response y, the random-effect design Z (n x q) and the group of every row.
 *  Formula parsing, DataFrame access, group labelling, summaries and prediction frames stay in
 *  the C++ wrapper. The random effects are b_g ~ N(0, Lambda Lambda^T) on the link scale;
 *  theta packs the lower triangle of Lambda row by row ((0,0), (1,0), (1,1), (2,0), ...).
 *
 *  C++: datamunge/stats/glmm.hpp (class GLMM, simulate_glmm_random_intercepts) wraps this API.
 */
#ifndef DATAMUNGE_STATS_GLMM_H
#define DATAMUNGE_STATS_GLMM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Conditional response family (C++ GLMMFamily; same values). */
typedef enum datamunge_stats_GLMMFamily {
  DATAMUNGE_STATS_GLMM_BINOMIAL = 0, /**< Binary responses, logit link. */
  DATAMUNGE_STATS_GLMM_POISSON = 1   /**< Nonnegative integer counts, log link. */
} datamunge_stats_GLMMFamily;

/** @brief PQL and covariance-search controls (C++ GLMMOptions). */
typedef struct datamunge_stats_GLMMOptions {
  datamunge_stats_GLMMFamily family; /**< Conditional family (default binomial). */
  size_t max_iterations;             /**< Positive maximum number of outer updates (default 20). */
  double tol;                        /**< Positive finite relative change tolerance (default 1e-6). */
  size_t de_population_size;         /**< DE candidates, at least 4 when searching (default 30). */
  size_t de_max_generations;         /**< Positive DE generations per outer update (default 150). */
  double theta_bound;                /**< Positive finite bound on factor entries (default 5). */
  uint64_t seed;                     /**< DE seed, reused at every outer update (default 42). */
  int has_fixed_random_intercept_sd; /**< Nonzero: condition on fixed_random_intercept_sd. */
  double fixed_random_intercept_sd;  /**< Known finite nonnegative intercept SD (q must be 1). */
} datamunge_stats_GLMMOptions;

/** @brief The C++ defaults of datamunge_stats_GLMMOptions (no known SD). */
DATAMUNGE_C_API datamunge_stats_GLMMOptions datamunge_stats_GLMMOptions_default(void);

/** @brief Validates @p options in the order of the C++ constructor.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("GLMM: unsupported family", "GLMM: invalid
 *          outer iteration, tolerance or covariance bound", "GLMM: known random-intercept SD must
 *          be finite and nonnegative", "GLMM: DE requires at least four candidates and positive
 *          generations"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_check_options(const datamunge_stats_GLMMOptions* options);

/** @brief Rejects responses outside the family's sample space.
 *  @param family Family.  @param y Responses.  @param n Their count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("GLMM: response must be finite", "GLMM:
 *          binomial response must be exactly zero or one", "GLMM: Poisson response must be a
 *          nonnegative integer") for the first offending value. */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_validate_response(datamunge_stats_GLMMFamily family,
                                                                        const double* y, size_t n);

/** @brief The numeric model (borrowed views; n = x.rows). */
typedef struct datamunge_stats_GLMMData {
  datamunge_cmat_f64 x;              /**< Fixed-effect design, n x p, finite. */
  const double* y;                   /**< Response, n values. */
  datamunge_cmat_f64 z;              /**< Random-effect design, n x q (q >= 1), finite. */
  const size_t* group_index;         /**< Group of each row, n values in [0, num_groups). */
  size_t num_groups;                 /**< Number of groups. */
  datamunge_stats_GLMMFamily family; /**< Conditional family. */
  int has_intercept;                 /**< Nonzero when column 0 of x is the intercept (starts beta_0 at the link of the mean). */
} datamunge_stats_GLMMData;

/** @brief Everything a fit computes. Matrices are row-major. The arrays are owned by the fit;
 *         release them with datamunge_stats_GLMMFit_free(). */
typedef struct datamunge_stats_GLMMFit {
  size_t n;                         /**< Rows. */
  size_t p;                         /**< Fixed effects. */
  size_t q;                         /**< Random effects per group. */
  size_t num_groups;                /**< Groups. */
  size_t iterations;                /**< Completed outer updates K. */
  int converged;                    /**< Nonzero when the relative change met the tolerance. */
  int covariance_at_boundary;       /**< Nonzero when the factor sits at a heuristic boundary. */
  double working_criterion;         /**< Final Gaussian working criterion. */
  double* coefficients;             /**< Fixed coefficients, p. */
  double* standard_errors;          /**< Conditional working standard errors, p. */
  double* z_values;                 /**< Wald z statistics, p. */
  double* p_values;                 /**< Two-sided normal p-values, p. */
  double* fixed_effect_covariance;  /**< Inverse final working information, p x p. */
  double* lambda;                   /**< Lower-triangular factor Lambda, q x q. */
  double* random_effect_covariance; /**< Lambda Lambda^T, q x q. */
  double* random_effects;           /**< Working BLUPs, num_groups x q. */
  double* linear_predictors;        /**< X beta + Z b per row, n. */
  double* fitted;                   /**< Guarded conditional means per row, n. */
  double* beta_path;                /**< Initial beta then each accepted beta, (K + 1) x p. */
  double* effects_path;             /**< Initial then accepted effects, (K + 1) x (num_groups q). */
  double* theta_path;               /**< Initial then accepted theta, (K + 1) x q(q+1)/2. */
  double* change_path;              /**< Relative infinity-norm change of each update, K. */
  double* criterion_path;           /**< Working criterion of each frozen working model, K. */
} datamunge_stats_GLMMFit;

/** @brief Releases the arrays of @p fit (NULL is allowed) and zeroes the struct. */
DATAMUNGE_C_API void datamunge_stats_GLMMFit_free(datamunge_stats_GLMMFit* fit);

/** @brief Fits the model by PQL.
 *
 *  Each outer update freezes the working response and precision at the current beta and b,
 *  searches theta (unless the intercept SD is known) by differential evolution in the box,
 *  polishes with Nelder-Mead (1000 iterations, tolerance 1e-10), tries theta = 0 when q = 1,
 *  then profiles beta and computes the BLUPs. Points where the working criterion cannot be
 *  evaluated count as DBL_MAX / 4 during the search.
 *  @param data Model.  @param options Controls (the family comes from data->family).
 *  @param out Receives the fit (release with datamunge_stats_GLMMFit_free()); untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (datamunge_stats_glmm_check_options() errors,
 *          "GLMM: response, design, random-effect design and group sizes must agree", "GLMM:
 *          random-effects term has no terms (no intercept, no slopes)", "GLMM: group index out of
 *          range", "GLMM: grouping factor must have at least 2 distinct levels", "GLMM: not enough
 *          complete observations to fit the fixed effects", "GLMM: fixed design must be finite",
 *          "GLMM: random slopes must be finite", datamunge_stats_glmm_validate_response() errors,
 *          "GLMM: a known intercept SD requires random-intercept-only structure");
 *          DATAMUNGE_RUNTIME_ERROR ("GLMM: working response mean is nonfinite", "GLMM: nonfinite
 *          working linear predictor", "GLMM: invalid working precision", "GLMM: working Woodbury
 *          matrix is not positive definite", "GLMM: fixed-effects design is rank-deficient",
 *          "GLMM: nonfinite working criterion", "GLMM: nonfinite PQL state");
 *          DATAMUNGE_LENGTH_ERROR ("GLMM: dimensions too large"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_fit(const datamunge_stats_GLMMData* data,
                                                          const datamunge_stats_GLMMOptions* options,
                                                          datamunge_stats_GLMMFit* out);

/** @brief Reconstructs the frozen working model of outer update @p iteration from its state.
 *  @param data Model.  @param beta x.cols coefficients of that state (may be NULL when out of range).
 *  @param effects num_groups x q effects of that state (may be NULL when out of range).
 *  @param iteration Update index.  @param iterations Completed updates (the valid range).
 *  @param eta,mu,weight,z Receive n values each: linear predictor, guarded mean, working
 *         precision and working response.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("GLMM::working_data: iteration out of range");
 *          DATAMUNGE_RUNTIME_ERROR ("GLMM: working response mean is nonfinite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_working_data(const datamunge_stats_GLMMData* data,
                                                                   const double* beta, const double* effects,
                                                                   size_t iteration, size_t iterations, double* eta,
                                                                   double* mu, double* weight, double* z);

/** @brief The Gaussian working criterion of the frozen working model of update @p iteration at
 *         @p theta (no search bounds imposed).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("GLMM: wrong covariance-factor dimension",
 *          "GLMM: factor entries must be finite", or a malformed @p data);
 *          DATAMUNGE_OUT_OF_RANGE ("GLMM::working_data: iteration out of range");
 *          DATAMUNGE_RUNTIME_ERROR (working-model failures as in datamunge_stats_glmm_fit());
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_working_criterion_at(const datamunge_stats_GLMMData* data,
                                                                           const double* beta, const double* effects,
                                                                           size_t iteration, size_t iterations,
                                                                           const double* theta, size_t theta_size,
                                                                           double* out);

/** @brief Stable inverse link: logistic for binomial, exp for Poisson (may overflow to inf). */
DATAMUNGE_C_API double datamunge_stats_glmm_inverse_link(datamunge_stats_GLMMFamily family, double eta);

/** @brief Zero-random-effect means and Pearson residuals of the training rows.
 *  @param data Model (x, y and family are read).  @param beta x.cols coefficients.
 *  @param fitted n conditional means.  @param fixed_fit Receives inverse_link(X beta), n.
 *  @param residual Receives (y - fitted) / sqrt(V(fitted)), n. */
DATAMUNGE_C_API void datamunge_stats_glmm_training_details(const datamunge_stats_GLMMData* data, const double* beta,
                                                           const double* fitted, double* fixed_fit, double* residual);

/** @brief Standard deviations sqrt(max(0, D_kk)) of a q x q covariance.  @param out rows values. */
DATAMUNGE_C_API void datamunge_stats_glmm_random_effect_std_devs(datamunge_cmat_f64 covariance, double* out);

/** @brief Correlation D_ij / sqrt(D_ii D_jj), or 0 if either variance is not positive.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("GLMM: random-effect correlation coordinate out
 *          of range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_random_effect_correlation(datamunge_cmat_f64 covariance,
                                                                                size_t i, size_t j, double* out);

/** @brief Random-effect SDs implied by a packed factor: the Euclidean norm of each row of Lambda.
 *  @param theta q(q+1)/2 packed entries.  @param q Dimension.  @param out q values. */
DATAMUNGE_C_API void datamunge_stats_glmm_theta_std_devs(const double* theta, size_t q, double* out);

/** @brief Working AIC: criterion + 2k, k = p + (fixed_sd ? 0 : q(q+1)/2). */
DATAMUNGE_C_API double datamunge_stats_glmm_aic(double working_criterion, size_t p, size_t q, int fixed_sd);

/** @brief Working BIC: criterion + log(n) k, k as in datamunge_stats_glmm_aic(). */
DATAMUNGE_C_API double datamunge_stats_glmm_bic(double working_criterion, size_t p, size_t q, int fixed_sd, size_t n);

/** @brief Simulated balanced random-intercept data (C++ simulate_glmm_random_intercepts).
 *         The arrays live in one block owned by @c x; release with
 *         datamunge_stats_GLMMSimulation_free(). Row r = g * observations_per_group + j. */
typedef struct datamunge_stats_GLMMSimulation {
  size_t n;           /**< groups * observations_per_group. */
  double* x;          /**< Evenly spaced on [-1, 1] within every group, n. */
  double* y;          /**< Simulated responses, n. */
  double* true_effect; /**< Generating group effect of each row, n. */
  double* true_mean;  /**< Generating conditional mean, n. */
} datamunge_stats_GLMMSimulation;

/** @brief Releases @p sim's block (NULL is allowed) and zeroes the struct. */
DATAMUNGE_C_API void datamunge_stats_GLMMSimulation_free(datamunge_stats_GLMMSimulation* sim);

/** @brief Simulates a balanced random-intercept fixture with MT19937-64 seeded by @p seed: every
 *         group effect (random_intercept_sd * standard normal) first, then the responses row by
 *         row (binomial: uniform01() < mean; Poisson: a Poisson variate of the mean).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulate_glmm_random_intercepts: invalid
 *          parameters", "simulate_glmm_random_intercepts: generating mean outside supported
 *          range"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_glmm_simulate_random_intercepts(
    datamunge_stats_GLMMFamily family, size_t groups, size_t observations_per_group, double intercept, double slope,
    double random_intercept_sd, uint64_t seed, datamunge_stats_GLMMSimulation* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GLMM_H */
