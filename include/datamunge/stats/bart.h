/** @file bart.h
 *  @brief Gaussian Bayesian additive regression trees (Chipman, George and McCulloch 2010):
 *         Bayesian backfitting with grow/prune proposals, conjugate leaf updates and a
 *         scaled-inverse-chi-square noise prior, plus posterior predictions.
 *
 *  The chain draws from MT19937-64 seeded with the options' seed through the library samplers
 *  (random.h, variates.h). C++: datamunge/stats/bart.hpp (BART) wraps this API.
 */
#ifndef DATAMUNGE_STATS_BART_H
#define DATAMUNGE_STATS_BART_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque fitted chain: retained forests, response scaling and noise draws. */
typedef struct datamunge_stats_BART datamunge_stats_BART;

/** @brief Prior and sampler settings (C++ BARTOptions). */
typedef struct datamunge_stats_BARTOptions {
  size_t   num_trees;            /**< Positive number of trees. Default 40. */
  size_t   warmup;               /**< Discarded sweeps. Default 200. */
  size_t   draws;                /**< Positive retained sweeps. Default 300. */
  size_t   min_leaf;             /**< Minimum rows per child. Default 3. */
  size_t   max_depth;            /**< Maximum leaf depth, 0..12. Default 6. */
  size_t   max_cutpoints;        /**< Positive cut grid capacity per predictor. Default 32. */
  double   split_base;           /**< Root split probability in (0, 1). Default 0.95. */
  double   split_power;          /**< Finite nonnegative depth-decay exponent. Default 2. */
  double   leaf_shrinkage;       /**< Positive k of the leaf SD 0.5 / (k sqrt(num_trees)). Default 2. */
  double   noise_prior_df;       /**< Positive noise prior degrees of freedom. Default 3. */
  double   noise_prior_quantile; /**< Prior probability that the noise SD is below the response SD. Default 0.9. */
  int      has_fixed_noise_sd;   /**< Nonzero when fixed_noise_sd is used. Default 0. */
  double   fixed_noise_sd;       /**< Positive known residual SD in response units. */
  uint64_t seed;                 /**< MCMC seed. Default 42. */
} datamunge_stats_BARTOptions;

/** @brief Uncertainty included in prediction intervals (C++ BARTPredictionTarget, same values). */
typedef enum datamunge_stats_BARTPredictionTarget {
  DATAMUNGE_STATS_BART_MEAN_RESPONSE   = 0, /**< Credible interval of the regression function. */
  DATAMUNGE_STATS_BART_NEW_OBSERVATION = 1  /**< Predictive interval with Gaussian noise. */
} datamunge_stats_BARTPredictionTarget;

/** @brief The documented defaults of datamunge_stats_BARTOptions. */
DATAMUNGE_C_API datamunge_stats_BARTOptions datamunge_stats_BARTOptions_default(void);

/** @brief Runs the chain on @p x (rows x features) and @p y (rows values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BART: invalid sampler or prior options", "BART:
 *          invalid predictor feature count", "BART: predictors must be finite", "BART: training response
 *          must be finite and match the predictor rows"); DATAMUNGE_OVERFLOW ("BART: response range
 *          overflows", "BART: nonfinite calculation", "BART: invalid scaled leaf variance", "BART: invalid
 *          scaled noise prior", "BART: invalid grow acceptance ratio", "BART: invalid prune acceptance
 *          ratio", "BART: nonpositive sampled noise variance"); DATAMUNGE_NO_MEMORY; or a sampler error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_BART_fit(datamunge_cmat_f64 x, const double* y, size_t n,
                                                          const datamunge_stats_BARTOptions* options,
                                                          datamunge_stats_BART** out);

/** @brief Releases a fitted chain (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_BART_free(datamunge_stats_BART* bart);

/** @brief Training feature count. */
DATAMUNGE_C_API size_t datamunge_stats_BART_features(const datamunge_stats_BART* bart);
/** @brief Number of retained draws. */
DATAMUNGE_C_API size_t datamunge_stats_BART_draws(const datamunge_stats_BART* bart);
/** @brief Number of trees per draw. */
DATAMUNGE_C_API size_t datamunge_stats_BART_trees(const datamunge_stats_BART* bart);
/** @brief Residual SD of each retained draw (draws values, owned by @p bart). */
DATAMUNGE_C_API const double* datamunge_stats_BART_noise_sd_draws(const datamunge_stats_BART* bart);
/** @brief Fraction of accepted grow/prune updates. */
DATAMUNGE_C_API double datamunge_stats_BART_structure_acceptance_rate(const datamunge_stats_BART* bart);

/** @brief Posterior mean prediction of each query row (out: rows values).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (feature count, finite predictors) or
 *          DATAMUNGE_OVERFLOW ("BART: nonfinite calculation"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_BART_predict(const datamunge_stats_BART* bart, datamunge_cmat_f64 x,
                                                              double* out);

/** @brief Every retained draw at every query row (out: draws x rows, row-major; NULL only validates).
 *  @return As datamunge_stats_BART_predict(), plus DATAMUNGE_OVERFLOW ("BART: prediction draw matrix
 *          too large"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_BART_posterior_draws(const datamunge_stats_BART* bart,
                                                                      datamunge_cmat_f64 x, double* out);

/** @brief Posterior mean and equal-tailed interval per query row (each output: rows values).
 *  @return As datamunge_stats_BART_predict(), plus DATAMUNGE_INVALID_ARGUMENT ("BART: invalid interval
 *          probability or target"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_BART_predict_interval(const datamunge_stats_BART* bart,
                                                                       datamunge_cmat_f64 x, double level,
                                                                       datamunge_stats_BARTPredictionTarget target,
                                                                       uint64_t seed, double* mean, double* lower,
                                                                       double* upper);

/** @brief Leaf count of every tree of every draw (out: draws x trees). */
DATAMUNGE_C_API void datamunge_stats_BART_tree_leaf_counts(const datamunge_stats_BART* bart, size_t* out);

/** @brief Splitting rules per feature in every draw (out: draws x features). */
DATAMUNGE_C_API void datamunge_stats_BART_variable_split_counts(const datamunge_stats_BART* bart, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BART_H */
