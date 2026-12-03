/** @file model_selection_plots.h
 *  @brief Model selection and resampling: k-fold splits, learning and validation curves, nested
 *         cross-validation, corrected paired comparisons, jackknife-after-bootstrap and
 *         bias-variance decompositions, with their figures written into plot builders.
 *
 *  C++: datamunge/stats/model_selection_plots.hpp wraps this API (callbacks through trampolines;
 *  plot_nested_cv() assembles its two panels into an `RLayout`). Arrays in the plot views are
 *  contiguous `datamunge_cvec_f64` (stride 1) so their lengths travel with them.
 */
#ifndef DATAMUNGE_STATS_MODEL_SELECTION_PLOTS_H
#define DATAMUNGE_STATS_MODEL_SELECTION_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ callbacks */

/** @brief Fits on @p train rows and scores on @p test rows (C++ `FitScore`).
 *  @param out Receives {training score, test score}.
 *  @return DATAMUNGE_OK or an error, which is passed on. */
typedef datamunge_status (*datamunge_stats_FitScore)(void* user, const size_t* train, size_t n_train, const size_t* test,
                                                     size_t n_test, double out[2]);

/** @brief datamunge_stats_FitScore with a hyperparameter value (C++ `ParamFitScore`). */
typedef datamunge_status (*datamunge_stats_ParamFitScore)(void* user, double param, const size_t* train, size_t n_train,
                                                          const size_t* test, size_t n_test, double out[2]);

/** @brief A statistic of a sample.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK or an error, which is passed on. */
typedef datamunge_status (*datamunge_stats_SampleStatisticFn)(void* user, const double* x, size_t n, double* out);

/* ------------------------------------------------------------------ k-fold */

/** @brief Shuffled k-fold partition of 0 ... n-1 (C++ kfold_indices()): row i of a Fisher-Yates
 *         permutation drawn from MT19937-64 seeded with @p seed goes to fold i mod k; each fold is
 *         sorted.
 *  @param indices Receives n indices, fold after fold.
 *  @param offsets Receives k + 1 offsets: fold f is indices[offsets[f] ... offsets[f + 1]).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("kfold_indices: need 2 <= k <= n"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_kfold_indices(size_t n, size_t k, uint64_t seed, size_t* indices,
                                                              size_t* offsets);

/* ------------------------------------------------------------------ learning curve */

/** @brief A learning curve (C++ `LearningCurve`). Release with datamunge_stats_LearningCurve_free(). */
typedef struct datamunge_stats_LearningCurve {
  size_t count;       /**< Number of training-set sizes. */
  size_t folds;       /**< Number of folds. */
  double* sizes;      /**< Training-set sizes (count). */
  double* train;      /**< train[s * folds + f]: training score at size s in fold f. */
  double* valid;      /**< valid[s * folds + f]: validation score. */
  double* train_mean; /**< Mean training score (count). */
  double* train_sd;   /**< SD of the training score (count). */
  double* valid_mean; /**< Mean validation score (count). */
  double* valid_sd;   /**< SD of the validation score (count). */
} datamunge_stats_LearningCurve;

/** @brief Releases the arrays of @p curve (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_LearningCurve_free(datamunge_stats_LearningCurve* curve);

/** @brief Cross-validated scores on growing training subsets (C++ learning_curve()).
 *  @param fractions Training fractions in (0, 1]; NULL / 0 uses 0.1, 0.2, ..., 1.
 *  @param out Receives the curve (library-allocated).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("learning_curve: fractions must lie in (0, 1]",
 *          k-fold errors), a callback error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_learning_curve(size_t n, datamunge_stats_FitScore fit_score, void* user,
                                                               const double* fractions, size_t n_fractions, size_t folds,
                                                               uint64_t seed, datamunge_stats_LearningCurve* out);

/** @brief Borrowed learning-curve arrays for datamunge_stats_plot_learning_curve(). */
typedef struct datamunge_stats_LearningCurveView {
  datamunge_cvec_f64 sizes;      /**< Training-set sizes. */
  datamunge_cvec_f64 train_mean; /**< Mean training scores. */
  datamunge_cvec_f64 train_sd;   /**< Training SDs. */
  datamunge_cvec_f64 valid_mean; /**< Mean validation scores. */
  datamunge_cvec_f64 valid_sd;   /**< Validation SDs. */
} datamunge_stats_LearningCurveView;

/** @brief Mean training and validation scores with +-1 SD bands (C++ plot_learning_curve()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_learning_curve: one SD per mean", verb
 *          errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_learning_curve(datamunge_plot_PlotBuilder* p,
                                                                    const datamunge_stats_LearningCurveView* curve,
                                                                    datamunge_text score_name);

/* ------------------------------------------------------------------ validation curve */

/** @brief Options of datamunge_stats_validation_curve() (C++ `ValidationCurveOptions`). */
typedef struct datamunge_stats_ValidationCurveOptions {
  size_t folds;           /**< Cross-validation folds. */
  uint64_t seed;          /**< Fold seed. */
  bool lower_is_better;   /**< Scores are losses. */
  bool larger_is_simpler; /**< Larger parameter values give simpler models. */
} datamunge_stats_ValidationCurveOptions;

/** @brief Defaults: 5 folds, seed 1, higher is better, larger is simpler. */
DATAMUNGE_C_API datamunge_stats_ValidationCurveOptions datamunge_stats_ValidationCurveOptions_default(void);

/** @brief A validation curve (C++ `ValidationCurve`). Release with datamunge_stats_ValidationCurve_free(). */
typedef struct datamunge_stats_ValidationCurve {
  size_t count;       /**< Number of parameter values. */
  double* params;     /**< Parameter values as supplied. */
  double* train_mean; /**< Mean training score. */
  double* train_sd;   /**< Training SD. */
  double* valid_mean; /**< Mean validation score. */
  double* valid_se;   /**< Standard error of the validation mean. */
  size_t best;        /**< Index of the best mean validation score. */
  size_t one_se;      /**< Simplest value within one standard error of the best. */
} datamunge_stats_ValidationCurve;

/** @brief Releases the arrays of @p curve (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_ValidationCurve_free(datamunge_stats_ValidationCurve* curve);

/** @brief Cross-validated scores across a hyperparameter grid with the one-SE rule (C++
 *         validation_curve()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("validation_curve: need at least one parameter
 *          value", k-fold errors), a callback error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_validation_curve(size_t n, const double* params, size_t n_params,
                                                                 datamunge_stats_ParamFitScore fit_score, void* user,
                                                                 const datamunge_stats_ValidationCurveOptions* options,
                                                                 datamunge_stats_ValidationCurve* out);

/** @brief Borrowed validation-curve arrays for datamunge_stats_plot_validation_curve(). */
typedef struct datamunge_stats_ValidationCurveView {
  datamunge_cvec_f64 params;     /**< Parameter values. */
  datamunge_cvec_f64 train_mean; /**< Mean training scores. */
  datamunge_cvec_f64 valid_mean; /**< Mean validation scores. */
  datamunge_cvec_f64 valid_se;   /**< Validation standard errors. */
  size_t best;                   /**< Best index. */
  size_t one_se;                 /**< One-SE index. */
} datamunge_stats_ValidationCurveView;

/** @brief Training and validation curves with SE bars and the best and one-SE choices (C++
 *         plot_validation_curve()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("log axis needs positive parameter values",
 *          "plot_validation_curve: one mean and SE per parameter and valid best/one_se", verb
 *          errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_validation_curve(datamunge_plot_PlotBuilder* p,
                                                                      const datamunge_stats_ValidationCurveView* curve,
                                                                      datamunge_text param_name, bool log_x);

/* ------------------------------------------------------------------ fold scores, grids, trials */

/** @brief Per-model boxes of fold scores joined by paired fold lines (C++ plot_fold_scores()).
 *  @param scores One view per model (contiguous).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_fold_scores: one name per model",
 *          "plot_fold_scores: models need equal fold counts") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_fold_scores(datamunge_plot_PlotBuilder* p,
                                                                 const datamunge_cvec_f64* scores, size_t n_models,
                                                                 const datamunge_text* names, size_t n_names,
                                                                 datamunge_text score_name);

/** @brief Heatmap of validation scores over a two-parameter grid, best cell outlined (C++
 *         plot_hyperparameter_grid()).
 *  @param scores One row (contiguous) per y value, one entry per x value.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_hyperparameter_grid: one row per y value",
 *          "plot_hyperparameter_grid: one column per x value", scale or heatmap errors) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_hyperparameter_grid(
    datamunge_plot_PlotBuilder* p, const double* x_values, size_t n_x, const double* y_values, size_t n_y,
    const datamunge_cvec_f64* scores, size_t n_rows, datamunge_text x_name, datamunge_text y_name, bool lower_is_better);

/** @brief Trial scores with the running best (C++ plot_search_history()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_search_history: no trials") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_search_history(datamunge_plot_PlotBuilder* p, const double* scores,
                                                                    size_t n, bool lower_is_better);

/** @brief Trials in parallel coordinates coloured by score, best on top (C++ plot_trials_parallel()).
 *  @param params One row (contiguous) per trial, one value per name.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_trials_parallel: one score per trial",
 *          "plot_trials_parallel: one value per hyperparameter", scale errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_trials_parallel(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_cvec_f64* params, size_t n_trials,
                                                                     const datamunge_text* names, size_t n_names,
                                                                     const double* scores, size_t n_scores);

/* ------------------------------------------------------------------ nested cross-validation */

/** @brief Nested cross-validation result (C++ `NestedCv`). Release with datamunge_stats_NestedCv_free(). */
typedef struct datamunge_stats_NestedCv {
  size_t outer;        /**< Number of outer folds. */
  size_t count;        /**< Number of candidate values. */
  double* outer_score; /**< Score on each outer test fold (outer). */
  double* selected;    /**< Value chosen by the inner loop for each outer fold (outer). */
  double* inner_mean;  /**< inner_mean[o * count + p]: inner CV mean of candidate p. */
  double* params;      /**< Candidate values (count). */
} datamunge_stats_NestedCv;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_NestedCv_free(datamunge_stats_NestedCv* result);

/** @brief Nested cross-validation (C++ nested_cross_validation()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("nested_cross_validation: need candidate
 *          values", k-fold errors), a callback error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_nested_cross_validation(size_t n, const double* params, size_t n_params,
                                                                        datamunge_stats_ParamFitScore fit_score, void* user,
                                                                        size_t outer, size_t inner, bool lower_is_better,
                                                                        uint64_t seed, datamunge_stats_NestedCv* out);

/** @brief Borrowed nested-CV arrays for datamunge_stats_plot_nested_cv(). */
typedef struct datamunge_stats_NestedCvView {
  datamunge_cvec_f64 outer_score;       /**< Outer-fold scores. */
  datamunge_cvec_f64 selected;          /**< Selected values. */
  const datamunge_cvec_f64* inner_mean; /**< One row per outer fold. */
  size_t n_inner_mean;                  /**< Number of rows. */
  datamunge_cvec_f64 params;            /**< Candidate values. */
} datamunge_stats_NestedCvView;

/** @brief Outer-fold scores (left) and inner CV curves (right) (C++ plot_nested_cv(), which places
 *         the panels side by side).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("log axis needs positive parameter values",
 *          "plot_nested_cv: one selected value and inner curve per outer fold, each among the params",
 *          verb errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_nested_cv(datamunge_plot_PlotBuilder* left,
                                                               datamunge_plot_PlotBuilder* right,
                                                               const datamunge_stats_NestedCvView* result,
                                                               datamunge_text param_name, bool log_x);

/* ------------------------------------------------------------------ paired comparison */

/** @brief Corrected resampled t-test of paired fold scores (C++ `ModelComparison`). */
typedef struct datamunge_stats_ModelComparison {
  double mean_difference; /**< Mean of (a - b). */
  double standard_error;  /**< sqrt((1/J + test_train_ratio) s^2). */
  double lower;           /**< Lower confidence limit. */
  double upper;           /**< Upper confidence limit. */
  double p_value;         /**< Two-sided p-value on J - 1 degrees of freedom. */
} datamunge_stats_ModelComparison;

/** @brief Nadeau-Bengio corrected comparison of paired fold scores (C++ corrected_comparison()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("corrected_comparison: need at least two
 *          paired folds") or a Student-t error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_corrected_comparison(const double* a, size_t n_a, const double* b,
                                                                     size_t n_b, double test_train_ratio, double level,
                                                                     datamunge_stats_ModelComparison* out);

/** @brief Corrected intervals of each model against a reference (C++ plot_model_comparison()).
 *  @param scores One view (contiguous) per model.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_model_comparison: bad names or
 *          reference", comparison errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_model_comparison(datamunge_plot_PlotBuilder* p,
                                                                      const datamunge_cvec_f64* scores, size_t n_models,
                                                                      const datamunge_text* names, size_t n_names,
                                                                      size_t reference, double test_train_ratio);

/* ------------------------------------------------------------------ resampling figures */

/** @brief Borrowed bootstrap result for datamunge_stats_plot_bootstrap() (C++ `BootstrapResult`). */
typedef struct datamunge_stats_BootstrapPlotView {
  const double* replicates;   /**< Replicates. */
  size_t n_replicates;        /**< Number of replicates. */
  double estimate;            /**< Original estimate. */
  double bias;                /**< Bias. */
  double standard_error;      /**< Standard error. */
  double confidence_level;    /**< Confidence level. */
  double percentile[2];       /**< Percentile interval. */
  double basic[2];            /**< Basic interval. */
  double normal[2];           /**< Normal interval. */
  double bca[2];              /**< BCa interval. */
  bool has_studentized;       /**< Whether @ref studentized is drawn. */
  double studentized[2];      /**< Bootstrap-t interval. */
} datamunge_stats_BootstrapPlotView;

/** @brief Replicate histogram with the interval methods stacked above it (C++ plot_bootstrap()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_bootstrap: no replicates") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bootstrap(datamunge_plot_PlotBuilder* p,
                                                               const datamunge_stats_BootstrapPlotView* result,
                                                               datamunge_text statistic_name);

/** @brief Permutation null histogram with the extreme bins shaded (C++ plot_permutation_null()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_permutation_null: empty null
 *          distribution") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_permutation_null(datamunge_plot_PlotBuilder* p,
                                                                      const double* null_distribution, size_t n,
                                                                      double observed, double null_mean, double p_value,
                                                                      datamunge_stats_Alternative alternative,
                                                                      datamunge_text statistic_name);

/** @brief Jackknife-after-bootstrap (C++ `JackAfterBoot`). Release with datamunge_stats_JackAfterBoot_free(). */
typedef struct datamunge_stats_JackAfterBoot {
  size_t count;          /**< Number of quantile levels. */
  size_t n;              /**< Number of observations. */
  double* probabilities; /**< Quantile levels (count). */
  double* influence;     /**< Standardized jackknife influence (n). */
  double* quantiles;     /**< quantiles[q * n + i]: level q without observation i (NaN if too few). */
  double* overall;       /**< Quantiles of all centred replicates (count). */
} datamunge_stats_JackAfterBoot;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_JackAfterBoot_free(datamunge_stats_JackAfterBoot* result);

/** @brief Jackknife-after-bootstrap (C++ jackknife_after_bootstrap()); resamples draw indices
 *         uniformly from MT19937-64 seeded with @p seed.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("jackknife_after_bootstrap: need at least three
 *          observations", "jackknife_after_bootstrap: need at least one resample"), a callback error
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_jackknife_after_bootstrap(const double* data, size_t n,
                                                                          datamunge_stats_SampleStatisticFn statistic,
                                                                          void* user, size_t resamples, uint64_t seed,
                                                                          const double* probabilities, size_t n_probabilities,
                                                                          datamunge_stats_JackAfterBoot* out);

/** @brief Borrowed jackknife-after-bootstrap arrays for the plot. */
typedef struct datamunge_stats_JackAfterBootView {
  datamunge_cvec_f64 probabilities;    /**< Quantile levels. */
  datamunge_cvec_f64 influence;        /**< Influence per observation. */
  const datamunge_cvec_f64* quantiles; /**< One row per level. */
  size_t n_quantiles;                  /**< Number of rows. */
  datamunge_cvec_f64 overall;          /**< Overall quantiles. */
} datamunge_stats_JackAfterBootView;

/** @brief Quantiles of the replicates omitting each observation against its influence (C++
 *         plot_jackknife_after_bootstrap()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_jackknife_after_bootstrap: one quantile row
 *          and overall value per level, one entry per observation", verb errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_jackknife_after_bootstrap(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_JackAfterBootView* result);

/** @brief Selection frequency of each feature along the regularization path (C++
 *         plot_stability_path()).
 *  @param frequencies Levels by features.
 *  @param levels Regularization levels.
 *  @param maximum_frequency Largest frequency of each feature.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_stability_path: one name per feature",
 *          "plot_stability_path: one frequency row per level and one maximum per feature", "log axis
 *          needs positive parameter values", verb errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_stability_path(
    datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 frequencies, const double* levels, size_t n_levels,
    const double* maximum_frequency, size_t n_maximum, const datamunge_text* names, size_t n_names, double threshold,
    bool log_x);

/* ------------------------------------------------------------------ bias-variance */

/** @brief Bias-variance decomposition (C++ `BiasVariance`). Release with datamunge_stats_BiasVariance_free(). */
typedef struct datamunge_stats_BiasVariance {
  size_t count;     /**< Number of complexities. */
  double* bias2;    /**< Squared bias. */
  double* variance; /**< Variance. */
  double* error;    /**< bias2 + variance + noise. */
  double noise;     /**< Noise variance. */
} datamunge_stats_BiasVariance;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_BiasVariance_free(datamunge_stats_BiasVariance* result);

/** @brief Squared bias and variance of replicated predictions (C++ bias_variance()).
 *  @param predictions All replicates, complexity after complexity: complexity c owns the next
 *         replicate_counts[c] views, each with one prediction per test point.
 *  @param replicate_counts Replicates per complexity.
 *  @param n_complexities Number of complexities.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("bias_variance: no test points", "bias_variance:
 *          need at least two replicates per complexity", "bias_variance: one prediction per test
 *          point") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_bias_variance(const double* truth, size_t n_truth,
                                                              const datamunge_cvec_f64* predictions,
                                                              const size_t* replicate_counts, size_t n_complexities,
                                                              double noise_variance, datamunge_stats_BiasVariance* out);

/** @brief Squared bias, variance, noise and expected error against complexity (C++
 *         plot_bias_variance()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_bias_variance: one complexity per entry",
 *          verb errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_bias_variance(datamunge_plot_PlotBuilder* p, const double* complexity,
                                                                   size_t n, datamunge_cvec_f64 bias2,
                                                                   datamunge_cvec_f64 variance, datamunge_cvec_f64 error,
                                                                   double noise, datamunge_text complexity_name);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MODEL_SELECTION_PLOTS_H */
