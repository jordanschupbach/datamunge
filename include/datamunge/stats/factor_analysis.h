/** @file factor_analysis.h
 *  @brief Principal-axis factor analysis, Kaiser-normalized varimax, direct oblimin and promax
 *         rotations, covariance checks and Gaussian factor-model samples.
 *
 *  Matrices are row-major. Arithmetic that cannot be represented as a finite double fails with
 *  DATAMUNGE_INVALID_ARGUMENT ("FactorAnalysis: nonfinite/unrepresentable arithmetic"). Oblique
 *  rotations work in long double through the linalg C kernels (svd_ld, lu_ld, dense_*_ld).
 *  Factors are ordered by descending variance with a stable sort (ties keep extraction order).
 *  factor_model_sample() draws standard normals from MT19937-64(seed) through the library
 *  samplers (random.h).
 *
 *  C++: datamunge/stats/factor_analysis.hpp wraps this API (DataFrame schema checks, result
 *  frames and summaries stay C++).
 *
 *  References: H. F. Kaiser (1958), The varimax criterion for analytic rotation in factor
 *  analysis, Psychometrika 23(3); R. I. Jennrich (2002), A simple general method for oblique
 *  rotation, Psychometrika 67(1); A. E. Hendrickson and P. O. White (1964), Promax,
 *  British Journal of Statistical Psychology 17(1).
 */
#ifndef DATAMUNGE_STATS_FACTOR_ANALYSIS_H
#define DATAMUNGE_STATS_FACTOR_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fit settings (FactorAnalysisOptions; the rotation is given by name). */
typedef struct datamunge_stats_FactorAnalysisOptions {
  size_t n_factors;        /**< Factors k in 1..p (default 2). */
  bool standardize;        /**< Fit the correlation rather than the covariance (default true). */
  datamunge_text rotation; /**< "none" or "varimax". */
  size_t max_iter;         /**< Extraction iterations and rotation sweeps (default 1000). */
  double tol;              /**< Communality update tolerance (default 1e-6). */
} datamunge_stats_FactorAnalysisOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_FactorAnalysisResult_free()). */
typedef struct datamunge_stats_FactorAnalysisResult {
  size_t* kept_rows;            /**< Original indices of the complete rows (observations of them). */
  size_t observations;          /**< Complete rows n. */
  size_t features;              /**< Features p. */
  size_t n_factors;             /**< Factors k. */
  double* mean;                 /**< p centring offsets. */
  double* scale;                /**< p divisors (1 when not standardized). */
  double* covariance;           /**< p x p observed covariance in fitted units. */
  double total_variance;        /**< Trace of the covariance. */
  double* loadings;             /**< p x k ordered, sign-fixed loadings. */
  double* variance_explained;   /**< k squared column norms, descending. */
  double* communalities;        /**< p squared row norms. */
  double* uniquenesses;         /**< p max(0, variance - communality). */
  double* scores;               /**< n x k regression scores. */
  size_t iterations;            /**< Completed extraction updates. */
  bool converged;               /**< Whether the update criterion was met. */
  size_t* history_heywood;      /**< iterations Heywood counts. */
  double* history_change;       /**< iterations maximum clipped communality changes. */
  double* history_rms;          /**< iterations off-diagonal residual RMS values. */
  double* history_communality;  /**< iterations x p clipped communalities. */
} datamunge_stats_FactorAnalysisResult;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_FactorAnalysisResult_free(datamunge_stats_FactorAnalysisResult* result);

/** @brief Validates the settings before any column is inspected.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features, zero factors, an unknown rotation, a zero
 *          iteration limit or a nonpositive/nonfinite tolerance. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_check(
    size_t features, const datamunge_stats_FactorAnalysisOptions* options);

/** @brief Fits by principal-axis factoring on the rows of the feature columns that have no null.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.  @param nrows Rows per column.
 *  @param options Settings.  @param out Receives the fit.
 *  @return datamunge_stats_factor_analysis_check() errors; DATAMUNGE_INVALID_ARGUMENT for too few
 *          rows, too many factors, constant features or nonfinite arithmetic; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_fit(
    const double* const* values, const uint8_t* const* valid, size_t features, size_t nrows,
    const datamunge_stats_FactorAnalysisOptions* options, datamunge_stats_FactorAnalysisResult* out);

/** @brief Kaiser-normalized varimax (varimax_rotation).
 *  @param loadings p x k finite loadings.  @param max_iter Pair sweeps (> 0).
 *  @param tolerance Objective change tolerance (> 0).  @param out Receives p x k rotated loadings.
 *  @return DATAMUNGE_INVALID_ARGUMENT for empty or nonfinite loadings or invalid controls. */
DATAMUNGE_C_API datamunge_status datamunge_stats_varimax_rotation(datamunge_cmat_f64 loadings, size_t max_iter,
                                                                  double tolerance, datamunge_mat_f64 out);

/** @brief Direct oblimin rotation (oblimin).
 *  @param loadings p x k finite loadings of full column rank (p >= k >= 1).
 *  @param gamma Obliqueness weight.  @param max_iter Iteration limit.  @param tolerance Gradient tolerance.
 *  @param pattern,structure Receive p x k.  @param factor_correlation Receives k x k.
 *  @param converged Receives whether the gradient tolerance was met.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid inputs; DATAMUNGE_RUNTIME_ERROR for a failed
 *          rank factorization; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_oblimin(datamunge_cmat_f64 loadings, double gamma, size_t max_iter,
                                                         double tolerance, double* pattern, double* structure,
                                                         double* factor_correlation, bool* converged);

/** @brief Promax rotation (promax); parameters as datamunge_stats_oblimin() with @p power > 1.
 *  @return As datamunge_stats_oblimin(), plus DATAMUNGE_RUNTIME_ERROR for singular axes. */
DATAMUNGE_C_API datamunge_status datamunge_stats_promax(datamunge_cmat_f64 loadings, double power, size_t max_iter,
                                                        double tolerance, double* pattern, double* structure,
                                                        double* factor_correlation, bool* converged);

/** @brief Root mean square of the off-diagonal residuals (covariance_residual_rms).
 *  @return DATAMUNGE_INVALID_ARGUMENT for unequal or non-square shapes or nonfinite entries. */
DATAMUNGE_C_API datamunge_status datamunge_stats_covariance_residual_rms(datamunge_cmat_f64 observed,
                                                                         datamunge_cmat_f64 reproduced, double* out);

/** @brief Gaussian samples of x = L f + sqrt(uniqueness) e (factor_model_sample).
 *  @param loadings p x k.  @param uniqueness p nonnegative values.  @param n_uniqueness Their count.
 *  @param observations Samples (>= 2).  @param seed MT19937-64 seed.
 *  @param out Receives p x observations values (one row per variable).
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid shapes or values. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_model_sample(datamunge_cmat_f64 loadings,
                                                                     const double* uniqueness, size_t n_uniqueness,
                                                                     size_t observations, uint64_t seed, double* out);

/** @brief Variables whose common variance materially exceeds the observed variance.
 *  @param covariance p x p.  @param loadings p x k. */
DATAMUNGE_C_API size_t datamunge_stats_factor_analysis_heywood_count(datamunge_cmat_f64 covariance,
                                                                     datamunge_cmat_f64 loadings);

/** @brief L L^T (out p x p), and with @p uniqueness non-NULL its diagonal plus the uniquenesses.
 *  @return DATAMUNGE_INVALID_ARGUMENT for unrepresentable values. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_covariance(datamunge_cmat_f64 loadings,
                                                                            const double* uniqueness,
                                                                            datamunge_mat_f64 out);

/** @brief Upper-triangle residuals observed - fitted (lower triangle zeroed).
 *  @return DATAMUNGE_INVALID_ARGUMENT for unrepresentable values. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_residual(datamunge_cmat_f64 observed,
                                                                          datamunge_cmat_f64 fitted,
                                                                          datamunge_mat_f64 out);

/** @brief Per-variable variance table columns (FactorAnalysis::variance_table).
 *  @param covariance p x p.  @param communalities p.
 *  @param raw,heywood,fraction Receive p values each.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an unrepresentable fraction. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_variance_table(datamunge_cmat_f64 covariance,
                                                                                const double* communalities,
                                                                                double* raw, double* heywood,
                                                                                double* fraction);

/** @brief Fit diagnostics (FactorAnalysis::diagnostics).
 *  @param covariance p x p.  @param loadings p x k.  @param communalities p.
 *  @param out Receives degrees_freedom, heywood_variables, offdiagonal_rms, max_diagonal_excess,
 *         common_variance and kaiser_varimax.
 *  @return DATAMUNGE_INVALID_ARGUMENT for unrepresentable values; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_diagnostics(datamunge_cmat_f64 covariance,
                                                                             datamunge_cmat_f64 loadings,
                                                                             const double* communalities, double out[6]);

/** @brief Scores on two factors coloured by group (FactorAnalysis::plot_scores).
 *  @return DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_plot_scores(datamunge_plot_PlotBuilder* p,
                                                                             datamunge_cmat_f64 scores, size_t factor_x,
                                                                             size_t factor_y,
                                                                             const datamunge_text* labels,
                                                                             size_t nlabels);

/** @brief Loading plot with stacked feature labels (FactorAnalysis::plot_loadings).
 *  @param loadings p x k.  @param names p feature names.
 *  @param unit_circle Whether to draw the unit circle (standardized fits).
 *  @return DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT for equal factors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_analysis_plot_loadings(datamunge_plot_PlotBuilder* p,
                                                                               datamunge_cmat_f64 loadings,
                                                                               size_t factor_x, size_t factor_y,
                                                                               const datamunge_text* names,
                                                                               bool unit_circle);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_FACTOR_ANALYSIS_H */
