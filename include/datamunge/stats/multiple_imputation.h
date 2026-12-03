/** @file multiple_imputation.h
 *  @brief Multiple imputation by chained equations (predictive mean matching and Bayesian linear
 *         regression), Rubin's rules with Barnard-Rubin degrees of freedom, the pooled multiparameter
 *         Wald test and delta-adjusted tipping-point analysis.
 *
 *  C++: datamunge/stats/multiple_imputation.hpp wraps this API.
 *
 *  Reference: S. van Buuren and K. Groothuis-Oudshoorn (2011), mice: Multivariate Imputation by Chained
 *  Equations in R, Journal of Statistical Software 45(3); D. B. Rubin (1987), Multiple Imputation for
 *  Nonresponse in Surveys, Wiley; J. Barnard and D. B. Rubin (1999), Biometrika 86(4), 948-955; K. H. Li,
 *  T. E. Raghunathan and D. B. Rubin (1991), JASA 86, 1065-1073; J. P. Reiter (2007), Biometrika 94(2),
 *  502-508.
 */
#ifndef DATAMUNGE_STATS_MULTIPLE_IMPUTATION_H
#define DATAMUNGE_STATS_MULTIPLE_IMPUTATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Univariate imputation method. */
typedef enum datamunge_stats_ImputationMethod {
  DATAMUNGE_STATS_IMPUTATION_PMM = 0, /**< Predictive mean matching (mice.impute.pmm). */
  DATAMUNGE_STATS_IMPUTATION_NORM = 1 /**< Bayesian linear regression (mice.impute.norm). */
} datamunge_stats_ImputationMethod;

/** @brief MICE controls (C++ defaults: 5, 10, 5, none, none, none, 1e-5). Optional arrays are NULL with size 0. */
typedef struct datamunge_stats_MiceOptions {
  size_t imputations;                              /**< Completed datasets m. */
  size_t iterations;                               /**< Gibbs iterations per chain. */
  size_t donors;                                   /**< Predictive-mean-matching donor pool. */
  const datamunge_stats_ImputationMethod* methods; /**< Method per column (size 0: pmm). */
  size_t methods_size;                             /**< 0 or the column count. */
  const double* shift;                             /**< Delta per column added after imputation. */
  size_t shift_size;                               /**< 0 or the column count. */
  const unsigned char* shift_rows;                 /**< Nonzero rows receive the shift (size 0: all). */
  size_t shift_rows_size;                          /**< 0 or the row count. */
  double ridge;                                    /**< Relative ridge on a singular X'X. */
} datamunge_stats_MiceOptions;

/** @brief MICE output (library-allocated; release with datamunge_stats_MiceResult_clear()). */
typedef struct datamunge_stats_MiceResult {
  size_t imputations;         /**< m. */
  size_t rows, cols;          /**< Data shape. */
  size_t iterations;          /**< Chain length. */
  double* completed;          /**< m blocks of rows x cols completed data. */
  double* chain_means;        /**< m blocks of iterations x cols imputed means (NaN for complete columns). */
  size_t* incomplete_columns; /**< Imputed columns in visit order. */
  size_t incomplete_count;    /**< Their number. */
} datamunge_stats_MiceResult;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MiceResult_clear(datamunge_stats_MiceResult* r);

/** @brief Imputes the NaN entries of @p data by chained equations, drawing from @p source.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mice_impute: empty data", "mice_impute: imputations,
 *          iterations and donors must be positive", "mice_impute: methods and shift need one entry per
 *          column", "mice_impute: shift_rows needs one entry per row", "mice_impute: values must be finite
 *          or NaN", "mice_impute: a column has no observed values", "mice_impute: shifts must be finite");
 *          DATAMUNGE_RUNTIME_ERROR ("mice_impute: singular regression (a column is constant among the
 *          observed cases)", "mice_impute: covariance of the regression coefficients is not positive
 *          definite"); DATAMUNGE_NO_MEMORY; or a source error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mice_impute(datamunge_cmat_f64 data, datamunge_random_Source* source,
                                                            const datamunge_stats_MiceOptions* options,
                                                            datamunge_stats_MiceResult* out);

/** @brief Rubin-pooled inference for one parameter. */
typedef struct datamunge_stats_PooledEstimate {
  double estimate;       /**< Mean of the m estimates. */
  double within;         /**< Mean complete-data variance. */
  double between;        /**< Between-imputation variance. */
  double total;          /**< within + (1 + 1/m) between. */
  double standard_error; /**< sqrt(total). */
  double df;             /**< Barnard-Rubin degrees of freedom. */
  double riv;            /**< Relative increase in variance. */
  double lambda;         /**< Proportion of variance due to missingness. */
  double fmi;            /**< Fraction of missing information. */
  double t_value;        /**< estimate / standard_error. */
  double p_value;        /**< Two-sided t p-value. */
  double lower;          /**< Lower confidence limit. */
  double upper;          /**< Upper confidence limit. */
} datamunge_stats_PooledEstimate;

/** @brief Rubin pooling (library-allocated; release with datamunge_stats_RubinPooling_clear()). */
typedef struct datamunge_stats_RubinPooling {
  size_t parameters_count;                   /**< k. */
  datamunge_stats_PooledEstimate* parameters; /**< k pooled estimates. */
  double* estimate;                          /**< k pooled point estimates. */
  double* within;                            /**< k x k mean within covariance. */
  double* between;                           /**< k x k between covariance. */
  size_t imputations;                        /**< m. */
  double complete_df;                        /**< Complete-data df used. */
} datamunge_stats_RubinPooling;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_RubinPooling_clear(datamunge_stats_RubinPooling* r);

/** @brief Pools @p m estimate vectors (@p estimates[i] with @p estimate_sizes[i] values) and
 *         @p covariance_count covariance matrices by Rubin's rules.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pool_rubin: need at least two imputations with one
 *          covariance each", "pool_rubin: complete-data df must be positive and confidence in (0, 1)",
 *          "pool_rubin: need at least one parameter", "pool_rubin: estimates and covariances must have
 *          matching sizes", "pool_rubin: estimates must be finite", "pool_rubin: covariances must be
 *          finite"); DATAMUNGE_NO_MEMORY; or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pool_rubin(const double* const* estimates, const size_t* estimate_sizes,
                                                           size_t m, const datamunge_cmat_f64* covariances,
                                                           size_t covariance_count, double complete_df,
                                                           double confidence, datamunge_stats_RubinPooling* out);

/** @brief Pooled multiparameter Wald test (D1). */
typedef struct datamunge_stats_PooledWaldTest {
  double statistic; /**< D1. */
  double df1;       /**< Tested parameters k. */
  double df2;       /**< Denominator degrees of freedom. */
  double riv;       /**< Average relative increase in variance. */
  double p_value;   /**< Upper F tail. */
} datamunge_stats_PooledWaldTest;

/** @brief Wald test of the @p k parameters @p indices of a pooling (@p p parameters: @p estimate,
 *         @p within and @p between p x p row-major).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pooled_wald_test: need a pooling result and at least
 *          one parameter", "pooled_wald_test: indices must be distinct and in range");
 *          DATAMUNGE_RUNTIME_ERROR ("pooled_wald_test: singular within-imputation covariance");
 *          DATAMUNGE_NO_MEMORY; or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pooled_wald_test(const double* estimate, const double* within,
                                                                 const double* between, size_t p, size_t imputations,
                                                                 double complete_df, const size_t* indices, size_t k,
                                                                 datamunge_stats_PooledWaldTest* out);

/** @brief Complete-data analysis of one completed dataset. It allocates *@p estimates (*@p count values)
 *  and *@p covariance (*@p rows x *@p cols row-major) with datamunge_alloc(); the library frees them. */
typedef datamunge_status (*datamunge_stats_ImputedAnalysis)(void* user, datamunge_cmat_f64 completed, double** estimates,
                                                            size_t* count, double** covariance, size_t* rows,
                                                            size_t* cols);

/** @brief Tipping-point controls (C++ defaults: column 0, all rows, no deltas, parameter 0, 0.05, inf, seed 1). */
typedef struct datamunge_stats_TippingPointOptions {
  size_t column;                       /**< Incomplete column whose imputations are shifted. */
  const unsigned char* shifted_rows;   /**< Rows whose imputations are shifted (size 0: all). */
  size_t shifted_rows_size;            /**< 0 or the row count. */
  const double* deltas;                /**< Departures from MAR in scan order. */
  size_t delta_count;                  /**< Their number. */
  size_t parameter;                    /**< Parameter of interest in the analysis output. */
  double alpha;                        /**< Significance level. */
  double complete_df;                  /**< Complete-data df for pooling. */
  datamunge_stats_MiceOptions mice;    /**< Imputation settings (shift and shift_rows are overridden). */
  uint64_t seed;                       /**< SplitMix64 seed reused for every delta. */
} datamunge_stats_TippingPointOptions;

/** @brief Tipping-point scan (library-allocated; release with datamunge_stats_TippingPointResult_clear()). */
typedef struct datamunge_stats_TippingPointResult {
  size_t count;                           /**< Rows (one per delta). */
  double* deltas;                         /**< The deltas. */
  datamunge_stats_PooledEstimate* results; /**< Pooled inference per delta. */
  int has_tipping_delta;                  /**< Nonzero when the p-value crosses alpha. */
  double tipping_delta;                   /**< Interpolated crossing delta. */
  int has_null_delta;                     /**< Nonzero when the estimate changes sign. */
  double null_delta;                      /**< Interpolated sign-change delta. */
} datamunge_stats_TippingPointResult;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_TippingPointResult_clear(datamunge_stats_TippingPointResult* r);

/** @brief Delta-adjusted tipping-point analysis: for each delta, impute with the shift, analyse each
 *         completed dataset with @p analysis and pool by Rubin's rules.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("tipping_point_analysis: need deltas, a valid column and
 *          an analysis", "tipping_point_analysis: shifted_rows needs one entry per row",
 *          "tipping_point_analysis: alpha must lie in (0, 1)", "tipping_point_analysis: deltas must be
 *          finite", "tipping_point_analysis: parameter index out of range"); the errors of
 *          datamunge_stats_mice_impute() and datamunge_stats_pool_rubin(); or the first analysis error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tipping_point_analysis(datamunge_cmat_f64 data,
                                                                       datamunge_stats_ImputedAnalysis analysis,
                                                                       void* user,
                                                                       const datamunge_stats_TippingPointOptions* options,
                                                                       datamunge_stats_TippingPointResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MULTIPLE_IMPUTATION_H */
