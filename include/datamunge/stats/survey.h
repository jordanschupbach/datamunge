/** @file survey.h
 *  @brief Design-based estimation for probability samples: Horvitz-Thompson and Hajek
 *         estimators with with-replacement or exact (Sen-Yates-Grundy or Horvitz-Thompson)
 *         variances, Taylor-linearized totals, means, ratios and domain estimates for stratified
 *         multistage designs, and replicate-weight (BRR, Fay, jackknife) variances.
 *
 *  Normal intervals use the standard normal quantile at 0.5 + confidence / 2. Domains are
 *  optional `bool` masks (NULL with size 0 for all units).
 *
 *  C++: datamunge/stats/survey.hpp wraps this API.
 *
 *  References: Horvitz and Thompson (1952); Sen (1953); Yates and Grundy (1953);
 *  Wolter (2007), Introduction to Variance Estimation; Lumley (2010), Complex Surveys.
 */
#ifndef DATAMUNGE_STATS_SURVEY_H
#define DATAMUNGE_STATS_SURVEY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A design-based point estimate with its standard error and normal interval. */
typedef struct datamunge_stats_SurveyEstimate {
  double estimate;       /**< Point estimate. */
  double standard_error; /**< Standard error (0 when the variance estimate is negative). */
  double lower;          /**< Lower interval end. */
  double upper;          /**< Upper interval end. */
  double variance;       /**< Variance estimate as computed (an exact estimator can make it negative). */
} datamunge_stats_SurveyEstimate;

/** @brief Options for datamunge_stats_horvitz_thompson() (C++ defaults: no N, 0.95). */
typedef struct datamunge_stats_HorvitzThompsonOptions {
  bool has_population_size; /**< Whether the population size N is known. */
  double population_size;   /**< N when has_population_size. */
  double confidence;        /**< Coverage of the normal intervals. */
} datamunge_stats_HorvitzThompsonOptions;

/** @brief Horvitz-Thompson total and the two design-weighted means. */
typedef struct datamunge_stats_HorvitzThompsonResult {
  datamunge_stats_SurveyEstimate total;      /**< Sum of y / pi. */
  datamunge_stats_SurveyEstimate hajek_mean; /**< Total / estimated N (linearized variance). */
  bool has_ht_mean;                          /**< Whether ht_mean is set (N known). */
  datamunge_stats_SurveyEstimate ht_mean;    /**< Total / N when N is known. */
  double estimated_population_size;          /**< Sum of 1 / pi. */
  size_t sample_size;                        /**< Number of sampled units. */
  bool negative_variance;                    /**< Whether an exact variance estimate was negative. */
} datamunge_stats_HorvitzThompsonResult;

/** @brief Horvitz-Thompson and Hajek estimation with with-replacement variances.
 *  @param y Finite values.  @param n Number of units (at least two).
 *  @param inclusion_probabilities Probabilities in (0, 1].  @param probability_count Their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("horvitz_thompson: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_stats_horvitz_thompson(const double* y, size_t n,
                                                                  const double* inclusion_probabilities,
                                                                  size_t probability_count,
                                                                  const datamunge_stats_HorvitzThompsonOptions* options,
                                                                  datamunge_stats_HorvitzThompsonResult* out);

/** @brief Exact design-variance estimator. */
typedef enum datamunge_stats_SurveyVariance {
  DATAMUNGE_STATS_SURVEY_VARIANCE_SEN_YATES_GRUNDY = 0, /**< Unbiased for fixed-size designs. */
  DATAMUNGE_STATS_SURVEY_VARIANCE_HORVITZ_THOMPSON = 1  /**< Unbiased for any design. */
} datamunge_stats_SurveyVariance;

/** @brief Options for datamunge_stats_horvitz_thompson_joint() (C++ defaults: SYG, no N, 0.95). */
typedef struct datamunge_stats_JointInclusionOptions {
  datamunge_stats_SurveyVariance method; /**< Variance estimator. */
  bool has_population_size;              /**< Whether the population size N is known. */
  double population_size;                /**< N when has_population_size. */
  double confidence;                     /**< Coverage of the normal intervals. */
} datamunge_stats_JointInclusionOptions;

/** @brief Horvitz-Thompson and Hajek estimation with exact variances from joint inclusion
 *         probabilities (diagonal: first-order probabilities).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("horvitz_thompson_joint: ..." or
 *          "horvitz_thompson: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_stats_horvitz_thompson_joint(
    const double* y, size_t n, datamunge_cmat_f64 joint_inclusion, const datamunge_stats_JointInclusionOptions* options,
    datamunge_stats_HorvitzThompsonResult* out);

/** @brief Treatment of strata with a single sampled PSU. */
typedef enum datamunge_stats_LonelyPsu {
  DATAMUNGE_STATS_LONELY_PSU_FAIL = 0,     /**< Fail: the stratum's variance cannot be estimated. */
  DATAMUNGE_STATS_LONELY_PSU_CERTAINTY = 1 /**< Contribute zero, as a certainty PSU. */
} datamunge_stats_LonelyPsu;

/** @brief A stratified multistage sample described by its first stage (borrowed arrays). */
typedef struct datamunge_stats_SurveyDesign {
  const double* weights;         /**< Positive sampling weight per unit. */
  size_t weight_count;           /**< Number of weights (the number of units). */
  const int* strata;             /**< Stratum label per unit, or NULL (one stratum). */
  size_t strata_count;           /**< Number of stratum labels (0 or the number of units). */
  const int* clusters;           /**< PSU label per unit, nested in strata, or NULL (each unit a PSU). */
  size_t cluster_count;          /**< Number of PSU labels (0 or the number of units). */
  const double* population_psus; /**< Population PSUs of each unit's stratum, or NULL (no correction). */
  size_t population_psu_count;   /**< Number of population counts (0 or the number of units). */
  datamunge_stats_LonelyPsu lonely_psu; /**< Policy for strata with one sampled PSU. */
  double confidence;             /**< Coverage of the normal intervals. */
} datamunge_stats_SurveyDesign;

/** @brief Design-weighted total with a linearized standard error.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("survey: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_total(const datamunge_stats_SurveyDesign* design,
                                                              const double* y, size_t y_size, const bool* domain,
                                                              size_t domain_size, datamunge_stats_SurveyEstimate* out);

/** @brief Design-weighted (Hajek) mean: the ratio of y to ones.
 *  @return As datamunge_stats_survey_ratio(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_mean(const datamunge_stats_SurveyDesign* design,
                                                             const double* y, size_t y_size, const bool* domain,
                                                             size_t domain_size, datamunge_stats_SurveyEstimate* out);

/** @brief Ratio of two design-weighted totals with a linearized standard error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("survey: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_ratio(const datamunge_stats_SurveyDesign* design,
                                                              const double* numerator, size_t numerator_size,
                                                              const double* denominator, size_t denominator_size,
                                                              const bool* domain, size_t domain_size,
                                                              datamunge_stats_SurveyEstimate* out);

/** @brief Linearized covariance matrix of the totals of the score columns.
 *  @param out Receives the cols x cols row-major matrix (datamunge_alloc; NULL for no columns).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_score_covariance(const datamunge_stats_SurveyDesign* design,
                                                                         datamunge_cmat_f64 scores, double** out);

/** @brief Design degrees of freedom: PSUs minus strata, within the domain.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_survey_degrees_of_freedom(const datamunge_stats_SurveyDesign* design,
                                                                           const bool* domain, size_t domain_size,
                                                                           double* out);

/** @brief Replicate-weight construction method. */
typedef enum datamunge_stats_ReplicateMethod {
  DATAMUNGE_STATS_REPLICATE_BRR = 0, /**< Balanced repeated replication (two PSUs per stratum). */
  DATAMUNGE_STATS_REPLICATE_FAY = 1, /**< Fay's BRR with perturbation factor rho. */
  DATAMUNGE_STATS_REPLICATE_JK1 = 2, /**< Delete-one-PSU jackknife, unstratified. */
  DATAMUNGE_STATS_REPLICATE_JKN = 3  /**< Stratified delete-one-PSU jackknife. */
} datamunge_stats_ReplicateMethod;

/** @brief Options for datamunge_stats_make_replicate_design() (C++ defaults: JKn, 0.5, false). */
typedef struct datamunge_stats_ReplicateOptions {
  datamunge_stats_ReplicateMethod method; /**< Construction method. */
  double fay_rho;                         /**< Fay factor in [0, 1) (Fay only). */
  bool mse;                               /**< Centre on the full-sample estimate. */
} datamunge_stats_ReplicateOptions;

/** @brief Replicate weights built by the library; release with datamunge_stats_ReplicateDesign_free(). */
typedef struct datamunge_stats_ReplicateDesign {
  double* weights;           /**< Full-sample weight per unit (units values). */
  size_t units;              /**< Number of units. */
  double* replicate_weights; /**< units x replicates, row-major. */
  size_t replicates;         /**< Number of replicates. */
  double scale;              /**< Overall multiplier c. */
  double* rscales;           /**< Per-replicate multipliers, or NULL (all 1). */
  size_t rscale_count;       /**< 0 or replicates. */
  bool mse;                  /**< Centre on the full-sample estimate. */
  double confidence;         /**< Coverage of the normal intervals. */
} datamunge_stats_ReplicateDesign;

/** @brief Releases the arrays of @p design (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_ReplicateDesign_free(datamunge_stats_ReplicateDesign* design);

/** @brief A replicate design to estimate from (borrowed arrays, e.g. published replicate weights). */
typedef struct datamunge_stats_ReplicateDesignView {
  const double* weights;               /**< Full-sample weight per unit. */
  size_t units;                        /**< Number of units. */
  datamunge_cmat_f64 replicate_weights; /**< Units by replicates. */
  double scale;                        /**< Overall multiplier c. */
  const double* rscales;               /**< Per-replicate multipliers, or NULL (all 1). */
  size_t rscale_count;                 /**< 0 or the number of replicates. */
  bool mse;                            /**< Centre on the full-sample estimate. */
  double confidence;                   /**< Coverage of the normal intervals. */
} datamunge_stats_ReplicateDesignView;

/** @brief Builds BRR (Hadamard-balanced), Fay or jackknife replicate weights.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("survey: ..." or "make_replicate_design: ...")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_make_replicate_design(const datamunge_stats_SurveyDesign* design,
                                                                       const datamunge_stats_ReplicateOptions* options,
                                                                       datamunge_stats_ReplicateDesign* out);

/** @brief Replicate-weight total.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("survey: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_replicate_total(const datamunge_stats_ReplicateDesignView* design,
                                                                 const double* y, size_t y_size, const bool* domain,
                                                                 size_t domain_size,
                                                                 datamunge_stats_SurveyEstimate* out);

/** @brief Replicate-weight (Hajek) mean.  @return As datamunge_stats_replicate_total(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_replicate_mean(const datamunge_stats_ReplicateDesignView* design,
                                                                const double* y, size_t y_size, const bool* domain,
                                                                size_t domain_size,
                                                                datamunge_stats_SurveyEstimate* out);

/** @brief Replicate-weight ratio of totals.  @return As datamunge_stats_replicate_total(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_replicate_ratio(const datamunge_stats_ReplicateDesignView* design,
                                                                 const double* numerator, size_t numerator_size,
                                                                 const double* denominator, size_t denominator_size,
                                                                 const bool* domain, size_t domain_size,
                                                                 datamunge_stats_SurveyEstimate* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVEY_H */
