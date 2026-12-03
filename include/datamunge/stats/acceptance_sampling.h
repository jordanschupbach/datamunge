/** @file acceptance_sampling.h
 *  @brief Attribute acceptance sampling: OC values, plan search, rectifying inspection and
 *         double sampling plans.
 *
 *  C++: datamunge/stats/acceptance_sampling.hpp wraps this API.
 *
 *  Reference: D. C. Montgomery, Introduction to Statistical Quality Control, ch. 15.
 */
#ifndef DATAMUNGE_STATS_ACCEPTANCE_SAMPLING_H
#define DATAMUNGE_STATS_ACCEPTANCE_SAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distribution of the nonconforming count in a sample. */
typedef enum datamunge_stats_SamplingModel {
  DATAMUNGE_STATS_SAMPLING_BINOMIAL = 0,       /**< Large lots: Binomial(n, p). */
  DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC = 1, /**< Finite lot N with round(pN) nonconforming items. */
  DATAMUNGE_STATS_SAMPLING_POISSON = 2         /**< Defects per unit: Poisson(np). */
} datamunge_stats_SamplingModel;

/** @brief Single sampling plan: inspect n, accept when at most c are nonconforming. */
typedef struct datamunge_stats_AttributePlan {
  size_t n; /**< Sample size. */
  size_t c; /**< Acceptance number. */
} datamunge_stats_AttributePlan;

/** @brief Model choice, lot size and search limit (C++ defaults: binomial, 0, 1000000). */
typedef struct datamunge_stats_SamplingOptions {
  datamunge_stats_SamplingModel model; /**< Distribution. */
  size_t lot_size;                     /**< Lot size N (required for hypergeometric). */
  size_t max_sample;                   /**< Search limit for the plan search. */
} datamunge_stats_SamplingOptions;

/** @brief Acceptance probability, average outgoing quality and average total inspection. */
typedef struct datamunge_stats_RectifyingPerformance {
  double acceptance; /**< P(accept). */
  double aoq;        /**< Average outgoing quality p Pa (N - n) / N. */
  double ati;        /**< Average total inspection n + (1 - Pa)(N - n). */
} datamunge_stats_RectifyingPerformance;

/** @brief Average outgoing quality limit and the incoming quality where it occurs. */
typedef struct datamunge_stats_Aoql {
  double aoql;    /**< Maximum of AOQ(p). */
  double quality; /**< Incoming quality at the maximum. */
} datamunge_stats_Aoql;

/** @brief Double sampling plan. */
typedef struct datamunge_stats_DoublePlan {
  size_t n1; /**< First sample size. */
  size_t c1; /**< First acceptance number. */
  size_t r1; /**< First rejection number. */
  size_t n2; /**< Second sample size. */
  size_t c2; /**< Acceptance number for the combined count. */
} datamunge_stats_DoublePlan;

/** @brief Performance of a double sampling plan (aoq and ati are NaN without a lot size). */
typedef struct datamunge_stats_DoublePerformance {
  double acceptance;    /**< P(accept) overall. */
  double accept_first;  /**< P(accept on the first sample). */
  double second_sample; /**< P(the second sample is taken). */
  double asn;           /**< Average sample number. */
  double aoq;           /**< Average outgoing quality with rectification. */
  double ati;           /**< Average total inspection with rectification. */
} datamunge_stats_DoublePerformance;

/** @brief The C++ default options (binomial model, no lot size, max_sample 1000000). */
DATAMUNGE_C_API datamunge_stats_SamplingOptions datamunge_stats_sampling_options_default(void);

/** @brief Probability that a lot of quality @p p is accepted by @p plan.
 *  @param plan The plan (n > 0).  @param p Fraction nonconforming (defects per unit for Poisson).
 *  @param options Model and lot size.  @param out Receives the probability.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (n zero, quality out of range, lot smaller than n). */
DATAMUNGE_C_API datamunge_status datamunge_stats_acceptance_probability(datamunge_stats_AttributePlan plan, double p,
                                                                        const datamunge_stats_SamplingOptions* options,
                                                                        double* out);

/** @brief Smallest plan meeting both producer's (AQL) and consumer's (RQL) risks.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (bad qualities or risks, missing lot size,
 *          no plan within the limit). */
DATAMUNGE_C_API datamunge_status datamunge_stats_find_attribute_plan(double aql, double producer_risk, double rql,
                                                                     double consumer_risk,
                                                                     const datamunge_stats_SamplingOptions* options,
                                                                     datamunge_stats_AttributePlan* out);

/** @brief Rectifying-inspection performance at quality @p p for a lot of @p lot_size.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rectifying_performance(datamunge_stats_AttributePlan plan, double p,
                                                                        size_t lot_size,
                                                                        datamunge_stats_SamplingOptions options,
                                                                        datamunge_stats_RectifyingPerformance* out);

/** @brief Maximum average outgoing quality over the incoming quality.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_average_outgoing_quality_limit(datamunge_stats_AttributePlan plan,
                                                                                size_t lot_size,
                                                                                datamunge_stats_SamplingOptions options,
                                                                                datamunge_stats_Aoql* out);

/** @brief Acceptance, average sample number and rectification measures of a double plan.
 *  @param lot_size Lot size, or 0 for none (aoq and ati are then NaN).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_double_plan_performance(datamunge_stats_DoublePlan plan, double p,
                                                                         size_t lot_size,
                                                                         const datamunge_stats_SamplingOptions* options,
                                                                         datamunge_stats_DoublePerformance* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ACCEPTANCE_SAMPLING_H */
