/** @file pps_sampling.h
 *  @brief Probability-proportional-to-size sampling without replacement: inclusion
 *         probabilities, systematic, Sampford, Brewer and pivotal designs, and joint inclusion
 *         probabilities.
 *
 *  C++: datamunge/stats/pps_sampling.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_PPS_SAMPLING_H
#define DATAMUNGE_STATS_PPS_SAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Sampling design. */
typedef enum datamunge_stats_PpsMethod {
  DATAMUNGE_STATS_PPS_SYSTEMATIC = 0,            /**< Systematic along the list order. */
  DATAMUNGE_STATS_PPS_RANDOMIZED_SYSTEMATIC = 1, /**< Systematic after a random permutation. */
  DATAMUNGE_STATS_PPS_SAMPFORD = 2,              /**< Sampford's rejective method. */
  DATAMUNGE_STATS_PPS_BREWER = 3,                /**< Brewer's draw-by-draw method. */
  DATAMUNGE_STATS_PPS_PIVOTAL = 4                /**< Ordered pivotal method (Deville–Tillé). */
} datamunge_stats_PpsMethod;

/** @brief Inclusion probabilities pi_k = n x_k / sum x for a sample of @p n from @p count sizes,
 *         with units reaching 1 taken with certainty and the rest rescaled; writes @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("inclusion_probabilities: sizes must be finite
 *          and nonnegative", "inclusion_probabilities: need 0 < n <= number of positive sizes");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_inclusion_probabilities(const double* sizes, size_t count, size_t n,
                                                                        double* inclusion);

/** @brief Draws a sample with inclusion probabilities @p inclusion (summing to an integer) from
 *         @p source; writes the selected indices in increasing order to @p sample (capacity
 *         @p count) and their number to @p sample_size.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pps_sample: need at least one unit",
 *          "pps_sample: inclusion probabilities must lie in [0, 1]", "pps_sample: inclusion
 *          probabilities must sum to an integer", "pps_sample: unknown method");
 *          DATAMUNGE_RUNTIME_ERROR ("pps_sample: Sampford rejection did not accept a sample in 1e6
 *          attempts", "pps_sample: Brewer draw found no positive weight"); the source's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pps_sample(const double* inclusion, size_t count,
                                                           datamunge_stats_PpsMethod method,
                                                           datamunge_random_Source* source, size_t* sample,
                                                           size_t* sample_size);

/** @brief Joint inclusion probabilities of systematic sampling in list order (@p count x @p count,
 *         row-major, pi_k on the diagonal).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT as datamunge_stats_pps_sample() (prefix
 *          "systematic_joint_inclusion"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_systematic_joint_inclusion(const double* inclusion, size_t count,
                                                                           double* joint);

/** @brief Exact joint inclusion probabilities of Sampford's design (@p count x @p count, row-major).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT as datamunge_stats_pps_sample() (prefix
 *          "sampford_joint_inclusion"); DATAMUNGE_RUNTIME_ERROR ("sampford_joint_inclusion:
 *          elementary symmetric polynomials overflowed"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_sampford_joint_inclusion(const double* inclusion, size_t count,
                                                                         double* joint);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PPS_SAMPLING_H */
