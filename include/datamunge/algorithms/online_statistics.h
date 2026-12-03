/** @file online_statistics.h
 *  @brief Welford running moments (with checked long double fallbacks), Chan merges, running
 *  covariance, observed update traces and an offset cancellation study.
 *
 *  C++: datamunge/algorithms/online_statistics.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_ONLINE_STATISTICS_H
#define DATAMUNGE_ALGORITHMS_ONLINE_STATISTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Running count, mean and M2 (zero-initialise for the empty state). */
typedef struct datamunge_algorithms_OnlineVariance {
  size_t count; /**< Accepted observations. */
  double mean;  /**< Running mean (0 when empty). */
  double m2;    /**< Sum of centered squared deviations (0 when empty). */
} datamunge_algorithms_OnlineVariance;

/** @brief One observed update. */
typedef struct datamunge_algorithms_OnlineVarianceUpdate {
  datamunge_algorithms_OnlineVariance before; /**< State before. */
  double input;                               /**< Accepted observation. */
  long double delta;                          /**< x - old mean (selected route). */
  long double delta_after;                    /**< x - new mean (selected route). */
  long double increment;                      /**< delta * delta_after. */
  datamunge_algorithms_OnlineVariance after;  /**< Committed state. */
  bool widened;                               /**< The long double fallback was used. */
} datamunge_algorithms_OnlineVarianceUpdate;

/** @brief One observed merge. */
typedef struct datamunge_algorithms_OnlineVarianceMerge {
  datamunge_algorithms_OnlineVariance left;  /**< Destination before. */
  datamunge_algorithms_OnlineVariance right; /**< Source snapshot. */
  datamunge_algorithms_OnlineVariance after; /**< Committed combined state. */
  long double delta;                         /**< right.mean - left.mean (0 for an empty side). */
  long double correction;                    /**< Between-group M2 term (0 for an empty side). */
  bool widened;                              /**< The long double fallback was used. */
} datamunge_algorithms_OnlineVarianceMerge;

/** @brief Running paired moments (zero-initialise for the empty state). */
typedef struct datamunge_algorithms_OnlineCovariance {
  size_t count;                            /**< Accepted pairs. */
  double mean_x;                           /**< First-coordinate mean. */
  double mean_y;                           /**< Second-coordinate mean. */
  double c;                                /**< Centered cross-product sum. */
  datamunge_algorithms_OnlineVariance vx;  /**< First-coordinate moments. */
  datamunge_algorithms_OnlineVariance vy;  /**< Second-coordinate moments. */
} datamunge_algorithms_OnlineCovariance;

/** @brief Every update of one accumulation. Release with datamunge_algorithms_OnlineVarianceTrace_free(). */
typedef struct datamunge_algorithms_OnlineVarianceTrace {
  datamunge_algorithms_OnlineVariance initial;       /**< Empty initial state. */
  datamunge_algorithms_OnlineVarianceUpdate* updates; /**< One per observation. */
  size_t updates_size;                               /**< Number of updates. */
  datamunge_algorithms_OnlineVariance final_state;   /**< Final state. */
  size_t captured_records;                           /**< 2 + N record units. */
} datamunge_algorithms_OnlineVarianceTrace;

/** @brief One row of the offset cancellation study. */
typedef struct datamunge_algorithms_VarianceOffsetRow {
  int exponent;                       /**< Offset exponent. */
  double offset;                      /**< pow(10, exponent). */
  size_t count;                       /**< Observations. */
  size_t distinct_values;             /**< Distinct shifted values. */
  double two_pass;                    /**< Double two-pass sample variance. */
  double naive;                       /**< Sum-of-squares sample variance (may be negative). */
  double welford;                     /**< Streaming sample variance. */
  long double wide_reference;         /**< Origin-centered long double two-pass sample variance. */
  double naive_relative_error;        /**< |naive - two_pass| / two_pass, or 0. */
  double welford_relative_error;      /**< |welford - two_pass| / two_pass, or 0. */
  double welford_wide_relative_error; /**< |welford - wide| / wide, or 0. */
  bool double_reference_spread;       /**< two_pass > 0. */
  bool wide_reference_spread;         /**< wide_reference > 0. */
} datamunge_algorithms_VarianceOffsetRow;

/** @brief Adds one observation.
 *  @param v The accumulator (unchanged on error).  @param x Finite observation.
 *  @param update Receives the observed update (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_OnlineVariance_add(datamunge_algorithms_OnlineVariance* v, double x,
                                                                         datamunge_algorithms_OnlineVarianceUpdate* update);
/** @brief Population variance (0 when empty).  @param v The accumulator.  @return M2 / n. */
DATAMUNGE_C_API double datamunge_algorithms_OnlineVariance_variance(const datamunge_algorithms_OnlineVariance* v);
/** @brief Sample variance (0 below two observations).  @param v The accumulator.  @return M2 / (n - 1). */
DATAMUNGE_C_API double datamunge_algorithms_OnlineVariance_sample_variance(const datamunge_algorithms_OnlineVariance* v);
/** @brief Square root of the sample variance.  @param v The accumulator.  @return The deviation. */
DATAMUNGE_C_API double datamunge_algorithms_OnlineVariance_sample_stddev(const datamunge_algorithms_OnlineVariance* v);
/** @brief Merges @p other into @p v (self-merge allowed).
 *  @param v Destination (unchanged on error).  @param other Source.  @param merge Receives the observed merge (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_OnlineVariance_merge(datamunge_algorithms_OnlineVariance* v,
                                                                           const datamunge_algorithms_OnlineVariance* other,
                                                                           datamunge_algorithms_OnlineVarianceMerge* merge);

/** @brief Adds one finite pair.
 *  @param c The accumulator (unchanged on error).  @param x First value.  @param y Second value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_OnlineCovariance_add(datamunge_algorithms_OnlineCovariance* c, double x,
                                                                           double y);
/** @brief Population covariance.  @param c The accumulator.  @return C / n (0 when empty). */
DATAMUNGE_C_API double datamunge_algorithms_OnlineCovariance_covariance(const datamunge_algorithms_OnlineCovariance* c);
/** @brief Sample covariance.  @param c The accumulator.  @return C / (n - 1) (0 below two pairs). */
DATAMUNGE_C_API double datamunge_algorithms_OnlineCovariance_sample_covariance(const datamunge_algorithms_OnlineCovariance* c);
/** @brief Pearson correlation (0 when either marginal M2 is zero).  @param c The accumulator.  @return The correlation. */
DATAMUNGE_C_API double datamunge_algorithms_OnlineCovariance_correlation(const datamunge_algorithms_OnlineCovariance* c);

/** @brief Accumulates @p values recording every update.
 *  @param values Finite observations.  @param n Count.  @param max_records Cap on 2 + n (zero disables).
 *  @param out Receives the trace; release with datamunge_algorithms_OnlineVarianceTrace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_online_variance_trace(const double* values, size_t n, size_t max_records,
                                                                            datamunge_algorithms_OnlineVarianceTrace* out);
/** @brief Releases a trace (NULL is accepted).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_OnlineVarianceTrace_free(datamunge_algorithms_OnlineVarianceTrace* trace);

/** @brief Demo data from a std::mt19937_64-compatible engine seeded 1 and the library normal sampler:
 *  10000 base draws, then 5000 (x, y = 3x + 0.5 z) pairs.
 *  @param base Receives 10000 values.  @param x Receives 5000 values.  @param y Receives 5000 values.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_online_variance_demo_data(double base[10000], double x[5000],
                                                                                double y[5000]);

/** @brief Compares two-pass, naive and Welford variances of base + 10^e for each exponent.
 *  @param base At least two finite observations.  @param n Count.  @param exponents Offsets.  @param m Count.
 *  @param max_values Cap on m * n (zero disables).  @param rows Receives m rows.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_online_variance_offset_study(const double* base, size_t n,
                                                                                   const int* exponents, size_t m,
                                                                                   size_t max_values,
                                                                                   datamunge_algorithms_VarianceOffsetRow* rows);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ONLINE_STATISTICS_H */
