/** @file leaky_bucket.h
 *  @brief Lazy leaky-bucket meter with atomic checked transitions and event capture.
 *
 *  C++: datamunge/algorithms/leaky_bucket.hpp wraps this API (datamunge::algorithms::LeakyBucket,
 *  leaky_bucket_trace).
 *
 *  Reference: J. S. Turner (1986), New directions in communications (or which way to the
 *  information age?), IEEE Communications Magazine 24(10), 8-15.
 */
#ifndef DATAMUNGE_ALGORITHMS_LEAKY_BUCKET_H
#define DATAMUNGE_ALGORITHMS_LEAKY_BUCKET_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One proposed arrival. */
typedef struct datamunge_algorithms_LeakyBucketArrival {
  double time;   /**< Finite nonnegative nondecreasing timestamp. */
  double amount; /**< Finite nonnegative amount (C++ default 1). */
} datamunge_algorithms_LeakyBucketArrival;

/** @brief One admission decision. */
typedef struct datamunge_algorithms_LeakyBucketEvent {
  double time;          /**< Timestamp. */
  double amount;        /**< Proposed amount. */
  double previous_time; /**< Prior committed timestamp. */
  double before;        /**< Stored level before the leak. */
  double leaked_level;  /**< Level after the leak. */
  double after;         /**< Committed level. */
  bool accepted;        /**< Whether the amount fit. */
  bool widened;         /**< Whether the leak used the long double fallback. */
} datamunge_algorithms_LeakyBucketEvent;

/** @brief Meter state (plain value). */
typedef struct datamunge_algorithms_LeakyBucket {
  double capacity;  /**< Positive finite maximum level. */
  double leak_rate; /**< Nonnegative finite drain rate. */
  double level;     /**< Committed level. */
  double last;      /**< Committed timestamp. */
} datamunge_algorithms_LeakyBucket;

/** @brief Complete run. Release with datamunge_algorithms_LeakyBucketTrace_free(). */
typedef struct datamunge_algorithms_LeakyBucketTrace {
  double capacity;                               /**< Capacity. */
  double rate;                                   /**< Leak rate. */
  datamunge_algorithms_LeakyBucketEvent* events; /**< Events in caller order. */
  size_t event_count;                            /**< Number of events. */
  size_t accepted;                               /**< Accepted events. */
  size_t rejected;                               /**< Rejected events. */
  size_t captured_entries;                       /**< Event records. */
} datamunge_algorithms_LeakyBucketTrace;

/** @brief Initializes an empty meter at time 0.
 *  @param self The meter.
 *  @param capacity Positive finite capacity.
 *  @param leak_rate Nonnegative finite rate.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("leaky bucket capacity/rate"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_LeakyBucket_init(datamunge_algorithms_LeakyBucket* self,
                                                                       double capacity, double leak_rate);

/** @brief Level after leaking from the committed time to @p now (no state change).
 *  @param self The meter.
 *  @param now Timestamp, at least self->last.
 *  @param widened Set to true when the long double fallback was needed (else untouched).
 *  @return max(0, level - (now - last) rate). */
DATAMUNGE_C_API double datamunge_algorithms_LeakyBucket_leak_value(const datamunge_algorithms_LeakyBucket* self,
                                                                   double now, bool* widened);

/** @brief Leaks to @p now and admits @p amount if it fits.
 *  @param self The meter.
 *  @param now Finite timestamp, at least self->last.
 *  @param amount Finite nonnegative amount.
 *  @param event Receives the decision (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("leaky bucket requires ordered finite nonnegative events"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_LeakyBucket_add(datamunge_algorithms_LeakyBucket* self,
                                                                      double now, double amount,
                                                                      datamunge_algorithms_LeakyBucketEvent* event);

/** @brief Leaks to @p now and commits that time.
 *  @param self The meter.
 *  @param now Finite timestamp, at least self->last.
 *  @param out Receives the level.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_LeakyBucket_level(datamunge_algorithms_LeakyBucket* self,
                                                                        double now, double* out);

/** @brief Runs a fresh meter over @p arrivals (all validated first).
 *  @param capacity Positive finite capacity.
 *  @param rate Nonnegative finite rate.
 *  @param arrivals Arrivals in time order.
 *  @param count Number of arrivals.
 *  @param max_entries Event ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("leaky bucket complete capture quota");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_leaky_bucket_trace(
    double capacity, double rate, const datamunge_algorithms_LeakyBucketArrival* arrivals, size_t count,
    size_t max_entries, datamunge_algorithms_LeakyBucketTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LeakyBucketTrace_free(datamunge_algorithms_LeakyBucketTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LEAKY_BUCKET_H */
