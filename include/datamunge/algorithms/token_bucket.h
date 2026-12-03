/** @file token_bucket.h
 *  @brief Token-bucket rate limiter with lazy refill: tokens accrue at @c rate per time unit up
 *         to @c capacity, each request consumes its cost when enough tokens are available, and
 *         every operation reports the refill and consumption it performed.
 *
 *  C++: datamunge/algorithms/token_bucket.hpp wraps this API (datamunge::algorithms::TokenBucket).
 *
 *  Reference: J. Turner (1986), New Directions in Communications (or Which Way to the
 *  Information Age?), IEEE Commun. Mag. 24(10).
 */
#ifndef DATAMUNGE_ALGORITHMS_TOKEN_BUCKET_H
#define DATAMUNGE_ALGORITHMS_TOKEN_BUCKET_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief One refill (and optional consumption). */
typedef struct datamunge_algorithms_TokenBucketStep {
  double time;          /**< Supplied time. */
  double previous_time; /**< Stored time before the operation. */
  double before;        /**< Stored tokens before the refill. */
  double refilled;      /**< Tokens added (after saturation). */
  double available;     /**< Tokens after the refill. */
  double cost;          /**< Requested cost (0 for peek). */
  bool consumed;        /**< The cost was available and consumed. */
  double after;         /**< Stored tokens after the operation. */
} datamunge_algorithms_TokenBucketStep;

/** @brief Bucket state (plain value; copy freely). Starts full at time 0. */
typedef struct datamunge_algorithms_TokenBucket {
  double capacity; /**< Finite nonnegative capacity. */
  double rate;     /**< Finite nonnegative refill rate. */
  double tokens;   /**< Stored tokens in [0, capacity]. */
  double last;     /**< Most recent supplied time. */
} datamunge_algorithms_TokenBucket;

/** @brief Initializes a full bucket at time 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("token bucket finite nonnegative configuration"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_TokenBucket_init(datamunge_algorithms_TokenBucket* bucket,
                                                                       double capacity, double rate);

/** @brief Refills to time @p now, then consumes @p cost when that many tokens are stored.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("token bucket finite nonnegative cost",
 *          "token bucket monotone finite time"); the bucket is unchanged on failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_TokenBucket_consume(datamunge_algorithms_TokenBucket* bucket,
                                                                          double now, double cost,
                                                                          datamunge_algorithms_TokenBucketStep* out);

/** @brief Refills to time @p now without consuming.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("token bucket monotone finite time"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_TokenBucket_peek(datamunge_algorithms_TokenBucket* bucket,
                                                                       double now,
                                                                       datamunge_algorithms_TokenBucketStep* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TOKEN_BUCKET_H */
