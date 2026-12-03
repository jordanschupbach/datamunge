/** @file karn.h
 *  @brief Educational Karn/Jacobson RTO estimator with atomic checked ACK and timeout transitions.
 *
 *  C++: datamunge/algorithms/karn.hpp wraps this API (datamunge::algorithms::KarnEstimator).
 *
 *  Reference: P. Karn and C. Partridge (1987), Improving round-trip time estimates in reliable
 *  transport protocols, SIGCOMM; V. Paxson et al. (2011), RFC 6298.
 */
#ifndef DATAMUNGE_ALGORITHMS_KARN_H
#define DATAMUNGE_ALGORITHMS_KARN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Complete estimator state. */
typedef struct datamunge_algorithms_KarnState {
  double srtt;      /**< Smoothed RTT seconds (zero before initialization). */
  double rttvar;    /**< Smoothed deviation seconds. */
  double rto;       /**< Timeout seconds. */
  bool initialized; /**< Whether a clean sample has initialized the smoother. */
} datamunge_algorithms_KarnState;

/** @brief Branch taken by one event. */
typedef enum datamunge_algorithms_KarnAction {
  DATAMUNGE_ALGORITHMS_KARN_IGNORED_ACK = 0,  /**< Retransmitted ACK ignored. */
  DATAMUNGE_ALGORITHMS_KARN_FIRST_SAMPLE = 1, /**< First clean RTT initializes the smoother. */
  DATAMUNGE_ALGORITHMS_KARN_CLEAN_SAMPLE = 2, /**< Later clean RTT update. */
  DATAMUNGE_ALGORITHMS_KARN_TIMEOUT = 3       /**< RTO doubling. */
} datamunge_algorithms_KarnAction;

/** @brief One transition. */
typedef struct datamunge_algorithms_KarnEvent {
  datamunge_algorithms_KarnAction action; /**< Branch. */
  double sample;                          /**< RTT sample (ignored for retransmitted ACKs). */
  datamunge_algorithms_KarnState before;  /**< State before. */
  datamunge_algorithms_KarnState after;   /**< Committed state after. */
} datamunge_algorithms_KarnEvent;

/** @brief Estimator (plain value). */
typedef struct datamunge_algorithms_KarnEstimator {
  datamunge_algorithms_KarnState state; /**< Current state. */
} datamunge_algorithms_KarnEstimator;

/** @brief Initializes an estimator with RTO @p initial_rto and no samples.
 *  @param self The estimator.
 *  @param initial_rto Positive finite initial timeout (C++ default 1).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Karn positive finite initial RTO"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_KarnEstimator_init(datamunge_algorithms_KarnEstimator* self,
                                                                         double initial_rto);

/** @brief Processes one ACK; the state changes only on success.
 *  @param self The estimator.
 *  @param rtt_sample RTT seconds (finite, nonnegative unless retransmitted).
 *  @param was_retransmitted Whether the segment was retransmitted (Karn: ignore the sample).
 *  @param event Receives the transition (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Karn clean sample"); DATAMUNGE_OVERFLOW
 *          ("Karn estimate overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_KarnEstimator_ack(datamunge_algorithms_KarnEstimator* self,
                                                                        double rtt_sample, bool was_retransmitted,
                                                                        datamunge_algorithms_KarnEvent* event);

/** @brief Doubles the RTO; the state changes only on success.
 *  @param self The estimator.
 *  @param event Receives the transition (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("Karn timeout overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_KarnEstimator_timeout(datamunge_algorithms_KarnEstimator* self,
                                                                            datamunge_algorithms_KarnEvent* event);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KARN_H */
