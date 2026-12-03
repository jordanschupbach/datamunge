/** @file lamport_clock.h
 *  @brief Lamport logical clock with atomic checked local, send and receive updates.
 *
 *  C++: datamunge/algorithms/lamport_clock.hpp wraps this API (datamunge::algorithms::LamportClock).
 *
 *  Reference: L. Lamport (1978), Time, clocks, and the ordering of events in a distributed system,
 *  CACM 21(7), 558-565.
 */
#ifndef DATAMUNGE_ALGORITHMS_LAMPORT_CLOCK_H
#define DATAMUNGE_ALGORITHMS_LAMPORT_CLOCK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Update kind. */
typedef enum datamunge_algorithms_LamportEventKind {
  DATAMUNGE_ALGORITHMS_LAMPORT_LOCAL = 0,  /**< Local event increment. */
  DATAMUNGE_ALGORITHMS_LAMPORT_SEND = 1,   /**< Send increment (after is the stamp to attach). */
  DATAMUNGE_ALGORITHMS_LAMPORT_RECEIVE = 2 /**< max(local, message) + 1. */
} datamunge_algorithms_LamportEventKind;

/** @brief One update. */
typedef struct datamunge_algorithms_LamportEvent {
  datamunge_algorithms_LamportEventKind kind; /**< Kind. */
  int64_t before;                             /**< Clock before. */
  int64_t message_time;                       /**< Incoming stamp (zero for Local/Send). */
  int64_t after;                              /**< Clock after. */
} datamunge_algorithms_LamportEvent;

/** @brief Clock (plain value; zero-initialize to start at time 0). */
typedef struct datamunge_algorithms_LamportClock {
  int64_t time; /**< Local logical time in [0, INT64_MAX]. */
} datamunge_algorithms_LamportClock;

/** @brief Applies one update; the clock changes only on success.
 *  @param self The clock.
 *  @param kind Update kind.
 *  @param message_time Incoming stamp for Receive (ignored otherwise; pass 0).
 *  @param event Receives the update (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Lamport negative message stamp"); DATAMUNGE_OVERFLOW
 *          ("Lamport timestamp overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_LamportClock_step(datamunge_algorithms_LamportClock* self,
                                                                        datamunge_algorithms_LamportEventKind kind,
                                                                        int64_t message_time,
                                                                        datamunge_algorithms_LamportEvent* event);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LAMPORT_CLOCK_H */
