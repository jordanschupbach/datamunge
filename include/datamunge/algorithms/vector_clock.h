/** @file vector_clock.h
 *  @brief Vector clocks over caller-owned arrays of nonnegative int counters.
 *
 *  C++: datamunge/algorithms/vector_clock.hpp wraps this API (VectorClock owns the array).
 *
 *  Reference: Fidge (1988); Mattern (1989), Virtual Time and Global States of Distributed Systems.
 */
#ifndef DATAMUNGE_ALGORITHMS_VECTOR_CLOCK_H
#define DATAMUNGE_ALGORITHMS_VECTOR_CLOCK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Largest supported process count. */
#define DATAMUNGE_ALGORITHMS_VECTOR_CLOCK_MAX_SIZE 1000000

/** @brief Checks a process count for a new clock.
 *  @param n Process count.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("clock size", n > 1000000). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vc_check_size(size_t n);

/** @brief Checks that no counter is negative.
 *  @param v Counters (may be NULL when @p n is 0).  @param n Count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative clock counter"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vc_validate(const int* v, size_t n);

/** @brief Increments the local counter of process @p pid.
 *  @param v Counters.  @param n Count.  @param pid Process.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative clock counter", "clock pid");
 *          DATAMUNGE_OVERFLOW ("clock overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vc_event(int* v, size_t n, size_t pid);

/** @brief Merges componentwise maxima of a message into @p v, then increments v[pid].
 *  @param v Receiver counters.  @param n Receiver count.  @param pid Receiving process.
 *  @param message Message counters.  @param message_n Message count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative clock counter", "clock shape/pid");
 *          DATAMUNGE_OVERFLOW ("clock overflow"); @p v is unchanged on error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vc_receive(int* v, size_t n, size_t pid, const int* message,
                                                                 size_t message_n);

/** @brief Strict causal order: a <= b componentwise with at least one strict inequality.
 *  @param a First stamp.  @param na Its count.  @param b Second stamp.  @param nb Its count.
 *  @param out Receives 1 or 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative clock counter", "clock shape"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vc_happens_before(const int* a, size_t na, const int* b, size_t nb,
                                                                        int* out);

/** @brief Distinct, incomparable stamps (equal stamps are not concurrent).
 *  @param a First stamp.  @param na Its count.  @param b Second stamp.  @param nb Its count.
 *  @param out Receives 1 or 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative clock counter", "clock shape"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vc_concurrent(const int* a, size_t na, const int* b, size_t nb,
                                                                    int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_VECTOR_CLOCK_H */
