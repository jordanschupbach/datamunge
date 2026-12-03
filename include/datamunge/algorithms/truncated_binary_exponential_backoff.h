/** @file truncated_binary_exponential_backoff.h
 *  @brief Truncated binary exponential backoff: capped contention windows and slot mapping.
 *
 *  Pure bounded arithmetic; no RNG, clock or shared state.
 *
 *  C++: datamunge/algorithms/truncated_binary_exponential_backoff.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_EXPONENTIAL_BACKOFF_H
#define DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_EXPONENTIAL_BACKOFF_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Contention window 2^min(collisions, 10).
 *  @param collisions Nonnegative collision count.  @param out Receives the window.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative collisions"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_contention_window(int collisions, int* out);

/** @brief Largest candidate slot, window - 1.
 *  @param collisions Nonnegative collision count.  @param out Receives the slot.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative collisions"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_backoff_slots(int collisions, int* out);

/** @brief Whether the 16-collision abandonment policy applies.
 *  @param collisions Nonnegative collision count.  @param out Receives 1 at 16 or more, else 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative collisions"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_backoff_give_up(int collisions, int* out);

/** @brief Maps a caller fraction u in [0, 1) to the slot floor(u * window).
 *  @param collisions Nonnegative collision count.  @param u Fraction.  @param out Receives the slot.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative collisions", "u outside [0,1)"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_backoff_slot(int collisions, double u, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_EXPONENTIAL_BACKOFF_H */
