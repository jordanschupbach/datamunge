/** @file clock.h
 *  @brief Bounded fixed-step time accumulation independent of windows and rendering.
 *
 *  The library owns no window, process main loop or wall clock: callers run the returned
 *  ticks in their own application loop. A clock is a plain value struct, single-writer.
 *
 *  C++: datamunge/game/clock.hpp (datamunge::game::FixedClock, TickBatch) wraps this API.
 */
#ifndef DATAMUNGE_GAME_CLOCK_H
#define DATAMUNGE_GAME_CLOCK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result of accumulating one render-frame duration into fixed simulation ticks. */
typedef struct datamunge_game_TickBatch {
  size_t steps;           /**< Fixed updates to execute, bounded by the clock's capacity. */
  double alpha;           /**< Fraction of one tick left for presentation interpolation, in [0,1). */
  double dropped_seconds; /**< Incoming duration discarded to prevent an unbounded catch-up loop. */
} datamunge_game_TickBatch;

/** @brief Fixed-step accumulator storing only the unconsumed fraction of a fixed tick. */
typedef struct datamunge_game_FixedClock {
  double step;      /**< Fixed tick duration in seconds. */
  size_t max_steps; /**< Positive catch-up bound per advance. */
  double remainder; /**< Unconsumed sub-tick seconds. */
} datamunge_game_FixedClock;

/** @brief Initializes an empty accumulator.
 *  @param clock Receives the clock (unchanged on failure).
 *  @param step Fixed seconds in [1e-6, 1] (the C++ default is 1/60).
 *  @param max_steps Maximum catch-up ticks per advance, in [1, 10000] (the C++ default is 8).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("invalid fixed clock configuration"). */
DATAMUNGE_C_API datamunge_status datamunge_game_FixedClock_init(datamunge_game_FixedClock* clock, double step,
                                                                size_t max_steps);

/** @brief Accumulates elapsed time and consumes complete fixed ticks.
 *  @param clock An initialized clock.
 *  @param elapsed Finite nonnegative seconds, bounded to step*max_steps before accumulation.
 *  @param out Receives the tick count, interpolation fraction and discarded incoming seconds.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("elapsed seconds must be finite and
 *          nonnegative"; the accumulator is then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_game_FixedClock_advance(datamunge_game_FixedClock* clock, double elapsed,
                                                                   datamunge_game_TickBatch* out);

/** @brief Clears pending fractional time without changing controls. */
DATAMUNGE_C_API void datamunge_game_FixedClock_reset(datamunge_game_FixedClock* clock);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GAME_CLOCK_H */
