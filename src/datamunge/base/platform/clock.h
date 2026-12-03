/** @file clock.h
 *  @brief Private portability layer: clocks.
 *
 *  Library-internal (not installed).
 */
#ifndef DATAMUNGE_BASE_PLATFORM_CLOCK_H
#define DATAMUNGE_BASE_PLATFORM_CLOCK_H

#include <stdint.h>

/** @brief Monotonic time in nanoseconds since an unspecified start (for durations). */
uint64_t datamunge_clock_monotonic_ns(void);

/** @brief Wall-clock time in nanoseconds since the Unix epoch (for seeds and timestamps). */
uint64_t datamunge_clock_wall_ns(void);

#endif /* DATAMUNGE_BASE_PLATFORM_CLOCK_H */
