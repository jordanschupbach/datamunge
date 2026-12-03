/** @file entropy.h
 *  @brief Private portability layer: operating-system randomness (std::random_device).
 *
 *  Library-internal (not installed).
 */
#ifndef DATAMUNGE_BASE_PLATFORM_ENTROPY_H
#define DATAMUNGE_BASE_PLATFORM_ENTROPY_H

#include <stdint.h>

/** @brief 64 bits from the operating system's random source (/dev/urandom, RtlGenRandom);
 *  falls back to mixing the clocks and an address if that source is unavailable. */
uint64_t datamunge_entropy64(void);

#endif /* DATAMUNGE_BASE_PLATFORM_ENTROPY_H */
