/** @file atomic.h
 *  @brief Private portability layer: C11 atomics.
 *
 *  Library-internal (not installed). MSVC supports <stdatomic.h> from Visual Studio 2022 17.5
 *  with /experimental:c11atomics, which the build adds for C sources.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_ATOMIC_H
#define DATAMUNGE_BASE_PLATFORM_ATOMIC_H

#include <stdatomic.h>

#endif /* DATAMUNGE_BASE_PLATFORM_ATOMIC_H */
