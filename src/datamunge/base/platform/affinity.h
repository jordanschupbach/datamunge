/** @file affinity.h
 *  @brief Linux cache-domain affinity for the native worker pool. */
#ifndef DATAMUNGE_BASE_PLATFORM_AFFINITY_H
#define DATAMUNGE_BASE_PLATFORM_AFFINITY_H

/** @brief Optional bindings for the caller and the persistent workers. */
typedef struct datamunge_affinity datamunge_affinity;

/** @brief Discover the number of physical cores, or zero if unavailable. */
int datamunge_physical_cores(void);

/** @brief Discover a binding with the caller's cache domain first.
 *  @param participants Caller plus workers.
 *  @return Owned binding, or null when disabled, unavailable or all CPUs share a domain. */
datamunge_affinity* datamunge_affinity_create(int participants);

/** @brief Release a binding, accepting null. */
void datamunge_affinity_free(datamunge_affinity* binding);

/** @brief Bind the current worker with the given one-based participant index. */
void datamunge_affinity_bind_worker(const datamunge_affinity* binding, int participant);

/** @brief Bind an unchanged caller affinity to the home cache domain. */
void datamunge_affinity_bind_caller(const datamunge_affinity* binding);

#endif
