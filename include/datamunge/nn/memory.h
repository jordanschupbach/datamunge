/** @file memory.h
 *  @brief Process-wide counters for live tensor storage and allocation history.
 *
 *  All operations use relaxed atomics. When other threads allocate or free
 *  storage, separate counter readings can observe different points in time.
 *  The C++ API for these counters is declared in memory.hpp. */
#ifndef DATAMUNGE_NN_MEMORY_H
#define DATAMUNGE_NN_MEMORY_H

#include <datamunge/base/status.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Read the logical bytes held by live tensor buffers.
 *  @return Live byte count, excluding allocator overhead.
 *  @see datamunge_nn_note_storage_alloc() */
DATAMUNGE_C_API int64_t datamunge_nn_live_memory_bytes(void);

/** @brief Read the high-water mark of live bytes since the last reset.
 *  @return Peak logical byte count.
 *  @see datamunge_nn_reset_peak_memory() */
DATAMUNGE_C_API int64_t datamunge_nn_peak_memory_bytes(void);

/** @brief Restart the process-wide high-water mark at the current live byte count.
 *  @par Example
 *  @code
 *  datamunge_nn_reset_peak_memory();
 *  int64_t baseline = datamunge_nn_live_memory_bytes();
 *  // Read datamunge_nn_peak_memory_bytes() - baseline after the measured work.
 *  @endcode */
DATAMUNGE_C_API void datamunge_nn_reset_peak_memory(void);

/** @brief Read cumulative logical bytes allocated by tensor storage.
 *  @return Allocated byte count, including storage that has been freed. */
DATAMUNGE_C_API int64_t datamunge_nn_total_allocated_bytes(void);

/** @brief Read the number of live tensor buffers, including empty buffers.
 *  @return Live buffer count. */
DATAMUNGE_C_API int64_t datamunge_nn_live_storage_count(void);

/** @brief Account for a new buffer and raise the peak as needed.
 *  @param nbytes Nonnegative logical byte size, excluding allocator overhead.
 *  @par Example
 *  @code
 *  datamunge_nn_note_storage_alloc(64);
 *  // Storage retains its 64 logical bytes until its matching release.
 *  datamunge_nn_note_storage_free(64);
 *  @endcode
 *  @see datamunge_nn_note_storage_free() */
DATAMUNGE_C_API void datamunge_nn_note_storage_alloc(int64_t nbytes);

/** @brief Remove a buffer's bytes and live count.
 *  @param nbytes Logical byte size used to account for this buffer at allocation.
 *  @see datamunge_nn_note_storage_alloc() */
DATAMUNGE_C_API void datamunge_nn_note_storage_free(int64_t nbytes);

DATAMUNGE_C_END
#endif
