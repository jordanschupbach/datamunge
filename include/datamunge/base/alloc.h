/** @file alloc.h
 *  @brief Memory the library hands to callers, and an optional allocator hook for embedders.
 *
 *  Anything the C API returns as an owned pointer (strings, variable-size arrays) is allocated
 *  with these functions and must be released with datamunge_free(). Opaque objects have their
 *  own `..._free` functions instead.
 */
#ifndef DATAMUNGE_BASE_ALLOC_H
#define DATAMUNGE_BASE_ALLOC_H

#include <stddef.h>

#include "export.h"

DATAMUNGE_C_BEGIN

/** @brief A replacement allocator (all three functions are required). */
typedef struct datamunge_allocator {
  void* (*allocate)(size_t size, void* userdata);                 /**< Like malloc. */
  void* (*reallocate)(void* pointer, size_t size, void* userdata); /**< Like realloc. */
  void (*release)(void* pointer, void* userdata);                  /**< Like free; never given NULL. */
  void* userdata;                                                  /**< Passed to each function. */
} datamunge_allocator;

/** @brief Installs @p allocator for all later allocations, or restores malloc/free when NULL.
 *
 *  Call it before any other library function: memory must be released by the allocator that
 *  made it. Not thread-safe with concurrent library calls.
 *  @param allocator The allocator to copy, or NULL. */
DATAMUNGE_C_API void datamunge_set_allocator(const datamunge_allocator* allocator);

/** @brief Allocates @p size bytes (at least 1).
 *  @param size Bytes to allocate.
 *  @return The memory, or NULL when allocation fails. */
DATAMUNGE_C_API void* datamunge_alloc(size_t size);

/** @brief Allocates @p count elements of @p size bytes, zero-filled, checking for overflow.
 *  @param count Number of elements.
 *  @param size Bytes per element.
 *  @return The memory, or NULL when allocation fails or count * size overflows. */
DATAMUNGE_C_API void* datamunge_calloc(size_t count, size_t size);

/** @brief Resizes a block from datamunge_alloc/datamunge_calloc (NULL acts as datamunge_alloc).
 *  @param pointer The block, or NULL.
 *  @param size New size in bytes.
 *  @return The resized block, or NULL on failure (the old block is then unchanged). */
DATAMUNGE_C_API void* datamunge_realloc(void* pointer, size_t size);

/** @brief Releases memory returned by the library; NULL is ignored.
 *  @param pointer The block to release. */
DATAMUNGE_C_API void datamunge_free(void* pointer);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BASE_ALLOC_H */
