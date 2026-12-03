/** @file threadsafe_vector.h
 *  @brief A dynamic array guarded by a reader-writer lock, and a block-parallel loop.
 *
 *  Every ThreadSafeVector function takes the lock itself (shared for reads, exclusive for
 *  writes), so one vector can be used from many threads. Elements are type-erased as in
 *  containers.h; reads copy elements out, so no reference escapes the lock.
 *
 *  `datamunge_dstruct_parallel_blocks(count, ncores, blocksize, body, context)` splits
 *  [0, count) into blocks of `blocksize` (at least 1) handed out to min(ncores, blocks) workers
 *  (at least 1; a single worker runs on the calling thread). The first failing body stops the
 *  remaining blocks and its status is returned.
 *
 *  C++: datamunge/dstruct/threadsafe_vector.hpp (ThreadSafeVector, apply).
 */
#ifndef DATAMUNGE_DSTRUCT_THREADSAFE_VECTOR_H
#define DATAMUNGE_DSTRUCT_THREADSAFE_VECTOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/dstruct/containers.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Lock-guarded dynamic array (opaque). */
typedef struct datamunge_dstruct_ThreadSafeVector datamunge_dstruct_ThreadSafeVector;

/** @brief Creates an empty vector.  @param type Element type.  @param out Receives the vector.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_create(const datamunge_dstruct_ElementType* type,
                                                                           datamunge_dstruct_ThreadSafeVector** out);
/** @brief Copies a vector (holding its shared lock).  @param v The source.  @param out Receives the copy.
 *  @return DATAMUNGE_OK or a failing copy / allocation status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_copy(datamunge_dstruct_ThreadSafeVector* v,
                                                                         datamunge_dstruct_ThreadSafeVector** out);
/** @brief Frees the vector (NULL is ignored; no thread may still use it).  @param v The vector. */
DATAMUNGE_C_API void datamunge_dstruct_ThreadSafeVector_free(datamunge_dstruct_ThreadSafeVector* v);
/** @brief Exchanges the contents of two vectors (both locked, in a fixed order).
 *  @param a A vector.  @param b A vector. */
DATAMUNGE_C_API void datamunge_dstruct_ThreadSafeVector_swap(datamunge_dstruct_ThreadSafeVector* a,
                                                             datamunge_dstruct_ThreadSafeVector* b);
/** @brief Element count.  @param v The vector.  @return The size. */
DATAMUNGE_C_API size_t datamunge_dstruct_ThreadSafeVector_size(datamunge_dstruct_ThreadSafeVector* v);
/** @brief Grows the capacity.  @param v The vector.  @param capacity Requested slots.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_reserve(datamunge_dstruct_ThreadSafeVector* v,
                                                                            size_t capacity);
/** @brief Destroys all elements.  @param v The vector. */
DATAMUNGE_C_API void datamunge_dstruct_ThreadSafeVector_clear(datamunge_dstruct_ThreadSafeVector* v);
/** @brief Appends by relocating @p value.  @param v The vector.  @param value The element.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_push_back(datamunge_dstruct_ThreadSafeVector* v,
                                                                              void* value);
/** @brief Appends copies of @p count contiguous elements (all or nothing).
 *  @param v The vector.  @param values The elements.  @param count Their number.
 *  @return DATAMUNGE_OK or a failing copy / allocation status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_append(datamunge_dstruct_ThreadSafeVector* v,
                                                                           const void* values, size_t count);
/** @brief Copies element @p index into raw @p out.  @param v The vector.  @param index Position.
 *  @param out Raw storage.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE ("ThreadSafeVector::at index out of range") or a copy status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_get(datamunge_dstruct_ThreadSafeVector* v,
                                                                        size_t index, void* out);
/** @brief Replaces element @p index by relocating @p value in.  @param v The vector.
 *  @param index Position.  @param value The element (untouched on failure).
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE ("ThreadSafeVector::set index out of range"). */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_set(datamunge_dstruct_ThreadSafeVector* v,
                                                                        size_t index, void* value);
/** @brief Removes the last element into raw @p out.  @param v The vector.  @param out Raw storage.
 *  @return 1 if removed, 0 if empty. */
DATAMUNGE_C_API int datamunge_dstruct_ThreadSafeVector_pop_back(datamunge_dstruct_ThreadSafeVector* v, void* out);
/** @brief Copies all elements into a new dynamic array.  @param v The vector.
 *  @param out Receives the copy (free with datamunge_dstruct_DynamicArray_free).
 *  @return DATAMUNGE_OK or a failing copy / allocation status. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_ThreadSafeVector_snapshot(datamunge_dstruct_ThreadSafeVector* v,
                                                                             datamunge_dstruct_DynamicArray** out);

/** @brief Loop body over [begin, end). */
typedef datamunge_status (*datamunge_dstruct_BlockBody)(size_t begin, size_t end, void* context);

/** @brief Runs @p body over [0, count) in blocks on worker threads (see the file comment).
 *  @param count Iterations.  @param ncores Maximum workers (0 means 1).  @param blocksize Block length (0 means 1).
 *  @param body The loop body.  @param context Passed to body.
 *  @return DATAMUNGE_OK, the first failing body's status, or a thread start failure. */
DATAMUNGE_C_API datamunge_status datamunge_dstruct_parallel_blocks(size_t count, size_t ncores, size_t blocksize,
                                                                   datamunge_dstruct_BlockBody body, void* context);

DATAMUNGE_C_END

#endif /* DATAMUNGE_DSTRUCT_THREADSAFE_VECTOR_H */
