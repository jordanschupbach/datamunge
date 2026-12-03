/** @file object_type.h
 *  @brief Type-erased objects for the optimizers that run over user-defined states, moves and
 *         descriptors (quality-diversity and neighborhood searches).
 *
 *  A datamunge_optim_ObjectType describes an opaque object: its size and alignment and optional
 *  copy / destroy callbacks (NULL callbacks mean plain bytes). Each object lives in its own
 *  aligned library allocation and is never moved: algorithms exchange object pointers instead
 *  of moving objects.
 *
 *  C++: the typed templates of datamunge/optim/quality_diversity_search.hpp and
 *  datamunge/optim/neighborhood_search.hpp build an ObjectType per C++ type.
 */
#ifndef DATAMUNGE_OPTIM_OBJECT_TYPE_H
#define DATAMUNGE_OPTIM_OBJECT_TYPE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Type-erased object type (states, moves, keys or behavior descriptors). */
typedef struct datamunge_optim_ObjectType {
  size_t size;  /**< Object size in bytes (positive). */
  size_t align; /**< Alignment (power of two; 0 means alignof(max_align_t)). */
  /** @brief Copy-constructs @p src into raw storage @p dst (NULL: memcpy). On failure nothing is constructed. */
  datamunge_status (*copy)(void* ctx, void* dst, const void* src);
  /** @brief Destroys an object (NULL: nothing to do). */
  void (*destroy)(void* ctx, void* object);
  void* ctx; /**< Passed to the callbacks. */
} datamunge_optim_ObjectType;

/** @brief Raw aligned storage for one object of @p type (nothing is constructed).
 *  @return The storage, or NULL when out of memory. Release with datamunge_optim_object_release(). */
DATAMUNGE_C_API void* datamunge_optim_object_alloc(const datamunge_optim_ObjectType* type);

/** @brief Releases storage from datamunge_optim_object_alloc() without destroying an object (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_object_release(void* storage);

/** @brief Destroys the object at @p object and releases its storage (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_object_delete(const datamunge_optim_ObjectType* type, void* object);

/** @brief Copy-constructs @p src into new storage.
 *  @param type The object type.  @param src The object to copy.  @param out Receives the copy (NULL on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY ("optim object: out of memory"); the copy callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_object_clone(const datamunge_optim_ObjectType* type, const void* src,
                                                              void** out);

/** @brief The out-of-memory status with the message "optim object: out of memory". */
DATAMUNGE_C_API datamunge_status datamunge_optim_object_no_memory(void);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_OBJECT_TYPE_H */
