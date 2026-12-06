/** @file atomic.h
 *  @brief Private portability layer: C11 atomics.
 *
 *  Library-internal (not installed). Windows TinyCC uses a serialized backend;
 *  DATAMUNGE_FORCE_SOFTWARE_ATOMICS enables it on GCC/Clang for verification.
 *  Other builds use C11 atomics. MSVC requires Visual Studio 2022 17.5 or newer
 *  with /experimental:c11atomics, which the build adds for C sources.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_ATOMIC_H
#define DATAMUNGE_BASE_PLATFORM_ATOMIC_H

#if defined(DATAMUNGE_FORCE_SOFTWARE_ATOMICS) || (defined(__TINYC__) && defined(_WIN32))
#define DATAMUNGE_SOFTWARE_ATOMICS 1
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* This is the library's private C11 subset, not a replacement system header.
 * All accesses share one process-local lock, providing sequential consistency
 * even when a caller requests weaker ordering. Objects must only be accessed
 * through these operations after publication. Initialization is not concurrent.
 * GNU statement expressions/typeof are supported by TinyCC, GCC and Clang. */
#define DATAMUNGE_ATOMIC(type) type
typedef bool atomic_bool; /**< Serialized boolean storage. */
typedef int atomic_int; /**< Serialized int storage. */
typedef size_t atomic_size_t; /**< Serialized size counter. */
typedef uint_fast64_t atomic_uint_fast64_t; /**< Serialized fast 64-bit counter. */
typedef uint_least64_t atomic_uint_least64_t; /**< Serialized least-width 64-bit counter. */
typedef bool atomic_flag; /**< Serialized test-and-set flag. */
#define ATOMIC_FLAG_INIT false

/** @brief Requested ordering; the software backend strengthens every order to seq_cst. */
typedef enum {
  memory_order_relaxed, /**< No caller-requested inter-object ordering. */
  memory_order_consume, /**< Dependency ordering. */
  memory_order_acquire, /**< Acquire ordering. */
  memory_order_release, /**< Release ordering. */
  memory_order_acq_rel, /**< Acquire and release ordering. */
  memory_order_seq_cst /**< Sequential consistency. */
} memory_order;

/** @brief Copy bytes out of an atomic object under the shared lock. */
void datamunge_atomic_read(const void* object, void* result, size_t bytes);
/** @brief Replace an atomic object's bytes under the shared lock. */
void datamunge_atomic_write(void* object, const void* value, size_t bytes);
/** @brief Replace matching bytes, or copy the actual value into expected, under the lock. */
bool datamunge_atomic_compare(void* object, void* expected, const void* desired, size_t bytes);
/** @brief Add/subtract modulo the integer width, returning the previous value in result. */
void datamunge_atomic_add(void* object, uint64_t operand, bool subtract, void* result, size_t bytes);
/** @brief Set a flag and return its previous value under the shared lock. */
bool datamunge_atomic_flag_set(atomic_flag* flag);

#define atomic_init(object, value) (*(object) = (value))
#define atomic_load_explicit(object, order) __extension__ ({ \
  __typeof__(object) dm_atomic_object_ = (object); \
  __typeof__(*dm_atomic_object_) dm_atomic_result_; \
  (void)(order); \
  datamunge_atomic_read(dm_atomic_object_, &dm_atomic_result_, sizeof dm_atomic_result_); \
  dm_atomic_result_; })
#define atomic_store_explicit(object, value, order) do { \
  __typeof__(object) dm_atomic_object_ = (object); \
  __typeof__(*dm_atomic_object_) dm_atomic_value_ = (value); \
  (void)(order); \
  datamunge_atomic_write(dm_atomic_object_, &dm_atomic_value_, sizeof dm_atomic_value_); \
} while (0)
#define atomic_compare_exchange_strong_explicit(object, expected, desired, success, failure) __extension__ ({ \
  __typeof__(object) dm_atomic_object_ = (object); \
  __typeof__(*dm_atomic_object_) dm_atomic_desired_ = (desired); \
  (void)(success); (void)(failure); \
  datamunge_atomic_compare(dm_atomic_object_, (expected), &dm_atomic_desired_, sizeof dm_atomic_desired_); })
#define atomic_compare_exchange_weak_explicit atomic_compare_exchange_strong_explicit
#define DATAMUNGE_ATOMIC_FETCH(object, operand, subtract, order) __extension__ ({ \
  __typeof__(object) dm_atomic_object_ = (object); \
  __typeof__(*dm_atomic_object_) dm_atomic_result_; \
  (void)(order); \
  datamunge_atomic_add(dm_atomic_object_, (uint64_t)(operand), (subtract), &dm_atomic_result_, sizeof dm_atomic_result_); \
  dm_atomic_result_; })
#define atomic_fetch_add_explicit(object, operand, order) DATAMUNGE_ATOMIC_FETCH(object, operand, false, order)
#define atomic_fetch_sub_explicit(object, operand, order) DATAMUNGE_ATOMIC_FETCH(object, operand, true, order)
#define atomic_flag_test_and_set_explicit(flag, order) ((void)(order), datamunge_atomic_flag_set(flag))
#define atomic_flag_clear_explicit(flag, order) atomic_store_explicit(flag, false, order)
#define atomic_load(object) atomic_load_explicit(object, memory_order_seq_cst)
#define atomic_store(object, value) atomic_store_explicit(object, value, memory_order_seq_cst)
#define atomic_fetch_add(object, value) atomic_fetch_add_explicit(object, value, memory_order_seq_cst)
#define atomic_fetch_sub(object, value) atomic_fetch_sub_explicit(object, value, memory_order_seq_cst)
#define atomic_compare_exchange_strong(object, expected, desired) \
  atomic_compare_exchange_strong_explicit(object, expected, desired, memory_order_seq_cst, memory_order_seq_cst)
#define atomic_compare_exchange_weak atomic_compare_exchange_strong
#else
#include <stdatomic.h>
/** @brief Private atomic storage type; native C11 except on the software backend. */
#define DATAMUNGE_ATOMIC(type) _Atomic(type)
#endif

#endif /* DATAMUNGE_BASE_PLATFORM_ATOMIC_H */
