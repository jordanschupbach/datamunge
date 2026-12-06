/** @file thread.h
 *  @brief Private portability layer: threads, mutexes, reader-writer locks, condition variables,
 *         once-initialisation, thread-local storage.
 *
 *  Library-internal (not installed). POSIX threads or Win32; C11 <threads.h> is not used
 *  because macOS and MSVC lack it.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_THREAD_H
#define DATAMUNGE_BASE_PLATFORM_THREAD_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>

#include "atomic.h"

/** @brief A running thread (opaque). */
typedef struct datamunge_thread datamunge_thread;

/** @brief Starts a thread running @p run(@p arg).
 *  @param out Receives the thread, released by datamunge_thread_join().
 *  @param run The thread body; its return value is reported by join.
 *  @param arg Passed to @p run.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR. */
datamunge_status datamunge_thread_start(datamunge_thread** out, int (*run)(void* arg), void* arg);

/** @brief Waits for @p thread to finish and releases it.
 *  @param thread A started thread.
 *  @param result Receives the body's return value (may be NULL).
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR. */
datamunge_status datamunge_thread_join(datamunge_thread* thread, int* result);

/** @brief Number of hardware threads (at least 1). */
size_t datamunge_hardware_concurrency(void);

/** @brief Pause briefly inside a bounded user-space spin loop. */
void datamunge_thread_yield(void);
static inline void datamunge_thread_relax(void) {
#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(__TINYC__)
  __builtin_ia32_pause();
#else
  datamunge_thread_yield();
#endif
}

/** @brief A non-recursive mutex (opaque). */
typedef struct datamunge_mutex datamunge_mutex;

/** @brief Creates a mutex.
 *  @param out Receives the mutex, released with datamunge_mutex_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR. */
datamunge_status datamunge_mutex_create(datamunge_mutex** out);
/** @brief Locks @p mutex. */
void datamunge_mutex_lock(datamunge_mutex* mutex);
/** @brief Tries to lock @p mutex without waiting. */
bool datamunge_mutex_try_lock(datamunge_mutex* mutex);
/** @brief Unlocks @p mutex. */
void datamunge_mutex_unlock(datamunge_mutex* mutex);
/** @brief Destroys @p mutex (NULL is ignored). */
void datamunge_mutex_free(datamunge_mutex* mutex);

/** @brief A reader-writer lock (opaque): many readers or one writer. */
typedef struct datamunge_rwlock datamunge_rwlock;

/** @brief Creates a reader-writer lock.
 *  @param out Receives the lock, released with datamunge_rwlock_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR. */
datamunge_status datamunge_rwlock_create(datamunge_rwlock** out);
/** @brief Acquires @p lock shared (for reading). */
void datamunge_rwlock_read_lock(datamunge_rwlock* lock);
/** @brief Releases a shared hold of @p lock. */
void datamunge_rwlock_read_unlock(datamunge_rwlock* lock);
/** @brief Acquires @p lock exclusively (for writing). */
void datamunge_rwlock_write_lock(datamunge_rwlock* lock);
/** @brief Releases an exclusive hold of @p lock. */
void datamunge_rwlock_write_unlock(datamunge_rwlock* lock);
/** @brief Destroys @p lock (NULL is ignored). */
void datamunge_rwlock_free(datamunge_rwlock* lock);

/** @brief A condition variable (opaque), used with a datamunge_mutex. */
typedef struct datamunge_cond datamunge_cond;

/** @brief Creates a condition variable.
 *  @param out Receives it, released with datamunge_cond_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR. */
datamunge_status datamunge_cond_create(datamunge_cond** out);
/** @brief Atomically unlocks @p mutex and waits on @p cond; relocks before returning.
 *  Spurious wake-ups are possible: wait in a loop on the predicate. */
void datamunge_cond_wait(datamunge_cond* cond, datamunge_mutex* mutex);
/** @brief Wakes one waiter of @p cond. */
void datamunge_cond_signal(datamunge_cond* cond);
/** @brief Wakes every waiter of @p cond. */
void datamunge_cond_broadcast(datamunge_cond* cond);
/** @brief Destroys @p cond (NULL is ignored). */
void datamunge_cond_free(datamunge_cond* cond);

/** @brief One-time initialisation flag; initialise with DATAMUNGE_ONCE_INIT. */
typedef struct datamunge_once {
  atomic_int state; /**< 0 not run, 1 running, 2 done. */
} datamunge_once;
#define DATAMUNGE_ONCE_INIT {0}

/** @brief Runs @p init exactly once across all threads; later callers wait until it finished.
 *  @param once The flag.
 *  @param init The initialiser. */
void datamunge_call_once(datamunge_once* once, void (*init)(void));

/** @brief Runs one initializer with the winning caller's context.
 *  @param once Once flag shared by the callers.
 *  @param init Initializer invoked on the first call.
 *  @param context The winning caller's data, borrowed only for the initializer's duration.
 */
void datamunge_call_once_context(datamunge_once* once, void (*init)(void*), void* context);

#ifdef DATAMUNGE_SOFTWARE_THREAD_LOCAL
/** @brief Process-lifetime key used to locate and release a per-thread value. */
typedef struct datamunge_thread_key datamunge_thread_key;

/** @brief Allocate a key without modifying the caller's last-error state.
 *  @return A process-lifetime key, or NULL if allocation failed. */
datamunge_thread_key* datamunge_thread_key_create(void);

/** @brief Look up a thread value, copying its initial bytes on first use.
 *  @param key A process-lifetime key, or NULL if key allocation failed.
 *  @param initial Bytes to copy when initializing a value.
 *  @param bytes Size of the value.
 *  @return Storage valid until the calling thread exits, or NULL on failure. */
void* datamunge_thread_key_value(datamunge_thread_key* key, const void* initial, size_t bytes);

/** @brief Declare typed thread storage using an OS key and a constant initializer. */
#define DATAMUNGE_THREAD_STORAGE(type, name, ...)                                            \
  static datamunge_thread_key* name##_key;                                                    \
  static datamunge_once name##_once = DATAMUNGE_ONCE_INIT;                                     \
  static void name##_initialize(void) { name##_key = datamunge_thread_key_create(); }           \
  static inline type* name(void) {                                                           \
    static type const initial = __VA_ARGS__;                                                 \
    datamunge_call_once(&name##_once, name##_initialize);                                     \
    return datamunge_thread_key_value(name##_key, &initial, sizeof initial);                   \
  }
#else
#if defined(_MSC_VER)
#define DATAMUNGE_THREAD_LOCAL __declspec(thread)
#else
#define DATAMUNGE_THREAD_LOCAL _Thread_local
#endif
/** @brief Declare typed native thread storage with a constant initializer. */
#define DATAMUNGE_THREAD_STORAGE(type, name, ...)                        \
  static DATAMUNGE_THREAD_LOCAL type name##_value = __VA_ARGS__;         \
  static inline type* name(void) { return &name##_value; }
#endif

/** @brief Require thread state for control paths whose API cannot recover without it.
 *  @param state The per-thread state. The process aborts if this is NULL.
 *  @return The state pointer. */
static inline void* datamunge_thread_require(void* state) {
  if (!state) abort();
  return state;
}

#endif /* DATAMUNGE_BASE_PLATFORM_THREAD_H */
