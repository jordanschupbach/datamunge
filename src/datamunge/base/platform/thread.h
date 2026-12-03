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
#include <stddef.h>

#include "atomic.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define DATAMUNGE_THREAD_LOCAL __declspec(thread)
#else
#define DATAMUNGE_THREAD_LOCAL _Thread_local
#endif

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

/** @brief A non-recursive mutex (opaque). */
typedef struct datamunge_mutex datamunge_mutex;

/** @brief Creates a mutex.
 *  @param out Receives the mutex, released with datamunge_mutex_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_RUNTIME_ERROR. */
datamunge_status datamunge_mutex_create(datamunge_mutex** out);
/** @brief Locks @p mutex. */
void datamunge_mutex_lock(datamunge_mutex* mutex);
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

#endif /* DATAMUNGE_BASE_PLATFORM_THREAD_H */
