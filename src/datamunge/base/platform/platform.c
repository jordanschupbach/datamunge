/** @file platform.c
 *  @brief POSIX and Win32 implementations of the private platform layer. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdio.h>

#include "clock.h"
#include "dl.h"
#include "entropy.h"
#include "thread.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
#include <ntsecapi.h> /* RtlGenRandom (SystemFunction036) */
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#endif

/* ---------------------------------------------------------------- threads */

struct datamunge_thread {
  int (*run)(void*);
  void* arg;
  int result;
#ifdef _WIN32
  HANDLE handle;
#else
  pthread_t handle;
#endif
};

#ifdef _WIN32
static unsigned __stdcall thread_entry(void* p) {
  datamunge_thread* t = (datamunge_thread*)p;
  t->result = t->run(t->arg);
  return 0;
}
#else
static void* thread_entry(void* p) {
  datamunge_thread* t = (datamunge_thread*)p;
  t->result = t->run(t->arg);
  return NULL;
}
#endif

datamunge_status datamunge_thread_start(datamunge_thread** out, int (*run)(void*), void* arg) {
  *out = NULL;
  datamunge_thread* t = (datamunge_thread*)datamunge_calloc(1, sizeof *t);
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate a thread");
  t->run = run;
  t->arg = arg;
#ifdef _WIN32
  t->handle = (HANDLE)_beginthreadex(NULL, 0, thread_entry, t, 0, NULL);
  if (!t->handle) {
#else
  if (pthread_create(&t->handle, NULL, thread_entry, t) != 0) {
#endif
    datamunge_free(t);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot start a thread");
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_thread_join(datamunge_thread* t, int* result) {
#ifdef _WIN32
  const int ok = WaitForSingleObject(t->handle, INFINITE) == WAIT_OBJECT_0;
  CloseHandle(t->handle);
#else
  const int ok = pthread_join(t->handle, NULL) == 0;
#endif
  if (result) *result = t->result;
  datamunge_free(t);
  return ok ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot join a thread");
}

size_t datamunge_hardware_concurrency(void) {
#ifdef _WIN32
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwNumberOfProcessors ? (size_t)info.dwNumberOfProcessors : 1;
#else
  const long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? (size_t)n : 1;
#endif
}

static void thread_yield(void) {
#ifdef _WIN32
  SwitchToThread();
#else
  sched_yield();
#endif
}

/* ---------------------------------------------------------------- mutexes */

struct datamunge_mutex {
#ifdef _WIN32
  SRWLOCK lock;
#else
  pthread_mutex_t lock;
#endif
};

datamunge_status datamunge_mutex_create(datamunge_mutex** out) {
  *out = NULL;
  datamunge_mutex* m = (datamunge_mutex*)datamunge_calloc(1, sizeof *m);
  if (!m) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate a mutex");
#ifdef _WIN32
  InitializeSRWLock(&m->lock);
#else
  if (pthread_mutex_init(&m->lock, NULL) != 0) {
    datamunge_free(m);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot create a mutex");
  }
#endif
  *out = m;
  return DATAMUNGE_OK;
}

void datamunge_mutex_lock(datamunge_mutex* m) {
#ifdef _WIN32
  AcquireSRWLockExclusive(&m->lock);
#else
  pthread_mutex_lock(&m->lock);
#endif
}

void datamunge_mutex_unlock(datamunge_mutex* m) {
#ifdef _WIN32
  ReleaseSRWLockExclusive(&m->lock);
#else
  pthread_mutex_unlock(&m->lock);
#endif
}

void datamunge_mutex_free(datamunge_mutex* m) {
  if (!m) return;
#ifndef _WIN32
  pthread_mutex_destroy(&m->lock);
#endif
  datamunge_free(m);
}

/* ---------------------------------------------------------------- reader-writer locks */

struct datamunge_rwlock {
#ifdef _WIN32
  SRWLOCK lock;
#else
  pthread_rwlock_t lock;
#endif
};

datamunge_status datamunge_rwlock_create(datamunge_rwlock** out) {
  *out = NULL;
  datamunge_rwlock* l = (datamunge_rwlock*)datamunge_calloc(1, sizeof *l);
  if (!l) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate a reader-writer lock");
#ifdef _WIN32
  InitializeSRWLock(&l->lock);
#else
  if (pthread_rwlock_init(&l->lock, NULL) != 0) {
    datamunge_free(l);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot create a reader-writer lock");
  }
#endif
  *out = l;
  return DATAMUNGE_OK;
}

void datamunge_rwlock_read_lock(datamunge_rwlock* l) {
#ifdef _WIN32
  AcquireSRWLockShared(&l->lock);
#else
  pthread_rwlock_rdlock(&l->lock);
#endif
}

void datamunge_rwlock_read_unlock(datamunge_rwlock* l) {
#ifdef _WIN32
  ReleaseSRWLockShared(&l->lock);
#else
  pthread_rwlock_unlock(&l->lock);
#endif
}

void datamunge_rwlock_write_lock(datamunge_rwlock* l) {
#ifdef _WIN32
  AcquireSRWLockExclusive(&l->lock);
#else
  pthread_rwlock_wrlock(&l->lock);
#endif
}

void datamunge_rwlock_write_unlock(datamunge_rwlock* l) {
#ifdef _WIN32
  ReleaseSRWLockExclusive(&l->lock);
#else
  pthread_rwlock_unlock(&l->lock);
#endif
}

void datamunge_rwlock_free(datamunge_rwlock* l) {
  if (!l) return;
#ifndef _WIN32
  pthread_rwlock_destroy(&l->lock);
#endif
  datamunge_free(l);
}

/* ---------------------------------------------------------------- condition variables */

struct datamunge_cond {
#ifdef _WIN32
  CONDITION_VARIABLE cond;
#else
  pthread_cond_t cond;
#endif
};

datamunge_status datamunge_cond_create(datamunge_cond** out) {
  *out = NULL;
  datamunge_cond* c = (datamunge_cond*)datamunge_calloc(1, sizeof *c);
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate a condition variable");
#ifdef _WIN32
  InitializeConditionVariable(&c->cond);
#else
  if (pthread_cond_init(&c->cond, NULL) != 0) {
    datamunge_free(c);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot create a condition variable");
  }
#endif
  *out = c;
  return DATAMUNGE_OK;
}

void datamunge_cond_wait(datamunge_cond* c, datamunge_mutex* m) {
#ifdef _WIN32
  SleepConditionVariableSRW(&c->cond, &m->lock, INFINITE, 0);
#else
  pthread_cond_wait(&c->cond, &m->lock);
#endif
}

void datamunge_cond_signal(datamunge_cond* c) {
#ifdef _WIN32
  WakeConditionVariable(&c->cond);
#else
  pthread_cond_signal(&c->cond);
#endif
}

void datamunge_cond_broadcast(datamunge_cond* c) {
#ifdef _WIN32
  WakeAllConditionVariable(&c->cond);
#else
  pthread_cond_broadcast(&c->cond);
#endif
}

void datamunge_cond_free(datamunge_cond* c) {
  if (!c) return;
#ifndef _WIN32
  pthread_cond_destroy(&c->cond);
#endif
  datamunge_free(c);
}

/* ---------------------------------------------------------------- once */

void datamunge_call_once(datamunge_once* once, void (*init)(void)) {
  if (atomic_load_explicit(&once->state, memory_order_acquire) == 2) return;
  int expected = 0;
  if (atomic_compare_exchange_strong_explicit(&once->state, &expected, 1, memory_order_acq_rel,
                                              memory_order_acquire)) {
    init();
    atomic_store_explicit(&once->state, 2, memory_order_release);
    return;
  }
  while (atomic_load_explicit(&once->state, memory_order_acquire) != 2) thread_yield();
}

/* ---------------------------------------------------------------- shared libraries */

datamunge_status datamunge_dl_open(const char* name, void** out) {
#ifdef _WIN32
  HMODULE h = LoadLibraryA(name);
  *out = (void*)h;
  if (!h) return datamunge_error(DATAMUNGE_UNSUPPORTED, "cannot load %s (error %lu)", name, GetLastError());
#else
  *out = dlopen(name, RTLD_NOW | RTLD_LOCAL);
  if (!*out) {
    const char* why = dlerror();
    return datamunge_error(DATAMUNGE_UNSUPPORTED, "cannot load %s: %s", name, why ? why : "unknown error");
  }
#endif
  return DATAMUNGE_OK;
}

void (*datamunge_dl_symbol(void* library, const char* symbol))(void) {
#ifdef _WIN32
  return (void (*)(void))GetProcAddress((HMODULE)library, symbol);
#else
  /* POSIX guarantees object and function pointers convert; ISO C does not, hence the union. */
  union {
    void* object;
    void (*function)(void);
  } address;
  address.object = dlsym(library, symbol);
  return address.function;
#endif
}

void datamunge_dl_close(void* library) {
  if (!library) return;
#ifdef _WIN32
  FreeLibrary((HMODULE)library);
#else
  dlclose(library);
#endif
}

/* ---------------------------------------------------------------- clocks */

uint64_t datamunge_clock_monotonic_ns(void) {
#ifdef _WIN32
  static LARGE_INTEGER frequency;
  LARGE_INTEGER now;
  if (!frequency.QuadPart) QueryPerformanceFrequency(&frequency);
  QueryPerformanceCounter(&now);
  return (uint64_t)((double)now.QuadPart * 1e9 / (double)frequency.QuadPart);
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

uint64_t datamunge_clock_wall_ns(void) {
#ifdef _WIN32
  FILETIME ft;
  GetSystemTimePreciseAsFileTime(&ft);
  const uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime; /* 100 ns since 1601 */
  return (ticks - 116444736000000000ull) * 100u;
#else
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
#endif
}

/* ------------------------------------------------------------------ entropy */

uint64_t datamunge_entropy64(void) {
  uint64_t value = 0;
#ifdef _WIN32
  if (RtlGenRandom(&value, sizeof value)) return value;
#else
  FILE* f = fopen("/dev/urandom", "rb");
  if (f) {
    const size_t got = fread(&value, sizeof value, 1, f);
    fclose(f);
    if (got == 1) return value;
  }
#endif
  /* Fallback: SplitMix64 finalizer over the clocks and a stack address. */
  uint64_t z = datamunge_clock_wall_ns() ^ (datamunge_clock_monotonic_ns() << 17) ^ (uint64_t)(uintptr_t)&value;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
