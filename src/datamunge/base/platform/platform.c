/** @file platform.c
 *  @brief POSIX and Win32 implementations of the private platform layer. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "clock.h"
#include "dl.h"
#include "entropy.h"
#include "process.h"
#include "thread.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
#if defined(__TINYC__)
#include "tinycc_win32.h"
#else
#include <ntsecapi.h> /* RtlGenRandom (SystemFunction036) */
#endif
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <crt_externs.h>
#else
/** @brief Inherited child process environment. */
extern char** environ;
#endif
#endif

#ifdef _WIN32
/** @brief Quote one argument for the Windows CRT command line built by _spawnvp. */
static datamunge_status quote_windows_argument(const char* argument, char** out) {
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, datamunge_text_of("\""));
  for (const char* ch = argument;;) {
    const char* end = ch;
    while (*end == '\\') ++end;
    const size_t slashes = (size_t)(end - ch);
    datamunge_text_append(&text, datamunge_text_n(ch, slashes));
    if (!*end || *end == '"')
      datamunge_text_append(&text, datamunge_text_n(ch, slashes));
    if (!*end) break;
    if (*end == '"') datamunge_text_append(&text, datamunge_text_of("\\"));
    datamunge_text_append(&text, datamunge_text_n(end, 1));
    ch = end + 1;
  }
  datamunge_text_append(&text, datamunge_text_of("\""));
  return datamunge_text_take(&text, out);
}
#endif

datamunge_process_result datamunge_process_run(char* const* argv, int* code) {
  *code = -1;
#ifdef _WIN32
  size_t count = 0;
  while (argv[count]) ++count;
  char** quoted = datamunge_calloc(count + 1, sizeof *quoted);
  if (!quoted) return DATAMUNGE_PROCESS_START_FAILED;
  size_t i = 0;
  while (i < count && quote_windows_argument(argv[i], &quoted[i]) == DATAMUNGE_OK) ++i;
  const intptr_t status = i == count ? _spawnvp(_P_WAIT, argv[0], (const char* const*)quoted) : -1;
  for (size_t j = 0; j < i; ++j) datamunge_free(quoted[j]);
  datamunge_free(quoted);
  if (status == -1) return DATAMUNGE_PROCESS_START_FAILED;
  *code = (int)status;
  return DATAMUNGE_PROCESS_EXITED;
#else
  pid_t pid;
#ifdef __APPLE__
  char** environment = *_NSGetEnviron();
#else
  char** environment = environ;
#endif
  if (posix_spawnp(&pid, argv[0], NULL, NULL, argv, environment) != 0)
    return DATAMUNGE_PROCESS_START_FAILED;
  int status;
  while (waitpid(pid, &status, 0) == -1)
    if (errno != EINTR) return DATAMUNGE_PROCESS_WAIT_FAILED;
  if (!WIFEXITED(status)) return DATAMUNGE_PROCESS_TERMINATED;
  *code = WEXITSTATUS(status);
  return DATAMUNGE_PROCESS_EXITED;
#endif
}

int datamunge_process_on_path(const char* name) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  const char* path = getenv("PATH");
  if (!path) return 0;
  datamunge_text_buffer candidate = {0};
  int found = 0;
  for (;;) {
    const char* end = strchr(path, ':');
    const size_t length = end ? (size_t)(end - path) : strlen(path);
    if (length) {
      candidate.size = 0;
      datamunge_text_append(&candidate, datamunge_text_n(path, length));
      datamunge_text_append(&candidate, datamunge_text_of("/"));
      datamunge_text_append(&candidate, datamunge_text_of(name));
      if (candidate.failed) break;
      if (access(candidate.data, X_OK) == 0) {
        found = 1;
        break;
      }
    }
    if (!end) break;
    path = end + 1;
  }
  datamunge_text_buffer_free(&candidate);
  return found;
#else
  (void)name;
  return 0;
#endif
}

datamunge_status datamunge_process_temp_file(char* path, int suffix, datamunge_text contents) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  const int fd = mkstemps(path, suffix);
  if (fd < 0) return datamunge_error(DATAMUNGE_IO_ERROR, "could not create temporary file");
  FILE* file = fdopen(fd, "wb");
  if (!file) {
    close(fd);
    remove(path);
    return datamunge_error(DATAMUNGE_IO_ERROR, "could not open temporary file");
  }
  const size_t written = contents.size ? fwrite(contents.data, 1, contents.size, file) : 0;
  const int closed = fclose(file);
  if (written != contents.size || closed) {
    remove(path);
    return datamunge_error(DATAMUNGE_IO_ERROR, "could not write temporary file");
  }
  return DATAMUNGE_OK;
#else
  (void)path;
  (void)suffix;
  (void)contents;
  return datamunge_error(DATAMUNGE_UNSUPPORTED, "temporary files are unavailable on this platform");
#endif
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
/** @brief Keeps pipe ends distinct from standard streams and sets close-on-exec. */
static int capture_descriptor(int* fd) {
  if (*fd <= STDERR_FILENO) {
    const int replacement = fcntl(*fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    if (replacement < 0) return -1;
    close(*fd);
    *fd = replacement;
  }
  return fcntl(*fd, F_SETFD, FD_CLOEXEC);
}

/** @brief Appends captured bytes, dropping the oldest when the capacity is reached. */
static void append_capture(char* tail, size_t capacity, size_t* size, const char* chunk, size_t count) {
  if (!capacity) return;
  if (count >= capacity) {
    memcpy(tail, chunk + count - capacity, capacity);
    *size = capacity;
    return;
  }
  if (*size > capacity - count) {
    const size_t drop = *size - (capacity - count);
    *size -= drop;
    memmove(tail, tail + drop, *size);
  }
  memcpy(tail + *size, chunk, count);
  *size += count;
}
#endif

datamunge_status datamunge_process_capture_tail(char* const* argv, char* tail, size_t capacity,
    size_t* size, int* code) {
  *size = 0;
  *code = 1;
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  int fds[2];
#ifdef __linux__
  if (pipe2(fds, O_CLOEXEC) != 0) return datamunge_error(DATAMUNGE_IO_ERROR, "pipe() failed");
#else
  if (pipe(fds) != 0) return datamunge_error(DATAMUNGE_IO_ERROR, "pipe() failed");
#endif
  posix_spawn_file_actions_t actions;
  int setup = capture_descriptor(&fds[0]) == 0 && capture_descriptor(&fds[1]) == 0 &&
      posix_spawn_file_actions_init(&actions) == 0;
  if (!setup) {
    close(fds[0]);
    close(fds[1]);
    return datamunge_error(DATAMUNGE_IO_ERROR, "pipe() failed");
  }
  setup = posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO) == 0 &&
      posix_spawn_file_actions_adddup2(&actions, fds[1], STDERR_FILENO) == 0 &&
      posix_spawn_file_actions_addclose(&actions, fds[0]) == 0 &&
      posix_spawn_file_actions_addclose(&actions, fds[1]) == 0;
#ifdef __APPLE__
  char** environment = *_NSGetEnviron();
#else
  char** environment = environ;
#endif
  pid_t pid;
  const int started = setup ? posix_spawnp(&pid, argv[0], &actions, NULL, argv, environment) : EINVAL;
  posix_spawn_file_actions_destroy(&actions);
  close(fds[1]);
  if (started != 0) {
    close(fds[0]);
    if (!setup || started == EAGAIN || started == ENOMEM) return datamunge_error(DATAMUNGE_IO_ERROR, "fork() failed");
    return DATAMUNGE_OK;
  }
  for (;;) {
    char chunk[4096];
    const ssize_t count = read(fds[0], chunk, sizeof(chunk));
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) break;
    append_capture(tail, capacity, size, chunk, (size_t)count);
  }
  close(fds[0]);
  int status;
  pid_t waited;
  do {
    waited = waitpid(pid, &status, 0);
  } while (waited == -1 && errno == EINTR);
  if (waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0) *code = 0;
  return DATAMUNGE_OK;
#else
  (void)argv;
  (void)tail;
  (void)capacity;
  return datamunge_error(DATAMUNGE_UNSUPPORTED, "process output capture is unavailable on this platform");
#endif
}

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

void datamunge_thread_yield(void) {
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

bool datamunge_mutex_try_lock(datamunge_mutex* m) {
#ifdef _WIN32
  return TryAcquireSRWLockExclusive(&m->lock) != 0;
#else
  return pthread_mutex_trylock(&m->lock) == 0;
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

void datamunge_call_once_context(datamunge_once* once, void (*init)(void*), void* context) {
  if (atomic_load_explicit(&once->state, memory_order_acquire) == 2) return;
  int expected = 0;
  if (atomic_compare_exchange_strong_explicit(&once->state, &expected, 1, memory_order_acq_rel,
                                              memory_order_acquire)) {
    init(context);
    atomic_store_explicit(&once->state, 2, memory_order_release);
    return;
  }
  while (atomic_load_explicit(&once->state, memory_order_acquire) != 2) datamunge_thread_yield();
}

/** @brief Forwards one-time initialization to a callback without context.
 *  @param context Address of the callback function pointer.
 */
static void init_without_context(void* context) {
  void (*const* init)(void) = context;
  (*init)();
}

void datamunge_call_once(datamunge_once* once, void (*init)(void)) {
  datamunge_call_once_context(once, init_without_context, &init);
}

#ifdef DATAMUNGE_SOFTWARE_THREAD_LOCAL
/** @brief Process-lifetime handle with an OS-owned destructor for thread values. */
struct datamunge_thread_key {
#ifdef _WIN32
  DWORD index; /**< Windows FLS key. */
#else
  pthread_key_t index; /**< POSIX thread-specific key. */
#endif
};

#ifdef _WIN32
/** @brief Release a thread value at thread or fiber destruction. */
static void CALLBACK free_thread_value(void* value) { free(value); }
#endif

datamunge_thread_key* datamunge_thread_key_create(void) {
  // Use the system allocator. The user allocator may itself report errors
  // and therefore attempt to access the same thread-local error storage.
  datamunge_thread_key* key = malloc(sizeof *key);
  if (!key) return NULL;
#ifdef _WIN32
  key->index = FlsAlloc(free_thread_value);
  const bool created = key->index != FLS_OUT_OF_INDEXES;
#else
  const bool created = pthread_key_create(&key->index, free) == 0;
#endif
  if (!created) {
    free(key);
    return NULL;
  }
  return key;
}

void* datamunge_thread_key_value(datamunge_thread_key* key, const void* initial, size_t bytes) {
  if (!key) return NULL;
#ifdef _WIN32
  void* value = FlsGetValue(key->index);
#else
  void* value = pthread_getspecific(key->index);
#endif
  if (value) return value;
  value = malloc(bytes);
  if (!value) return NULL;
  memcpy(value, initial, bytes);
#ifdef _WIN32
  const bool stored = FlsSetValue(key->index, value) != 0;
#else
  const bool stored = pthread_setspecific(key->index, value) == 0;
#endif
  if (!stored) {
    free(value);
    return NULL;
  }
  return value;
}
#endif

/* ---------------------------------------------------------------- shared libraries */

void* datamunge_dl_try_open(const char* name) {
#ifdef _WIN32
  return (void*)LoadLibraryA(name);
#else
  return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

#ifndef _WIN32
const char* datamunge_dl_error(void) { return dlerror(); }
#endif

datamunge_status datamunge_dl_open(const char* name, void** out) {
  *out = datamunge_dl_try_open(name);
  if (*out) return DATAMUNGE_OK;
#ifdef _WIN32
  return datamunge_error(DATAMUNGE_UNSUPPORTED, "cannot load %s (error %lu)", name, GetLastError());
#else
  const char* why = datamunge_dl_error();
  return datamunge_error(DATAMUNGE_UNSUPPORTED, "cannot load %s: %s", name, why ? why : "unknown error");
#endif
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

#ifdef _WIN32
static LARGE_INTEGER performance_frequency;

static void load_performance_frequency(void) {
  QueryPerformanceFrequency(&performance_frequency);
}
#endif

uint64_t datamunge_clock_monotonic_ns(void) {
#ifdef _WIN32
  static datamunge_once once = DATAMUNGE_ONCE_INIT;
  LARGE_INTEGER now;
  datamunge_call_once(&once, load_performance_frequency);
  QueryPerformanceCounter(&now);
  return (uint64_t)((double)now.QuadPart * 1e9 / (double)performance_frequency.QuadPart);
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
