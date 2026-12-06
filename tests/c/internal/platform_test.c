/** @file platform_test.c
 *  @brief The private platform layer: threads, mutexes, reader-writer locks, condition variables,
 *         once, thread-local errors, dl, clocks and floating-point limits.
 *
 *  Internal API: linked against the C core's object files, not the installed library. */
#include <stdint.h>

#include "../../../src/datamunge/base/platform/clock.h"
#include "../../../src/datamunge/base/platform/dl.h"
#include "../../../src/datamunge/base/platform/floating_point.h"
#include "../../../src/datamunge/base/platform/thread.h"
#include "../check.h"

enum { THREADS = 8, ROUNDS = 20000 };

static datamunge_mutex* lock;
static long counter;
static atomic_int initialised;
static datamunge_once once = DATAMUNGE_ONCE_INIT;

static void initialise(void) { atomic_fetch_add(&initialised, 1); }

static int work(void* arg) {
  const int id = (int)(intptr_t)arg;
  datamunge_call_once(&once, initialise);
  for (int i = 0; i < ROUNDS; ++i) {
    datamunge_mutex_lock(lock);
    ++counter;
    datamunge_mutex_unlock(lock);
  }
  return 100 + id;
}

static int message_is_own(void* arg) {
  const int id = (int)(intptr_t)arg;
  char expected[32];
  snprintf(expected, sizeof expected, "thread %d", id);
  for (int i = 0; i < 1000; ++i) {
    datamunge_error(DATAMUNGE_RUNTIME_ERROR, "thread %d", id);
    if (strcmp(datamunge_last_error(), expected) != 0) return 1;
  }
  return 0;
}

static datamunge_rwlock* rw;
static long shared_value;

static int rw_work(void* arg) {
  (void)arg;
  for (int i = 0; i < ROUNDS; ++i) {
    datamunge_rwlock_write_lock(rw);
    ++shared_value;
    datamunge_rwlock_write_unlock(rw);
    datamunge_rwlock_read_lock(rw);
    const long seen = shared_value;
    datamunge_rwlock_read_unlock(rw);
    if (seen <= 0) return 1;
  }
  return 0;
}

/* A one-slot handoff: the producer waits until the slot is empty, the consumer until it is full. */
static datamunge_mutex* slot_lock;
static datamunge_cond* slot_changed;
static int slot_full;
static long slot_value, consumed_sum;

static int producer(void* arg) {
  (void)arg;
  for (long v = 1; v <= 1000; ++v) {
    datamunge_mutex_lock(slot_lock);
    while (slot_full) datamunge_cond_wait(slot_changed, slot_lock);
    slot_value = v;
    slot_full = 1;
    datamunge_cond_broadcast(slot_changed);
    datamunge_mutex_unlock(slot_lock);
  }
  return 0;
}

static int consumer(void* arg) {
  (void)arg;
  for (int i = 0; i < 1000; ++i) {
    datamunge_mutex_lock(slot_lock);
    while (!slot_full) datamunge_cond_wait(slot_changed, slot_lock);
    consumed_sum += slot_value;
    slot_full = 0;
    datamunge_cond_signal(slot_changed);
    datamunge_mutex_unlock(slot_lock);
  }
  return 0;
}

int main(void) {
  const double smallest = datamunge_double_true_min();
  CHECK(smallest > 0.0);
  CHECK(smallest == nextafter(0.0, 1.0));
  CHECK(nextafter(smallest, 0.0) == 0.0);

  CHECK_OK(datamunge_rwlock_create(&rw));
  {
    datamunge_thread* workers[THREADS];
    for (int i = 0; i < THREADS; ++i) CHECK_OK(datamunge_thread_start(&workers[i], rw_work, NULL));
    for (int i = 0; i < THREADS; ++i) {
      int result = -1;
      CHECK_OK(datamunge_thread_join(workers[i], &result));
      CHECK(result == 0);
    }
    CHECK(shared_value == (long)THREADS * ROUNDS);
  }
  datamunge_rwlock_free(rw);
  datamunge_rwlock_free(NULL);

  CHECK_OK(datamunge_mutex_create(&slot_lock));
  CHECK_OK(datamunge_cond_create(&slot_changed));
  {
    datamunge_thread* p = NULL;
    datamunge_thread* c = NULL;
    CHECK_OK(datamunge_thread_start(&c, consumer, NULL));
    CHECK_OK(datamunge_thread_start(&p, producer, NULL));
    CHECK_OK(datamunge_thread_join(p, NULL));
    CHECK_OK(datamunge_thread_join(c, NULL));
    CHECK(consumed_sum == 1000L * 1001L / 2);
  }
  datamunge_cond_free(slot_changed);
  datamunge_cond_free(NULL);
  datamunge_mutex_free(slot_lock);

  CHECK_OK(datamunge_mutex_create(&lock));
  datamunge_thread* threads[THREADS];
  for (int i = 0; i < THREADS; ++i) CHECK_OK(datamunge_thread_start(&threads[i], work, (void*)(intptr_t)i));
  for (int i = 0; i < THREADS; ++i) {
    int result = -1;
    CHECK_OK(datamunge_thread_join(threads[i], &result));
    CHECK(result == 100 + i);
  }
  CHECK(counter == (long)THREADS * ROUNDS);
  CHECK(atomic_load(&initialised) == 1);
  datamunge_mutex_free(lock);
  datamunge_mutex_free(NULL);

  datamunge_error(DATAMUNGE_LOGIC_ERROR, "main thread");
  for (int i = 0; i < THREADS; ++i) CHECK_OK(datamunge_thread_start(&threads[i], message_is_own, (void*)(intptr_t)i));
  for (int i = 0; i < THREADS; ++i) {
    int result = -1;
    CHECK_OK(datamunge_thread_join(threads[i], &result));
    CHECK(result == 0);
  }
  CHECK_STR(datamunge_last_error(), "main thread");
  CHECK(datamunge_hardware_concurrency() >= 1);

  void* library = NULL;
  CHECK(datamunge_dl_try_open("libdatamunge-no-such-library.so") == NULL);
  CHECK_STR(datamunge_last_error(), "main thread");
  CHECK_STATUS(datamunge_dl_open("libdatamunge-no-such-library.so", &library), DATAMUNGE_UNSUPPORTED);
  CHECK(library == NULL);
  CHECK_CONTAINS(datamunge_last_error(), "libdatamunge-no-such-library");
#if defined(__linux__)
  if (datamunge_dl_open("libm.so.6", &library) == DATAMUNGE_OK) {
    double (*cosine)(double) = (double (*)(double))datamunge_dl_symbol(library, "cos");
    CHECK(cosine && cosine(0.0) == 1.0);
    CHECK(datamunge_dl_symbol(library, "datamunge_no_such_symbol") == NULL);
    datamunge_dl_close(library);
  }
#endif
  datamunge_dl_close(NULL);

  const uint64_t a = datamunge_clock_monotonic_ns(), b = datamunge_clock_monotonic_ns();
  CHECK(b >= a);
  CHECK(datamunge_clock_wall_ns() > (uint64_t)1600000000 * 1000000000u);
  return check_finish();
}
