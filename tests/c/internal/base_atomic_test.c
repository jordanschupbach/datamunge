/** @file atomic_test.c
 *  @brief Private atomic backend: publication, CAS, wrapping counters and concurrent access. */
#include "../check.h"
#include "../../../src/datamunge/base/platform/atomic.h"
#include <limits.h>
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

/** @brief Shared counter and release/acquire publication state. */
static atomic_int counter;
static atomic_int published;
static int payload;
/** @brief Serialize a second counter through the atomic-flag interface. */
static atomic_flag gate = ATOMIC_FLAG_INIT;
static int protected_counter;

/** @brief Exercise all worker-side operations without reporting assertions concurrently. */
static void exercise(void) {
  while (!atomic_load_explicit(&published, memory_order_acquire)) {}
  if (payload != 12345) abort();
  for (int i = 0; i < 10000; ++i) {
    atomic_fetch_add_explicit(&counter, 1, memory_order_relaxed);
    while (atomic_flag_test_and_set_explicit(&gate, memory_order_acquire)) {}
    ++protected_counter;
    atomic_flag_clear_explicit(&gate, memory_order_release);
  }
}
#ifdef _WIN32
/** @brief Win32 worker entry. */
static DWORD WINAPI worker(void* unused) { (void)unused; exercise(); return 0; }
#else
/** @brief POSIX worker entry. */
static void* worker(void* unused) { (void)unused; exercise(); return NULL; }
#endif

int main(void) {
  atomic_int integer;
  atomic_init(&integer, 7);
  int expected = 6;
  CHECK(!atomic_compare_exchange_strong(&integer, &expected, 9));
  CHECK(expected == 7);
  CHECK(atomic_compare_exchange_weak(&integer, &expected, 9));
  CHECK(atomic_load(&integer) == 9);
  atomic_store(&integer, INT_MAX);
  CHECK(atomic_fetch_add(&integer, 1) == INT_MAX);
  CHECK(atomic_load(&integer) == INT_MIN);
  CHECK(atomic_fetch_sub(&integer, 1) == INT_MIN);
  CHECK(atomic_load(&integer) == INT_MAX);
  DATAMUNGE_ATOMIC(uint64_t) wide = UINT64_MAX;
  CHECK(atomic_fetch_add(&wide, 1) == UINT64_MAX);
  CHECK(atomic_load(&wide) == 0);
  DATAMUNGE_ATOMIC(uint8_t) byte = UINT8_MAX;
  DATAMUNGE_ATOMIC(uint16_t) half = UINT16_MAX;
  CHECK(atomic_fetch_add(&byte, 1) == UINT8_MAX);
  CHECK(atomic_load(&byte) == 0);
  CHECK(atomic_fetch_add(&half, 1) == UINT16_MAX);
  CHECK(atomic_load(&half) == 0);
  atomic_int* once = &integer;
  int delta = 0;
  atomic_store(&integer, 0);
  CHECK(atomic_fetch_add(once++, ++delta) == 0);
  CHECK(once == &integer + 1 && delta == 1 && atomic_load(&integer) == 1);
  int one, two;
  DATAMUNGE_ATOMIC(int*) pointer = &one;
  int* wanted = &two;
  CHECK(!atomic_compare_exchange_strong(&pointer, &wanted, &two));
  CHECK(wanted == &one);
  CHECK(atomic_compare_exchange_strong(&pointer, &wanted, &two));
  CHECK(atomic_load_explicit(&pointer, memory_order_acquire) == &two);
  atomic_bool flag;
  atomic_init(&flag, false);
  bool wanted_flag = false;
  CHECK(atomic_compare_exchange_strong(&flag, &wanted_flag, true));
  CHECK(atomic_load(&flag));
  for (int round = 0; round < 3; ++round) {
    atomic_store(&counter, 0);
    atomic_store(&published, 0);
    protected_counter = 0;
#ifdef _WIN32
    HANDLE threads[4];
    for (int i = 0; i < 4; ++i) {
      threads[i] = CreateThread(NULL, 0, worker, NULL, 0, NULL);
      if (!threads[i]) return 1;
    }
#else
    pthread_t threads[4];
    for (int i = 0; i < 4; ++i)
      if (pthread_create(&threads[i], NULL, worker, NULL)) return 1;
#endif
    payload = 12345;
    atomic_store_explicit(&published, 1, memory_order_release);
    for (int i = 0; i < 4; ++i) {
#ifdef _WIN32
      CHECK(WaitForSingleObject(threads[i], 30000) == WAIT_OBJECT_0);
      CloseHandle(threads[i]);
#else
      CHECK(pthread_join(threads[i], NULL) == 0);
#endif
    }
    CHECK(atomic_load(&counter) == 40000);
    CHECK(protected_counter == 40000);
  }
  return check_finish();
}
