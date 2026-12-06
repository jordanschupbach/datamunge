/** @file atomic.c
 *  @brief Serialized fallback for the private atomics subset on Windows TinyCC.
 *
 *  A single lock orders operations across translation units and atomic objects.
 *  The lock uses x86/x64 exchange (a full hardware and compiler barrier), not
 *  volatile loads/stores as a substitute for synchronization. Other platforms
 *  can force this backend for testing and use a statically initialized pthread mutex.
 */
#include "atomic.h"
#ifdef DATAMUNGE_SOFTWARE_ATOMICS
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#if !defined(__i386__) && !defined(__x86_64__)
#error Software atomics on Windows require x86 or x64 TinyCC
#endif
/** @brief Shared lock word, acquired/released only by hardware exchange. */
static int atomic_gate;
/** @brief Exchange the lock word with a full hardware/compiler barrier. */
static int exchange_gate(int value) {
  __asm__ __volatile__("xchgl %0, %1" : "+r"(value), "+m"(atomic_gate) : : "memory");
  return value;
}
/** @brief Acquire the common total-order lock, yielding while contended. */
static void atomic_enter(void) { while (exchange_gate(1)) Sleep(0); }
/** @brief Publish writes and release the common total-order lock. */
static void atomic_leave(void) { (void)exchange_gate(0); }
#else
#include <pthread.h>
/** @brief Statically initialized shared lock for forced-backend testing on POSIX. */
static pthread_mutex_t atomic_gate = PTHREAD_MUTEX_INITIALIZER;
/** @brief Acquire the common total-order lock. */
static void atomic_enter(void) { if (pthread_mutex_lock(&atomic_gate)) abort(); }
/** @brief Release the common total-order lock. */
static void atomic_leave(void) { if (pthread_mutex_unlock(&atomic_gate)) abort(); }
#endif

void datamunge_atomic_read(const void* object, void* result, size_t bytes) {
  atomic_enter();
  memcpy(result, object, bytes);
  atomic_leave();
}
void datamunge_atomic_write(void* object, const void* value, size_t bytes) {
  atomic_enter();
  memcpy(object, value, bytes);
  atomic_leave();
}
bool datamunge_atomic_compare(void* object, void* expected, const void* desired, size_t bytes) {
  atomic_enter();
  const bool equal = memcmp(object, expected, bytes) == 0;
  if (equal) memcpy(object, desired, bytes);
  else memcpy(expected, object, bytes);
  atomic_leave();
  return equal;
}
void datamunge_atomic_add(void* object, uint64_t operand, bool subtract, void* result, size_t bytes) {
  atomic_enter();
  memcpy(result, object, bytes);
  /* Unsigned arithmetic wraps without invoking signed-overflow UB. memcpy
   * preserves the representation of signed two's-complement counters. */
#define UPDATE(width) do { \
    uint##width##_t value; memcpy(&value, object, sizeof value); \
    value = (uint##width##_t)(subtract ? (uint64_t)value - operand : (uint64_t)value + operand); \
    memcpy(object, &value, sizeof value); \
  } while (0)
  switch (bytes) {
    case 1: UPDATE(8); break;
    case 2: UPDATE(16); break;
    case 4: UPDATE(32); break;
    case 8: UPDATE(64); break;
    default: abort();
  }
#undef UPDATE
  atomic_leave();
}
bool datamunge_atomic_flag_set(atomic_flag* flag) {
  atomic_enter();
  const bool previous = *flag;
  *flag = true;
  atomic_leave();
  return previous;
}
#endif
