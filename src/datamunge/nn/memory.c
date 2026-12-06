/** @file memory.c
 *  @brief Process-wide relaxed atomic accounting for tensor-buffer lifetimes. */
#include <datamunge/nn/memory.h>
#include "../base/platform/atomic.h"

/** @brief Sum of logical bytes currently owned by tensor buffers. */
static DATAMUNGE_ATOMIC(int64_t) live_bytes;
/** @brief Largest observed live-byte count since the last reset. */
static DATAMUNGE_ATOMIC(int64_t) peak_bytes;
/** @brief Cumulative logical size of allocated buffers. */
static DATAMUNGE_ATOMIC(int64_t) allocated_total;
/** @brief Count of live buffers, including zero-byte buffers. */
static DATAMUNGE_ATOMIC(int64_t) live_count;

void datamunge_nn_note_storage_alloc(int64_t nbytes) {
  atomic_fetch_add_explicit(&live_count, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&allocated_total, nbytes, memory_order_relaxed);
  const int64_t now = atomic_fetch_add_explicit(&live_bytes, nbytes, memory_order_relaxed) + nbytes;
  int64_t peak = atomic_load_explicit(&peak_bytes, memory_order_relaxed);
  while (now > peak &&
         !atomic_compare_exchange_weak_explicit(
             &peak_bytes, &peak, now, memory_order_relaxed, memory_order_relaxed)) {
  }
}

void datamunge_nn_note_storage_free(int64_t nbytes) {
  atomic_fetch_sub_explicit(&live_count, 1, memory_order_relaxed);
  atomic_fetch_sub_explicit(&live_bytes, nbytes, memory_order_relaxed);
}

int64_t datamunge_nn_live_memory_bytes(void) {
  return atomic_load_explicit(&live_bytes, memory_order_relaxed);
}

int64_t datamunge_nn_peak_memory_bytes(void) {
  return atomic_load_explicit(&peak_bytes, memory_order_relaxed);
}

void datamunge_nn_reset_peak_memory(void) {
  atomic_store_explicit(&peak_bytes, datamunge_nn_live_memory_bytes(), memory_order_relaxed);
}

int64_t datamunge_nn_total_allocated_bytes(void) {
  return atomic_load_explicit(&allocated_total, memory_order_relaxed);
}

int64_t datamunge_nn_live_storage_count(void) {
  return atomic_load_explicit(&live_count, memory_order_relaxed);
}
