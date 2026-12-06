/** @file memory_test.c
 *  @brief C tests for tensor storage accounting and peak reset. */
#include <datamunge/nn/memory.h>
#include "../check.h"

int main(void) {
  const int64_t live = datamunge_nn_live_memory_bytes();
  const int64_t count = datamunge_nn_live_storage_count();
  const int64_t total = datamunge_nn_total_allocated_bytes();
  datamunge_nn_reset_peak_memory();
  CHECK(datamunge_nn_peak_memory_bytes() == live);
  datamunge_nn_note_storage_alloc(0);
  CHECK(datamunge_nn_live_storage_count() == count + 1);
  CHECK(datamunge_nn_live_memory_bytes() == live);
  datamunge_nn_note_storage_alloc(64);
  datamunge_nn_note_storage_alloc(32);
  CHECK(datamunge_nn_live_storage_count() == count + 3);
  CHECK(datamunge_nn_live_memory_bytes() == live + 96);
  CHECK(datamunge_nn_total_allocated_bytes() == total + 96);
  CHECK(datamunge_nn_peak_memory_bytes() == live + 96);
  datamunge_nn_note_storage_free(64);
  CHECK(datamunge_nn_live_memory_bytes() == live + 32);
  CHECK(datamunge_nn_peak_memory_bytes() == live + 96);
  datamunge_nn_reset_peak_memory();
  CHECK(datamunge_nn_peak_memory_bytes() == live + 32);
  datamunge_nn_note_storage_free(32);
  datamunge_nn_note_storage_free(0);
  CHECK(datamunge_nn_live_memory_bytes() == live);
  CHECK(datamunge_nn_live_storage_count() == count);
  CHECK(datamunge_nn_total_allocated_bytes() == total + 96);
  return check_finish();
}
