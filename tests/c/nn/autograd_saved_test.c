/** @file autograd_saved_test.c
 *  @brief Saved tensor lifetime, versioned writes and thread-local recording. */
#include <datamunge/nn/autograd_saved.h>
#include <datamunge/nn/memory.h>
#include "../../../src/datamunge/base/platform/thread.h"
#include "../check.h"

static int worker(void* user) {
  (void)user;
  if (!datamunge_nn_autograd_grad_enabled() || datamunge_nn_autograd_in_recompute())
    return 1;
  datamunge_nn_autograd_set_grad_enabled(false);
  datamunge_nn_autograd_begin_recompute();
  return datamunge_nn_autograd_grad_enabled() || !datamunge_nn_autograd_in_recompute();
}

int main(void) {
  CHECK(datamunge_nn_autograd_grad_enabled());
  datamunge_nn_autograd_set_grad_enabled(false);
  CHECK(!datamunge_nn_autograd_grad_enabled());
  datamunge_nn_autograd_begin_recompute();
  datamunge_nn_autograd_begin_recompute();
  datamunge_nn_autograd_end_recompute();
  CHECK(datamunge_nn_autograd_in_recompute());
  datamunge_thread* thread = NULL;
  CHECK_OK(datamunge_thread_start(&thread, worker, NULL));
  int result = -1;
  if (thread)
    CHECK_OK(datamunge_thread_join(thread, &result));
  CHECK(result == 0);
  CHECK(!datamunge_nn_autograd_grad_enabled() && datamunge_nn_autograd_in_recompute());
  datamunge_nn_autograd_end_recompute();
  CHECK(!datamunge_nn_autograd_in_recompute());
  datamunge_nn_autograd_set_grad_enabled(true);
  const uint64_t first = datamunge_nn_autograd_sequence_boundary();
  CHECK(datamunge_nn_autograd_next_sequence() == first);
  CHECK(datamunge_nn_autograd_next_sequence() == first + 1);
  CHECK(datamunge_nn_autograd_sequence_boundary() == first + 2);

  const int64_t before = datamunge_nn_live_memory_bytes();
  datamunge_compute_Context* cpu = NULL;
  CHECK_OK(datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CPU, 0}, 1, &cpu));
  datamunge_nn_Tensor *tensor = NULL, *view = NULL, *scalar = NULL;
  CHECK_OK(datamunge_nn_Tensor_empty(cpu, (int64_t[]){2, 3}, 2, DATAMUNGE_NN_INT32, &tensor));
  CHECK_OK(datamunge_nn_Tensor_view(tensor, (int64_t[]){3}, (int64_t[]){-1}, 1, 2, &view));
  CHECK_OK(datamunge_nn_Tensor_empty(cpu, NULL, 0, DATAMUNGE_NN_FLOAT64, &scalar));
  CHECK(datamunge_nn_Tensor_version(tensor) == 0 && datamunge_nn_Tensor_version(view) == 0);
  CHECK_OK(datamunge_nn_Tensor_fill(scalar, -3.7));
  CHECK_OK(datamunge_nn_Tensor_copy(tensor, scalar));
  CHECK(datamunge_nn_Tensor_version(tensor) == 1 && datamunge_nn_Tensor_version(view) == 1);
  double value = 0;
  CHECK_OK(datamunge_nn_Tensor_at(view, (int64_t[]){0}, 1, &value));
  CHECK(value == -3);

  datamunge_nn_SavedTensor saved = {0};
  datamunge_nn_Tensor* found = NULL;
  CHECK_OK(datamunge_nn_SavedTensor_get(&saved, &found));
  CHECK(found == NULL);
  datamunge_nn_SavedTensor_save(&saved, view);
  CHECK_OK(datamunge_nn_SavedTensor_get(&saved, &found));
  CHECK(found == view);
  CHECK_STATUS(datamunge_nn_Tensor_copy(scalar, view), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(datamunge_nn_Tensor_version(scalar) == 1 && datamunge_nn_Tensor_version(view) == 1);
  CHECK_OK(datamunge_nn_Tensor_fill(view, 2.5));
  CHECK(datamunge_nn_Tensor_version(tensor) == 2);
  CHECK_STATUS(datamunge_nn_SavedTensor_get(&saved, &found), DATAMUNGE_LOGIC_ERROR);
  CHECK(found == view);

  CHECK_OK(datamunge_nn_Tensor_copy(tensor, view));
  CHECK(datamunge_nn_Tensor_version(tensor) == 3);
  CHECK_OK(datamunge_nn_Tensor_at(tensor, (int64_t[]){1, 1}, 2, &value));
  CHECK(value == 2);
  datamunge_nn_SavedTensor_save(&saved, found);
  datamunge_nn_Tensor_release(view);
  datamunge_nn_Tensor_release(scalar);
  datamunge_nn_Tensor_release(tensor);
  datamunge_compute_Context_release(cpu);
  CHECK(datamunge_nn_live_memory_bytes() == before + 24);
  CHECK_OK(datamunge_nn_SavedTensor_get(&saved, &found));
  CHECK_OK(datamunge_nn_Tensor_at(found, (int64_t[]){-1}, 1, &value));
  CHECK(value == 2);
  datamunge_nn_Tensor_mark_modified(found);
  CHECK_STATUS(datamunge_nn_SavedTensor_get(&saved, &found), DATAMUNGE_LOGIC_ERROR);
  datamunge_nn_SavedTensor_clear(&saved);
  datamunge_nn_SavedTensor_clear(&saved);
  CHECK(datamunge_nn_live_memory_bytes() == before);
  CHECK_OK(datamunge_nn_SavedTensor_get(&saved, &found));
  CHECK(found == NULL);
  return check_finish();
}
