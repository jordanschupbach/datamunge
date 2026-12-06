/** @file autograd_saved.c
 *  @brief Native recording state and the lifetime of saved tensor references. */
#include <datamunge/nn/autograd_saved.h>

#include "../base/platform/thread.h"

#include "autograd_saved_impl.h"

/** @brief Per-thread autograd mode and checkpoint activity. */
typedef struct AutogradThread {
  bool grad_enabled; /**< Whether this thread records gradients. */
  size_t recompute_depth; /**< Number of active recomputation scopes. */
} AutogradThread;

DATAMUNGE_THREAD_STORAGE(AutogradThread, autograd_storage, {true, 0})

/** @brief Return the mutable thread state required by autograd mode operations. */
static AutogradThread* autograd_thread(void) {
  return datamunge_thread_require(autograd_storage());
}
static atomic_uint_least64_t next_sequence = 1;

bool datamunge_nn_autograd_grad_enabled(void) { return autograd_thread()->grad_enabled; }
void datamunge_nn_autograd_set_grad_enabled(bool enabled) { autograd_thread()->grad_enabled = enabled; }

uint64_t datamunge_nn_autograd_next_sequence(void) {
  return atomic_fetch_add_explicit(&next_sequence, 1, memory_order_relaxed);
}

uint64_t datamunge_nn_autograd_sequence_boundary(void) {
  return atomic_load_explicit(&next_sequence, memory_order_relaxed);
}

bool datamunge_nn_autograd_in_recompute(void) { return autograd_thread()->recompute_depth != 0; }
void datamunge_nn_autograd_begin_recompute(void) { ++autograd_thread()->recompute_depth; }
void datamunge_nn_autograd_end_recompute(void) {
  AutogradThread* thread = autograd_thread();
  if (thread->recompute_depth)
    --thread->recompute_depth;
}

void datamunge_nn_SavedTensor_save(datamunge_nn_SavedTensor* saved, datamunge_nn_Tensor* tensor) {
  datamunge_nn_SavedTensor replacement = {0};
  if (tensor) {
    datamunge_nn_Tensor_retain(tensor);
    replacement.tensor = tensor;
    replacement.version = datamunge_nn_Tensor_version(tensor);
  }
  datamunge_nn_Tensor_release(saved->tensor);
  *saved = replacement;
}

datamunge_status datamunge_nn_SavedTensor_get(
    const datamunge_nn_SavedTensor* saved, datamunge_nn_Tensor** out) {
  if (!saved || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "autograd: missing saved tensor or result");
  if (saved->tensor && !datamunge_nn_saved_version_matches(saved->version, datamunge_nn_Tensor_version(saved->tensor)))
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
                           "autograd: a tensor saved for backward was modified in place after it was saved");
  *out = saved->tensor;
  return DATAMUNGE_OK;
}

void datamunge_nn_SavedTensor_clear(datamunge_nn_SavedTensor* saved) {
  if (saved)
    datamunge_nn_SavedTensor_save(saved, NULL);
}
