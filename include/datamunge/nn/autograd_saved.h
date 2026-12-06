/** @file autograd_saved.h
 *  @brief Recording state and versioned tensor captures for reverse-mode differentiation. */
#ifndef DATAMUNGE_NN_AUTOGRAD_SAVED_H
#define DATAMUNGE_NN_AUTOGRAD_SAVED_H

#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Whether the calling thread records gradients. The initial value is true. */
DATAMUNGE_C_API bool datamunge_nn_autograd_grad_enabled(void);

/** @brief Set recording mode on the calling thread. */
DATAMUNGE_C_API void datamunge_nn_autograd_set_grad_enabled(bool enabled);

/** @brief Acquire the next process-wide node sequence number. */
DATAMUNGE_C_API uint64_t datamunge_nn_autograd_next_sequence(void);

/** @brief Read the next sequence number without advancing it, for checkpoint boundaries. */
DATAMUNGE_C_API uint64_t datamunge_nn_autograd_sequence_boundary(void);

/** @brief Whether the calling thread is inside a recomputation. */
DATAMUNGE_C_API bool datamunge_nn_autograd_in_recompute(void);

/** @brief Enter one nested recomputation scope on the calling thread. */
DATAMUNGE_C_API void datamunge_nn_autograd_begin_recompute(void);

/** @brief Leave one recomputation scope on the same thread. */
DATAMUNGE_C_API void datamunge_nn_autograd_end_recompute(void);

/** @brief An owned capture of a tensor at a particular storage version.
 *  Initialize to zero, replace with datamunge_nn_SavedTensor_save() and release with
 *  datamunge_nn_SavedTensor_clear(). Copying the struct does not retain its tensor. */
typedef struct datamunge_nn_SavedTensor {
  datamunge_nn_Tensor* tensor; /**< Retained tensor, or null for an undefined capture. */
  uint64_t version;           /**< The shared storage version at capture time. */
} datamunge_nn_SavedTensor;

/** @brief Replace a capture, retaining tensor and taking its current version.
 *  @param saved Initialized capture to replace.
 *  @param tensor Borrowed tensor, or null to clear the capture. */
DATAMUNGE_C_API void datamunge_nn_SavedTensor_save(datamunge_nn_SavedTensor* saved, datamunge_nn_Tensor* tensor);

/** @brief Borrow a captured tensor after checking its storage version.
 *  @param saved Initialized capture.
 *  @param out Receives the borrowed handle, or null for an undefined capture, on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_LOGIC_ERROR for a changed version, or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_SavedTensor_get(
    const datamunge_nn_SavedTensor* saved, datamunge_nn_Tensor** out);

/** @brief Release a capture. Clearing an empty capture or null pointer is harmless. */
DATAMUNGE_C_API void datamunge_nn_SavedTensor_clear(datamunge_nn_SavedTensor* saved);

DATAMUNGE_C_END
#endif
