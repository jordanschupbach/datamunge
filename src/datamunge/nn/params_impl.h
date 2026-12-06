/** @file params_impl.h
 *  @brief Native parameter adapters shared with the C++ Tensor wrapper. */
#ifndef DATAMUNGE_NN_PARAMS_IMPL_H
#define DATAMUNGE_NN_PARAMS_IMPL_H

#include <datamunge/nn/detail/farmhash_fingerprint.h>
#include <datamunge/nn/params.h>
#include <string.h>

#include "shape_impl.h"

DATAMUNGE_C_BEGIN

/** @brief Format the existing diagnostic for a parameter shape mismatch. */
typedef enum datamunge_nn_ParameterShapeError {
  DATAMUNGE_NN_PARAM_LOOKUP,     /**< Existing parameter requested with a different shape. */
  DATAMUNGE_NN_PARAM_INITIALIZE, /**< Initializer returned the wrong shape. */
  DATAMUNGE_NN_PARAM_SET         /**< In-place replacement would change the shape. */
} datamunge_nn_ParameterShapeError;

/** @brief Report a parameter shape mismatch using the caller's operation wording. */
datamunge_status datamunge_nn_parameter_shape_error(
    datamunge_nn_ParameterShapeError kind,
    datamunge_text                   name,
    datamunge_nn_ShapeSpan           actual,
    datamunge_nn_ShapeSpan           expected);

/** @brief Report a lookup of an absent parameter. */
datamunge_status datamunge_nn_parameter_missing(datamunge_text name);

/** @brief Validate flat input length with the existing Tensor frontend diagnostic. */
datamunge_status datamunge_nn_parameter_check_flat(size_t supplied, size_t expected);

/** @brief Derive the store's initializer stream seed and validate its dtype. */
datamunge_status datamunge_nn_parameter_seed(uint64_t seed, int dtype, uint64_t* derived);

/** @brief Sum shape products and check the result before publishing the count. */
static inline datamunge_status datamunge_nn_parameter_count_inline(
    const datamunge_nn_ParameterView* store,
    size_t*                           count,
    bool                              validate) {
  uint64_t total = 0;
  for (size_t index = 0; index < store->names.size; ++index) {
    const datamunge_nn_ShapeSpan shape    = store->shape_at(store->tensors, index);
    int64_t                      elements = 0;
    if (!validate && shape.rank == 1) {
      elements = shape.dims[0];
    } else {
      if (validate && shape.rank && !shape.dims)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing shape dimensions");
      DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape.dims, shape.rank, &elements));
    }
    if ((uint64_t)elements > INT64_MAX - total || (uint64_t)elements > SIZE_MAX - total)
      return datamunge_error(DATAMUNGE_OVERFLOW, "ParameterStore: parameter count overflow");
    total += (uint64_t)elements;
  }
  *count = (size_t)total;
  return DATAMUNGE_OK;
}

/** @brief Validate orthogonal geometry before allocating the Tensor output. */
datamunge_status datamunge_nn_initializer_orthogonal_size(
    datamunge_nn_ShapeSpan shape,
    int64_t*               count);

/** @brief Obtain the first probe for a name and a power-of-two capacity. */
static inline size_t datamunge_nn_parameter_bucket(datamunge_text key, size_t capacity) {
  return (size_t)datamunge_nn_farmhash_fingerprint64(key.data, key.size) & (capacity - 1);
}

/** @brief Probe a native index, optionally checking the caller's bucket and name metadata. */
static inline datamunge_status datamunge_nn_parameter_probe(
    datamunge_nn_ParameterNames names,
    datamunge_text              key,
    size_t*                     index,
    size_t*                     bucket,
    bool                        validate) {
  size_t found = names.size, slot = 0;
  if (names.capacity) {
    slot          = datamunge_nn_parameter_bucket(key, names.capacity);
    size_t probes = 0;
    while (names.buckets[slot]) {
      const size_t entry = names.buckets[slot] - 1;
      if (validate && (entry >= names.size || probes++ >= names.size))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: invalid name bucket");
      const datamunge_text name = names.name_at(names.user, entry);
      if (validate && name.size && !name.data)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParameterStore: missing name bytes");
      if (name.size == key.size && (!key.size || memcmp(name.data, key.data, key.size) == 0)) {
        found = entry;
        break;
      }
      slot = (slot + 1) & (names.capacity - 1);
    }
  }
  *index = found;
  if (bucket)
    *bucket = slot;
  return DATAMUNGE_OK;
}

DATAMUNGE_C_END
#endif
