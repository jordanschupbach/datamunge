/** @file derivatives.c
 *  @brief Native derivative orchestration over differentiable tensor primitives. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/derivatives.h>

#include "dtype_impl.h"

/** @brief Short aliases for the backend and its owned or borrowed tensor handles. */
typedef datamunge_nn_DerivativeBackend Backend;
/** @brief Opaque tensor handle from the backend. */
typedef datamunge_nn_DerivativeValue Value;

/** @brief Destroy one owned reference if present. */
static void release(const Backend* backend, Value value) {
  if (value)
    backend->release(backend->user, value);
}

/** @brief Reject different axis lengths before starting a product. */
static datamunge_status same_shape(const Backend* backend, Value a, Value b, const char* name) {
  datamunge_nn_DerivativeShape x, y;
  DATAMUNGE_TRY(backend->shape(backend->user, a, &x));
  DATAMUNGE_TRY(backend->shape(backend->user, b, &y));
  if (x.rank != y.rank)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: shape mismatch", name);
  for (size_t i = 0; i < x.rank; ++i)
    if (x.axes[i] != y.axes[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: shape mismatch", name);
  return DATAMUNGE_OK;
}

/** @brief Evaluate a scalar function and normalize its one-element result to rank zero. */
static datamunge_status
scalar_value(const Backend* backend, Value x, const char* name, Value* out) {
  Value value = NULL;
  DATAMUNGE_TRY(backend->eval(backend->user, x, &value));
  int64_t          count  = 0;
  datamunge_status status = backend->count(backend->user, value, &count);
  if (status == DATAMUNGE_OK) {
    if (count != 1)
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: f must return one element", name);
    else
      status = backend->reshape(backend->user, value, NULL, 0, out);
  }
  release(backend, value);
  return status;
}

/** @brief Differentiate a tracked result and materialize zero for an unused input. */
static datamunge_status backward_or_zeros(
    const Backend* backend,
    Value          y,
    Value          x,
    Value          seed,
    bool           create,
    bool           retain,
    Value*         out) {
  Value gradient = NULL;
  DATAMUNGE_TRY(backend->gradient(backend->user, y, x, seed, create, retain, &gradient));
  if (!gradient)
    return backend->zeros(backend->user, x, DATAMUNGE_NN_DERIVATIVE_ZEROS_LIKE, out);
  *out = gradient;
  return DATAMUNGE_OK;
}

/** @brief Return the derivative, or a correctly shaped zero for a constant or unused input. */
static datamunge_status
grad_or_zeros(const Backend* backend, Value y, Value x, Value seed, bool create, Value* out) {
  bool tracked = false;
  DATAMUNGE_TRY(backend->tracked(backend->user, y, &tracked));
  if (!tracked)
    return backend->zeros(backend->user, x, DATAMUNGE_NN_DERIVATIVE_ZEROS_LIKE, out);
  return backward_or_zeros(backend, y, x, seed, create, false, out);
}

/** @brief Compute the first reverse pass and its distinct options for each product. */
static datamunge_status product(
    const Backend*              backend,
    datamunge_nn_DerivativeKind kind,
    Value                       leaf,
    Value                       value,
    Value                       vector,
    Value*                      result) {
  if (kind == DATAMUNGE_NN_VJP)
    DATAMUNGE_TRY(same_shape(backend, value, vector, "vjp"));
  Value            seed = NULL, gradient = NULL, direction = NULL, scalar = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (kind == DATAMUNGE_NN_VJP)
    status = backend->detach(backend->user, vector, &seed);
  else if (kind == DATAMUNGE_NN_JVP)
    status = backend->zeros(backend->user, value, DATAMUNGE_NN_DERIVATIVE_ZERO_LEAF, &seed);
  if (status == DATAMUNGE_OK)
    status = grad_or_zeros(backend, value, leaf, seed, kind != DATAMUNGE_NN_VJP, &gradient);
  if (status == DATAMUNGE_OK) {
    if (kind == DATAMUNGE_NN_VJP) {
      *result  = gradient;
      gradient = NULL;
    } else {
      status = backend->detach(backend->user, vector, &direction);
      if (status == DATAMUNGE_OK)
        status = backend->inner(backend->user, gradient, direction, &scalar);
      if (status == DATAMUNGE_OK)
        status = grad_or_zeros(
            backend, scalar, kind == DATAMUNGE_NN_JVP ? seed : leaf, NULL, false, result);
    }
  }
  release(backend, scalar);
  release(backend, direction);
  release(backend, gradient);
  release(backend, seed);
  return status;
}

/** @brief Run one retained reverse pass with a one-hot output cotangent. */
static datamunge_status jacobian_row(
    const Backend* backend,
    Value          y,
    Value          leaf,
    int64_t        index,
    int64_t        width,
    Value*         out) {
  bool tracked = false;
  DATAMUNGE_TRY(backend->tracked(backend->user, y, &tracked));
  if (!tracked)
    return backend->zeros(backend->user, leaf, DATAMUNGE_NN_DERIVATIVE_FLAT_ZEROS, out);
  Value seed = NULL, gradient = NULL;
  DATAMUNGE_TRY(backend->basis(backend->user, y, index, &seed));
  datamunge_status status = backward_or_zeros(backend, y, leaf, seed, false, true, &gradient);
  if (status == DATAMUNGE_OK)
    status = backend->reshape(backend->user, gradient, &width, 1, out);
  release(backend, gradient);
  release(backend, seed);
  return status;
}

/** @brief Assemble Jacobian rows in flattened output order. */
static datamunge_status matrix(const Backend* backend, Value y, Value leaf, Value* out) {
  int64_t m = 0, n = 0;
  DATAMUNGE_TRY(backend->count(backend->user, y, &m));
  DATAMUNGE_TRY(backend->count(backend->user, leaf, &n));
  Value local[16];
  if (m < 0 || n < 0 || (uint64_t)m > SIZE_MAX / sizeof(*local))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jacobian: too many rows");
  const size_t count = (size_t)m;
  Value*       rows =
      count <= sizeof(local) / sizeof(*local) ? local : datamunge_alloc(count * sizeof(*rows));
  if (!rows)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "jacobian: allocating rows");
  datamunge_status status   = DATAMUNGE_OK;
  size_t           built    = 0;
  Value            repeated = NULL;
  if (count) {
    bool tracked = false;
    status       = backend->tracked(backend->user, y, &tracked);
    if (status == DATAMUNGE_OK && !tracked) {
      status = backend->zeros(backend->user, leaf, DATAMUNGE_NN_DERIVATIVE_FLAT_ZEROS, &repeated);
      if (status == DATAMUNGE_OK)
        for (size_t i = 0; i < count; ++i)
          rows[i] = repeated;
    }
  }
  if (status == DATAMUNGE_OK && !repeated) {
    for (; built < count; ++built) {
      status = jacobian_row(backend, y, leaf, (int64_t)built, n, &rows[built]);
      if (status != DATAMUNGE_OK)
        break;
    }
  }
  if (status == DATAMUNGE_OK)
    status = backend->stack(backend->user, rows, count, out);
  release(backend, repeated);
  while (built)
    release(backend, rows[--built]);
  if (rows != local)
    datamunge_free(rows);
  return status;
}

/** @brief Check that the tensor backend can supply every derivative primitive. */
static bool valid_backend(const Backend* b) {
  return b && b->leaf && b->eval && b->shape && b->count && b->tracked && b->detach && b->zeros &&
         b->reshape && b->basis && b->gradient && b->inner && b->stack && b->release;
}

/** @brief Evaluate and discard a scalar result before recording the Hessian. */
static datamunge_status validate_hessian(const Backend* backend, Value x) {
  Value leaf = NULL, scalar = NULL;
  DATAMUNGE_TRY(backend->leaf(backend->user, x, &leaf));
  const datamunge_status status = scalar_value(backend, leaf, "hessian", &scalar);
  release(backend, scalar);
  release(backend, leaf);
  return status;
}

datamunge_status datamunge_nn_derivative(
    datamunge_nn_DerivativeKind kind,
    const Backend*              backend,
    Value                       x,
    Value                       direction,
    Value*                      out) {
  if ((unsigned)kind > DATAMUNGE_NN_HVP || !valid_backend(backend) || !x || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "derivative: invalid operator or backend");
  if ((kind == DATAMUNGE_NN_VJP || kind == DATAMUNGE_NN_JVP || kind == DATAMUNGE_NN_HVP) &&
      !direction)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "derivative: missing product direction");
  if (kind == DATAMUNGE_NN_JVP || kind == DATAMUNGE_NN_HVP)
    DATAMUNGE_TRY(same_shape(backend, x, direction, kind == DATAMUNGE_NN_JVP ? "jvp" : "hvp"));
  if (kind == DATAMUNGE_NN_HESSIAN)
    DATAMUNGE_TRY(validate_hessian(backend, x));

  Value leaf = NULL, value = NULL, gradient = NULL;
  DATAMUNGE_TRY(backend->leaf(backend->user, x, &leaf));
  datamunge_status status;
  if (kind == DATAMUNGE_NN_HESSIAN || kind == DATAMUNGE_NN_HVP)
    status = scalar_value(backend, leaf, kind == DATAMUNGE_NN_HESSIAN ? "hessian" : "hvp", &value);
  else
    status = backend->eval(backend->user, leaf, &value);
  if (status == DATAMUNGE_OK) {
    if (kind == DATAMUNGE_NN_HESSIAN) {
      status = grad_or_zeros(backend, value, leaf, NULL, true, &gradient);
      release(backend, value);
      value = NULL;
      if (status == DATAMUNGE_OK)
        status = matrix(backend, gradient, leaf, out);
    } else if (kind == DATAMUNGE_NN_JACOBIAN)
      status = matrix(backend, value, leaf, out);
    else
      status = product(backend, kind, leaf, value, direction, out);
  }
  release(backend, gradient);
  release(backend, value);
  release(backend, leaf);
  return status;
}

datamunge_status datamunge_nn_derivative_seed(int dtype, int64_t count, int64_t index, void* out) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width || !out || index < 0 || index >= count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jacobian: invalid seed index or dtype");
  if ((uint64_t)count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "jacobian: seed extent overflow");
  uint8_t* bytes = out;
  memset(bytes, 0, (size_t)count * width);
  return datamunge_nn_dtype_scalar_pattern_inline(dtype, 1, false, bytes + (size_t)index * width);
}
