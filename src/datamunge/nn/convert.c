/** @file convert.c
 *  @brief Copy and convert numeric tensors between the NN and linear algebra layouts. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/convert.h>
#include <datamunge/nn/shape.h>
#include <string.h>

/** @brief Map the two numeric linear algebra dtypes to their NN codes. */
static datamunge_status numeric_dtype(const datamunge_linalg_Tensor* input, int* dtype) {
  if (!input)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "from_linalg: missing input tensor");
  switch (datamunge_linalg_Tensor_dtype(input)) {
    case DATAMUNGE_LINALG_TENSOR_FLOAT64:
      *dtype = DATAMUNGE_NN_FLOAT64;
      return DATAMUNGE_OK;
    case DATAMUNGE_LINALG_TENSOR_BOOL:
      *dtype = DATAMUNGE_NN_BOOL;
      return DATAMUNGE_OK;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "from_linalg: string tensors cannot be converted");
  }
}

datamunge_status datamunge_nn_from_linalg_shape(
    const datamunge_linalg_Tensor* input, int64_t* shape, size_t rank, int* dtype) {
  if (!dtype || (rank && !shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "from_linalg: missing shape or dtype buffer");
  DATAMUNGE_TRY(numeric_dtype(input, dtype));
  if (rank != datamunge_linalg_Tensor_ndim(input))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "from_linalg: rank mismatch");
  const size_t* dimensions = datamunge_linalg_Tensor_shape(input);
  for (size_t i = 0; i < rank; ++i) {
#if SIZE_MAX > INT64_MAX
    if (dimensions[i] > INT64_MAX)
      return datamunge_error(DATAMUNGE_OVERFLOW, "from_linalg: tensor axis exceeds INT64_MAX");
#endif
    shape[i] = (int64_t)dimensions[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_from_linalg_copy(
    const datamunge_linalg_Tensor* input, void* output, size_t output_bytes) {
  int dtype = 0;
  DATAMUNGE_TRY(numeric_dtype(input, &dtype));
  const size_t count = datamunge_linalg_Tensor_size(input);
  if (!count)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "from_linalg: missing destination buffer");
  const size_t width = datamunge_nn_dtype_size(dtype);
  if (count > output_bytes / width)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "from_linalg: destination buffer too small");
  const void* source = datamunge_linalg_Tensor_numeric_data(input);
  if (dtype == DATAMUNGE_NN_BOOL) {
    const uint8_t* in = source;
    uint8_t* out = output;
    for (size_t i = 0; i < count; ++i)
      out[i] = in[i] != 0;
  } else {
    memcpy(output, source, count * width);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_to_linalg(
    const void* input, datamunge_nn_HostLayout layout, int dtype, const int64_t* shape,
    size_t rank, datamunge_linalg_Tensor** out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_linalg: missing result");
  *out = NULL;
  if (!datamunge_nn_dtype_size(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_linalg: unknown dtype");

  int64_t elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, rank, &elements));
  const bool boolean = dtype == DATAMUNGE_NN_BOOL;
  const size_t width = boolean ? 1 : sizeof(double);
  if ((uint64_t)elements > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "to_linalg: tensor byte count overflow");
  const size_t bytes = (size_t)elements * width;

  size_t local[16];
  size_t* dimensions = rank <= sizeof local / sizeof local[0] ? local : datamunge_calloc(rank, sizeof *dimensions);
  if (!dimensions)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "to_linalg: shape allocation");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < rank; ++i) {
#if SIZE_MAX < INT64_MAX
    if ((uint64_t)shape[i] > SIZE_MAX) {
      status = datamunge_error(DATAMUNGE_OVERFLOW, "to_linalg: tensor axis exceeds SIZE_MAX");
      break;
    }
#endif
    dimensions[i] = (size_t)shape[i];
  }
  datamunge_linalg_Tensor* tensor = NULL;
  if (status == DATAMUNGE_OK)
    status = datamunge_linalg_Tensor_create(
        dimensions, rank, boolean ? DATAMUNGE_LINALG_TENSOR_BOOL : DATAMUNGE_LINALG_TENSOR_FLOAT64, &tensor);
  if (dimensions != local)
    datamunge_free(dimensions);
  if (status == DATAMUNGE_OK) {
    void* output = boolean ? (void*)datamunge_linalg_Tensor_bool_data(tensor)
                           : (void*)datamunge_linalg_Tensor_f64_data(tensor);
    status = datamunge_nn_host_cast(
        input, layout, dtype, output, bytes, boolean ? DATAMUNGE_NN_BOOL : DATAMUNGE_NN_FLOAT64, shape, rank);
  }
  if (status == DATAMUNGE_OK)
    *out = tensor;
  else
    datamunge_linalg_Tensor_free(tensor);
  return status;
}
