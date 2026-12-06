/** @file dtype.c
 *  @brief Size and name metadata for the supported tensor element types. */
#include "dtype_impl.h"

const char* datamunge_nn_dtype_name(int dtype) {
  switch (dtype) {
    case DATAMUNGE_NN_BOOL: return "bool";
    case DATAMUNGE_NN_INT32: return "int32";
    case DATAMUNGE_NN_INT64: return "int64";
    case DATAMUNGE_NN_FLOAT32: return "float32";
    case DATAMUNGE_NN_FLOAT64: return "float64";
    default: return "unknown";
  }
}

size_t datamunge_nn_dtype_size(int dtype) {
  return datamunge_nn_dtype_size_inline(dtype);
}

datamunge_status datamunge_nn_dtype_scalar_pattern(
    int dtype, double value, bool check_range, uint8_t pattern[8]) {
  if (!pattern || !datamunge_nn_dtype_size_inline(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid scalar pattern dtype or output");
  return datamunge_nn_dtype_scalar_pattern_inline(dtype, value, check_range, pattern);
}
