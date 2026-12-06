/** @file dtype.h
 *  @brief Element type codes and promotion for tensor storage. See dtype.hpp for C++. */
#ifndef DATAMUNGE_NN_DTYPE_H
#define DATAMUNGE_NN_DTYPE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Storage types in increasing promotion order. */
typedef enum datamunge_nn_DType {
  DATAMUNGE_NN_BOOL = 0,    /**< Boolean stored as one byte. */
  DATAMUNGE_NN_INT32 = 1,   /**< Signed 32-bit integer. */
  DATAMUNGE_NN_INT64 = 2,   /**< Signed 64-bit integer. */
  DATAMUNGE_NN_FLOAT32 = 3, /**< 32-bit floating point. */
  DATAMUNGE_NN_FLOAT64 = 4  /**< 64-bit floating point. */
} datamunge_nn_DType;

/** @brief Look up a lowercase dtype name.
 *  @param dtype Tensor element type code.
 *  @return Borrowed string with static lifetime, or "unknown" for an invalid code.
 *  @see datamunge_nn_dtype_size() */
DATAMUNGE_C_API const char* datamunge_nn_dtype_name(int dtype);

/** @brief Look up the number of bytes in one element.
 *  @param dtype Tensor element type code.
 *  @return Element width in bytes, or zero for an invalid code.
 *  @par Example
 *  @code
 *  size_t bytes = datamunge_nn_dtype_size(DATAMUNGE_NN_INT64); // 8
 *  @endcode */
DATAMUNGE_C_API size_t datamunge_nn_dtype_size(int dtype);

/** @brief Encode a double as a host tensor element.
 *  @param dtype Element type code.
 *  @param value Scalar to convert.
 *  @param check_range Reject values outside a signed integer dtype's range.
 *                     Otherwise invalid integer conversions yield the dtype minimum.
 *  @param pattern Receives the first datamunge_nn_dtype_size(dtype) bytes in native byte order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_dtype_scalar_pattern(
    int dtype, double value, bool check_range, uint8_t pattern[8]);

#ifdef __cplusplus
#define DATAMUNGE_NN_DTYPE_INLINE constexpr
#else
#define DATAMUNGE_NN_DTYPE_INLINE static inline
#endif

/** @brief Determine whether a type stores floating-point elements.
 *  @param dtype Tensor element type code.
 *  @return True for float32 or float64. */
DATAMUNGE_NN_DTYPE_INLINE bool datamunge_nn_dtype_is_floating(int dtype) {
  return dtype == DATAMUNGE_NN_FLOAT32 || dtype == DATAMUNGE_NN_FLOAT64;
}

/** @brief Determine whether a type stores signed integer elements.
 *  @param dtype Tensor element type code.
 *  @return True for int32 or int64. */
DATAMUNGE_NN_DTYPE_INLINE bool datamunge_nn_dtype_is_integral(int dtype) {
  return dtype == DATAMUNGE_NN_INT32 || dtype == DATAMUNGE_NN_INT64;
}

/** @brief Choose the common element type for a binary operation.
 *  @param a First type code.
 *  @param b Second type code.
 *  @return The larger code in bool, int32, int64, float32, float64 order.
 *  @par Example
 *  @code
 *  int dtype = datamunge_nn_dtype_promote(DATAMUNGE_NN_INT64, DATAMUNGE_NN_FLOAT32);
 *  // dtype == DATAMUNGE_NN_FLOAT32
 *  @endcode */
DATAMUNGE_NN_DTYPE_INLINE int datamunge_nn_dtype_promote(int a, int b) {
  return a >= b ? a : b;
}

/** @brief Choose the floating-point type for a float-valued operation.
 *  @param dtype Tensor element type code.
 *  @return The original floating-point code or float32 for other codes. */
DATAMUNGE_NN_DTYPE_INLINE int datamunge_nn_dtype_to_floating(int dtype) {
  return datamunge_nn_dtype_is_floating(dtype) ? dtype : DATAMUNGE_NN_FLOAT32;
}

#undef DATAMUNGE_NN_DTYPE_INLINE

DATAMUNGE_C_END
#endif
