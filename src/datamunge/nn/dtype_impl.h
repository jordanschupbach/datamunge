/** @file dtype_impl.h
 *  @brief Shared hot path for tensor element widths. */
#ifndef DATAMUNGE_NN_DTYPE_IMPL_H
#define DATAMUNGE_NN_DTYPE_IMPL_H

#include <datamunge/nn/dtype.h>
#include <stdint.h>
#include <string.h>

/** @brief Return the storage width of a dtype code, with zero for invalid codes. */
static inline size_t datamunge_nn_dtype_size_inline(int dtype) {
  switch (dtype) {
    case DATAMUNGE_NN_BOOL: return 1;
    case DATAMUNGE_NN_INT32:
    case DATAMUNGE_NN_FLOAT32: return 4;
    case DATAMUNGE_NN_INT64:
    case DATAMUNGE_NN_FLOAT64: return 8;
    default: return 0;
  }
}

/** @brief Read a previously validated dtype as a double without an indirect row call. */
static inline double datamunge_nn_dtype_read_f64_inline(const void* input, int dtype) {
  switch (dtype) {
    case DATAMUNGE_NN_BOOL:
      return *(const uint8_t*)input != 0;
    case DATAMUNGE_NN_INT32: {
      int32_t value;
      memcpy(&value, input, sizeof value);
      return (double)value;
    }
    case DATAMUNGE_NN_INT64: {
      int64_t value;
      memcpy(&value, input, sizeof value);
      return (double)value;
    }
    case DATAMUNGE_NN_FLOAT32: {
      float value;
      memcpy(&value, input, sizeof value);
      return (double)value;
    }
    default: {
      double value;
      memcpy(&value, input, sizeof value);
      return value;
    }
  }
}

/* TinyCC advertises SSE2 without providing intrinsic headers; use scalar conversions. */
#if !defined(__TINYC__) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define DATAMUNGE_NN_DTYPE_SSE2 1
#endif

/** @brief Truncate Float64 to Int32, using the integer sentinel outside its range. */
static inline int32_t datamunge_nn_i32_from_f64_inline(double value) {
#if defined(DATAMUNGE_NN_DTYPE_SSE2)
  return _mm_cvttsd_si32(_mm_set_sd(value));
#else
  return value >= -0x1p31 && value < 0x1p31 ? (int32_t)value : INT32_MIN;
#endif
}

/** @brief Truncate Float64 to Int64, using the integer sentinel outside its range. */
static inline int64_t datamunge_nn_i64_from_f64_inline(double value) {
#if defined(DATAMUNGE_NN_DTYPE_SSE2) && (defined(__x86_64__) || defined(_M_X64))
  return _mm_cvttsd_si64(_mm_set_sd(value));
#else
  return value >= -0x1p63 && value < 0x1p63 ? (int64_t)value : INT64_MIN;
#endif
}

/** @brief Encode into a validated pattern buffer using the host representation. */
static inline datamunge_status datamunge_nn_dtype_scalar_pattern_inline(
    int dtype, double value, bool check_range, uint8_t* pattern) {
  switch (dtype) {
    case DATAMUNGE_NN_BOOL:
      pattern[0] = value != 0;
      break;
    case DATAMUNGE_NN_INT32: {
      if (check_range && !(value >= -0x1p31 && value < 0x1p31))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scalar outside integral dtype range");
      const int32_t converted = datamunge_nn_i32_from_f64_inline(value);
      memcpy(pattern, &converted, sizeof converted);
      break;
    }
    case DATAMUNGE_NN_INT64: {
      if (check_range && !(value >= -0x1p63 && value < 0x1p63))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scalar outside integral dtype range");
      const int64_t converted = datamunge_nn_i64_from_f64_inline(value);
      memcpy(pattern, &converted, sizeof converted);
      break;
    }
    case DATAMUNGE_NN_FLOAT32: {
      const float converted = (float)value;
      memcpy(pattern, &converted, sizeof converted);
      break;
    }
    case DATAMUNGE_NN_FLOAT64:
      memcpy(pattern, &value, sizeof value);
      break;
    default:
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "nn: unknown dtype");
  }
  return DATAMUNGE_OK;
}

#undef DATAMUNGE_NN_DTYPE_SSE2
#endif
