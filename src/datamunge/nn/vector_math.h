/** @file vector_math.h
 *  @brief CPU vector math with fixed reduction order and optional platform kernels. */
#ifndef DATAMUNGE_NN_VECTOR_MATH_H
#define DATAMUNGE_NN_VECTOR_MATH_H

#include <limits.h>
#include <math.h>
#include <stdint.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

/** @brief Widen each Float32 lane before accumulation. */
static inline double datamunge_nn_sum_f32_neon(const float* values, int64_t count) {
  float64x2_t accumulators[8];
  for (int lane = 0; lane < 8; ++lane)
    accumulators[lane] = vdupq_n_f64(0);
  int64_t i = 0;
  for (; count - i >= 16; i += 16)
    for (int lane = 0; lane < 8; lane += 2) {
      const float32x4_t packed = vld1q_f32(values + i + lane * 2);
      accumulators[lane] = vaddq_f64(accumulators[lane], vcvt_f64_f32(vget_low_f32(packed)));
      accumulators[lane + 1] = vaddq_f64(accumulators[lane + 1], vcvt_high_f64_f32(packed));
    }
  for (int half = 4; half; half /= 2)
    for (int lane = 0; lane < half; ++lane)
      accumulators[lane] = vaddq_f64(accumulators[lane], accumulators[lane + half]);
  double total = vaddvq_f64(accumulators[0]);
  for (; i < count; ++i)
    total += (double)values[i];
  return total;
}

/** @brief Accumulate long double-precision rows in eight NEON vectors. */
static inline double datamunge_nn_sum_f64_neon(const double* values, int64_t count) {
  float64x2_t accumulators[8];
  for (int lane = 0; lane < 8; ++lane)
    accumulators[lane] = vdupq_n_f64(0);
  int64_t i = 0;
  for (; count - i >= 16; i += 16)
    for (int lane = 0; lane < 8; ++lane)
      accumulators[lane] = vaddq_f64(accumulators[lane], vld1q_f64(values + i + lane * 2));
  for (int half = 4; half; half /= 2)
    for (int lane = 0; lane < half; ++lane)
      accumulators[lane] = vaddq_f64(accumulators[lane], accumulators[lane + half]);
  double total = vaddvq_f64(accumulators[0]);
  for (; i < count; ++i)
    total += values[i];
  return total;
}

#define DATAMUNGE_NN_SUM_NATIVE(TYPE, LIMIT) \
  if (count >= (LIMIT)) return datamunge_nn_sum_##TYPE##_neon(values, count);

#define DATAMUNGE_NN_MAX_NATIVE_F32()                                             \
  float32x4_t packed = vdupq_n_f32(largest);                                       \
  for (; count - i >= 4; i += 4) packed = vmaxq_f32(packed, vld1q_f32(source + i)); \
  largest = vmaxvq_f32(packed);
#define DATAMUNGE_NN_MAX_NATIVE_F64()                                             \
  float64x2_t packed = vdupq_n_f64(largest);                                       \
  for (; count - i >= 2; i += 2) packed = vmaxq_f64(packed, vld1q_f64(source + i)); \
  largest = vmaxvq_f64(packed);
#else
#define DATAMUNGE_NN_SUM_NATIVE(TYPE, LIMIT)
#define DATAMUNGE_NN_MAX_NATIVE_F32()
#define DATAMUNGE_NN_MAX_NATIVE_F64()
#endif

#if defined(__APPLE__) && defined(DATAMUNGE_HAVE_CBLAS)
#include <Accelerate/Accelerate.h>

#define DATAMUNGE_NN_VECTOR_NATIVE(KERNEL)                 \
  if (count >= 32) {                                       \
    while (count > 0) {                                    \
      const int n = count > INT_MAX ? INT_MAX : (int)count; \
      KERNEL(dest, source, &n);                            \
      source += n;                                         \
      dest += n;                                           \
      count -= n;                                          \
    }                                                      \
    return;                                                \
  }

#define DATAMUNGE_NN_SIGMOID_BODY(TYPE, ABS, EXP_VALUES, EXP) \
  for (int64_t i = 0; i < count; ++i)                        \
    dest[i] = -ABS(source[i]);                              \
  EXP_VALUES(dest, dest, count);                            \
  for (int64_t i = 0; i < count; ++i) {                      \
    const TYPE e = dest[i], denominator = (TYPE)1 + e;     \
    dest[i] = source[i] >= 0 ? (TYPE)1 / denominator : e / denominator; \
  }
#else
#define DATAMUNGE_NN_VECTOR_NATIVE(KERNEL)
#define DATAMUNGE_NN_SIGMOID_BODY(TYPE, ABS, EXP_VALUES, EXP) \
  for (int64_t i = 0; i < count; ++i) {                      \
    const TYPE value = source[i];                          \
    if (value >= 0)                                        \
      dest[i] = (TYPE)1 / ((TYPE)1 + EXP(-value));           \
    else {                                                 \
      const TYPE e = EXP(value);                           \
      dest[i] = e / ((TYPE)1 + e);                          \
    }                                                      \
  }
#endif

/** @brief Sum each group of eight in independent double-precision lanes. */
#define DATAMUNGE_NN_VECTOR_SUM(TYPE, KIND, LIMIT)                                   \
  static inline double datamunge_nn_sum_##KIND(const TYPE* values, int64_t count) {   \
    DATAMUNGE_NN_SUM_NATIVE(KIND, LIMIT)                                              \
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;            \
    int64_t i = 0;                                                                  \
    for (; count - i >= 8; i += 8) {                                                \
      a0 += values[i]; a1 += values[i + 1]; a2 += values[i + 2]; a3 += values[i + 3]; \
      a4 += values[i + 4]; a5 += values[i + 5]; a6 += values[i + 6]; a7 += values[i + 7]; \
    }                                                                               \
    double total = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));                \
    for (; i < count; ++i) total += values[i];                                      \
    return total;                                                                  \
  }

DATAMUNGE_NN_VECTOR_SUM(float, f32, 32)
DATAMUNGE_NN_VECTOR_SUM(double, f64, 256)
#undef DATAMUNGE_NN_VECTOR_SUM

/** @brief Keep the original NaN-propagating maximum on each architecture. */
#define DATAMUNGE_NN_VECTOR_MAX(TYPE, KIND, NATIVE)                               \
  static inline TYPE datamunge_nn_max_##KIND(const TYPE* source, int64_t count) {  \
    TYPE largest = -INFINITY;                                                     \
    int64_t i = 0;                                                               \
    NATIVE()                                                                     \
    for (; i < count; ++i)                                                        \
      if (source[i] > largest || isnan(source[i])) largest = source[i];           \
    return largest;                                                              \
  }

DATAMUNGE_NN_VECTOR_MAX(float, f32, DATAMUNGE_NN_MAX_NATIVE_F32)
DATAMUNGE_NN_VECTOR_MAX(double, f64, DATAMUNGE_NN_MAX_NATIVE_F64)
#undef DATAMUNGE_NN_VECTOR_MAX

/** @brief Contiguous vector function, supporting exact in-place operation. */
#define DATAMUNGE_NN_VECTOR_UNARY(NAME, TYPE, FN, NATIVE)                                  \
  static inline void NAME(const TYPE* source, TYPE* dest, int64_t count) {                  \
    DATAMUNGE_NN_VECTOR_NATIVE(NATIVE)                                                     \
    for (int64_t i = 0; i < count; ++i) dest[i] = FN(source[i]);                            \
  }

DATAMUNGE_NN_VECTOR_UNARY(datamunge_nn_exp_f32, float, expf, vvexpf)
DATAMUNGE_NN_VECTOR_UNARY(datamunge_nn_exp_f64, double, exp, vvexp)
DATAMUNGE_NN_VECTOR_UNARY(datamunge_nn_tanh_f32, float, tanhf, vvtanhf)
DATAMUNGE_NN_VECTOR_UNARY(datamunge_nn_tanh_f64, double, tanh, vvtanh)
#undef DATAMUNGE_NN_VECTOR_UNARY

/** @brief Stable sigmoid; the Accelerate path uses disjoint destination scratch. */
#define DATAMUNGE_NN_VECTOR_SIGMOID(NAME, TYPE, ABS, EXP_VALUES, EXP)                     \
  static inline void NAME(const TYPE* source, TYPE* dest, int64_t count) {                 \
    DATAMUNGE_NN_SIGMOID_BODY(TYPE, ABS, EXP_VALUES, EXP)                                   \
  }

DATAMUNGE_NN_VECTOR_SIGMOID(datamunge_nn_sigmoid_f32, float, fabsf, datamunge_nn_exp_f32, expf)
DATAMUNGE_NN_VECTOR_SIGMOID(datamunge_nn_sigmoid_f64, double, fabs, datamunge_nn_exp_f64, exp)
#undef DATAMUNGE_NN_VECTOR_SIGMOID
#undef DATAMUNGE_NN_SUM_NATIVE
#undef DATAMUNGE_NN_MAX_NATIVE_F32
#undef DATAMUNGE_NN_MAX_NATIVE_F64
#undef DATAMUNGE_NN_VECTOR_NATIVE
#undef DATAMUNGE_NN_SIGMOID_BODY
#endif
