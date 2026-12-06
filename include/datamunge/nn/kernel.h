/** @file kernel.h
 *  @brief Ordered, pairwise, compensated and widened sums over packed floating-point buffers.
 *
 *  The inline C kernels also serve the typed C++ adapters in kernel.hpp. */
#ifndef DATAMUNGE_NN_KERNEL_H
#define DATAMUNGE_NN_KERNEL_H

#include <datamunge/nn/dtype.h>
#include <float.h>

DATAMUNGE_C_BEGIN

/** @brief Select the order and precision of a sum.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Summation method = DATAMUNGE_NN_SUM_KAHAN;
 *  @endcode
 *  @see datamunge_nn_summation_error_bound() */
typedef enum datamunge_nn_Summation {
  DATAMUNGE_NN_SUM_NAIVE,    /**< Left to right in the element type. */
  DATAMUNGE_NN_SUM_PAIRWISE, /**< Split in halves, with sequential leaves of at most eight terms. */
  DATAMUNGE_NN_SUM_KAHAN,    /**< Left to right with compensation in the element type. */
  DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR /**< Left to right in double, then round to the element type. */
} datamunge_nn_Summation;

/** @brief Look up the display name of the method.
 *  @param method A summation method.
 *  @return Borrowed static name, or "unknown" for an unrecognized code.
 *  @par Example
 *  @code{.c}
 *  const char* name = datamunge_nn_summation_name(DATAMUNGE_NN_SUM_KAHAN);
 *  @endcode
 *  @see datamunge_nn_summation_error_bound() */
DATAMUNGE_C_API const char* datamunge_nn_summation_name(int method);

/** @brief Compute the worst-case absolute error factor relative to the sum of absolute inputs.
 *  The method uses the element type's unit roundoff and sequential or pairwise depth.
 *  A sequential bound is infinite once its depth times unit roundoff reaches one.
 *  @param method Summation method.
 *  @param n Positive number of values.
 *  @param dtype Float32 or Float64.
 *  @param out Receives the bound factor.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double bound;
 *  datamunge_nn_summation_error_bound(DATAMUNGE_NN_SUM_PAIRWISE, 1024, DATAMUNGE_NN_FLOAT32,
 * &bound);
 *  @endcode
 *  @par References
 *  - N. J. Higham (2002), Accuracy and Stability of Numerical Algorithms, second edition.
 *  @see datamunge_nn_summation_name() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_summation_error_bound(int method, int64_t n, int dtype, double* out);

/** @brief Sum packed Float32 values in a specified order and precision.
 *  @param values Contiguous values. May be null when n <= 0.
 *  @param n Number of values. A nonpositive count yields zero.
 *  @param method Summation order and working precision.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  float values[] = {1, 2, 3}, sum;
 *  datamunge_nn_sum_f32(values, 3, DATAMUNGE_NN_SUM_PAIRWISE, &sum); // 6
 *  @endcode
 *  @see datamunge_nn_summation_error_bound() */
static inline datamunge_status
datamunge_nn_sum_f32(const float* values, int64_t n, int method, float* out);

/** @brief Sum packed Float64 values.
 *  @param values Contiguous values. May be null when n <= 0.
 *  @param n Number of values. A nonpositive count yields zero.
 *  @param method Summation order and working precision.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double input[] = {1, 2, 3};
 *  double sum;
 *  datamunge_nn_sum_f64(input, 3, DATAMUNGE_NN_SUM_PAIRWISE, &sum); // 6
 *  @endcode
 *  @see datamunge_nn_sum_f32() */
static inline datamunge_status
datamunge_nn_sum_f64(const double* values, int64_t n, int method, double* out);

/** @brief Sum packed long double values.
 *  @param values Contiguous values. May be null when n <= 0.
 *  @param n Number of values. A nonpositive count yields zero.
 *  @param method Summation order and working precision.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  long double input[] = {1, 2, 3};
 *  long double sum;
 *  datamunge_nn_sum_fld(input, 3, DATAMUNGE_NN_SUM_PAIRWISE, &sum); // 6
 *  @endcode
 *  @see datamunge_nn_sum_f32() */
static inline datamunge_status
datamunge_nn_sum_fld(const long double* values, int64_t n, int method, long double* out);

/** @brief Sum packed Float32 values through a volatile pointer.
 *  @param values Contiguous values. May be null when n <= 0.
 *  @param n Number of values. A nonpositive count yields zero.
 *  @param method Summation order and working precision.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  volatile float input[] = {1, 2, 3};
 *  float sum;
 *  datamunge_nn_sum_f32_volatile(input, 3, DATAMUNGE_NN_SUM_PAIRWISE, &sum); // 6
 *  @endcode
 *  @see datamunge_nn_sum_f32() */
static inline datamunge_status
datamunge_nn_sum_f32_volatile(const volatile float* values, int64_t n, int method, float* out);

/** @brief Sum packed Float64 values through a volatile pointer.
 *  @param values Contiguous values. May be null when n <= 0.
 *  @param n Number of values. A nonpositive count yields zero.
 *  @param method Summation order and working precision.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  volatile double input[] = {1, 2, 3};
 *  double sum;
 *  datamunge_nn_sum_f64_volatile(input, 3, DATAMUNGE_NN_SUM_PAIRWISE, &sum); // 6
 *  @endcode
 *  @see datamunge_nn_sum_f32() */
static inline datamunge_status
datamunge_nn_sum_f64_volatile(const volatile double* values, int64_t n, int method, double* out);

/** @brief Sum packed long double values through a volatile pointer.
 *  @param values Contiguous values. May be null when n <= 0.
 *  @param n Number of values. A nonpositive count yields zero.
 *  @param method Summation order and working precision.
 *  @param out Receives the sum.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  volatile long double input[] = {1, 2, 3};
 *  long double sum;
 *  datamunge_nn_sum_fld_volatile(input, 3, DATAMUNGE_NN_SUM_PAIRWISE, &sum); // 6
 *  @endcode
 *  @see datamunge_nn_sum_f32() */
static inline datamunge_status datamunge_nn_sum_fld_volatile(
    const volatile long double* values,
    int64_t                     n,
    int                         method,
    long double*                out);

/** @cond DATAMUNGE_INTERNAL */
/* Force a rounded intermediate when registers can carry excess precision or reassociation is
 * enabled. */
#if FLT_EVAL_METHOD != 0 || defined(__FAST_MATH__) || defined(_M_FP_FAST)
#define DATAMUNGE_NN_SUM_ROUND volatile
#else
#define DATAMUNGE_NN_SUM_ROUND
#endif

/** @brief Instantiate the typed inline kernels with the selected load qualifier. */
#define DATAMUNGE_NN_DEFINE_SUM(TYPE, QUALIFIER, SUFFIX)                                           \
  static inline TYPE datamunge_nn_naive_sum_##SUFFIX(const QUALIFIER TYPE* values, int64_t n) {    \
    TYPE    sum = 0;                                                                               \
    int64_t i   = 0;                                                                               \
    for (; n - i >= 4; i += 4) {                                                                   \
      sum += values[i];                                                                            \
      sum += values[i + 1];                                                                        \
      sum += values[i + 2];                                                                        \
      sum += values[i + 3];                                                                        \
    }                                                                                              \
    for (; i < n; ++i)                                                                             \
      sum += values[i];                                                                            \
    return sum;                                                                                    \
  }                                                                                                \
                                                                                                   \
  static inline TYPE datamunge_nn_pairwise_sum_##SUFFIX(const QUALIFIER TYPE* values, int64_t n) { \
    if (n <= 8)                                                                                    \
      return datamunge_nn_naive_sum_##SUFFIX(values, n);                                           \
    const int64_t half = n / 2;                                                                    \
    return datamunge_nn_pairwise_sum_##SUFFIX(values, half) +                                      \
           datamunge_nn_pairwise_sum_##SUFFIX(values + half, n - half);                            \
  }                                                                                                \
                                                                                                   \
  static inline datamunge_status datamunge_nn_sum_##SUFFIX(                                        \
      const QUALIFIER TYPE* values, int64_t n, int method, TYPE* out) {                            \
    if (!out || (n > 0 && !values))                                                                \
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sum_with: missing sum buffer");          \
    switch (method) {                                                                              \
      case DATAMUNGE_NN_SUM_NAIVE:                                                                 \
        *out = datamunge_nn_naive_sum_##SUFFIX(values, n);                                         \
        return DATAMUNGE_OK;                                                                       \
      case DATAMUNGE_NN_SUM_PAIRWISE:                                                              \
        *out = datamunge_nn_pairwise_sum_##SUFFIX(values, n);                                      \
        return DATAMUNGE_OK;                                                                       \
      case DATAMUNGE_NN_SUM_KAHAN: {                                                               \
        TYPE sum = 0, correction = 0;                                                              \
        for (int64_t i = 0; i < n; ++i) {                                                          \
          const TYPE                        y     = values[i] - correction;                        \
          const DATAMUNGE_NN_SUM_ROUND TYPE total = sum + y;                                       \
          correction                              = (total - sum) - y;                             \
          sum                                     = total;                                         \
        }                                                                                          \
        *out = sum;                                                                                \
        return DATAMUNGE_OK;                                                                       \
      }                                                                                            \
      case DATAMUNGE_NN_SUM_WIDE_ACCUMULATOR: {                                                    \
        double sum = 0;                                                                            \
        for (int64_t i = 0; i < n; ++i)                                                            \
          sum += (double)values[i];                                                                \
        *out = (TYPE)sum;                                                                          \
        return DATAMUNGE_OK;                                                                       \
      }                                                                                            \
    }                                                                                              \
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sum_with: unknown method");                \
  }

DATAMUNGE_NN_DEFINE_SUM(float, , f32)
DATAMUNGE_NN_DEFINE_SUM(double, , f64)
DATAMUNGE_NN_DEFINE_SUM(long double, , fld)
DATAMUNGE_NN_DEFINE_SUM(float, volatile, f32_volatile)
DATAMUNGE_NN_DEFINE_SUM(double, volatile, f64_volatile)
DATAMUNGE_NN_DEFINE_SUM(long double, volatile, fld_volatile)
#undef DATAMUNGE_NN_DEFINE_SUM
#undef DATAMUNGE_NN_SUM_ROUND
/** @endcond */

DATAMUNGE_C_END
#endif
