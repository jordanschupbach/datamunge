/** @file vector.h
 *  @brief Numeric kernels behind dm::Vector: R rounding, element-wise math, summaries, R
 *         factor codes, and the seeded global generator of runif() / rnorm().
 *
 *  The C++ Vector<T> class template and its lazy expressions are C++-only sugar over these
 *  kernels (C++: datamunge/vector.hpp).
 */
#ifndef DATAMUNGE_VECTOR_H
#define DATAMUNGE_VECTOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Element-wise unary operations. */
typedef enum datamunge_vector_UnaryOp {
  DATAMUNGE_VECTOR_NEGATE = 0, /**< -x */
  DATAMUNGE_VECTOR_SIN,        /**< sin(x) */
  DATAMUNGE_VECTOR_COS,        /**< cos(x) */
  DATAMUNGE_VECTOR_TAN,        /**< tan(x) */
  DATAMUNGE_VECTOR_EXP,        /**< exp(x) */
  DATAMUNGE_VECTOR_LOG,        /**< log(x) */
  DATAMUNGE_VECTOR_SQRT,       /**< sqrt(x) */
  DATAMUNGE_VECTOR_ABS         /**< |x| */
} datamunge_vector_UnaryOp;

/** @brief Element-wise binary operations with a scalar. */
typedef enum datamunge_vector_BinaryOp {
  DATAMUNGE_VECTOR_ADD = 0, /**< + */
  DATAMUNGE_VECTOR_SUBTRACT, /**< - */
  DATAMUNGE_VECTOR_MULTIPLY, /**< * */
  DATAMUNGE_VECTOR_DIVIDE    /**< / */
} datamunge_vector_BinaryOp;

/** @brief R's round(): of the two decimal candidates bracketing @p value, the one nearer to the
 *  stored value; an exact tie goes to the even last digit (round(2.5) = 2, round(0.15, 1) = 0.1). */
DATAMUNGE_C_API double datamunge_vector_round(double value, int digits);
/** @brief datamunge_vector_round() of each of @p n values, in place. */
DATAMUNGE_C_API void datamunge_vector_round_f64(double* values, size_t n, int digits);
/** @brief Applies @p op to each of @p n values, in place. */
DATAMUNGE_C_API void datamunge_vector_unary_f64(datamunge_vector_UnaryOp op, double* values, size_t n);
/** @brief pow(x, @p exponent) of each of @p n values, in place. */
DATAMUNGE_C_API void datamunge_vector_pow_f64(double* values, size_t n, double exponent);
/** @brief x op scalar (or scalar op x when @p scalar_first) for each of @p n values, in place. */
DATAMUNGE_C_API void datamunge_vector_scalar_f64(datamunge_vector_BinaryOp op, double* values, size_t n, double scalar,
                                                 int scalar_first);

/** @brief @p n equally spaced values from @p from to @p to (n == 1: just @p from). */
DATAMUNGE_C_API void datamunge_vector_seql(double from, double to, size_t n, double* out);
/** @brief Left-to-right double sum. */
DATAMUNGE_C_API double datamunge_vector_sum(const double* values, size_t n);
/** @brief Mean (NaN when empty). */
DATAMUNGE_C_API double datamunge_vector_mean(const double* values, size_t n);
/** @brief Median (NaN when empty or when any value is NaN); the middle pair is averaged
 *  overflow-safely (std::midpoint).  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_vector_median(const double* values, size_t n, double* out);
/** @brief Welford sample standard deviation in long double (NaN for n < 2 or a non-finite value). */
DATAMUNGE_C_API double datamunge_vector_sd(const double* values, size_t n);

/** @brief R factor codes: 1-based index of each value among the sorted distinct values (byte order).
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or DATAMUNGE_LENGTH_ERROR ("factor: too many levels"). */
DATAMUNGE_C_API datamunge_status datamunge_vector_factor(const datamunge_text* values, size_t n, int* codes);
/** @brief Text of a scalar for c() over mixed values: "NaN", "Inf", "-Inf", "0" for zeros, else
 *  the shortest round-trip form.  @return The full text length. */
DATAMUNGE_C_API size_t datamunge_vector_scalar_text(double value, char* buffer, size_t size);

/** @brief Reseeds the global SplitMix64 generator (seeded from the OS on first use). */
DATAMUNGE_C_API void datamunge_vector_set_seed(uint64_t seed);
/** @brief @p n uniform draws on [lower, upper) from the global generator. */
DATAMUNGE_C_API datamunge_status datamunge_vector_runif(double lower, double upper, size_t n, double* out);
/** @brief @p n normal draws from the global generator. */
DATAMUNGE_C_API datamunge_status datamunge_vector_rnorm(double mean, double sd, size_t n, double* out);
/** @brief Product of the @p rank extents of @p shape ("runif: tensor shape overflows":
 *  DATAMUNGE_LENGTH_ERROR when a row-major stride overflows). */
DATAMUNGE_C_API datamunge_status datamunge_vector_shape_size(const size_t* shape, size_t rank, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_VECTOR_H */
