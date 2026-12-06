/** @file elementwise.c
 *  @brief Native CPU elementwise arithmetic and strided scheduling. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/elementwise.h>
#include <datamunge/nn/parallel.h>

#include <math.h>
#include <string.h>

#include "host_storage_impl.h"
#include "shape_impl.h"
#include "tensor_impl.h"
#include "vector_math.h"

typedef void (*ElementwiseRow)(
    void*, const void*, const void*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
    const double*);

/* Specialize the common inner strides once per strip of fixed-pitch rows. */
#define BINARY_LOOP(T, OUT, EXPR, A, B)                                                                 \
  for (int64_t r = 0; r < row_count; ++r) {                                                             \
    OUT* d = out + r * pitch_out;                                                                       \
    const T* a = left_values + r * pitch_a;                                                             \
    const T* b = right_values + r * pitch_b;                                                            \
    for (int64_t i = 0; i < n; ++i) {                                                                   \
      const T x = (A), y = (B);                                                                         \
      d[i] = (EXPR);                                                                                    \
    }                                                                                                   \
  }

#define BINARY_ROW_ARGS(NAME, T, OUT, DECLARE, EXPR)                                                    \
  static void NAME(void* target, const void* left, const void* right,                                   \
                   int64_t n, int64_t sa, int64_t sb, int64_t row_count,                                \
                   int64_t pitch_out, int64_t pitch_a, int64_t pitch_b, const double* parameters) {     \
    DECLARE                                                                                             \
    OUT* restrict out = target;                                                                         \
    const T* left_values = left;                                                                        \
    const T* right_values = right;                                                                      \
    if (sa == 1 && sb == 1) {                                                                           \
      BINARY_LOOP(T, OUT, EXPR, a[i], b[i])                                                             \
    } else if (sa == 1 && !sb) {                                                                        \
      BINARY_LOOP(T, OUT, EXPR, a[i], *b)                                                               \
    } else if (!sa && sb == 1) {                                                                        \
      BINARY_LOOP(T, OUT, EXPR, *a, b[i])                                                               \
    } else {                                                                                            \
      BINARY_LOOP(T, OUT, EXPR, a[i * sa], b[i * sb])                                                   \
    }                                                                                                   \
  }


#define BINARY_ROW_TYPED(NAME, T, OUT, EXPR)                                                            \
  BINARY_ROW_ARGS(NAME, T, OUT, (void)parameters;, EXPR)
#define BINARY_ROW(NAME, T, EXPR) BINARY_ROW_TYPED(NAME, T, T, EXPR)

#define COMPARE(KIND, T)                                                                                \
  BINARY_ROW_TYPED(equal_##KIND, T, uint8_t, x == y)                                                    \
  BINARY_ROW_TYPED(not_equal_##KIND, T, uint8_t, x != y)                                                \
  BINARY_ROW_TYPED(less_##KIND, T, uint8_t, x < y)                                                      \
  BINARY_ROW_TYPED(le_##KIND, T, uint8_t, x <= y)                                                       \
  BINARY_ROW_TYPED(greater_##KIND, T, uint8_t, x > y)                                                   \
  BINARY_ROW_TYPED(ge_##KIND, T, uint8_t, x >= y)
COMPARE(b, uint8_t)
COMPARE(i32, int32_t)
COMPARE(i64, int64_t)
COMPARE(f32, float)
COMPARE(f64, double)
BINARY_ROW_TYPED(and_b, uint8_t, uint8_t, x && y)
BINARY_ROW_TYPED(or_b, uint8_t, uint8_t, x || y)
#undef COMPARE

/* Signed integer tensor arithmetic retains its low bits, without signed overflow. */
#define ARITHMETIC(KIND, T)                                                                             \
  BINARY_ROW(add_##KIND, T, x + y)                                                                      \
  BINARY_ROW(sub_##KIND, T, x - y)                                                                      \
  BINARY_ROW(mul_##KIND, T, x * y)                                                                      \
  BINARY_ROW(sqdiff_##KIND, T, (x - y) * (x - y))                                                       \
  BINARY_ROW(mul_twice_##KIND, T, x * y + x * y)                                                        \
  BINARY_ROW(mul_doubled_##KIND, T, x * (y + y))

#define EXTREMA(KIND, T)                                                                                \
  BINARY_ROW(max_##KIND, T, x >= y ? x : y)                                                             \
  BINARY_ROW(min_##KIND, T, x <= y ? x : y)

#define FLOAT_ONLY(KIND, T, POW, ATAN)                                                                  \
  BINARY_ROW(div_##KIND, T, x / y)                                                                      \
  BINARY_ROW(pow_##KIND, T, POW(x, y))                                                                  \
  BINARY_ROW(atan_##KIND, T, ATAN(x, y))

ARITHMETIC(i32, uint32_t)
ARITHMETIC(i64, uint64_t)
ARITHMETIC(f32, float)
ARITHMETIC(f64, double)
EXTREMA(i32, int32_t)
EXTREMA(i64, int64_t)
/* MSVC can lower ordered selection to MIN/MAX instructions whose zero ties
 * select the right operand. Preserve the API's left-operand tie explicitly. */
BINARY_ROW(max_f32, float, x == 0 && y == 0 ? copysignf(0.0f, x) : x >= y ? x : y)
BINARY_ROW(min_f32, float, x == 0 && y == 0 ? copysignf(0.0f, x) : x <= y ? x : y)
BINARY_ROW(max_f64, double, x == 0 && y == 0 ? copysign(0.0, x) : x >= y ? x : y)
BINARY_ROW(min_f64, double, x == 0 && y == 0 ? copysign(0.0, x) : x <= y ? x : y)
FLOAT_ONLY(f32, float, powf, atan2f)
FLOAT_ONLY(f64, double, pow, atan2)
#undef FLOAT_ONLY
#undef EXTREMA
#undef ARITHMETIC

#define ALL(NAME) {NULL, NAME##_i32, NAME##_i64, NAME##_f32, NAME##_f64}
#define PREDICATE(NAME) {NAME##_b, NAME##_i32, NAME##_i64, NAME##_f32, NAME##_f64}
#define FLOAT(NAME) {NULL, NULL, NULL, NAME##_f32, NAME##_f64}
static const ElementwiseRow binary_rows[][5] = {
    [DATAMUNGE_NN_ADD] = ALL(add),
    [DATAMUNGE_NN_SUBTRACT] = ALL(sub),
    [DATAMUNGE_NN_MULTIPLY] = ALL(mul),
    [DATAMUNGE_NN_DIVIDE] = FLOAT(div),
    [DATAMUNGE_NN_POWER] = FLOAT(pow),
    [DATAMUNGE_NN_ELEMENT_MAX] = ALL(max),
    [DATAMUNGE_NN_ELEMENT_MIN] = ALL(min),
    [DATAMUNGE_NN_SQUARED_DIFFERENCE] = ALL(sqdiff),
    [DATAMUNGE_NN_ATAN2] = FLOAT(atan),
    [DATAMUNGE_NN_MUL_ADD_SELF] = ALL(mul_twice),
    [DATAMUNGE_NN_MUL_BY_DOUBLED] = ALL(mul_doubled),
    [DATAMUNGE_NN_EQUAL] = PREDICATE(equal),
    [DATAMUNGE_NN_NOT_EQUAL] = PREDICATE(not_equal),
    [DATAMUNGE_NN_LESS] = PREDICATE(less),
    [DATAMUNGE_NN_LESS_EQUAL] = PREDICATE(le),
    [DATAMUNGE_NN_GREATER] = PREDICATE(greater),
    [DATAMUNGE_NN_GREATER_EQUAL] = PREDICATE(ge),
    [DATAMUNGE_NN_LOGICAL_AND] = {and_b},
    [DATAMUNGE_NN_LOGICAL_OR] = {or_b},
};
#undef FLOAT
#undef PREDICATE
#undef ALL

/* Tensor digamma/trigamma keep the original recurrence and expansion order. */
static const double pi = 3.14159265358979323846;

static inline float sigmoid_scalar_f32(float x) {
  const float e = expf(x >= 0 ? -x : x);
  return (x >= 0 ? 1.0f : e) / (1.0f + e);
}

static inline double sigmoid_scalar_f64(double x) {
  const double e = exp(x >= 0 ? -x : x);
  return (x >= 0 ? 1.0 : e) / (1.0 + e);
}

static double digamma_scalar(double x) {
  if (isnan(x)) return x;
  if (x <= 0 && floor(x) == x) return NAN;
  if (x < 0) return digamma_scalar(1 - x) - pi / tan(pi * x);
  double result = 0;
  while (x < 6) {
    result -= 1 / x;
    x += 1;
  }
  const double f = 1 / (x * x);
  return result + log(x) - 0.5 / x -
         f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))));
}

static double trigamma_scalar(double x) {
  if (isnan(x)) return x;
  if (x <= 0 && floor(x) == x) return INFINITY;
  if (x < 0) {
    const double s = sin(pi * x);
    return pi * pi / (s * s) - trigamma_scalar(1 - x);
  }
  double result = 0;
  while (x < 6) {
    result += 1 / (x * x);
    x += 1;
  }
  const double f = 1 / (x * x);
  return result + 1 / x + f / 2 + (f / x) * (1.0 / 6 - f * (1.0 / 30 - f * (1.0 / 42 - f * (1.0 / 30))));
}

#define UNARY_LOOP(T, OUT, EXPR, GET)                                                                   \
  for (int64_t r = 0; r < row_count; ++r) {                                                             \
    OUT* d = out + r * pitch_out;                                                                       \
    const T* a = source + r * pitch_a;                                                                  \
    for (int64_t i = 0; i < n; ++i) {                                                                   \
      const T x = (GET);                                                                                \
      d[i] = (EXPR);                                                                                    \
    }                                                                                                   \
  }

#define UNARY_ROW_ARGS(NAME, T, OUT, DECLARE, EXPR)                                                     \
  static void NAME(void* target, const void* input, const void* unused,                                 \
                   int64_t n, int64_t step, int64_t unused_step, int64_t row_count,                     \
                   int64_t pitch_out, int64_t pitch_a, int64_t unused_pitch, const double* parameters) { \
    DECLARE                                                                                             \
    (void)unused;                                                                                       \
    (void)unused_step;                                                                                  \
    (void)unused_pitch;                                                                                 \
    OUT* restrict out = target;                                                                         \
    const T* source = input;                                                                            \
    if (step == 1) {                                                                                    \
      UNARY_LOOP(T, OUT, EXPR, a[i])                                                                    \
    } else {                                                                                            \
      UNARY_LOOP(T, OUT, EXPR, a[i * step])                                                             \
    }                                                                                                   \
  }


#define UNARY_ROW_TYPED(NAME, T, OUT, EXPR)                                                             \
  UNARY_ROW_ARGS(NAME, T, OUT, (void)parameters;, EXPR)
#define UNARY_ROW(NAME, T, EXPR) UNARY_ROW_TYPED(NAME, T, T, EXPR)
UNARY_ROW_TYPED(not_b, uint8_t, uint8_t, !x)
UNARY_ROW_TYPED(finite_f32, float, uint8_t, isfinite(x) != 0)
UNARY_ROW_TYPED(finite_f64, double, uint8_t, isfinite(x) != 0)
UNARY_ROW_TYPED(nan_f32, float, uint8_t, isnan(x) != 0)
UNARY_ROW_TYPED(nan_f64, double, uint8_t, isnan(x) != 0)

#define UNARY_ARITHMETIC(KIND, T, NEG)                                                                  \
  UNARY_ROW(neg_##KIND, T, NEG)                                                                         \
  UNARY_ROW(square_##KIND, T, x * x)

#define UNARY_ORDER(KIND, T, ABS)                                                                       \
  UNARY_ROW(abs_##KIND, T, ABS)                                                                         \
  UNARY_ROW(sign_##KIND, T, (T)((x > 0) - (x < 0)))                                                          \
  UNARY_ROW(relu_##KIND, T, x > 0 ? x : 0)                                                              \
  UNARY_ROW(relu6_##KIND, T, x < 0 ? 0 : x > 6 ? 6 : x)

#define UNARY_ROUND(KIND, T, FLOOR, CEIL, ROUND)                                                        \
  UNARY_ROW(floor_##KIND, T, FLOOR(x))                                                                  \
  UNARY_ROW(ceil_##KIND, T, CEIL(x))                                                                    \
  UNARY_ROW(round_##KIND, T, ROUND(x))

UNARY_ARITHMETIC(i32, uint32_t, (uint32_t)0 - x)
UNARY_ARITHMETIC(i64, uint64_t, (uint64_t)0 - x)
UNARY_ARITHMETIC(f32, float, -x)
UNARY_ARITHMETIC(f64, double, -x)
UNARY_ORDER(i32, int32_t, x < 0 ? (int32_t)(0 - (uint32_t)x) : x)
UNARY_ORDER(i64, int64_t, x < 0 ? (int64_t)(0 - (uint64_t)x) : x)
UNARY_ORDER(f32, float, x < 0 ? -x : x)
UNARY_ORDER(f64, double, x < 0 ? -x : x)
UNARY_ROUND(f32, float, floorf, ceilf, nearbyintf)
UNARY_ROUND(f64, double, floor, ceil, nearbyint)
UNARY_ROW(identity_b, uint8_t, x != 0)
UNARY_ROW(identity_i32, int32_t, x)
UNARY_ROW(identity_i64, int64_t, x)
#define MATH_ROWS(NAME)                                                                                 \
  UNARY_ROW(math_##NAME##_f32, float, NAME##f(x))                                                       \
  UNARY_ROW(math_##NAME##_f64, double, NAME(x))
MATH_ROWS(sqrt)
MATH_ROWS(exp)
MATH_ROWS(log)
MATH_ROWS(log1p)
MATH_ROWS(expm1)
MATH_ROWS(sin)
MATH_ROWS(cos)
MATH_ROWS(tan)
MATH_ROWS(asin)
MATH_ROWS(acos)
MATH_ROWS(atan)
MATH_ROWS(sinh)
MATH_ROWS(cosh)
MATH_ROWS(erf)
MATH_ROWS(erfc)
MATH_ROWS(lgamma)
MATH_ROWS(tanh)
#undef MATH_ROWS
UNARY_ROW(math_rsqrt_f32, float, 1.0f / sqrtf(x))
UNARY_ROW(math_rsqrt_f64, double, 1.0 / sqrt(x))
UNARY_ROW(math_reciprocal_f32, float, 1.0f / x)
UNARY_ROW(math_reciprocal_f64, double, 1.0 / x)
UNARY_ROW(math_digamma_f32, float, (float)digamma_scalar(x))
UNARY_ROW(math_digamma_f64, double, digamma_scalar(x))
UNARY_ROW(math_trigamma_f32, float, (float)trigamma_scalar(x))
UNARY_ROW(math_trigamma_f64, double, trigamma_scalar(x))
UNARY_ROW(math_sigmoid_f32, float, sigmoid_scalar_f32(x))
UNARY_ROW(math_sigmoid_f64, double, sigmoid_scalar_f64(x))
/* Keep the input sign and payload when both terms would be NaN. */
UNARY_ROW(math_softplus_f32, float, isnan(x) ? x + x : (x < 0 ? 0.0f : x) + log1pf(expf(-fabsf(x))))
UNARY_ROW(math_softplus_f64, double, isnan(x) ? x + x : (x < 0 ? 0.0 : x) + log1p(exp(-fabs(x))))
UNARY_ROW(math_softsign_f32, float, x / (1.0f + fabsf(x)))
UNARY_ROW(math_softsign_f64, double, x / (1.0 + fabs(x)))
/* Convert both bounds once per strip, with the host tensor cast semantics. */
#define CLIP_ROW(KIND, T, CONVERT)                                                                      \
  UNARY_ROW_ARGS(clip_##KIND, T, T,                                                                     \
      const T low = CONVERT(parameters[0]); const T high = CONVERT(parameters[1]);,                     \
      x < low ? low : x > high ? high : x)
#define BOOL_VALUE(X) ((X) != 0)
#define FLOAT_VALUE(X) ((float)(X))
#define DOUBLE_VALUE(X) (X)
CLIP_ROW(b, uint8_t, BOOL_VALUE)
CLIP_ROW(i32, int32_t, datamunge_nn_i32_from_f64_inline)
CLIP_ROW(i64, int64_t, datamunge_nn_i64_from_f64_inline)
CLIP_ROW(f32, float, FLOAT_VALUE)
CLIP_ROW(f64, double, DOUBLE_VALUE)
#undef BOOL_VALUE
#undef FLOAT_VALUE
#undef DOUBLE_VALUE
#undef CLIP_ROW

/** @brief Fixed Float64 constants for SELU and the error-function GELU scale. */
static const double selu_scale = 1.0507009873554804934193349852946;
static const double selu_alpha = 1.6732632423543772848170429916717;
static const double gelu_scale = 0x1.6a09e667f3bccp-1;

#define ACTIVATIONS(KIND, T, POW, EXPM1, ERF)                                                           \
  UNARY_ROW_ARGS(power_##KIND, T, T, const T scalar = (T)parameters[0];, POW(x, scalar))                \
  UNARY_ROW_ARGS(leaky_##KIND, T, T, const T scalar = (T)parameters[0];, x > 0 ? x : scalar * x)        \
  UNARY_ROW_ARGS(elu_##KIND, T, T, const T scalar = (T)parameters[0];, x > 0 ? x : scalar * EXPM1(x))   \
  UNARY_ROW(selu_##KIND, T, (T)selu_scale * (x > 0 ? x : (T)selu_alpha * EXPM1(x)))                     \
  UNARY_ROW(gelu_##KIND, T, (x * (T)0.5) * ((T)1 + ERF(x * (T)gelu_scale)))                             \
  BINARY_ROW_ARGS(leaky_grad_##KIND, T, T, const T slope = (T)parameters[0];, y * (x > 0 ? 1 : slope))
ACTIVATIONS(f32, float, powf, expm1f, erff)
ACTIVATIONS(f64, double, pow, expm1, erf)
#undef ACTIVATIONS

BINARY_ROW_ARGS(leaky_grad_i32, int32_t, int32_t,
    const uint32_t slope = (uint32_t)datamunge_nn_i32_from_f64_inline(parameters[0]);,
    (int32_t)((uint32_t)y * (x > 0 ? 1 : slope)))
BINARY_ROW_ARGS(leaky_grad_i64, int64_t, int64_t,
    const uint64_t slope = (uint64_t)datamunge_nn_i64_from_f64_inline(parameters[0]);,
    (int64_t)((uint64_t)y * (x > 0 ? 1 : slope)))
#undef BINARY_ROW
#undef BINARY_ROW_TYPED
#undef BINARY_ROW_ARGS
#undef BINARY_LOOP
#undef UNARY_ROUND
#undef UNARY_ORDER
#undef UNARY_ARITHMETIC
#undef UNARY_ROW
#undef UNARY_ROW_TYPED
#undef UNARY_ROW_ARGS
#undef UNARY_LOOP

#define NUMERIC(NAME) {NULL, NAME##_i32, NAME##_i64, NAME##_f32, NAME##_f64}
#define BOOL_IDENTITY(NAME) {identity_b, NAME##_i32, NAME##_i64, NAME##_f32, NAME##_f64}
#define INTEGER_IDENTITY(NAME) {identity_b, identity_i32, identity_i64, NAME##_f32, NAME##_f64}
#define MATH(NAME) {NULL, NULL, NULL, math_##NAME##_f32, math_##NAME##_f64}
static const ElementwiseRow unary_rows[][5] = {
    [DATAMUNGE_NN_NEGATE] = NUMERIC(neg),
    [DATAMUNGE_NN_SQUARE] = NUMERIC(square),
    [DATAMUNGE_NN_ABSOLUTE] = BOOL_IDENTITY(abs),
    [DATAMUNGE_NN_SIGN] = BOOL_IDENTITY(sign),
    [DATAMUNGE_NN_FLOOR] = INTEGER_IDENTITY(floor),
    [DATAMUNGE_NN_CEIL] = INTEGER_IDENTITY(ceil),
    [DATAMUNGE_NN_ROUND] = INTEGER_IDENTITY(round),
    [DATAMUNGE_NN_RELU] = BOOL_IDENTITY(relu),
    [DATAMUNGE_NN_RELU6] = BOOL_IDENTITY(relu6),
    [DATAMUNGE_NN_SQRT] = MATH(sqrt),
    [DATAMUNGE_NN_EXP] = MATH(exp),
    [DATAMUNGE_NN_LOG] = MATH(log),
    [DATAMUNGE_NN_LOG1P] = MATH(log1p),
    [DATAMUNGE_NN_EXPM1] = MATH(expm1),
    [DATAMUNGE_NN_SIN] = MATH(sin),
    [DATAMUNGE_NN_COS] = MATH(cos),
    [DATAMUNGE_NN_TAN] = MATH(tan),
    [DATAMUNGE_NN_ASIN] = MATH(asin),
    [DATAMUNGE_NN_ACOS] = MATH(acos),
    [DATAMUNGE_NN_ATAN] = MATH(atan),
    [DATAMUNGE_NN_SINH] = MATH(sinh),
    [DATAMUNGE_NN_COSH] = MATH(cosh),
    [DATAMUNGE_NN_ERF] = MATH(erf),
    [DATAMUNGE_NN_ERFC] = MATH(erfc),
    [DATAMUNGE_NN_LGAMMA] = MATH(lgamma),
    [DATAMUNGE_NN_TANH] = MATH(tanh),
    [DATAMUNGE_NN_RSQRT] = MATH(rsqrt),
    [DATAMUNGE_NN_RECIPROCAL] = MATH(reciprocal),
    [DATAMUNGE_NN_DIGAMMA] = MATH(digamma),
    [DATAMUNGE_NN_TRIGAMMA] = MATH(trigamma),
    [DATAMUNGE_NN_SIGMOID] = MATH(sigmoid),
    [DATAMUNGE_NN_SOFTPLUS] = MATH(softplus),
    [DATAMUNGE_NN_SOFTSIGN] = MATH(softsign),
    [DATAMUNGE_NN_LOGICAL_NOT] = {not_b},
    [DATAMUNGE_NN_IS_FINITE] = {NULL, NULL, NULL, finite_f32, finite_f64},
    [DATAMUNGE_NN_IS_NAN] = {NULL, NULL, NULL, nan_f32, nan_f64},
};
#undef MATH
#undef INTEGER_IDENTITY
#undef BOOL_IDENTITY
#undef NUMERIC

#define ACTIVATION_FLOAT(NAME) {NULL, NULL, NULL, NAME##_f32, NAME##_f64}
static const ElementwiseRow activation_rows[][5] = {
    [DATAMUNGE_NN_POWER_SCALAR] = ACTIVATION_FLOAT(power),
    [DATAMUNGE_NN_CLIP] = {clip_b, clip_i32, clip_i64, clip_f32, clip_f64},
    [DATAMUNGE_NN_LEAKY_RELU] = ACTIVATION_FLOAT(leaky),
    [DATAMUNGE_NN_ELU] = ACTIVATION_FLOAT(elu),
    [DATAMUNGE_NN_SELU] = ACTIVATION_FLOAT(selu),
    [DATAMUNGE_NN_GELU_ERF] = ACTIVATION_FLOAT(gelu),
    [DATAMUNGE_NN_LEAKY_RELU_GRAD] = {NULL, leaky_grad_i32, leaky_grad_i64, leaky_grad_f32, leaky_grad_f64},
};
#undef ACTIVATION_FLOAT

typedef struct ElementwiseJob {
  const unsigned char *left, *right;
  unsigned char* target;
  const int64_t* shape;
  const int64_t *sa, *sb;
  size_t rank, width, output_width;
  size_t base_a, base_b;
  int64_t step_a, step_b;
  ElementwiseRow row;
  const double* parameters;
} ElementwiseJob;

static ElementwiseRow select_binary(int dtype, datamunge_nn_BinaryOp operation) {
  if ((unsigned)dtype >= 5 || (unsigned)operation >= sizeof binary_rows / sizeof *binary_rows)
    return NULL;
  return binary_rows[operation][dtype];
}

static ElementwiseRow select_unary(int dtype, datamunge_nn_UnaryOp operation) {
  if ((unsigned)dtype >= 5 || (unsigned)operation >= sizeof unary_rows / sizeof *unary_rows)
    return NULL;
  return unary_rows[operation][dtype];
}

static datamunge_status run_flat(void* user, int64_t first, int64_t last) {
  const ElementwiseJob* job = user;
  const size_t width = job->width;
  const size_t a = job->base_a + (size_t)first * (size_t)job->step_a;
  const size_t b = job->base_b + (size_t)first * (size_t)job->step_b;
  job->row(job->target + first * job->output_width, job->left + a * width, job->right + b * width,
           last - first, job->step_a, job->step_b, 1, 0, 0, 0, job->parameters);
  return DATAMUNGE_OK;
}

/** @brief Dispatch a packed row using the same native pool and grain size. */
static datamunge_status packed(
    const void* left, const void* right, void* output, int64_t count, size_t width, size_t output_width, ElementwiseRow row,
    bool left_scalar, bool right_scalar, const double* parameters) {
  if (!row || count < 0 || (count && (!left || !right || !output)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: invalid packed arithmetic");
  if ((uint64_t)count > SIZE_MAX / width || (uint64_t)count > SIZE_MAX / output_width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "elementwise: packed byte count overflow");
  if (!count)
    return DATAMUNGE_OK;
  ElementwiseJob job = {.left = left, .right = right, .target = output, .width = width, .output_width = output_width,
                        .step_a = !left_scalar, .step_b = !right_scalar, .row = row, .parameters = parameters};
  if (count <= 32768)
    return run_flat(&job, 0, count);
  return datamunge_nn_parallel_for(0, count, 32768, run_flat, &job);
}

datamunge_status datamunge_nn_binary_packed(
    const void* left, const void* right, void* output, int64_t count, int dtype,
    bool left_scalar, bool right_scalar, datamunge_nn_BinaryOp operation) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  return packed(left, right, output, count, width, operation >= DATAMUNGE_NN_EQUAL ? 1 : width,
                select_binary(dtype, operation), left_scalar, right_scalar, NULL);
}

/* Vector providers are restricted to packed inputs, as in the C++ path. */
#define VECTOR_ROW(NAME, FN)                                                                            \
  static void NAME(void* target, const void* source, const void* ignored, int64_t count,                \
                   int64_t sa, int64_t sb, int64_t rows, int64_t pitch_out, int64_t pa, int64_t pb,     \
                   const double* parameters) {                                                          \
    (void)parameters;                                                                                   \
    (void)ignored; (void)sa; (void)sb; (void)rows; (void)pitch_out; (void)pa; (void)pb;                 \
    FN(source, target, count);                                                                          \
  }
VECTOR_ROW(vector_exp_f32, datamunge_nn_exp_f32)
VECTOR_ROW(vector_exp_f64, datamunge_nn_exp_f64)
VECTOR_ROW(vector_tanh_f32, datamunge_nn_tanh_f32)
VECTOR_ROW(vector_tanh_f64, datamunge_nn_tanh_f64)
VECTOR_ROW(vector_sigmoid_f32, datamunge_nn_sigmoid_f32)
VECTOR_ROW(vector_sigmoid_f64, datamunge_nn_sigmoid_f64)
#undef VECTOR_ROW

datamunge_status datamunge_nn_unary_packed(
    const void* input, void* output, int64_t count, int dtype, datamunge_nn_UnaryOp operation) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  ElementwiseRow row = select_unary(dtype, operation);
  if (row && (dtype == DATAMUNGE_NN_FLOAT32 || dtype == DATAMUNGE_NN_FLOAT64)) {
    const bool f32 = dtype == DATAMUNGE_NN_FLOAT32;
    if (operation == DATAMUNGE_NN_EXP)
      row = f32 ? vector_exp_f32 : vector_exp_f64;
    else if (operation == DATAMUNGE_NN_TANH && count >= 32)
      row = f32 ? vector_tanh_f32 : vector_tanh_f64;
    else if (operation == DATAMUNGE_NN_SIGMOID && count >= 32)
      row = f32 ? vector_sigmoid_f32 : vector_sigmoid_f64;
  }
  return packed(input, input, output, count, width, operation >= DATAMUNGE_NN_LOGICAL_NOT ? 1 : width,
                row, false, true, NULL);
}

/** @brief Right-align input strides and zero stretched axes. */
static datamunge_status broadcast_strides(datamunge_nn_TensorLayout layout, size_t rank, int64_t* out) {
  const size_t leading = rank - layout.rank;
  for (size_t i = 0; i < leading; ++i) out[i] = 0;
  if (layout.strides) {
    if (layout.rank)
      memcpy(out + leading, layout.strides, layout.rank * sizeof *out);
  } else {
    DATAMUNGE_TRY(datamunge_nn_contiguous_strides_inline(layout.shape, layout.rank, out + leading));
  }
  for (size_t i = 0; i < layout.rank; ++i)
    if (layout.shape[i] == 1)
      out[leading + i] = 0;
  return DATAMUNGE_OK;
}

/** @brief Walk outer coordinates once per strided row. */
static datamunge_status run_rows(void* user, int64_t first, int64_t last) {
  const ElementwiseJob* job = user;
  const size_t outer = job->rank - 1;
  const int64_t inner = job->shape[outer];
  const size_t width = job->width;
  if (outer == 1) {
    const size_t a = job->base_a + (size_t)first * (size_t)job->sa[0];
    const size_t b = job->base_b + (size_t)first * (size_t)job->sb[0];
    job->row(job->target + first * inner * job->output_width, job->left + a * width, job->right + b * width,
             inner, job->sa[1], job->sb[1], last - first, inner, job->sa[0], job->sb[0], job->parameters);
    return DATAMUNGE_OK;
  }
  int64_t local[8];
  int64_t* indices = outer <= sizeof local / sizeof *local ? local : datamunge_alloc(outer * sizeof *indices);
  if (!indices)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "elementwise: row coordinates");
  size_t a = job->base_a, b = job->base_b;
  int64_t linear = first;
  for (size_t axis = outer; axis-- > 0;) {
    indices[axis] = linear % job->shape[axis];
    linear /= job->shape[axis];
    a += (size_t)indices[axis] * (size_t)job->sa[axis];
    b += (size_t)indices[axis] * (size_t)job->sb[axis];
  }
  for (int64_t row = first; row < last; ++row) {
    job->row(job->target + row * inner * job->output_width, job->left + a * width, job->right + b * width,
             inner, job->sa[outer], job->sb[outer], 1, 0, 0, 0, job->parameters);
    if (row + 1 == last)
      break;
    for (size_t axis = outer; axis-- > 0;) {
      ++indices[axis];
      a += (size_t)job->sa[axis];
      b += (size_t)job->sb[axis];
      if (indices[axis] < job->shape[axis])
        break;
      a -= (size_t)job->sa[axis] * (size_t)indices[axis];
      b -= (size_t)job->sb[axis] * (size_t)indices[axis];
      indices[axis] = 0;
    }
  }
  if (indices != local)
    datamunge_free(indices);
  return DATAMUNGE_OK;
}

enum { TILE_ROWS = 16, TILE_COLUMNS = 32 };

/** @brief Keep both transposed inputs and their output tile in cache. */
static datamunge_status run_tiles(void* user, int64_t first, int64_t last) {
  const ElementwiseJob* job = user;
  const int64_t rows_count = job->shape[0], cols = job->shape[1];
  const int64_t columns = 1 + (cols - 1) / TILE_COLUMNS;
  const size_t width = job->width;
  for (int64_t tile = first; tile < last; ++tile) {
    const int64_t begin_row = (tile / columns) * TILE_ROWS;
    const int64_t begin_col = (tile % columns) * TILE_COLUMNS;
    const int64_t row_count = rows_count - begin_row < TILE_ROWS ? rows_count - begin_row : TILE_ROWS;
    const int64_t col_count = cols - begin_col < TILE_COLUMNS ? cols - begin_col : TILE_COLUMNS;
    const size_t start_a = job->base_a + begin_col * job->sa[1] + begin_row;
    const size_t start_b = job->base_b + begin_col * job->sb[1] + begin_row;
    job->row(job->target + (begin_row * cols + begin_col) * job->output_width,
             job->left + start_a * width, job->right + start_b * width,
             col_count, job->sa[1], job->sb[1], row_count, cols, 1, 1, job->parameters);
  }
  return DATAMUNGE_OK;
}

static datamunge_status run_view(ElementwiseJob* job, int64_t count) {
  if (!job->rank) {
    job->row(job->target, job->left + job->base_a * job->width, job->right + job->base_b * job->width,
             1, 0, 0, 1, 0, 0, 0, job->parameters);
    return DATAMUNGE_OK;
  }
  if (job->rank == 1) {
    job->step_a = job->sa[0];
    job->step_b = job->sb[0];
    if (count < 65536)
      return run_flat(job, 0, count);
    return datamunge_nn_parallel_for(0, count, 32768, run_flat, job);
  }
  if (job->rank == 2 && job->shape[0] >= TILE_ROWS && job->shape[1] >= TILE_COLUMNS && count >= 32768 &&
      job->sa[0] == 1 && job->sb[0] == 1 && job->sa[1] >= job->shape[0] && job->sb[1] >= job->shape[0]) {
    const int64_t tiles = (1 + (job->shape[0] - 1) / TILE_ROWS) * (1 + (job->shape[1] - 1) / TILE_COLUMNS);
    return datamunge_nn_parallel_for(0, tiles, 64, run_tiles, job);
  }
  const int64_t inner = job->shape[job->rank - 1];
  const int64_t row_count = count / inner;
  if (count < 65536 || row_count < 2)
    return run_rows(job, 0, row_count);
  const int64_t grain = 32768 / inner;
  return datamunge_nn_parallel_for(0, row_count, grain ? grain : 1, run_rows, job);
}

static datamunge_status binary_view(
    const void* left, datamunge_nn_TensorLayout a, const void* right, datamunge_nn_TensorLayout b,
    void* output, size_t output_bytes, const int64_t* shape, size_t rank, ElementwiseRow row,
    size_t width, size_t output_width, const double* parameters) {
  if (!row || a.dtype != b.dtype || (rank && !shape) || (a.rank && !a.shape) || (b.rank && !b.shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: invalid arithmetic layout");
  if (!datamunge_nn_tensor_broadcasts_into(a.shape, a.rank, shape, rank) ||
      !datamunge_nn_tensor_broadcasts_into(b.shape, b.rank, shape, rank))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: incompatible broadcast");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, rank, &count));
  if (!count)
    return DATAMUNGE_OK;
  if ((uint64_t)count > output_bytes / output_width || !left || !right || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: missing or short storage");
  size_t begin_a = 0, end_a = 0, begin_b = 0, end_b = 0;
  const datamunge_nn_HostLayout left_view = {a.storage_bytes, a.strides, a.offset};
  const datamunge_nn_HostLayout right_view = {b.storage_bytes, b.strides, b.offset};
  DATAMUNGE_TRY(datamunge_nn_view_interval(left_view, width, a.shape, a.rank, &begin_a, &end_a));
  DATAMUNGE_TRY(datamunge_nn_view_interval(right_view, width, b.shape, b.rank, &begin_b, &end_b));
  const size_t bytes = (size_t)count * output_width;
  if (datamunge_nn_host_ranges_overlap(output, bytes, (const unsigned char*)left + begin_a, end_a - begin_a) ||
      datamunge_nn_host_ranges_overlap(output, bytes, (const unsigned char*)right + begin_b, end_b - begin_b))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: output overlaps an input");

  int64_t local[16];
  int64_t* strides = rank <= 8 ? local : datamunge_calloc(rank, 2 * sizeof *strides);
  if (!strides)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "elementwise: broadcast strides");
  ElementwiseJob job = {.left = left, .right = right, .target = output, .shape = shape,
                   .sa = strides, .sb = strides + rank, .rank = rank, .width = width, .output_width = output_width,
                   .base_a = (size_t)a.offset, .base_b = (size_t)b.offset, .row = row, .parameters = parameters};
  datamunge_status status = broadcast_strides(a, rank, strides);
  if (status == DATAMUNGE_OK)
    status = broadcast_strides(b, rank, strides + rank);
  if (status == DATAMUNGE_OK)
    status = run_view(&job, count);
  if (strides != local)
    datamunge_free(strides);
  return status;
}

datamunge_status datamunge_nn_binary_view(
    const void* left, datamunge_nn_TensorLayout a, const void* right, datamunge_nn_TensorLayout b,
    void* output, size_t output_bytes, const int64_t* shape, size_t rank, datamunge_nn_BinaryOp operation) {
  const size_t width = datamunge_nn_dtype_size_inline(a.dtype);
  return binary_view(left, a, right, b, output, output_bytes, shape, rank,
                     select_binary(a.dtype, operation), width, operation >= DATAMUNGE_NN_EQUAL ? 1 : width, NULL);
}

static datamunge_status unary_view(
    const void* input, datamunge_nn_TensorLayout layout, void* output, size_t output_bytes,
    ElementwiseRow row, size_t output_width, datamunge_nn_UnaryOp vector_op, const double* parameters) {
  if (!row || (layout.rank && !layout.shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: invalid unary layout");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(layout.shape, layout.rank, &count));
  if (!count)
    return DATAMUNGE_OK;
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  if ((uint64_t)count > output_bytes / output_width || !input || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: missing or short storage");
  size_t begin = 0, end = 0;
  const datamunge_nn_HostLayout view = {layout.storage_bytes, layout.strides, layout.offset};
  DATAMUNGE_TRY(datamunge_nn_view_interval(view, width, layout.shape, layout.rank, &begin, &end));
  const unsigned char* source = input;
  if (datamunge_nn_host_ranges_overlap(output, (size_t)count * output_width, source + begin, end - begin))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elementwise: output overlaps the input");
  if (!layout.strides || datamunge_nn_shape_is_contiguous_inline(layout.shape, layout.strides, layout.rank, false))
    return parameters ? packed(source + begin, source + begin, output, count, width, output_width,
                               row, false, true, parameters) :
                        datamunge_nn_unary_packed(source + begin, output, count, layout.dtype, vector_op);

  ElementwiseJob job = {.left = source, .right = source, .target = output, .shape = layout.shape,
                        .sa = layout.strides, .sb = layout.strides, .rank = layout.rank, .width = width, .output_width = output_width,
                        .base_a = (size_t)layout.offset, .base_b = (size_t)layout.offset, .row = row, .parameters = parameters};
  return run_view(&job, count);
}

datamunge_status datamunge_nn_unary_view(
    const void* input, datamunge_nn_TensorLayout layout, void* output, size_t output_bytes,
    datamunge_nn_UnaryOp operation) {
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  return unary_view(input, layout, output, output_bytes, select_unary(layout.dtype, operation),
                    operation >= DATAMUNGE_NN_LOGICAL_NOT ? 1 : width, operation, NULL);
}

/** @brief Resolve the operation and reject reversed clip bounds before conversion. */
static ElementwiseRow select_activation(int dtype, datamunge_nn_ActivationOp op, double first, double second) {
  if ((unsigned)dtype >= 5 || (unsigned)op >= sizeof activation_rows / sizeof *activation_rows ||
      (op == DATAMUNGE_NN_CLIP && first > second))
    return NULL;
  return activation_rows[op][dtype];
}

/* A packed gradient has no row pitches or broadcast strides. */
#define LEAKY_GRAD_PACKED(NAME, T)                                                                       \
  static void NAME(void* target, const void* input, const void* seed, int64_t n,                         \
                   int64_t sa, int64_t sb, int64_t rows, int64_t pitch_out, int64_t pa, int64_t pb,     \
                   const double* parameters) {                                                         \
    (void)sa; (void)sb; (void)rows; (void)pitch_out; (void)pa; (void)pb;                                 \
    const T* x = input;                                                                                 \
    const T* y = seed;                                                                                  \
    T* restrict out = target;                                                                          \
    const T slope = (T)parameters[0];                                                                   \
    for (int64_t i = 0; i < n; ++i)                                                                     \
      out[i] = y[i] * (x[i] > 0 ? 1 : slope);                                                           \
  }

LEAKY_GRAD_PACKED(leaky_grad_packed_f32, float)
LEAKY_GRAD_PACKED(leaky_grad_packed_f64, double)
#undef LEAKY_GRAD_PACKED

datamunge_status datamunge_nn_activation_packed(
    const void* input, const void* seed, void* output, int64_t count, int dtype,
    datamunge_nn_ActivationOp operation, double first, double second) {
  const double parameters[] = {first, second};
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  const bool uses_seed = operation == DATAMUNGE_NN_LEAKY_RELU_GRAD;
  ElementwiseRow row = select_activation(dtype, operation, first, second);
  if (uses_seed) {
    if (dtype == DATAMUNGE_NN_FLOAT32) row = leaky_grad_packed_f32;
    if (dtype == DATAMUNGE_NN_FLOAT64) row = leaky_grad_packed_f64;
  }
  return packed(input, uses_seed ? seed : input, output, count, width, width,
                row, false, !uses_seed, parameters);
}

datamunge_status datamunge_nn_activation_view(
    const void* input, datamunge_nn_TensorLayout layout, const void* seed,
    datamunge_nn_TensorLayout seed_layout, void* output, size_t output_bytes,
    datamunge_nn_ActivationOp operation, double first, double second) {
  const double parameters[] = {first, second};
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  const ElementwiseRow row = select_activation(layout.dtype, operation, first, second);
  if (operation == DATAMUNGE_NN_LEAKY_RELU_GRAD)
    return binary_view(input, layout, seed, seed_layout, output, output_bytes, layout.shape,
                       layout.rank, row, width, width, parameters);
  return unary_view(input, layout, output, output_bytes, row, width, DATAMUNGE_NN_NEGATE, parameters);
}

/** @brief Row selection copies the chosen representation without floating-point conversion. */
typedef void (*SelectRow)(
    unsigned char* restrict, const unsigned char*, const unsigned char*, const unsigned char*, int64_t, int64_t, int64_t, int64_t);

#define SELECT_ROW(WIDTH)                                                                               \
  static void select_##WIDTH(unsigned char* restrict dst, const unsigned char* condition,               \
      const unsigned char* left, const unsigned char* right, int64_t count,                             \
      int64_t sc, int64_t sa, int64_t sb) {                                                             \
    if (!sc) {                                                                                          \
      const unsigned char* source = *condition ? left : right;                                          \
      const int64_t step = *condition ? sa : sb;                                                        \
      if (step == 1) {                                                                                  \
        memcpy(dst, source, (size_t)count * (WIDTH));                                                   \
      } else {                                                                                          \
        for (int64_t i = 0; i < count; ++i)                                                             \
          memcpy(dst + (size_t)i * (WIDTH), source + i * step * (WIDTH), (WIDTH));                      \
      }                                                                                                 \
    } else {                                                                                            \
      for (int64_t i = 0; i < count; ++i) {                                                             \
        const unsigned char* value = condition[i * sc] ? left + i * sa * (WIDTH) : right + i * sb * (WIDTH); \
        memcpy(dst + (size_t)i * (WIDTH), value, (WIDTH));                                              \
      }                                                                                                 \
    }                                                                                                   \
  }

SELECT_ROW(1)
SELECT_ROW(4)
SELECT_ROW(8)
#undef SELECT_ROW

typedef struct SelectionJob {
  const unsigned char* inputs[3];
  const int64_t* strides[3];
  size_t origins[3];
  unsigned char* output;
  const int64_t* shape;
  size_t rank, width;
  SelectRow row;
} SelectionJob;

static datamunge_status run_selection(void* user, int64_t first, int64_t last) {
  const SelectionJob* job = user;
  const size_t width = job->width;
  const size_t outer = job->rank ? job->rank - 1 : 0;
  const int64_t inner = job->rank ? job->shape[outer] : 1;
  size_t offsets[3] = {job->origins[0], job->origins[1], job->origins[2]};
  int64_t steps[3] = {0, 0, 0};
  if (job->rank)
    for (size_t k = 0; k < 3; ++k)
      steps[k] = job->strides[k][outer];
  if (job->rank <= 1) {
    for (size_t k = 0; k < 3; ++k)
      offsets[k] += (size_t)first * (size_t)steps[k];
    job->row(job->output + first * width, job->inputs[0] + offsets[0],
             job->inputs[1] + offsets[1] * width, job->inputs[2] + offsets[2] * width,
             last - first, steps[0], steps[1], steps[2]);
    return DATAMUNGE_OK;
  }

  int64_t local[8];
  int64_t* indices = outer <= sizeof local / sizeof *local ? local : datamunge_alloc(outer * sizeof *indices);
  if (!indices)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "where: row coordinates");
  int64_t linear = first;
  for (size_t axis = outer; axis-- > 0;) {
    indices[axis] = linear % job->shape[axis];
    linear /= job->shape[axis];
    for (size_t k = 0; k < 3; ++k)
      offsets[k] += (size_t)indices[axis] * (size_t)job->strides[k][axis];
  }
  for (int64_t row = first; row < last; ++row) {
    job->row(job->output + row * inner * width, job->inputs[0] + offsets[0],
             job->inputs[1] + offsets[1] * width, job->inputs[2] + offsets[2] * width,
             inner, steps[0], steps[1], steps[2]);
    if (row + 1 == last)
      break;
    for (size_t axis = outer; axis-- > 0;) {
      ++indices[axis];
      for (size_t k = 0; k < 3; ++k)
        offsets[k] += (size_t)job->strides[k][axis];
      if (indices[axis] < job->shape[axis])
        break;
      for (size_t k = 0; k < 3; ++k)
        offsets[k] -= (size_t)job->strides[k][axis] * (size_t)indices[axis];
      indices[axis] = 0;
    }
  }
  if (indices != local)
    datamunge_free(indices);
  return DATAMUNGE_OK;
}

static bool selection_flat_stride(
    const int64_t* shape, const int64_t* strides, size_t rank, int64_t* step) {
  bool scalar = true;
  for (size_t axis = 0; axis < rank; ++axis)
    if (shape[axis] > 1 && strides[axis] != 0) {
      scalar = false;
      break;
    }
  *step = scalar ? 0 : 1;
  return scalar || datamunge_nn_shape_is_contiguous_inline(shape, strides, rank, false);
}

datamunge_status datamunge_nn_where_view(
    const void* condition, datamunge_nn_TensorLayout c, const void* left, datamunge_nn_TensorLayout a,
    const void* right, datamunge_nn_TensorLayout b, void* output, size_t output_bytes,
    const int64_t* shape, size_t rank) {
  const size_t width = datamunge_nn_dtype_size_inline(a.dtype);
  if (!width || c.dtype != DATAMUNGE_NN_BOOL || a.dtype != b.dtype || (rank && !shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "where: invalid selection layout");
  const datamunge_nn_TensorLayout layouts[3] = {c, a, b};
  const unsigned char* inputs[3] = {condition, left, right};
  for (size_t k = 0; k < 3; ++k)
    if ((layouts[k].rank && !layouts[k].shape) ||
        !datamunge_nn_tensor_broadcasts_into(layouts[k].shape, layouts[k].rank, shape, rank))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "where: incompatible broadcast");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, rank, &count));
  if (!count)
    return DATAMUNGE_OK;
  if ((uint64_t)count > output_bytes / width || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "where: short output storage");
  const size_t bytes = (size_t)count * width;
  for (size_t k = 0; k < 3; ++k) {
    if (!inputs[k])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "where: missing input storage");
    const datamunge_nn_TensorLayout t = layouts[k];
    const datamunge_nn_HostLayout layout = {t.storage_bytes, t.strides, t.offset};
    size_t begin = 0, end = 0;
    DATAMUNGE_TRY(datamunge_nn_view_interval(layout, k ? width : 1, t.shape, t.rank, &begin, &end));
    if (datamunge_nn_host_ranges_overlap(output, bytes, inputs[k] + begin, end - begin))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "where: output overlaps an input");
  }

  int64_t local[24];
  int64_t* strides = rank <= 8 ? local : datamunge_calloc(rank, 3 * sizeof *strides);
  if (!strides)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "where: broadcast strides");
  SelectionJob job = {
      .inputs = {condition, left, right}, .strides = {strides, strides + rank, strides + 2 * rank},
      .origins = {(size_t)c.offset, (size_t)a.offset, (size_t)b.offset}, .output = output,
      .shape = shape, .rank = rank, .width = width,
      .row = width == 1 ? select_1 : width == 4 ? select_4 : select_8};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t k = 0; k < 3 && status == DATAMUNGE_OK; ++k)
    status = broadcast_strides(layouts[k], rank, strides + k * rank);
  if (status == DATAMUNGE_OK) {
    int64_t flat[3];
    if (rank > 1 &&
        selection_flat_stride(shape, job.strides[0], rank, &flat[0]) &&
        selection_flat_stride(shape, job.strides[1], rank, &flat[1]) &&
        selection_flat_stride(shape, job.strides[2], rank, &flat[2])) {
      job.rank = 1;
      job.shape = &count;
      for (size_t k = 0; k < 3; ++k)
        job.strides[k] = flat + k;
    }
    const int64_t row_width = job.rank > 1 ? shape[rank - 1] : 1;
    const int64_t rows_count = count / row_width;
    const int64_t grain = 32768 / row_width;
    status = count >= 65536 && rows_count > 1 ?
        datamunge_nn_parallel_for(0, rows_count, grain ? grain : 1, run_selection, &job) :
        run_selection(&job, 0, rows_count);
  }
  if (strides != local)
    datamunge_free(strides);
  return status;
}

/** @brief Packed bias/ReLU data and deterministic column-reduction workspace. */
typedef struct BiasReluJob {
  const void* input;
  const void* second;
  void* output;
  double* partial;
  int64_t rows, cols, seed_stride, chunk_rows;
} BiasReluJob;

/* Copy job fields before entering a strip so the inner loops can vectorize. */
#define BIAS_RELU_ROWS(KIND, T)                                                                         \
  static datamunge_status bias_relu_forward_##KIND(void* user, int64_t first, int64_t last) {            \
    const BiasReluJob* job = user;                                                                       \
    const int64_t cols = job->cols;                                                                      \
    const T* restrict input = job->input;                                                               \
    const T* restrict bias = job->second;                                                               \
    T* restrict output = job->output;                                                                   \
    for (int64_t r = first; r < last; ++r) {                                                             \
      const T* x = input + r * cols;                                                                    \
      T* y = output + r * cols;                                                                         \
      for (int64_t j = 0; j < cols; ++j) {                                                               \
        const T v = x[j] + bias[j];                                                                     \
        y[j] = v > 0 ? v : 0;                                                                           \
      }                                                                                                 \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                 \
  }                                                                                                    \
  static datamunge_status bias_relu_backward_##KIND(void* user, int64_t first, int64_t last) {           \
    const BiasReluJob* job = user;                                                                       \
    const int64_t cols = job->cols, rows = job->rows;                                                    \
    const int64_t stride = job->seed_stride, chunk_rows = job->chunk_rows;                               \
    const T* restrict output = job->input;                                                              \
    const T* restrict seed = job->second;                                                               \
    T* restrict grad = job->output;                                                                     \
    double* restrict partial = job->partial;                                                            \
    for (int64_t chunk = first; chunk < last; ++chunk) {                                                 \
      double* restrict sums = partial + chunk * cols;                                                   \
      const int64_t begin = chunk * chunk_rows;                                                         \
      const int64_t end = rows - begin < chunk_rows ? rows : begin + chunk_rows;                         \
      for (int64_t r = begin; r < end; ++r) {                                                            \
        const T* y = output + r * cols;                                                                 \
        const T* g = seed + r * stride;                                                                 \
        T* dx = grad + r * cols;                                                                        \
        for (int64_t j = 0; j < cols; ++j) {                                                             \
          const T value = g[j];                                                                         \
          const T masked = y[j] > 0 ? value : 0;                                                        \
          dx[j] = masked;                                                                               \
          sums[j] += (double)masked;                                                                    \
        }                                                                                               \
      }                                                                                                 \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                 \
  }                                                                                                    \
  static void bias_relu_sum_##KIND(void* target, const double* partial, int64_t chunks, int64_t cols) {  \
    T* bias_grad = target;                                                                             \
    for (int64_t j = 0; j < cols; ++j) {                                                               \
      double sum = 0;                                                                                   \
      for (int64_t chunk = 0; chunk < chunks; ++chunk)                                                    \
        sum += partial[chunk * cols + j];                                                              \
      bias_grad[j] = (T)sum;                                                                            \
    }                                                                                                   \
  }

BIAS_RELU_ROWS(f32, float)
BIAS_RELU_ROWS(f64, double)
#undef BIAS_RELU_ROWS

/** @brief Validate the element and byte extents of bias/ReLU arrays. */
static datamunge_status bias_relu_extent(int64_t rows, int64_t cols, int64_t stride, int dtype) {
  if (rows < 0 || cols < 0 || stride < cols || (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_add_relu: invalid matrix layout");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if ((uint64_t)cols > SIZE_MAX / width ||
      (rows > 1 && stride > (INT64_MAX - cols) / (rows - 1)) ||
      (rows && (uint64_t)((rows - 1) * stride + cols) > SIZE_MAX / width))
    return datamunge_error(DATAMUNGE_OVERFLOW, "bias_add_relu: matrix extent overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_bias_relu_forward(
    const void* input, const void* bias, void* output, int64_t rows, int64_t cols, int dtype) {
  DATAMUNGE_TRY(bias_relu_extent(rows, cols, cols, dtype));
  if (!rows || !cols)
    return DATAMUNGE_OK;
  if (!input || !bias || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_add_relu: missing matrix storage");
  BiasReluJob job = {.input = input, .second = bias, .output = output, .cols = cols};
  const int64_t grain = 32768 / cols;
  return datamunge_nn_parallel_for(0, rows, grain ? grain : 1,
      dtype == DATAMUNGE_NN_FLOAT32 ? bias_relu_forward_f32 : bias_relu_forward_f64, &job);
}

datamunge_status datamunge_nn_bias_relu_backward(
    const void* output, const void* seed, int64_t seed_stride, void* input_grad,
    void* bias_grad, int64_t rows, int64_t cols, int dtype) {
  DATAMUNGE_TRY(bias_relu_extent(rows, cols, seed_stride, dtype));
  if (!cols)
    return DATAMUNGE_OK;
  if (!bias_grad || (rows && (!output || !seed || !input_grad)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_add_relu: missing gradient storage");
  if (!rows) {
    memset(bias_grad, 0, (size_t)cols * datamunge_nn_dtype_size_inline(dtype));
    return DATAMUNGE_OK;
  }

  const int64_t grain = 32768 / cols;
  const int64_t row_limit = 1 + (rows - 1) / 64;
  const int64_t chunk_rows = grain > row_limit ? grain : row_limit;
  const int64_t chunks = 1 + (rows - 1) / chunk_rows;
  if ((uint64_t)cols > SIZE_MAX / sizeof(double) / (uint64_t)chunks)
    return datamunge_error(DATAMUNGE_OVERFLOW, "bias_add_relu: workspace extent overflow");
  double* partial = datamunge_calloc((size_t)chunks * (size_t)cols, sizeof *partial);
  if (!partial)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "bias_add_relu: gradient workspace");
  BiasReluJob job = {.input = output, .second = seed, .output = input_grad, .partial = partial,
                    .rows = rows, .cols = cols, .seed_stride = seed_stride, .chunk_rows = chunk_rows};
  const bool f32 = dtype == DATAMUNGE_NN_FLOAT32;
  const datamunge_status status = datamunge_nn_parallel_for(
      0, chunks, 1, f32 ? bias_relu_backward_f32 : bias_relu_backward_f64, &job);
  if (status == DATAMUNGE_OK) {
    if (f32)
      bias_relu_sum_f32(bias_grad, partial, chunks, cols);
    else
      bias_relu_sum_f64(bias_grad, partial, chunks, cols);
  }
  datamunge_free(partial);
  return status;
}
