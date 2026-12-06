/** @file conv_impl.h
 *  @brief Shared convolution geometry and typed CPU patch kernels. */
#ifndef DATAMUNGE_NN_CONV_IMPL_H
#define DATAMUNGE_NN_CONV_IMPL_H

#include <datamunge/nn/conv.h>
#include <string.h>

#include "gemm.h"

DATAMUNGE_C_BEGIN

/** @brief Report a shape with the wrong convolution rank. */
datamunge_status datamunge_nn_conv_expected_shape(
    const char*            operation,
    const char*            expected,
    datamunge_nn_ShapeSpan shape);

/** @brief Report inconsistent input and filter channel groups. */
datamunge_status datamunge_nn_conv_incompatible_filter(
    const char*            operation,
    datamunge_nn_ShapeSpan input,
    datamunge_nn_ShapeSpan filter,
    int64_t                groups);

/** @brief Report a mismatch between a gradient and the planned output. */
datamunge_status datamunge_nn_conv_gradient_shape_error(
    const char*            operation,
    datamunge_nn_ShapeSpan gradient,
    datamunge_nn_ShapeSpan expected);

/** @brief Task for one flattened batch and output-depth index. */
typedef datamunge_status (*datamunge_nn_ConvPlaneTask)(void* user, int64_t plane);

/** @brief Run planes in disjoint input-depth phases, preserving the serial phase order. */
datamunge_status datamunge_nn_conv_depth_phases(
    int64_t                    first,
    int64_t                    last,
    int64_t                    depth,
    int64_t                    effective,
    int64_t                    stride,
    datamunge_nn_ConvPlaneTask task,
    void*                      user);

/** @brief Expand trusted compact taps to global indices for the Tensor adjoint. */
datamunge_status datamunge_nn_max_pool_expand_taps(
    const datamunge_nn_ConvGeometry* plan,
    const uint8_t*                   taps,
    int64_t*                         argmax);

/** @brief Convert saved 2-D global argmax indices to image-relative indices. */
void datamunge_nn_max_pool_local_indices(
    int64_t  batch,
    int64_t  image_elements,
    int64_t  pooled_elements,
    int64_t* argmax);

/** @brief Run packed max pooling with Tensor-validated shape and buffers. */
datamunge_status datamunge_nn_max_pool_tensor(
    const datamunge_nn_ConvGeometry* plan,
    size_t                           axes,
    int                              dtype,
    const void*                      input,
    void*                            output,
    int64_t*                         argmax,
    uint8_t*                         taps);

/** @brief Route into a newly allocated Tensor, checking indices during scatter. */
datamunge_status datamunge_nn_max_pool_route_tensor(
    int64_t        batch,
    int64_t        image,
    int64_t        pooled,
    int            dtype,
    bool           gather,
    const int64_t* argmax,
    const void*    source,
    void*          destination);

/** @brief Identify windows whose positions fit alongside the compact sentinel. */
static inline bool datamunge_nn_max_pool_uses_taps(int64_t height, int64_t width) {
  return height > 0 && width > 0 && height <= (UINT8_MAX - 1) / width;
}

/** @brief Recorded tensor operations used by composed normalization. */
typedef enum NormPrimitive {
  NORM_CAST,         /**< Convert a Tensor to the inference dtype. */
  NORM_ADD_SCALAR,   /**< Add the scalar to a. */
  NORM_MUL_SCALAR,   /**< Multiply a by the scalar. */
  NORM_DIV_SCALAR,   /**< Divide a by the scalar. */
  NORM_ADD,          /**< Add a and b. */
  NORM_MUL,          /**< Multiply a by b. */
  NORM_SUB,          /**< Subtract b from a. */
  NORM_SQUARE,       /**< Square a. */
  NORM_RSQRT,        /**< Take the reciprocal square root of a. */
  NORM_POW,          /**< Raise a to the scalar exponent. */
  NORM_MEAN_KEEP,    /**< Average over leading axes and retain their dimensions. */
  NORM_SUM_LEADING,  /**< Sum over leading axes. */
  NORM_CHANNEL_ROWS, /**< Pack the last axis into width of a 2-D pooling Tensor. */
  NORM_PAD_CHANNELS, /**< Pad the packed channel axis with zeros. */
  NORM_AVG_CHANNELS, /**< Average across the packed channel axis. */
  NORM_RESTORE       /**< Restore the original Tensor shape. */
} NormPrimitive;

/** @brief Synchronous normalization primitive over caller-owned Tensor slots. */
typedef datamunge_status (
    *NormApply)(void* user, size_t dest, NormPrimitive op, size_t a, size_t b, double scalar);

/** @brief Indices in the normalization workspace for recorded results. */
enum {
  NORM_VALUE         = 5, /**< Normalized value or input adjoint. */
  NORM_SCALE_GRAD    = 6, /**< Scale adjoint in the training backward formula. */
  NORM_OFFSET_GRAD   = 7, /**< Offset adjoint in the training backward formula. */
  NORM_FORMULA_SLOTS = 11 /**< Number of required Tensor slots. */
};

/** @brief Plan a window along the last axis without overflowing its padded size. */
datamunge_status datamunge_nn_norm_channel_window(int64_t channels, int64_t radius, int64_t* width);

/** @brief Apply inference to slots holding input, scale, offset, mean and variance. */
datamunge_status datamunge_nn_norm_infer_formula(NormApply apply, void* user, double epsilon);

/** @brief Normalize slot zero using a windowed channel sum of squares. */
datamunge_status datamunge_nn_norm_response_formula(
    NormApply apply,
    void*     user,
    int64_t   width,
    double    bias,
    double    alpha,
    double    beta);

/** @brief Record training adjoints from slots holding input, scale and the incoming gradient. */
datamunge_status datamunge_nn_norm_grad_formula(
    NormApply apply,
    void*     user,
    int64_t   rows,
    double    epsilon,
    bool      input_gradient);

/** @brief Declare the packed fast paths for validated 2-D tiles. */
#define DATAMUNGE_NN_CONV_TILE_API(T, suffix)   \
  void datamunge_nn_conv_pack_tile_##suffix(    \
      const datamunge_nn_ConvGeometry* g,       \
      const T*                         image,   \
      int64_t                          batch,   \
      int64_t                          first,   \
      int64_t                          last,    \
      int64_t                          group,   \
      T*                               patches);                              \
  void datamunge_nn_conv_fold_tile_##suffix(    \
      const datamunge_nn_ConvGeometry* g,       \
      const T*                         patches, \
      int64_t                          batch,   \
      int64_t                          first,   \
      int64_t                          last,    \
      int64_t                          group,   \
      T*                               gradient);

/** @cond CONV_TILE_INTERNALS */
DATAMUNGE_NN_CONV_TILE_API(float, f32)
DATAMUNGE_NN_CONV_TILE_API(double, f64)
/** @endcond */
#undef DATAMUNGE_NN_CONV_TILE_API

/** @brief Convolution scratch slots that can be cached independently by a caller. */
typedef enum datamunge_nn_ConvSlot {
  CONV_PATCH,         /**< Packed input tile. */
  CONV_PATCH_ADJOINT, /**< GEMM result for the input adjoint. */
  CONV_MASK,          /**< Masked activation gradient. */
  CONV_PARTIAL,       /**< Ordered filter partials. */
  CONV_BIAS_PARTIAL,  /**< Ordered double bias partials. */
  CONV_SLOT_COUNT     /**< Number of scratch slots. */
} datamunge_nn_ConvSlot;

/** @brief Borrow provider-owned storage on the current thread. */
typedef datamunge_status (
    *datamunge_nn_ConvBorrow)(datamunge_nn_ConvSlot slot, size_t bytes, void** out, void* userdata);

/** @brief Optional workspace caches used by the Tensor adapter. */
typedef struct datamunge_nn_ConvResources {
  datamunge_nn_ConvBorrow        borrow;   /**< Cache for convolution buffers. */
  void*                          userdata; /**< Context of borrow. */
  const datamunge_nn_BlasMemory* blas;     /**< Native GEMM workspace provider. */
} datamunge_nn_ConvResources;

/** @brief Mode shared by the native scheduler and its typed kernels. */
typedef enum datamunge_nn_ConvMode {
  CONV_FORWARD,       /**< Ordinary forward. */
  CONV_INPUT,         /**< Ordinary input adjoint. */
  CONV_FILTER,        /**< Ordinary filter adjoint. */
  CONV_FUSED_FORWARD, /**< Forward with bias and ReLU. */
  CONV_FUSED_BACKWARD /**< Optional fused adjoints. */
} datamunge_nn_ConvMode;

/** @brief Borrowed CPU convolution operands and destinations. */
typedef struct datamunge_nn_ConvCall {
  const datamunge_nn_ConvGeometry* plan;            /**< Validated shape geometry. */
  datamunge_nn_ConvMode            mode;            /**< Operation to perform. */
  size_t                           axes;            /**< Number of spatial axes. */
  int                              dtype;           /**< Floating-point element type. */
  const void*                      input;           /**< Image buffer when read. */
  const void*                      filter;          /**< Filter buffer when read. */
  const void*                      bias;            /**< Bias for fused forward. */
  const void*                      activation;      /**< Saved activation for fused backward. */
  const void*                      gradient;        /**< Incoming output gradient when read. */
  void*                            output;          /**< Forward output. */
  void*                            input_gradient;  /**< Optional input adjoint. */
  void*                            filter_gradient; /**< Optional filter adjoint. */
  void*                            bias_gradient;   /**< Optional bias adjoint. */
  int64_t                          output_pitch;    /**< Forward or saved activation pixel pitch. */
  int64_t                          gradient_pitch;  /**< Incoming gradient pixel pitch. */
  bool accumulate_input; /**< Preserve prior contributions to the input adjoint. */
} datamunge_nn_ConvCall;

/** @brief Execute the CPU scheduler, optionally borrowing adapter-owned workspace.
 *  @param call Validated shape and operation. The adapter validates spans and pitches
 *         before calling with a workspace.
 *  @param resources Optional workspace hooks. NULL selects internal allocation and
 *         checks the operand spans before dispatch.
 */
datamunge_status datamunge_nn_conv_cpu_work(
    const datamunge_nn_ConvCall*      call,
    const datamunge_nn_ConvResources* resources);

DATAMUNGE_C_END

/** @brief Inline geometry entry points so the wrapper can specialize for spatial rank. */
#if defined(__GNUC__) || defined(__clang__)
#define DATAMUNGE_NN_CONV_INLINE static inline __attribute__((always_inline))
#else
#define DATAMUNGE_NN_CONV_INLINE static inline
#endif

/** @brief Add signed sizes before performing pointer or extent arithmetic. */
static inline bool conv_add_i64(int64_t a, int64_t b, int64_t* out) {
#if defined(__GNUC__) || defined(__clang__)
  return !__builtin_add_overflow(a, b, out);
#else
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b))
    return false;
  *out = a + b;
  return true;
#endif
}

/** @brief Subtract a signed extent or crop without negating INT64_MIN. */
static inline bool conv_sub_i64(int64_t a, int64_t b, int64_t* out) {
#if defined(__GNUC__) || defined(__clang__)
  return !__builtin_sub_overflow(a, b, out);
#else
  if ((b > 0 && a < INT64_MIN + b) || (b < 0 && a > INT64_MAX + b))
    return false;
  *out = a - b;
  return true;
#endif
}

/** @brief Multiply a signed displacement by a known nonnegative scale. */
static inline bool conv_mul_i64(int64_t a, int64_t b, int64_t* out) {
#if defined(__GNUC__) || defined(__clang__)
  return !__builtin_mul_overflow(a, b, out);
#else
  if ((b > 1) && (a > INT64_MAX / b || a < INT64_MIN / b))
    return false;
  *out = a * b;
  return true;
#endif
}

/** @brief Return the shared overflow diagnostic for unrepresentable extents. */
static inline datamunge_status conv_overflow(void) {
  return datamunge_error(DATAMUNGE_OVERFLOW, "convolution: geometry overflow");
}

/** @brief Calculate an output length, and its leading padding when requested. */
static inline datamunge_status datamunge_nn_conv_axis_inline(
    int64_t                  input,
    int64_t                  kernel,
    int64_t                  stride,
    int64_t                  dilation,
    datamunge_nn_ConvPadding mode,
    int64_t                  before,
    int64_t                  after,
    bool                     need_padding,
    datamunge_nn_ConvAxis*   out) {
  if (!out || input < 0 || stride <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid axis geometry");
  if (!need_padding && mode == DATAMUNGE_NN_CONV_SAME) {
    const uint64_t              numerator = (uint64_t)input + (uint64_t)stride - 1;
    const datamunge_nn_ConvAxis length    = {(int64_t)(numerator / (uint64_t)stride), 0};
    *out                                  = length;
    return DATAMUNGE_OK;
  }
  if (kernel < 0 || dilation <= 0 || (unsigned)mode > DATAMUNGE_NN_CONV_EXPLICIT)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid axis geometry");
  int64_t effective;
  if (!conv_mul_i64(kernel - 1, dilation, &effective) || !conv_add_i64(effective, 1, &effective))
    return conv_overflow();
  datamunge_nn_ConvAxis axis = {0, 0};
  if (mode == DATAMUNGE_NN_CONV_SAME) {
    int64_t tail = 1;
    axis.out     = input;
    if (stride != 1) {
      const int64_t remainder = input % stride;
      axis.out                = input / stride + (remainder != 0);
      tail                    = remainder ? remainder : stride;
    }
    if (effective > tail)
      axis.pad_before = (effective - tail) / 2;
  } else {
    int64_t padded = input;
    if (mode == DATAMUNGE_NN_CONV_EXPLICIT) {
      if (!conv_add_i64(padded, before, &padded) || !conv_add_i64(padded, after, &padded))
        return conv_overflow();
      axis.pad_before = before;
    }
    if (padded >= effective) {
      int64_t difference;
      if (!conv_sub_i64(padded, effective, &difference) ||
          !conv_add_i64(difference / stride, 1, &axis.out))
        return conv_overflow();
    }
  }
  *out = axis;
  return DATAMUNGE_OK;
}

/** @brief Check the option arrays before inspecting the input or filter shape. */
static inline datamunge_status
conv_check_options(datamunge_nn_ConvOptions options, size_t axes, const char* operation) {
  if (!options.strides || !options.dilations ||
      (unsigned)options.mode > DATAMUNGE_NN_CONV_EXPLICIT ||
      (options.mode == DATAMUNGE_NN_CONV_EXPLICIT && !options.padding))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "%s: invalid convolution options", operation);
  for (size_t i = 0; i < axes; ++i)
    if (options.strides[i] < 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: strides must be >= 1", operation);
  for (size_t i = 0; i < axes; ++i)
    if (options.dilations[i] < 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: dilations must be >= 1", operation);
  if (options.groups < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: groups must be >= 1", operation);
  return DATAMUNGE_OK;
}

/** @brief Reject negative shape extents before calculating products. */
static inline datamunge_status conv_nonnegative_shape(
    datamunge_nn_ShapeSpan shape,
    const char*            operation) {
  for (size_t i = 0; i < shape.rank; ++i)
    if (shape.dims[i] < 0)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "%s: negative tensor dimension", operation);
  return DATAMUNGE_OK;
}

/** @brief Return whether the caller supplies a readable shape span. */
static inline bool conv_readable(datamunge_nn_ShapeSpan shape) {
  return (!shape.rank || shape.dims) && shape.rank <= SIZE_MAX / sizeof(*shape.dims);
}

/** @brief Validate the activation layout common to convolution and pooling. */
static inline datamunge_status
conv_check_input(datamunge_nn_ShapeSpan input, size_t axes, const char* operation) {
  if (input.rank != axes + 2)
    return datamunge_nn_conv_expected_shape(
        operation,
        axes == 2 ? "input must be [N, H, W, C]" : "input must be [N, D, H, W, C]",
        input);
  return DATAMUNGE_OK;
}

/** @brief Populate the spatial part of the plan, including the synthetic depth of 2-D data. */
DATAMUNGE_NN_CONV_INLINE datamunge_status conv_plan_spatial(
    const int64_t*             input,
    const int64_t*             kernel,
    size_t                     axes,
    datamunge_nn_ConvOptions   options,
    datamunge_nn_ConvGeometry* g) {
  datamunge_nn_ConvAxis spatial[3] = {{1, 0}, {0, 0}, {0, 0}};
  for (size_t i = 0; i < axes; ++i)
    DATAMUNGE_TRY(datamunge_nn_conv_axis_inline(
        input[i + 1],
        kernel[i],
        options.strides[i],
        options.dilations[i],
        options.mode,
        options.mode == DATAMUNGE_NN_CONV_EXPLICIT ? options.padding[2 * i] : 0,
        options.mode == DATAMUNGE_NN_CONV_EXPLICIT ? options.padding[2 * i + 1] : 0,
        true,
        &spatial[i + 3 - axes]));
  const size_t y = axes - 2;
  g->n           = input[0];
  g->d           = axes == 3 ? input[1] : 1;
  g->h           = input[1 + y];
  g->w           = input[2 + y];
  g->c           = input[axes + 1];
  g->kd          = axes == 3 ? kernel[0] : 1;
  g->kh          = kernel[y];
  g->kw          = kernel[y + 1];
  g->sd          = axes == 3 ? options.strides[0] : 1;
  g->sh          = options.strides[y];
  g->sw          = options.strides[y + 1];
  g->dd          = axes == 3 ? options.dilations[0] : 1;
  g->dh          = options.dilations[y];
  g->dw          = options.dilations[y + 1];
  g->od          = spatial[0].out;
  g->oh          = spatial[1].out;
  g->ow          = spatial[2].out;
  g->pf          = spatial[0].pad_before;
  g->pt          = spatial[1].pad_before;
  g->pl          = spatial[2].pad_before;
  return DATAMUNGE_OK;
}

/** @brief Check flattened work sizes and select the pointwise fast path. */
DATAMUNGE_NN_CONV_INLINE datamunge_status conv_finalize(datamunge_nn_ConvGeometry* g) {
  int64_t window, image;
  if (!conv_mul_i64(g->kd, g->kh, &window) || !conv_mul_i64(window, g->kw, &window) ||
      !conv_mul_i64(window, g->cg, &g->columns) || !conv_mul_i64(g->n, g->od, &g->planes) ||
      !conv_mul_i64(g->oh, g->ow, &g->rows) || !conv_mul_i64(g->d, g->h, &image) ||
      !conv_mul_i64(image, g->w, &g->pixels))
    return conv_overflow();
  g->pointwise = g->kd == 1 && g->kh == 1 && g->kw == 1 && g->sd == 1 && g->sh == 1 && g->sw == 1 &&
                 g->pf == 0 && g->pt == 0 && g->pl == 0 && g->od == g->d && g->oh == g->h &&
                 g->ow == g->w && g->groups == 1;
  return DATAMUNGE_OK;
}

/** @brief Plan convolution at the spatial rank known by the caller. */
DATAMUNGE_NN_CONV_INLINE datamunge_status datamunge_nn_conv_geometry_inline(
    datamunge_nn_ShapeSpan     input,
    datamunge_nn_ShapeSpan     filter,
    size_t                     axes,
    datamunge_nn_ConvOptions   options,
    const char*                operation,
    datamunge_nn_ConvGeometry* out) {
  if ((axes != 2 && axes != 3) || !operation || !out || !conv_readable(input) ||
      !conv_readable(filter))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid geometry request");
  DATAMUNGE_TRY(conv_check_options(options, axes, operation));
  DATAMUNGE_TRY(conv_check_input(input, axes, operation));
  if (filter.rank != axes + 2)
    return datamunge_nn_conv_expected_shape(
        operation,
        axes == 2 ? "filter must be [KH, KW, C_in, C_out]"
                  : "filter must be [KD, KH, KW, C_in, C_out]",
        filter);
  DATAMUNGE_TRY(conv_nonnegative_shape(input, operation));
  DATAMUNGE_TRY(conv_nonnegative_shape(filter, operation));
  const int64_t             channels = input.dims[axes + 1];
  datamunge_nn_ConvGeometry g;
  g.o      = filter.dims[axes + 1];
  g.groups = options.groups;
  g.cg     = filter.dims[axes];
  int64_t grouped_channels;
  if (!conv_mul_i64(g.cg, g.groups, &grouped_channels) || grouped_channels != channels)
    return datamunge_nn_conv_incompatible_filter(operation, input, filter, g.groups);
  g.og = g.o;
  if (g.groups != 1) {
    if (g.o % g.groups)
      return datamunge_nn_conv_incompatible_filter(operation, input, filter, g.groups);
    g.og = g.o / g.groups;
  }
  DATAMUNGE_TRY(conv_plan_spatial(input.dims, filter.dims, axes, options, &g));
  DATAMUNGE_TRY(conv_finalize(&g));
  *out = g;
  return DATAMUNGE_OK;
}

/** @brief Plan pooling at the spatial rank known by the caller. */
DATAMUNGE_NN_CONV_INLINE datamunge_status datamunge_nn_pool_geometry_inline(
    datamunge_nn_ShapeSpan     input,
    const int64_t*             window,
    const int64_t*             strides,
    size_t                     axes,
    datamunge_nn_ConvPadding   mode,
    const char*                operation,
    datamunge_nn_ConvGeometry* out) {
  if ((axes != 2 && axes != 3) || !operation || !out || !conv_readable(input) || !window ||
      !strides)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pooling: invalid geometry request");
  DATAMUNGE_TRY(conv_check_input(input, axes, operation));
  for (size_t i = 0; i < axes; ++i)
    if (window[i] < 1 || strides[i] < 1)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "%s: window and strides must be >= 1", operation);
  if (mode != DATAMUNGE_NN_CONV_SAME && mode != DATAMUNGE_NN_CONV_VALID)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: use SAME or VALID padding", operation);
  DATAMUNGE_TRY(conv_nonnegative_shape(input, operation));
  const int64_t                  unit[]  = {1, 1, 1};
  const datamunge_nn_ConvOptions options = {strides, unit, NULL, 1, mode};
  datamunge_nn_ConvGeometry      g;
  DATAMUNGE_TRY(conv_plan_spatial(input.dims, window, axes, options, &g));
  g.o      = g.c;
  g.groups = 1;
  g.cg = g.og = g.c;
  DATAMUNGE_TRY(conv_finalize(&g));
  *out = g;
  return DATAMUNGE_OK;
}

/** @brief Compare a gradient shape against output extents without temporary allocation. */
static inline datamunge_status datamunge_nn_conv_check_gradient(
    const datamunge_nn_ConvGeometry* plan,
    size_t                           axes,
    datamunge_nn_ShapeSpan           gradient,
    const char*                      operation) {
  const int64_t spatial[] = {plan->od, plan->oh, plan->ow};
  int64_t       expected[5];
  expected[0] = plan->n;
  for (size_t i = 0; i < axes; ++i)
    expected[i + 1] = spatial[3 - axes + i];
  expected[axes + 1] = plan->o;
  if (gradient.rank == axes + 2) {
    size_t i = 0;
    for (; i < gradient.rank && gradient.dims[i] == expected[i]; ++i) {
    }
    if (i == gradient.rank)
      return DATAMUNGE_OK;
  }
  const datamunge_nn_ShapeSpan expected_span = {expected, axes + 2};
  return datamunge_nn_conv_gradient_shape_error(operation, gradient, expected_span);
}

/** @brief Generate typed patch transfer. Boolean arguments specialize the 2-D and adjoint paths. */
#define DATAMUNGE_NN_CONV_PATCH_ROWS(T, suffix)                                             \
  DATAMUNGE_NN_CONV_INLINE void datamunge_nn_conv_patch_rows_##suffix(                      \
      const datamunge_nn_ConvGeometry* g,                                                   \
      const T*                         input,                                               \
      int64_t                          n,                                                   \
      int64_t                          oz,                                                  \
      int64_t                          first,                                               \
      int64_t                          last,                                                \
      int64_t                          group,                                               \
      T*                               output,                                              \
      bool                             volume,                                              \
      bool                             fold,                                                \
      bool                             contiguous_channels) {                                                           \
    const int64_t line = g->kw * g->cg, plane = g->kh * line;                               \
    if (first == last || !g->ow || !g->columns)                                             \
      return;                                                                               \
    if ((volume && !g->d) || !g->h || !g->w) {                                              \
      if (!fold)                                                                            \
        memset(output, 0, (size_t)(last - first) * g->ow * g->columns * sizeof(T));         \
      return;                                                                               \
    }                                                                                       \
    const int64_t kernel_depth = volume ? g->kd : 1;                                        \
    const int64_t z_start      = volume ? oz * g->sd - g->pf : 0;                           \
    const int64_t x_span       = (g->kw - 1) * g->dw;                                       \
    for (int64_t oy = first; oy < last; ++oy) {                                             \
      for (int64_t ox = 0; ox < g->ow; ++ox) {                                              \
        const int64_t x_start = ox * g->sw - g->pl;                                         \
        const bool    dense_line =                                                          \
            contiguous_channels && g->dw == 1 && x_start >= 0 && x_start <= g->w - g->kw;   \
        const int64_t patch = ((oy - first) * g->ow + ox) * g->columns;                     \
        const T*      src   = fold ? input + patch : NULL;                                  \
        T*            dst   = fold ? NULL : output + patch;                                 \
        for (int64_t a = 0; a < kernel_depth; ++a) {                                        \
          const int64_t iz = volume ? z_start + a * g->dd : 0;                              \
          if (volume && (iz < 0 || iz >= g->d)) {                                           \
            if (fold) {                                                                     \
              src += plane;                                                                 \
            } else {                                                                        \
              memset(dst, 0, (size_t)plane * sizeof(T));                                    \
              dst += plane;                                                                 \
            }                                                                               \
            continue;                                                                       \
          }                                                                                 \
          for (int64_t i = 0; i < g->kh; ++i) {                                             \
            const int64_t iy = oy * g->sh - g->pt + i * g->dh;                              \
            if (iy < 0 || iy >= g->h) {                                                     \
              if (fold) {                                                                   \
                src += line;                                                                \
              } else {                                                                      \
                memset(dst, 0, (size_t)line * sizeof(T));                                   \
                dst += line;                                                                \
              }                                                                             \
              continue;                                                                     \
            }                                                                               \
            const int64_t image_row = volume ? (n * g->d + iz) * g->h + iy : n * g->h + iy; \
            const int64_t offset    = image_row * g->w * g->c + group * g->cg;              \
            if (dense_line) {                                                               \
              const int64_t pixel = offset + x_start * g->c;                                \
              if (fold) {                                                                   \
                T* target = output + pixel;                                                 \
                for (int64_t c = 0; c < line; ++c)                                          \
                  target[c] += src[c];                                                      \
                src += line;                                                                \
              } else {                                                                      \
                memcpy(dst, input + pixel, (size_t)line * sizeof(T));                       \
                dst += line;                                                                \
              }                                                                             \
              continue;                                                                     \
            }                                                                               \
            if (!fold && !contiguous_channels && x_start >= 0 && x_span < g->w - x_start) { \
              const T* row = input + offset;                                                \
              for (int64_t j = 0; j < g->kw; ++j, dst += g->cg) {                           \
                const int64_t ix = x_start + j * g->dw;                                     \
                memcpy(dst, row + ix * g->c, (size_t)g->cg * sizeof(T));                    \
              }                                                                             \
              continue;                                                                     \
            }                                                                               \
            if (fold) {                                                                     \
              T* row = output + offset;                                                     \
              for (int64_t j = 0; j < g->kw; ++j, src += g->cg) {                           \
                const int64_t ix = x_start + j * g->dw;                                     \
                if (ix < 0 || ix >= g->w)                                                   \
                  continue;                                                                 \
                T* pixel = row + ix * g->c;                                                 \
                for (int64_t c = 0; c < g->cg; ++c)                                         \
                  pixel[c] += src[c];                                                       \
              }                                                                             \
            } else {                                                                        \
              const T* row = input + offset;                                                \
              for (int64_t j = 0; j < g->kw; ++j, dst += g->cg) {                           \
                const int64_t ix = x_start + j * g->dw;                                     \
                if (ix < 0 || ix >= g->w)                                                   \
                  memset(dst, 0, (size_t)g->cg * sizeof(T));                                \
                else                                                                        \
                  memcpy(dst, row + ix * g->c, (size_t)g->cg * sizeof(T));                  \
              }                                                                             \
            }                                                                               \
          }                                                                                 \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
  }

/** @cond CONV_TYPED_PATCH_KERNELS */
DATAMUNGE_NN_CONV_PATCH_ROWS(float, f32)
DATAMUNGE_NN_CONV_PATCH_ROWS(double, f64)
/** @endcond */
#undef DATAMUNGE_NN_CONV_PATCH_ROWS

#undef DATAMUNGE_NN_CONV_INLINE

#endif
