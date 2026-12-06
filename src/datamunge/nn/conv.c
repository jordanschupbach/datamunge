/** @file conv.c
 *  @brief Geometry and native CPU kernels for convolution and pooling. */

#include <math.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/nn/conv.h>
#include <datamunge/nn/parallel.h>

#include "conv_impl.h"
#include "parallel_impl.h"
#include "shape_impl.h"

/** @brief Format a rank error with the actual shape. */
datamunge_status datamunge_nn_conv_expected_shape(
    const char*            operation,
    const char*            expected,
    datamunge_nn_ShapeSpan shape) {
  datamunge_text_buffer message = {0};
  datamunge_text_appendf(&message, "%s: %s, got ", operation, expected);
  datamunge_nn_shape_append_text(&message, shape);
  return datamunge_nn_shape_message(&message);
}

/** @brief Report an incompatible grouped filter using both original shapes. */
datamunge_status datamunge_nn_conv_incompatible_filter(
    const char*            operation,
    datamunge_nn_ShapeSpan input,
    datamunge_nn_ShapeSpan filter,
    int64_t                groups) {
  datamunge_text_buffer message = {0};
  datamunge_text_appendf(&message, "%s: filter ", operation);
  datamunge_nn_shape_append_text(&message, filter);
  datamunge_text_append(&message, datamunge_text_of(" does not fit input "));
  datamunge_nn_shape_append_text(&message, input);
  datamunge_text_appendf(&message, " with groups=%" PRId64, groups);
  return datamunge_nn_shape_message(&message);
}

datamunge_status datamunge_nn_conv_gradient_shape_error(
    const char*            operation,
    datamunge_nn_ShapeSpan gradient,
    datamunge_nn_ShapeSpan expected) {
  datamunge_text_buffer message = {0};
  datamunge_text_appendf(&message, "%s: gradient shape ", operation);
  datamunge_nn_shape_append_text(&message, gradient);
  datamunge_text_append(&message, datamunge_text_of(" does not match the convolution output "));
  datamunge_nn_shape_append_text(&message, expected);
  return datamunge_nn_shape_message(&message);
}

datamunge_status datamunge_nn_conv_axis(
    int64_t                  input,
    int64_t                  kernel,
    int64_t                  stride,
    int64_t                  dilation,
    datamunge_nn_ConvPadding mode,
    int64_t                  before,
    int64_t                  after,
    datamunge_nn_ConvAxis*   out) {
  return datamunge_nn_conv_axis_inline(
      input, kernel, stride, dilation, mode, before, after, true, out);
}

datamunge_status datamunge_nn_conv_geometry(
    datamunge_nn_ShapeSpan     input,
    datamunge_nn_ShapeSpan     filter,
    size_t                     axes,
    datamunge_nn_ConvOptions   options,
    const char*                operation,
    datamunge_nn_ConvGeometry* out) {
  return datamunge_nn_conv_geometry_inline(input, filter, axes, options, operation, out);
}

datamunge_status datamunge_nn_pool_geometry(
    datamunge_nn_ShapeSpan     input,
    const int64_t*             window,
    const int64_t*             strides,
    size_t                     axes,
    datamunge_nn_ConvPadding   mode,
    const char*                operation,
    datamunge_nn_ConvGeometry* out) {
  return datamunge_nn_pool_geometry_inline(input, window, strides, axes, mode, operation, out);
}

/** @brief Invert one output extent under the conventional transpose size rule. */
static bool transpose_length(
    int64_t                  input,
    int64_t                  kernel,
    int64_t                  stride,
    int64_t                  dilation,
    datamunge_nn_ConvPadding mode,
    int64_t                  before,
    int64_t                  after,
    int64_t*                 out) {
  if (mode == DATAMUNGE_NN_CONV_SAME)
    return conv_mul_i64(input, stride, out);
  int64_t effective, length;
  if (!conv_mul_i64(kernel - 1, dilation, &effective) || !conv_add_i64(effective, 1, &effective) ||
      !conv_mul_i64(input - 1, stride, &length) || !conv_add_i64(length, effective, &length))
    return false;
  if (mode == DATAMUNGE_NN_CONV_EXPLICIT &&
      (!conv_sub_i64(length, before, &length) || !conv_sub_i64(length, after, &length)))
    return false;
  *out = length;
  return true;
}

datamunge_status datamunge_nn_conv_transposed_shape(
    datamunge_nn_ShapeSpan   input,
    datamunge_nn_ShapeSpan   filter,
    size_t                   axes,
    datamunge_nn_ConvOptions options,
    int64_t*                 out) {
  if ((axes != 2 && axes != 3) || !out || !conv_readable(input) || !conv_readable(filter))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid transpose request");
  if (input.rank != axes + 2 || filter.rank != axes + 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "%s",
        axes == 2 ? "conv2d_transpose: need x [N, H, W, C] and filter [KH, KW, O, C]"
                  : "conv3d_transpose: need x [N, D, H, W, C] and filter [KD, KH, KW, O, C]");
  const char* operation = axes == 2 ? "conv2d_backprop_input" : "conv3d_backprop_input";
  DATAMUNGE_TRY(conv_check_options(options, axes, operation));
  DATAMUNGE_TRY(conv_nonnegative_shape(input, operation));
  DATAMUNGE_TRY(conv_nonnegative_shape(filter, operation));
  int64_t shape[5] = {input.dims[0]};
  for (size_t i = 0; i < axes; ++i)
    if (!transpose_length(
            input.dims[i + 1],
            filter.dims[i],
            options.strides[i],
            options.dilations[i],
            options.mode,
            options.mode == DATAMUNGE_NN_CONV_EXPLICIT ? options.padding[2 * i] : 0,
            options.mode == DATAMUNGE_NN_CONV_EXPLICIT ? options.padding[2 * i + 1] : 0,
            &shape[i + 1]))
      return conv_overflow();
  if (!conv_mul_i64(filter.dims[axes], options.groups, &shape[axes + 1]))
    return conv_overflow();
  memcpy(out, shape, (axes + 2) * sizeof(*out));
  return DATAMUNGE_OK;
}

/** @brief Mapping from consecutive worker indices to planes of one depth phase. */
typedef struct ConvPhase {
  int64_t                    depth;     /**< Output planes per example. */
  int64_t                    phase;     /**< First depth in this phase. */
  int64_t                    step;      /**< Distance between disjoint depths. */
  int64_t                    per_image; /**< Number of matching depths in each full example. */
  datamunge_nn_ConvPlaneTask task;      /**< Operation for one plane. */
  void*                      user;      /**< Borrowed task context. */
} ConvPhase;

/** @brief Count the entries before a flattened index in the current phase. */
static int64_t phase_prefix(const ConvPhase* p, int64_t end) {
  const int64_t depth = end % p->depth;
  const int64_t tail  = depth <= p->phase ? 0 : 1 + (depth - p->phase - 1) / p->step;
  return (end / p->depth) * p->per_image + tail;
}

/** @brief Map a worker's range back to the original increasing plane indices. */
static datamunge_status run_phase(void* user, int64_t first, int64_t last) {
  const ConvPhase* p = user;
  for (int64_t i = first; i < last; ++i) {
    const int64_t n = i / p->per_image, oz = p->phase + (i % p->per_image) * p->step;
    DATAMUNGE_TRY(p->task(p->user, n * p->depth + oz));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_conv_depth_phases(
    int64_t                    first,
    int64_t                    last,
    int64_t                    depth,
    int64_t                    effective,
    int64_t                    stride,
    datamunge_nn_ConvPlaneTask task,
    void*                      user) {
  if (first < 0 || last < first || stride <= 0 || !task || (first < last && depth <= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid depth phase range");
  if (first == last)
    return DATAMUNGE_OK;
  const int64_t step = effective <= 0 ? 1 : 1 + (effective - 1) / stride;
  ConvPhase     p    = {depth, 0, step, 0, task, user};
  for (p.phase = 0; p.phase < step && p.phase < depth; ++p.phase) {
    p.per_image = 1 + (depth - p.phase - 1) / step;
    DATAMUNGE_TRY(datamunge_nn_parallel_for(
        phase_prefix(&p, first), phase_prefix(&p, last), 1, run_phase, &p));
  }
  return DATAMUNGE_OK;
}

/** @brief Borrowed buffers and offsets for one dense patch transfer. */
typedef struct ConvPatch {
  const datamunge_nn_ConvGeometry* plan;  /**< Validated convolution geometry. */
  const void*                      input; /**< Image for packing or patch matrix for folding. */
  void*   output;      /**< Patch matrix for packing or gradient image for folding. */
  int64_t first_plane; /**< First output plane represented in the patch buffer. */
  int64_t group;       /**< Input-channel group. */
  int     dtype;       /**< Floating point type of both buffers. */
} ConvPatch;

/** @brief Bound the coordinate arithmetic used for dilation and signed cropping. */
static bool patch_coordinate_fits(
    int64_t outputs,
    int64_t stride,
    int64_t before,
    int64_t kernel,
    int64_t dilation) {
  int64_t offset, last;
  return before != INT64_MIN && conv_mul_i64(outputs - 1, stride, &last) &&
         conv_sub_i64(last, before, &last) && conv_mul_i64(kernel - 1, dilation, &offset) &&
         conv_add_i64(last, offset, &last);
}

/** @brief Check pointers, group boundaries and representable offsets before dispatch. */
static datamunge_status
check_patch(const ConvPatch* p, const void* image, const void* patches, int64_t rows) {
  const datamunge_nn_ConvGeometry* g = p->plan;
  int64_t                          tile, size;
  if (!datamunge_nn_dtype_is_floating(p->dtype) || p->group < 0 || p->group >= g->groups)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid patch dtype or group");
  if (!rows || !g->ow || !g->columns)
    return DATAMUNGE_OK;
  const size_t width = p->dtype == DATAMUNGE_NN_FLOAT32 ? sizeof(float) : sizeof(double);
  if (!conv_mul_i64(rows, g->ow, &tile) || !conv_mul_i64(tile, g->columns, &tile) ||
      (uint64_t)tile > SIZE_MAX / width || !conv_mul_i64(g->n, g->pixels, &size) ||
      !conv_mul_i64(size, g->c, &size) || (uint64_t)size > SIZE_MAX / width ||
      !patch_coordinate_fits(g->od, g->sd, g->pf, g->kd, g->dd) ||
      !patch_coordinate_fits(g->oh, g->sh, g->pt, g->kh, g->dh) ||
      !patch_coordinate_fits(g->ow, g->sw, g->pl, g->kw, g->dw))
    return conv_overflow();
  if (!patches || (size && !image))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "convolution: missing patch or image buffer");
  return DATAMUNGE_OK;
}

/** @brief Specialize the native patch loops for validated 2-D tiles. */
#define DATAMUNGE_NN_CONV_TILE_TASKS(T, suffix)                                           \
  void datamunge_nn_conv_pack_tile_##suffix(                                              \
      const datamunge_nn_ConvGeometry* g,                                                 \
      const T*                         image,                                             \
      int64_t                          batch,                                             \
      int64_t                          first,                                             \
      int64_t                          last,                                              \
      int64_t                          group,                                             \
      T*                               patches) {                                                                       \
    datamunge_nn_conv_patch_rows_##suffix(                                                \
        g, image, batch, 0, first, last, group, patches, false, false, g->groups == 1);   \
  }                                                                                       \
  void datamunge_nn_conv_fold_tile_##suffix(                                              \
      const datamunge_nn_ConvGeometry* g,                                                 \
      const T*                         patches,                                           \
      int64_t                          batch,                                             \
      int64_t                          first,                                             \
      int64_t                          last,                                              \
      int64_t                          group,                                             \
      T*                               gradient) {                                                                      \
    datamunge_nn_conv_patch_rows_##suffix(                                                \
        g, patches, batch, 0, first, last, group, gradient, false, true, g->groups == 1); \
  }

/** @cond CONV_TILE_INTERNALS */
DATAMUNGE_NN_CONV_TILE_TASKS(float, f32)
DATAMUNGE_NN_CONV_TILE_TASKS(double, f64)
/** @endcond */
#undef DATAMUNGE_NN_CONV_TILE_TASKS

/** @brief Specialize patch workers for packing, accumulation and channel grouping. */
#if defined(__GNUC__) || defined(__clang__)
#define DATAMUNGE_NN_PATCH_INLINE static inline __attribute__((always_inline))
#else
#define DATAMUNGE_NN_PATCH_INLINE static inline
#endif

/** @brief Transfer a row tile, indexing the patch buffer separately from the image. */
DATAMUNGE_NN_PATCH_INLINE void transfer_rows(
    const ConvPatch* p,
    int64_t          plane,
    int64_t          first,
    int64_t          last,
    int64_t          offset,
    bool             fold,
    bool             contiguous_channels) {
  const datamunge_nn_ConvGeometry* g = p->plan;
  const int64_t                    n = plane / g->od, oz = plane % g->od;
  if (p->dtype == DATAMUNGE_NN_FLOAT32) {
    const float* src = p->input;
    float*       dst = p->output;
    datamunge_nn_conv_patch_rows_f32(
        g,
        fold ? src + offset : src,
        n,
        oz,
        first,
        last,
        p->group,
        fold ? dst : dst + offset,
        true,
        fold,
        contiguous_channels);
  } else {
    const double* src = p->input;
    double*       dst = p->output;
    datamunge_nn_conv_patch_rows_f64(
        g,
        fold ? src + offset : src,
        n,
        oz,
        first,
        last,
        p->group,
        fold ? dst : dst + offset,
        true,
        fold,
        contiguous_channels);
  }
}

/** @brief Check and transfer a single tile in the caller's thread. */
static datamunge_status patch_rows(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const void*                      image,
    const void*                      patches,
    int64_t                          plane,
    int64_t                          first,
    int64_t                          last,
    int64_t                          group,
    void*                            output,
    bool                             fold) {
  if (!g || plane < 0 || plane >= g->planes || first < 0 || last < first || last > g->oh)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid patch row range");
  const ConvPatch p = {g, fold ? patches : image, output, plane, group, dtype};
  DATAMUNGE_TRY(check_patch(&p, image, patches, last - first));
  if (first != last && g->ow && g->columns && (!fold || g->pixels))
    transfer_rows(&p, plane, first, last, 0, fold, g->groups == 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_conv_pack_rows(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const void*                      input,
    int64_t                          plane,
    int64_t                          first,
    int64_t                          last,
    int64_t                          group,
    void*                            patches) {
  return patch_rows(g, dtype, input, patches, plane, first, last, group, patches, false);
}

datamunge_status datamunge_nn_conv_fold_rows(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const void*                      patches,
    int64_t                          plane,
    int64_t                          first,
    int64_t                          last,
    int64_t                          group,
    void*                            gradient) {
  return patch_rows(g, dtype, gradient, patches, plane, first, last, group, gradient, true);
}

/** @brief Pack independent rows from a contiguous range of output planes. */
static inline datamunge_status
pack_plane_rows(void* user, int64_t first, int64_t last, bool contiguous_channels) {
  const ConvPatch*                 p     = user;
  const datamunge_nn_ConvGeometry* g     = p->plan;
  const int64_t                    width = g->ow * g->columns;
  int64_t plane = p->first_plane + first / g->oh;
  int64_t oy = first % g->oh;
  while (first < last) {
    const int64_t available = g->oh - oy;
    const int64_t rows = last - first < available ? last - first : available;
    transfer_rows(p, plane, oy, oy + rows, first * width, false, contiguous_channels);
    first += rows;
    ++plane;
    oy = 0;
  }
  return DATAMUNGE_OK;
}

/** @brief Pack patches covering the full channel range of each pixel. */
static datamunge_status pack_ungrouped(void* user, int64_t first, int64_t last) {
  return pack_plane_rows(user, first, last, true);
}

/** @brief Pack patches containing a subset of channels at each pixel. */
static datamunge_status pack_grouped(void* user, int64_t first, int64_t last) {
  return pack_plane_rows(user, first, last, false);
}

/** @brief Add one plane of ungrouped patches to the original input pixels. */
static datamunge_status fold_ungrouped(void* user, int64_t plane) {
  const ConvPatch*                 p = user;
  const datamunge_nn_ConvGeometry* g = p->plan;
  transfer_rows(p, plane, 0, g->oh, (plane - p->first_plane) * g->rows * g->columns, true, true);
  return DATAMUNGE_OK;
}

/** @brief Add one plane of grouped patches to the original input pixels. */
static datamunge_status fold_grouped(void* user, int64_t plane) {
  const ConvPatch*                 p = user;
  const datamunge_nn_ConvGeometry* g = p->plan;
  transfer_rows(p, plane, 0, g->oh, (plane - p->first_plane) * g->rows * g->columns, true, false);
  return DATAMUNGE_OK;
}

#undef DATAMUNGE_NN_PATCH_INLINE

/** @brief Check and schedule a contiguous range of planes. */
static datamunge_status patch_planes(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const void*                      image,
    const void*                      patches,
    int64_t                          first,
    int64_t                          last,
    int64_t                          group,
    void*                            output,
    bool                             fold) {
  if (!g || first < 0 || last < first || last > g->planes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid patch plane range");
  int64_t count;
  if (!conv_mul_i64(last - first, g->oh, &count))
    return conv_overflow();
  ConvPatch p = {g, fold ? patches : image, output, first, group, dtype};
  DATAMUNGE_TRY(check_patch(&p, image, patches, count));
  if (!count || !g->ow || !g->columns || (fold && !g->pixels))
    return DATAMUNGE_OK;
  if (!fold) {
    const int64_t grain = 4096 / (g->ow * g->columns);
    return datamunge_nn_parallel_for(
        0, count, grain > 1 ? grain : 1, g->groups == 1 ? pack_ungrouped : pack_grouped, &p);
  }
  const int64_t effective = (g->kd - 1) * g->dd + 1;
  return datamunge_nn_conv_depth_phases(
      first, last, g->od, effective, g->sd, g->groups == 1 ? fold_ungrouped : fold_grouped, &p);
}

datamunge_status datamunge_nn_conv_pack_planes(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const void*                      input,
    int64_t                          first,
    int64_t                          last,
    int64_t                          group,
    void*                            patches) {
  return patch_planes(g, dtype, input, patches, first, last, group, patches, false);
}

datamunge_status datamunge_nn_conv_fold_planes(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const void*                      patches,
    int64_t                          first,
    int64_t                          last,
    int64_t                          group,
    void*                            gradient) {
  return patch_planes(g, dtype, gradient, patches, first, last, group, gradient, true);
}

/** @brief Borrowed depthwise buffers for a synchronous native submission. */
typedef struct DepthwiseWork {
  const datamunge_nn_ConvGeometry* plan;    /**< Spatial geometry and group counts. */
  const void*                      first;   /**< Input image or filter. */
  const void*                      second;  /**< Filter or output gradient. */
  void*                            output;  /**< Dense destination. */
  double*                          partial; /**< Per-image filter sums for the filter adjoint. */
} DepthwiseWork;

/** @brief Compute independent depthwise output rows. */
#define DATAMUNGE_NN_DEPTHWISE_FORWARD(T, suffix)                                            \
  static datamunge_status depthwise_forward_##suffix(void* opaque, int64_t lo, int64_t hi) { \
    const DepthwiseWork*             work = opaque;                                          \
    const datamunge_nn_ConvGeometry* g    = work->plan;                                      \
    const T* restrict x                   = work->first;                                     \
    const T* restrict f                   = work->second;                                    \
    T* restrict y                         = work->output;                                    \
    const int64_t m                       = g->og;                                           \
    for (int64_t r = lo; r < hi; ++r) {                                                      \
      const int64_t n = r / g->oh, oy = r % g->oh;                                           \
      for (int64_t ox = 0; ox < g->ow; ++ox) {                                               \
        T* out = y + ((n * g->oh + oy) * g->ow + ox) * g->o;                                 \
        memset(out, 0, (size_t)g->o * sizeof(T));                                            \
        for (int64_t i = 0; i < g->kh; ++i) {                                                \
          const int64_t iy = oy * g->sh - g->pt + i * g->dh;                                 \
          if (iy < 0 || iy >= g->h)                                                          \
            continue;                                                                        \
          for (int64_t j = 0; j < g->kw; ++j) {                                              \
            const int64_t ix = ox * g->sw - g->pl + j * g->dw;                               \
            if (ix < 0 || ix >= g->w)                                                        \
              continue;                                                                      \
            const T* in = x + ((n * g->h + iy) * g->w + ix) * g->c;                          \
            const T* fk = f + (i * g->kw + j) * g->o;                                        \
            if (m == 1) {                                                                    \
              for (int64_t c = 0; c < g->c; ++c)                                             \
                out[c] += in[c] * fk[c];                                                     \
            } else if (m == 2) {                                                             \
              for (int64_t c = 0; c < g->c; ++c) {                                           \
                out[2 * c] += in[c] * fk[2 * c];                                             \
                out[2 * c + 1] += in[c] * fk[2 * c + 1];                                     \
              }                                                                              \
            } else {                                                                         \
              for (int64_t c = 0; c < g->c; ++c)                                             \
                for (int64_t k = 0; k < m; ++k)                                              \
                  out[c * m + k] += in[c] * fk[c * m + k];                                   \
            }                                                                                \
          }                                                                                  \
        }                                                                                    \
      }                                                                                      \
    }                                                                                        \
    return DATAMUNGE_OK;                                                                     \
  }

/** @brief Gather contributions to independent input rows. */
#define DATAMUNGE_NN_DEPTHWISE_INPUT(T, suffix)                                            \
  static datamunge_status depthwise_input_##suffix(void* opaque, int64_t lo, int64_t hi) { \
    const DepthwiseWork*             work = opaque;                                        \
    const datamunge_nn_ConvGeometry* g    = work->plan;                                    \
    const T*                         f    = work->first;                                   \
    const T*                         dy   = work->second;                                  \
    T*                               dx   = work->output;                                  \
    const int64_t                    m    = g->og;                                         \
    for (int64_t r = lo; r < hi; ++r) {                                                    \
      const int64_t n = r / g->h, iy = r % g->h;                                           \
      for (int64_t ix = 0; ix < g->w; ++ix) {                                              \
        T* d = dx + ((n * g->h + iy) * g->w + ix) * g->c;                                  \
        memset(d, 0, (size_t)g->c * sizeof(T));                                            \
        for (int64_t i = 0; i < g->kh; ++i) {                                              \
          const int64_t ty = iy + g->pt - i * g->dh; /* Invert the output row stride. */   \
          if (ty < 0 || ty % g->sh != 0 || ty / g->sh >= g->oh)                            \
            continue;                                                                      \
          const int64_t oy = ty / g->sh;                                                   \
          for (int64_t j = 0; j < g->kw; ++j) {                                            \
            const int64_t tx = ix + g->pl - j * g->dw;                                     \
            if (tx < 0 || tx % g->sw != 0 || tx / g->sw >= g->ow)                          \
              continue;                                                                    \
            const int64_t ox   = tx / g->sw;                                               \
            const T*      grad = dy + ((n * g->oh + oy) * g->ow + ox) * g->o;              \
            const T*      fk   = f + (i * g->kw + j) * g->o;                               \
            if (m == 1) {                                                                  \
              for (int64_t c = 0; c < g->c; ++c)                                           \
                d[c] += grad[c] * fk[c];                                                   \
            } else {                                                                       \
              for (int64_t c = 0; c < g->c; ++c)                                           \
                for (int64_t k = 0; k < m; ++k)                                            \
                  d[c] += grad[c * m + k] * fk[c * m + k];                                 \
            }                                                                              \
          }                                                                                \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
    return DATAMUNGE_OK;                                                                   \
  }

/** @brief Accumulate filter contributions into independent per-image sums. */
#define DATAMUNGE_NN_DEPTHWISE_FILTER(T, suffix)                                            \
  static datamunge_status depthwise_filter_##suffix(void* opaque, int64_t lo, int64_t hi) { \
    const DepthwiseWork*             work = opaque;                                         \
    const datamunge_nn_ConvGeometry* g    = work->plan;                                     \
    const T*                         x    = work->first;                                    \
    const T*                         dy   = work->second;                                   \
    const int64_t                    taps = g->kh * g->kw;                                  \
    const int64_t                    m    = g->og;                                          \
    for (int64_t n = lo; n < hi; ++n) {                                                     \
      double* acc = work->partial + n * taps * g->o;                                        \
      for (int64_t oy = 0; oy < g->oh; ++oy)                                                \
        for (int64_t ox = 0; ox < g->ow; ++ox) {                                            \
          const T* grad = dy + ((n * g->oh + oy) * g->ow + ox) * g->o;                      \
          for (int64_t i = 0; i < g->kh; ++i) {                                             \
            const int64_t iy = oy * g->sh - g->pt + i * g->dh;                              \
            if (iy < 0 || iy >= g->h)                                                       \
              continue;                                                                     \
            for (int64_t j = 0; j < g->kw; ++j) {                                           \
              const int64_t ix = ox * g->sw - g->pl + j * g->dw;                            \
              if (ix < 0 || ix >= g->w)                                                     \
                continue;                                                                   \
              const T* in = x + ((n * g->h + iy) * g->w + ix) * g->c;                       \
              double*  a  = acc + (i * g->kw + j) * g->o;                                   \
              if (m == 1) {                                                                 \
                for (int64_t c = 0; c < g->c; ++c)                                          \
                  a[c] += (double)(in[c] * grad[c]);                                        \
              } else {                                                                      \
                for (int64_t c = 0; c < g->c; ++c)                                          \
                  for (int64_t k = 0; k < m; ++k)                                           \
                    a[c * m + k] += (double)(in[c] * grad[c * m + k]);                      \
              }                                                                             \
            }                                                                               \
          }                                                                                 \
        }                                                                                   \
    }                                                                                       \
    return DATAMUNGE_OK;                                                                    \
  }

/** @cond CONV_TYPED_DEPTHWISE_KERNELS */
DATAMUNGE_NN_DEPTHWISE_FORWARD(float, f32)
DATAMUNGE_NN_DEPTHWISE_FORWARD(double, f64)
DATAMUNGE_NN_DEPTHWISE_INPUT(float, f32)
DATAMUNGE_NN_DEPTHWISE_INPUT(double, f64)
DATAMUNGE_NN_DEPTHWISE_FILTER(float, f32)
DATAMUNGE_NN_DEPTHWISE_FILTER(double, f64)
/** @endcond */
#undef DATAMUNGE_NN_DEPTHWISE_FILTER
#undef DATAMUNGE_NN_DEPTHWISE_INPUT
#undef DATAMUNGE_NN_DEPTHWISE_FORWARD

/** @brief Native worker kernels indexed by operation and floating dtype. */
static const datamunge_nn_ParallelTask depthwise_tasks[3][2] = {
    {depthwise_forward_f32, depthwise_forward_f64},
    {depthwise_input_f32, depthwise_input_f64},
    {depthwise_filter_f32, depthwise_filter_f64},
};

/** @brief Validate the numerator limits in the inverse stride mapping. */
static bool
depthwise_inverse_fits(int64_t extent, int64_t padding, int64_t kernel, int64_t dilation) {
  int64_t last, offset;
  return conv_add_i64(extent - 1, padding, &last) && conv_mul_i64(kernel - 1, dilation, &offset) &&
         conv_sub_i64(padding, offset, &last);
}

/** @brief Add image partials in batch order and cast the finished filter gradient. */
static datamunge_status finish_depthwise_filter(
    DepthwiseWork*            work,
    int64_t                   count,
    int                       dtype,
    datamunge_nn_ParallelTask task) {
  const int64_t n = work->plan->n;
  int64_t       elements;
  if (!conv_mul_i64(n, count, &elements) || (uint64_t)elements > SIZE_MAX / sizeof(double))
    return conv_overflow();
  work->partial = datamunge_calloc((size_t)elements, sizeof(double));
  if (!work->partial)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "convolution: depthwise filter workspace");
  const datamunge_status status = datamunge_nn_parallel_for(0, n, 1, task, work);
  if (status == DATAMUNGE_OK) {
    for (int64_t q = 0; q < count; ++q) {
      double total = 0.0;
      for (int64_t image = 0; image < n; ++image)
        total += work->partial[image * count + q];
      if (dtype == DATAMUNGE_NN_FLOAT32)
        ((float*)work->output)[q] = (float)total;
      else
        ((double*)work->output)[q] = total;
    }
  }
  datamunge_free(work->partial);
  return status;
}

datamunge_status datamunge_nn_depthwise_2d(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    datamunge_nn_DepthwiseDirection  direction,
    const void*                      first,
    const void*                      second,
    void*                            output) {
  if (!g || g->d != 1 || g->kd != 1 || g->od != 1 || g->cg != 1 ||
      !datamunge_nn_dtype_is_floating(dtype) ||
      (unsigned)direction > DATAMUNGE_NN_DEPTHWISE_FILTER_GRADIENT)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid depthwise plan or dtype");
  int64_t image, filter, activation;
  if (!conv_mul_i64(g->n, g->pixels, &image) || !conv_mul_i64(image, g->c, &image) ||
      !conv_mul_i64(g->columns, g->o, &filter) || !conv_mul_i64(g->n, g->rows, &activation) ||
      !conv_mul_i64(activation, g->o, &activation))
    return conv_overflow();
  const size_t width = dtype == DATAMUNGE_NN_FLOAT32 ? sizeof(float) : sizeof(double);
  if ((uint64_t)image > SIZE_MAX / width || (uint64_t)filter > SIZE_MAX / width ||
      (uint64_t)activation > SIZE_MAX / width)
    return conv_overflow();
  const int64_t dst = direction == DATAMUNGE_NN_DEPTHWISE_FORWARD          ? activation
                      : direction == DATAMUNGE_NN_DEPTHWISE_INPUT_GRADIENT ? image
                                                                           : filter;
  if (!dst)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: missing depthwise output");
  if (!image || !filter || !activation) {
    memset(output, 0, (size_t)dst * width);
    return DATAMUNGE_OK;
  }
  if (!first || !second)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: missing depthwise input");
  if (!patch_coordinate_fits(g->oh, g->sh, g->pt, g->kh, g->dh) ||
      !patch_coordinate_fits(g->ow, g->sw, g->pl, g->kw, g->dw) ||
      (direction == DATAMUNGE_NN_DEPTHWISE_INPUT_GRADIENT &&
       (!depthwise_inverse_fits(g->h, g->pt, g->kh, g->dh) ||
        !depthwise_inverse_fits(g->w, g->pl, g->kw, g->dw))))
    return conv_overflow();

  const datamunge_nn_ParallelTask task = depthwise_tasks[direction][dtype == DATAMUNGE_NN_FLOAT64];
  DepthwiseWork                   work = {g, first, second, output, NULL};
  if (direction == DATAMUNGE_NN_DEPTHWISE_FILTER_GRADIENT)
    return finish_depthwise_filter(&work, filter, dtype, task);
  const int64_t height = direction == DATAMUNGE_NN_DEPTHWISE_FORWARD ? g->oh : g->h;
  return datamunge_nn_parallel_for(0, g->n * height, 1, task, &work);
}

/** @brief Cache and parallelism budgets of the convolution scheduler. */
enum {
  CONV_TILE_BYTES   = 384 << 10, /**< Patch cache budget of one 2-D worker. */
  CONV_VOLUME_BYTES = 64 << 20,  /**< Patch workspace budget for 3-D chunks. */
  CONV_PARTS        = 16         /**< Fixed maximum number of filter partials. */
};

/** @brief One native invocation and its validated task geometry. */
typedef struct ConvJob {
  const datamunge_nn_ConvCall*      args;         /**< Caller buffers and geometry. */
  const datamunge_nn_ConvResources* resource;     /**< Optional caches. */
  int64_t                           image;        /**< Elements per input example. */
  int64_t                           pixels;       /**< Output positions across all examples. */
  int64_t                           kernel;       /**< Elements in the complete filter. */
  int64_t                           block;        /**< Output height rows per 2-D tile. */
  int64_t                           blocks;       /**< Number of 2-D tiles per image. */
  int64_t                           columns;      /**< Elements in the patch workspace. */
  int64_t                           chunk;        /**< Output planes per 3-D chunk. */
  int64_t                           flat;         /**< Output pixel rows per pointwise task. */
  void*                             partial;      /**< Dense filter partials. */
  double*                           bias_partial; /**< Dense bias partials, in double. */
} ConvJob;

/** @brief Own the fallback allocations of one submission or worker callback. */
typedef struct ConvScratch {
  const datamunge_nn_ConvResources* resource; /**< Optional borrowed cache. */
  void* owned[CONV_SLOT_COUNT];               /**< Fallback storage freed on return. */
} ConvScratch;

/** @brief Borrow workspace without zero-initializing a tile that GEMM will overwrite. */
static datamunge_status
conv_borrow(ConvScratch* scratch, datamunge_nn_ConvSlot slot, int64_t n, size_t width, void** out) {
  if ((uint64_t)n > SIZE_MAX / width)
    return conv_overflow();
  const size_t bytes = (size_t)n * width;
  if (!bytes) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  if (scratch->resource && scratch->resource->borrow)
    return scratch->resource->borrow(slot, bytes, out, scratch->resource->userdata);
  *out = scratch->owned[slot] = datamunge_alloc(bytes);
  return *out ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "convolution: CPU workspace");
}

/** @brief Release fallback allocations while leaving provider-owned storage alone. */
static void conv_release(ConvScratch* scratch) {
  if (scratch->resource && scratch->resource->borrow)
    return;
  for (size_t i = 0; i < CONV_SLOT_COUNT; ++i)
    if (scratch->owned[i])
      datamunge_free(scratch->owned[i]);
}

/** @brief Scheduler callback with a scratch scope local to each worker. */
typedef datamunge_status (*ConvWorker)(const ConvJob*, ConvScratch*, int64_t, int64_t);

/** @brief Borrow the job while a worker submission is active. */
typedef struct ConvLaunch {
  const ConvJob* job;    /**< Shared read-only geometry and independent destinations. */
  ConvWorker     worker; /**< Concrete typed range kernel. */
} ConvLaunch;

/** @brief Invoke a task and clean up on both success and failure. */
static datamunge_status conv_run_task(void* context, int64_t first, int64_t last) {
  const ConvLaunch*      launch  = context;
  ConvScratch            scratch = {.resource = launch->job->resource};
  const datamunge_status status  = launch->worker(launch->job, &scratch, first, last);
  conv_release(&scratch);
  return status;
}

/** @brief Run a convolution range in the native worker pool. */
static datamunge_status
conv_launch(const ConvJob* job, int64_t end, int64_t grain, ConvWorker worker) {
  if (end <= 0)
    return DATAMUNGE_OK;
  ConvLaunch launch = {job, worker};
  if (datamunge_nn_parallel_short(0, end, grain) || datamunge_nn_parallel_one_thread())
    return conv_run_task(&launch, 0, end);
  return datamunge_nn_parallel_for(0, end, grain, conv_run_task, &launch);
}

/** @brief Submit native GEMM tasks using the same worker pool as convolution. */
static datamunge_status
conv_gemm_submit(int64_t n, int64_t grain, datamunge_nn_BlasRange task, void* context, void* user) {
  (void)user;
  return datamunge_nn_parallel_for(0, n, grain, task, context);
}

/** @brief Query the pool through the GEMM worker-count interface. */
static datamunge_status conv_gemm_workers(int64_t* threads) {
  int n;
  DATAMUNGE_TRY(datamunge_nn_get_num_threads(&n));
  *threads = n;
  return DATAMUNGE_OK;
}

/** @brief Synchronous executor for the parallel GEMM path. */
static const datamunge_nn_BlasExecutor conv_executor = {conv_gemm_submit, NULL, 1};

/** @brief Smaller of two extents. */
static inline int64_t conv_min(int64_t a, int64_t b) {
  return a < b ? a : b;
}

/** @brief Clamp a scheduling divisor to one. */
static inline int64_t conv_positive(int64_t n) {
  return n > 1 ? n : 1;
}

/** @brief Determine how many rows or planes fit in one scratch budget. */
static int64_t
conv_block(int64_t length, int64_t rows, int64_t cols, size_t width, int64_t budget) {
  int64_t bytes;
  if (!conv_mul_i64(rows, cols, &bytes) || !conv_mul_i64(bytes, (int64_t)width, &bytes))
    return 1;
  return conv_positive(conv_min(length, budget / conv_positive(bytes)));
}

/** @brief Compute extents and schedule without changing the original tiling rules. */
static datamunge_status conv_job_geometry(ConvJob* job, size_t width) {
  const datamunge_nn_ConvGeometry* g = job->args->plan;
  if (!conv_mul_i64(g->pixels, g->c, &job->image) ||
      !conv_mul_i64(g->planes, g->rows, &job->pixels) ||
      !conv_mul_i64(g->columns, g->o, &job->kernel))
    return conv_overflow();
  if (g->pointwise) {
    if (job->args->mode == CONV_FUSED_FORWARD || job->args->mode == CONV_FUSED_BACKWARD) {
      const int64_t wider = g->c > g->o ? g->c : g->o;
      int64_t       bytes;
      job->flat = conv_mul_i64(wider, (int64_t)width, &bytes)
                      ? conv_min(256, CONV_TILE_BYTES / conv_positive(bytes))
                      : 0;
      if (job->flat < 64)
        job->flat = 64;
    }
    return DATAMUNGE_OK;
  }
  int64_t rows;
  if (job->args->axes == 2) {
    job->block  = conv_block(g->oh, g->ow, g->columns, width, CONV_TILE_BYTES);
    job->blocks = g->oh ? 1 + (g->oh - 1) / job->block : 0;
    if (!conv_mul_i64(job->block, g->ow, &rows))
      return conv_overflow();
  } else {
    job->chunk = conv_block(g->planes, g->rows, g->columns, width, CONV_VOLUME_BYTES);
    if (!conv_mul_i64(job->chunk, g->rows, &rows))
      return conv_overflow();
  }
  if (!conv_mul_i64(rows, g->columns, &job->columns))
    return conv_overflow();
  return DATAMUNGE_OK;
}

/** @cond CONV_CPU_INSTANTIATIONS */
#define CV_SUFFIX(name) name##_f32
#define CV_TYPE float
#define CV_GEMM datamunge_nn_sgemm_work
#define CV_PACK datamunge_nn_conv_pack_tile_f32
#define CV_FOLD datamunge_nn_conv_fold_tile_f32
#include "conv_cpu.inc"
#undef CV_FOLD
#undef CV_PACK
#undef CV_GEMM
#undef CV_TYPE
#undef CV_SUFFIX

#define CV_SUFFIX(name) name##_f64
#define CV_TYPE double
#define CV_GEMM datamunge_nn_dgemm_work
#define CV_PACK datamunge_nn_conv_pack_tile_f64
#define CV_FOLD datamunge_nn_conv_fold_tile_f64
#include "conv_cpu.inc"
#undef CV_FOLD
#undef CV_PACK
#undef CV_GEMM
#undef CV_TYPE
#undef CV_SUFFIX
/** @endcond */

/** @brief Dense buffers submitted to a synchronous pooling worker. */
typedef struct PoolJob {
  const datamunge_nn_ConvGeometry* plan;        /**< Pooling geometry. */
  const void*                      source;      /**< Input or output gradient. */
  void*                            destination; /**< Output or input gradient. */
} PoolJob;

/** @cond AVG_POOL_INSTANTIATIONS */
#define CV_SUFFIX(name) name##_f32
#define CV_TYPE float
#include "avg_pool_cpu.inc"
#undef CV_TYPE
#undef CV_SUFFIX
#define CV_SUFFIX(name) name##_f64
#define CV_TYPE double
#include "avg_pool_cpu.inc"
#undef CV_TYPE
#undef CV_SUFFIX
/** @endcond */

datamunge_status datamunge_nn_avg_pool_cpu(
    const datamunge_nn_ConvGeometry* g,
    size_t                           axes,
    int                              dtype,
    bool                             backward,
    const void*                      source,
    void*                            destination) {
  if (!g || (axes != 2 && axes != 3) || !datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "average pooling: invalid CPU request");
  int64_t      input_elements, output_elements;
  const bool   single = dtype == DATAMUNGE_NN_FLOAT32;
  const size_t width  = single ? sizeof(float) : sizeof(double);
  if (!conv_mul_i64(g->n, g->pixels, &input_elements) ||
      !conv_mul_i64(input_elements, g->c, &input_elements) ||
      !conv_mul_i64(g->planes, g->rows, &output_elements) ||
      !conv_mul_i64(output_elements, g->c, &output_elements) ||
      (uint64_t)input_elements > SIZE_MAX / width || (uint64_t)output_elements > SIZE_MAX / width)
    return conv_overflow();
  const int64_t from = backward ? output_elements : input_elements;
  const int64_t to   = backward ? input_elements : output_elements;
  if ((from && !source) || (to && !destination))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "average pooling: missing CPU buffer");
  if (backward && to)
    memset(destination, 0, (size_t)to * width);
  if (!from || !to)
    return DATAMUNGE_OK;

  PoolJob job = {g, source, destination};
  if (backward && axes == 3)
    return datamunge_nn_conv_depth_phases(
        0,
        g->planes,
        g->od,
        g->kd,
        g->sd,
        single ? avg_pool_3d_adjoint_f32 : avg_pool_3d_adjoint_f64,
        &job);
  const datamunge_nn_ParallelTask worker =
      backward    ? (single ? avg_pool_2d_adjoint_f32 : avg_pool_2d_adjoint_f64)
      : axes == 3 ? (single ? avg_pool_3d_rows_f32 : avg_pool_3d_rows_f64)
                  : (single ? avg_pool_2d_rows_f32 : avg_pool_2d_rows_f64);
  const int64_t count = backward ? g->n : g->planes * g->oh;
  if (count <= 1 || datamunge_nn_parallel_one_thread())
    return worker(&job, 0, count);
  return datamunge_nn_parallel_for(0, count, 1, worker, &job);
}

/** @brief Inclusive start and exclusive end of one in-bounds pooling interval. */
typedef struct PoolRange {
  int64_t origin; /**< Unclipped window start. */
  int64_t first;  /**< First in-bounds element. */
  int64_t last;   /**< One past the last in-bounds element. */
} PoolRange;

/** @brief Clip one window axis to the input extent. */
static inline PoolRange
pool_range(int64_t output, int64_t stride, int64_t pad, int64_t kernel, int64_t input) {
  const int64_t start = output * stride - pad;
  return (PoolRange){start, start > 0 ? start : 0, conv_min(start + kernel, input)};
}

/** @brief Dense pooling and gradient routing operands. */
typedef struct MaxPoolJob {
  const datamunge_nn_ConvGeometry* plan;            /**< Geometry for position-dependent paths. */
  const void*                      source;          /**< Dense source values. */
  void*                            destination;     /**< Dense destination values. */
  int64_t*                         argmax;          /**< Global index output. */
  uint8_t*                         taps;            /**< Compact index output. */
  const int64_t*                   saved_argmax;    /**< Global routing indices. */
  const uint8_t*                   saved_taps;      /**< Compact routing indices. */
  int64_t                          image_elements;  /**< Dense values per example. */
  int64_t                          pooled_elements; /**< Pooled values per example. */
} MaxPoolJob;

/** @brief Reject an argmax that would cross an image boundary. */
static datamunge_status max_pool_index_error(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max pooling: argmax is outside its image");
}

/** @cond MAX_POOL_INSTANTIATIONS */
#define MP_SUFFIX(name) name##_f32
#define MP_TYPE float
#include "max_pool_cpu.inc"
#undef MP_TYPE
#undef MP_SUFFIX
#define MP_SUFFIX(name) name##_f64
#define MP_TYPE double
#include "max_pool_cpu.inc"
#undef MP_TYPE
#undef MP_SUFFIX
/** @endcond */

/** @brief Run a synchronous pooling worker, avoiding executor overhead for serial work. */
static datamunge_status
max_pool_submit(MaxPoolJob* job, int64_t count, int64_t grain, datamunge_nn_ParallelTask worker) {
  if (count <= grain || datamunge_nn_parallel_one_thread())
    return worker(job, 0, count);
  return datamunge_nn_parallel_for(0, count, grain, worker, job);
}

/** @brief Validate the dense span sizes described by a pooling plan. */
static bool
max_pool_sizes(const datamunge_nn_ConvGeometry* g, size_t width, int64_t* input, int64_t* output) {
  return conv_mul_i64(g->n, g->pixels, input) && conv_mul_i64(*input, g->c, input) &&
         conv_mul_i64(g->planes, g->rows, output) && conv_mul_i64(*output, g->c, output) &&
         (uint64_t)*input <= SIZE_MAX / width && (uint64_t)*output <= SIZE_MAX / width;
}

datamunge_status datamunge_nn_max_pool_cpu(
    const datamunge_nn_ConvGeometry* g,
    size_t                           axes,
    int                              dtype,
    const void*                      input,
    void*                            output,
    int64_t*                         argmax,
    uint8_t*                         taps) {
  if (!g || (axes != 2 && axes != 3) || !datamunge_nn_dtype_is_floating(dtype) ||
      (taps && (argmax || axes != 2 || !datamunge_nn_max_pool_uses_taps(g->kh, g->kw))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max pooling: invalid CPU request");
  const bool   single = dtype == DATAMUNGE_NN_FLOAT32;
  const size_t width  = single ? sizeof(float) : sizeof(double);
  int64_t      from, to;
  if (!max_pool_sizes(g, width, &from, &to))
    return conv_overflow();
  if (!to)
    return DATAMUNGE_OK;
  if (argmax && (uint64_t)to > SIZE_MAX / sizeof(*argmax))
    return conv_overflow();
  if ((from && !input) || !output || (!argmax && !taps))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max pooling: missing CPU buffer");
  return datamunge_nn_max_pool_tensor(g, axes, dtype, input, output, argmax, taps);
}

datamunge_status datamunge_nn_max_pool_tensor(
    const datamunge_nn_ConvGeometry* g,
    size_t                           axes,
    int                              dtype,
    const void*                      input,
    void*                            output,
    int64_t*                         argmax,
    uint8_t*                         taps) {
  if (!g->planes || !g->rows || !g->c)
    return DATAMUNGE_OK;
  const bool single = dtype == DATAMUNGE_NN_FLOAT32;
  MaxPoolJob job    = {
         .plan = g, .source = input, .destination = output, .argmax = argmax, .taps = taps};
  if (taps && g->kh == 2 && g->kw == 2 && g->sh == 2 && g->sw == 2 && !g->pt && !g->pl &&
      g->oh <= g->h / 2 && g->ow <= g->w / 2)
    return max_pool_submit(
        &job, g->n * g->oh, 1, single ? max_pool_disjoint_2x2_f32 : max_pool_disjoint_2x2_f64);
  const datamunge_nn_ParallelTask worker =
      taps        ? (single ? max_pool_tap_rows_f32 : max_pool_tap_rows_f64)
      : axes == 2 ? (single ? max_pool_image_rows_f32 : max_pool_image_rows_f64)
                  : (single ? max_pool_volume_rows_f32 : max_pool_volume_rows_f64);
  return max_pool_submit(&job, g->planes * g->oh, 1, worker);
}

datamunge_status datamunge_nn_max_pool_tap_grad_cpu(
    const datamunge_nn_ConvGeometry* g,
    int                              dtype,
    const uint8_t*                   taps,
    const void*                      gradient,
    void*                            destination) {
  if (!g || g->d != 1 || g->od != 1 || g->kd != 1 ||
      !datamunge_nn_max_pool_uses_taps(g->kh, g->kw) || !datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max pooling: invalid tap adjoint request");
  const bool   single = dtype == DATAMUNGE_NN_FLOAT32;
  const size_t width  = single ? sizeof(float) : sizeof(double);
  int64_t      to, from;
  if (!max_pool_sizes(g, width, &to, &from))
    return conv_overflow();
  if ((from && (!taps || !gradient)) || (to && !destination))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max pooling: missing tap adjoint buffer");
  if (!to)
    return DATAMUNGE_OK;
  if (!from) {
    memset(destination, 0, (size_t)to * width);
    return DATAMUNGE_OK;
  }
  MaxPoolJob job = {
      .plan           = g,
      .source         = gradient,
      .destination    = destination,
      .saved_taps     = taps,
      .image_elements = to / g->n};
  return max_pool_submit(&job, g->n, 1, single ? max_pool_tap_grad_f32 : max_pool_tap_grad_f64);
}

/** @brief Expand compact saved positions in independent output rows. */
static datamunge_status expand_pool_taps(void* context, int64_t first, int64_t last) {
  const MaxPoolJob*                job = context;
  const datamunge_nn_ConvGeometry* g   = job->plan;
  for (int64_t row = first; row < last; ++row) {
    const int64_t n = row / g->oh, oy = row % g->oh;
    const int64_t ys = oy * g->sh - g->pt;
    for (int64_t ox = 0; ox < g->ow; ++ox) {
      const int64_t xs = ox * g->sw - g->pl, offset = (row * g->ow + ox) * g->c;
      for (int64_t c = 0; c < g->c; ++c) {
        const uint8_t t = job->saved_taps[offset + c];
        job->argmax[offset + c] =
            t == UINT8_MAX ? -1
                           : (((n * g->h + (ys + t / g->kw)) * g->w) + (xs + t % g->kw)) * g->c + c;
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_max_pool_expand_taps(
    const datamunge_nn_ConvGeometry* g,
    const uint8_t*                   taps,
    int64_t*                         argmax) {
  if (!g->n || !g->c || !g->rows)
    return DATAMUNGE_OK;
  MaxPoolJob job = {.plan = g, .argmax = argmax, .saved_taps = taps};
  return max_pool_submit(&job, g->n * g->oh, 1, expand_pool_taps);
}

datamunge_status datamunge_nn_max_pool_route_cpu(
    int64_t        batch,
    int64_t        image,
    int64_t        pooled,
    int            dtype,
    bool           gather,
    const int64_t* argmax,
    const void*    source,
    void*          destination) {
  if (batch < 0 || image < 0 || pooled < 0 || !datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "max pooling: invalid gradient routing request");
  const bool   single = dtype == DATAMUNGE_NN_FLOAT32;
  const size_t width  = single ? sizeof(float) : sizeof(double);
  int64_t      dense_count, pooled_count;
  if (!conv_mul_i64(batch, image, &dense_count) || !conv_mul_i64(batch, pooled, &pooled_count) ||
      (uint64_t)dense_count > SIZE_MAX / width ||
      (uint64_t)pooled_count > SIZE_MAX / sizeof(*argmax))
    return conv_overflow();
  const int64_t from = gather ? dense_count : pooled_count;
  const int64_t to   = gather ? pooled_count : dense_count;
  if ((from && !source) || (to && !destination) || (pooled_count && !argmax))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "max pooling: missing gradient routing buffer");
  if (pooled_count)
    for (int64_t n = 0; n < batch; ++n)
      for (int64_t i = n * pooled, end = i + pooled; i < end; ++i) {
        const int64_t at = argmax[i], begin = n * image;
        if (at != -1 && (at < begin || at >= begin + image))
          return max_pool_index_error();
      }
  if (!to)
    return DATAMUNGE_OK;
  MaxPoolJob job = {
      .source          = source,
      .destination     = destination,
      .saved_argmax    = argmax,
      .image_elements  = image,
      .pooled_elements = pooled};
  if (gather)
    return max_pool_submit(
        &job, pooled_count, 32768, single ? max_pool_gather_f32 : max_pool_gather_f64);
  return max_pool_submit(&job, batch, 1, single ? max_pool_scatter_f32 : max_pool_scatter_f64);
}

datamunge_status datamunge_nn_max_pool_route_tensor(
    int64_t        batch,
    int64_t        image,
    int64_t        pooled,
    int            dtype,
    bool           gather,
    const int64_t* argmax,
    const void*    source,
    void*          destination) {
  if (gather)
    return datamunge_nn_max_pool_route_cpu(
        batch, image, pooled, dtype, gather, argmax, source, destination);
  if (!batch || (!image && !pooled))
    return DATAMUNGE_OK;
  MaxPoolJob job = {
      .source          = source,
      .destination     = destination,
      .saved_argmax    = argmax,
      .image_elements  = image,
      .pooled_elements = pooled};
  return max_pool_submit(
      &job,
      batch,
      1,
      dtype == DATAMUNGE_NN_FLOAT32 ? max_pool_scatter_checked_f32 : max_pool_scatter_checked_f64);
}

void datamunge_nn_max_pool_local_indices(
    int64_t  batch,
    int64_t  image,
    int64_t  pooled,
    int64_t* argmax) {
  for (int64_t n = 0; n < batch; ++n)
    for (int64_t i = n * pooled, end = i + pooled; i < end; ++i)
      argmax[i] -= n * image;
}

datamunge_status datamunge_nn_max_unpool_indices(
    datamunge_nn_ShapeSpan shape,
    int64_t                count,
    bool                   global,
    int64_t*               argmax) {
  if (shape.rank != 4 || !shape.dims || count < 0 || (count && !argmax))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max_unpool2d: invalid index request");
  if ((uint64_t)count > SIZE_MAX / sizeof(*argmax))
    return conv_overflow();
  int64_t elements;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape.dims, shape.rank, &elements));
  const int64_t batch = shape.dims[0];
  if (!count)
    return DATAMUNGE_OK;
  if (!batch || count % batch)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "max_unpool2d: invalid index batch size");
  const int64_t image = elements / batch, pooled = count / batch;
  for (int64_t n = 0; n < batch; ++n) {
    const int64_t offset = global ? n * image : 0;
    for (int64_t i = n * pooled, end = i + pooled; i < end; ++i) {
      if (argmax[i] >= offset && argmax[i] < offset + image)
        continue;
      datamunge_text_buffer message = {0};
      datamunge_text_appendf(
          &message,
          "max_unpool2d: argmax entry %" PRId64 " is outside image %" PRId64 " of ",
          i,
          n);
      datamunge_nn_shape_append_text(&message, shape);
      return datamunge_nn_shape_message(&message);
    }
  }
  if (!global)
    for (int64_t n = 1; n < batch; ++n)
      for (int64_t i = n * pooled, end = i + pooled; i < end; ++i)
        argmax[i] += n * image;
  return DATAMUNGE_OK;
}

/** @brief Validate independent spans and optional operands before writing results. */
static datamunge_status conv_validate_buffers(const ConvJob* job, size_t width) {
  const datamunge_nn_ConvCall*     a = job->args;
  const datamunge_nn_ConvGeometry* g = a->plan;
  const bool fused = a->mode == CONV_FUSED_FORWARD || a->mode == CONV_FUSED_BACKWARD;
  if (fused && (a->axes != 2 || g->groups != 1 || a->output_pitch < g->o ||
                (a->mode == CONV_FUSED_BACKWARD && a->gradient_pitch < g->o)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid fused pixel pitch or grouping");
  int64_t image, activation, pitched, grad_pitched, mask;
  if (!conv_mul_i64(g->n, job->image, &image) || !conv_mul_i64(job->pixels, g->o, &activation) ||
      !conv_mul_i64(job->pixels, a->output_pitch, &pitched) ||
      !conv_mul_i64(job->pixels, a->gradient_pitch, &grad_pitched) ||
      !conv_mul_i64(g->ow, job->block, &mask) ||
      !conv_mul_i64(g->pointwise ? job->flat : mask, g->o, &mask) ||
      (uint64_t)image > SIZE_MAX / width || (uint64_t)activation > SIZE_MAX / width ||
      (uint64_t)pitched > SIZE_MAX / width || (uint64_t)grad_pitched > SIZE_MAX / width ||
      (uint64_t)job->kernel > SIZE_MAX / width || (uint64_t)job->columns > SIZE_MAX / width ||
      (fused && (uint64_t)mask > SIZE_MAX / width))
    return conv_overflow();
  if ((a->mode == CONV_FORWARD || a->mode == CONV_FUSED_FORWARD) && activation &&
      (!a->output || (image && !a->input) || (job->kernel && !a->filter) || (fused && !a->bias)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: missing forward buffer");
  if (a->mode == CONV_INPUT && image &&
      (!a->input_gradient || (activation && !a->gradient) || (job->kernel && !a->filter)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: missing input adjoint buffer");
  if (a->mode == CONV_FILTER && job->kernel &&
      (!a->filter_gradient || (image && !a->input) || (activation && !a->gradient)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "convolution: missing filter adjoint buffer");
  if (a->mode == CONV_FUSED_BACKWARD && activation &&
      (a->input_gradient || a->filter_gradient || a->bias_gradient) &&
      (!a->activation || !a->gradient || (a->input_gradient && job->kernel && !a->filter) ||
       (a->filter_gradient && image && !a->input)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: missing fused adjoint buffer");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_conv_cpu_work(
    const datamunge_nn_ConvCall*      call,
    const datamunge_nn_ConvResources* resources) {
  if (!call || !call->plan || (call->axes != 2 && call->axes != 3) ||
      !datamunge_nn_dtype_is_floating(call->dtype) || (unsigned)call->mode > CONV_FUSED_BACKWARD)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid CPU convolution request");
  const datamunge_nn_ConvGeometry* g = call->plan;
  if (call->axes == 2 && g->groups > 1 && g->cg == 1 && call->mode <= CONV_FILTER) {
    if (call->mode == CONV_FORWARD)
      return datamunge_nn_depthwise_2d(
          g, call->dtype, DATAMUNGE_NN_DEPTHWISE_FORWARD, call->input, call->filter, call->output);
    if (call->mode == CONV_INPUT)
      return datamunge_nn_depthwise_2d(
          g,
          call->dtype,
          DATAMUNGE_NN_DEPTHWISE_INPUT_GRADIENT,
          call->filter,
          call->gradient,
          call->input_gradient);
    return datamunge_nn_depthwise_2d(
        g,
        call->dtype,
        DATAMUNGE_NN_DEPTHWISE_FILTER_GRADIENT,
        call->input,
        call->gradient,
        call->filter_gradient);
  }
  const size_t width = call->dtype == DATAMUNGE_NN_FLOAT32 ? sizeof(float) : sizeof(double);
  ConvJob      job   = {.args = call, .resource = resources};
  DATAMUNGE_TRY(conv_job_geometry(&job, width));
  if (!resources)
    DATAMUNGE_TRY(conv_validate_buffers(&job, width));
  ConvScratch            scratch = {.resource = resources};
  const datamunge_status status  = call->dtype == DATAMUNGE_NN_FLOAT32
                                       ? cpu_execute_f32(&job, &scratch)
                                       : cpu_execute_f64(&job, &scratch);
  conv_release(&scratch);
  return status;
}

datamunge_status datamunge_nn_conv_cpu(
    const datamunge_nn_ConvGeometry* plan,
    size_t                           axes,
    int                              dtype,
    datamunge_nn_ConvDirection       direction,
    const void*                      first,
    const void*                      second,
    void*                            output) {
  if ((unsigned)direction > DATAMUNGE_NN_CONV_FILTER_GRADIENT)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convolution: invalid direction");
  datamunge_nn_ConvCall call = {.plan = plan, .axes = axes, .dtype = dtype};
  switch (direction) {
    case DATAMUNGE_NN_CONV_FORWARD:
      call.mode   = CONV_FORWARD;
      call.input  = first;
      call.filter = second;
      call.output = output;
      break;
    case DATAMUNGE_NN_CONV_INPUT_GRADIENT:
      call.mode           = CONV_INPUT;
      call.filter         = first;
      call.gradient       = second;
      call.input_gradient = output;
      break;
    case DATAMUNGE_NN_CONV_FILTER_GRADIENT:
      call.mode            = CONV_FILTER;
      call.input           = first;
      call.gradient        = second;
      call.filter_gradient = output;
      break;
  }
  return datamunge_nn_conv_cpu_work(&call, NULL);
}

datamunge_status datamunge_nn_conv_bias_relu_cpu(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      input,
    const void*                      filter,
    const void*                      bias,
    void*                            output,
    int64_t                          pitch) {
  const datamunge_nn_ConvCall call = {
      .plan         = plan,
      .mode         = CONV_FUSED_FORWARD,
      .axes         = 2,
      .dtype        = dtype,
      .input        = input,
      .filter       = filter,
      .bias         = bias,
      .output       = output,
      .output_pitch = pitch};
  return datamunge_nn_conv_cpu_work(&call, NULL);
}

datamunge_status datamunge_nn_conv_bias_relu_grad_cpu(
    const datamunge_nn_ConvGeometry* plan,
    int                              dtype,
    const void*                      input,
    const void*                      filter,
    const void*                      activation,
    int64_t                          activation_pitch,
    const void*                      gradient,
    int64_t                          gradient_pitch,
    void*                            dx,
    bool                             accumulate_input,
    void*                            df,
    void*                            db) {
  const datamunge_nn_ConvCall call = {
      .plan             = plan,
      .mode             = CONV_FUSED_BACKWARD,
      .axes             = 2,
      .dtype            = dtype,
      .input            = input,
      .filter           = filter,
      .activation       = activation,
      .gradient         = gradient,
      .output_pitch     = activation_pitch,
      .gradient_pitch   = gradient_pitch,
      .input_gradient   = dx,
      .filter_gradient  = df,
      .bias_gradient    = db,
      .accumulate_input = accumulate_input};
  return datamunge_nn_conv_cpu_work(&call, NULL);
}

/** @brief Per-channel reductions used by training and its adjoints. */
typedef enum NormReduction {
  NORM_MEAN,     /**< Sum of training inputs. */
  NORM_VARIANCE, /**< Sum of squared deviations from the mean. */
  NORM_GRAD      /**< Sums of the seed and normalized seed products. */
} NormReduction;

/** @brief Dense training buffers and a fixed row partition. */
typedef struct NormJob {
  int64_t     rows;           /**< Number of rows. */
  int64_t     channels;       /**< Dense channels per row. */
  int64_t     chunks;         /**< Number of logical worker regions. */
  int64_t     step;           /**< Rows per region before the last region is clipped. */
  size_t      partial_stride; /**< Double elements between independent worker regions. */
  double*     sum;            /**< Input sums or the seed sums. */
  double*     square_sum;     /**< Squared deviations or the normalized seed sums. */
  double*     partials;       /**< Optional cache-line-separated worker regions. */
  const void* input;          /**< Dense input. */
  const void* gamma;          /**< Channel scale. */
  const void* beta;           /**< Channel offset. */
  const void* mean;           /**< Mean saved by forward training. */
  const void* inv_std;        /**< Inverse deviation saved by forward training. */
  const void* gradient;       /**< Dense incoming adjoint. */
  const void* scale;          /**< Affine scale workspace. */
  const void* shift;          /**< Affine offset workspace. */
  void*       output;         /**< Training result or its input adjoint. */
  void*       saved_mean;     /**< Per-channel mean destination. */
  void*       variance;       /**< Running variance destination. */
  void*       saved_inv_std;  /**< Training inverse deviation destination. */
  void*       gamma_gradient; /**< Channel scale adjoint destination. */
  void*       beta_gradient;  /**< Channel offset adjoint destination. */
} NormJob;

/** @brief Fixed capacities of the batch-normalization workspace. */
enum {
  NORM_STACK_CHANNELS = 64 /**< Channels processed using fixed-size stack scratch. */
};

/** @brief Run a reduction and combine worker regions in logical input order. */
static datamunge_status
norm_reduce(NormJob* job, datamunge_nn_ParallelTask task, NormReduction reduction) {
  if (!job->rows)
    return DATAMUNGE_OK;
  if (job->chunks == 1)
    return task(job, 0, 1);
  memset(job->partials, 0, (size_t)job->chunks * job->partial_stride * sizeof(double));
  DATAMUNGE_TRY(datamunge_nn_parallel_for(0, job->chunks, 1, task, job));
  double* accumulated = reduction == NORM_VARIANCE ? job->square_sum : job->sum;
  for (int64_t chunk = 0; chunk < job->chunks; ++chunk) {
    const double* a = job->partials + chunk * job->partial_stride;
    for (int64_t c = 0; c < job->channels; ++c)
      accumulated[c] += a[c];
    if (reduction == NORM_GRAD) {
      const double* b = a + job->partial_stride / 2;
      for (int64_t c = 0; c < job->channels; ++c)
        job->square_sum[c] += b[c];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Apply a normalization transform to independent row ranges. */
static datamunge_status norm_apply_rows(NormJob* job, datamunge_nn_ParallelTask task) {
  const int64_t grain = conv_positive(16384 / job->channels);
  if (job->rows <= grain || datamunge_nn_parallel_one_thread())
    return task(job, 0, job->rows);
  return datamunge_nn_parallel_for(0, job->rows, grain, task, job);
}

/** @cond BATCH_NORM_INSTANTIATIONS */
#define BN_SUFFIX(name) name##_f32
#define BN_TYPE float
#include "batch_norm_cpu.inc"
#undef BN_TYPE
#undef BN_SUFFIX
#define BN_SUFFIX(name) name##_f64
#define BN_TYPE double
#include "batch_norm_cpu.inc"
#undef BN_TYPE
#undef BN_SUFFIX
/** @endcond */

/** @brief Allocate channel scratch and form deterministic worker regions. */
static datamunge_status norm_run(NormJob* job, int dtype, bool backward, double epsilon) {
  const int64_t c     = job->channels;
  const int64_t grain = conv_positive(8192 / c);
  const size_t  line = 128 / sizeof(double), limit = SIZE_MAX / sizeof(double);
  job->chunks = 1;
  if (job->rows > grain) {
    int threads;
    DATAMUNGE_TRY(datamunge_nn_get_num_threads(&threads));
    if (threads > 1)
      job->chunks = conv_min(1 + (job->rows - 1) / grain, (int64_t)threads * 4);
  }
  job->step = job->rows ? 1 + (job->rows - 1) / job->chunks : 0;

  if ((uint64_t)c > limit / 2)
    return conv_overflow();
  size_t count = 2 * (size_t)c;
  if (job->chunks > 1) {
    job->partial_stride = ((size_t)c + line - 1) / line * line * (backward ? 2 : 1);
    if (limit - count < line - 1 ||
        (uint64_t)job->chunks > (limit - count - (line - 1)) / job->partial_stride)
      return conv_overflow();
    count += (size_t)job->chunks * job->partial_stride + line - 1;
  }

  double  small[2 * NORM_STACK_CHANNELS];
  double* scratch =
      count <= sizeof(small) / sizeof(*small) ? small : datamunge_alloc(count * sizeof(double));
  if (!scratch)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "batch normalization: channel workspace");
  job->sum        = scratch;
  job->square_sum = scratch + c;
  memset(scratch, 0, 2 * (size_t)c * sizeof(double));
  if (job->chunks > 1) {
    double*         partial      = scratch + 2 * c;
    const uintptr_t misalignment = (uintptr_t)partial % 128;
    job->partials                = partial + ((128 - misalignment) % 128) / sizeof(double);
  }
  const bool             single = dtype == DATAMUNGE_NN_FLOAT32;
  const datamunge_status status =
      backward ? (single ? norm_grad_f32(job) : norm_grad_f64(job))
               : (single ? norm_train_f32(job, epsilon) : norm_train_f64(job, epsilon));
  if (scratch != small)
    datamunge_free(scratch);
  return status;
}

/** @brief Validate dtype and representable dense row and channel spans. */
static datamunge_status norm_validate(int64_t rows, int64_t channels, int dtype) {
  if (rows < 0 || channels < 0 || !datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "batch normalization: invalid CPU request");
  const size_t width = dtype == DATAMUNGE_NN_FLOAT32 ? sizeof(float) : sizeof(double);
  int64_t      elements;
  if (!conv_mul_i64(rows, channels, &elements) || (uint64_t)elements > SIZE_MAX / width ||
      (uint64_t)channels > SIZE_MAX / width)
    return conv_overflow();
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_batch_norm_train_cpu(
    int64_t     rows,
    int64_t     channels,
    int         dtype,
    double      epsilon,
    const void* input,
    const void* gamma,
    const void* beta,
    void*       output,
    void*       mean,
    void*       variance,
    void*       inv_std) {
  DATAMUNGE_TRY(norm_validate(rows, channels, dtype));
  if (!channels)
    return DATAMUNGE_OK;
  if ((rows && (!input || !output)) || !gamma || !beta || !mean || !variance || !inv_std)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "batch normalization: missing training buffer");
  NormJob job = {
      .rows          = rows,
      .channels      = channels,
      .input         = input,
      .gamma         = gamma,
      .beta          = beta,
      .output        = output,
      .saved_mean    = mean,
      .variance      = variance,
      .saved_inv_std = inv_std};
  return norm_run(&job, dtype, false, epsilon);
}

datamunge_status datamunge_nn_batch_norm_grad_cpu(
    int64_t     rows,
    int64_t     channels,
    int         dtype,
    const void* input,
    const void* gamma,
    const void* mean,
    const void* inv_std,
    const void* gradient,
    void*       input_gradient,
    void*       gamma_gradient,
    void*       beta_gradient) {
  DATAMUNGE_TRY(norm_validate(rows, channels, dtype));
  if (!channels)
    return DATAMUNGE_OK;
  if ((rows && (!input || !gradient || !input_gradient)) || !gamma || !mean || !inv_std ||
      !gamma_gradient || !beta_gradient)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "batch normalization: missing adjoint buffer");
  NormJob job = {
      .rows           = rows,
      .channels       = channels,
      .input          = input,
      .gamma          = gamma,
      .mean           = mean,
      .inv_std        = inv_std,
      .gradient       = gradient,
      .output         = input_gradient,
      .gamma_gradient = gamma_gradient,
      .beta_gradient  = beta_gradient};
  return norm_run(&job, dtype, true, 0.0);
}

datamunge_status
datamunge_nn_norm_channel_window(int64_t channels, int64_t radius, int64_t* width) {
  if (radius < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "local_response_normalization: depth_radius must be >= 0");
  int64_t total_padding, padded;
  if (!conv_mul_i64(radius, 2, &total_padding) || !conv_add_i64(channels, total_padding, &padded) ||
      !conv_add_i64(total_padding, 1, width))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "local_response_normalization: padded channel extent overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_norm_infer_formula(NormApply apply, void* user, double epsilon) {
  DATAMUNGE_TRY(apply(user, 4, NORM_CAST, 4, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_ADD_SCALAR, 4, 0, epsilon));
  DATAMUNGE_TRY(apply(user, 8, NORM_RSQRT, 8, 0, 0));
  DATAMUNGE_TRY(apply(user, 1, NORM_CAST, 1, 0, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_MUL, 1, 8, 0));
  DATAMUNGE_TRY(apply(user, 3, NORM_CAST, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_MUL, 3, 9, 0));
  DATAMUNGE_TRY(apply(user, 2, NORM_CAST, 2, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_SUB, 2, 8, 0));
  DATAMUNGE_TRY(apply(user, 0, NORM_CAST, 0, 0, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_MUL, 0, 9, 0));
  return apply(user, NORM_VALUE, NORM_ADD, 9, 8, 0);
}

datamunge_status datamunge_nn_norm_response_formula(
    NormApply apply,
    void*     user,
    int64_t   width,
    double    bias,
    double    alpha,
    double    beta) {
  DATAMUNGE_TRY(apply(user, 8, NORM_SQUARE, 0, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_CHANNEL_ROWS, 8, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_PAD_CHANNELS, 8, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_AVG_CHANNELS, 8, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_MUL_SCALAR, 8, 0, (double)width));
  DATAMUNGE_TRY(apply(user, 8, NORM_RESTORE, 8, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_MUL_SCALAR, 8, 0, alpha));
  DATAMUNGE_TRY(apply(user, 8, NORM_ADD_SCALAR, 8, 0, bias));
  DATAMUNGE_TRY(apply(user, 8, NORM_POW, 8, 0, -beta));
  return apply(user, NORM_VALUE, NORM_MUL, 0, 8, 0);
}

datamunge_status datamunge_nn_norm_grad_formula(
    NormApply apply,
    void*     user,
    int64_t   rows,
    double    epsilon,
    bool      input_gradient) {
  DATAMUNGE_TRY(apply(user, 8, NORM_MEAN_KEEP, 0, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_SUB, 0, 8, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_SQUARE, 8, 0, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_MEAN_KEEP, 9, 0, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_ADD_SCALAR, 9, 0, epsilon));
  DATAMUNGE_TRY(apply(user, 9, NORM_RSQRT, 9, 0, 0));
  DATAMUNGE_TRY(apply(user, 10, NORM_MUL, 8, 9, 0));
  DATAMUNGE_TRY(apply(user, NORM_OFFSET_GRAD, NORM_SUM_LEADING, 2, 0, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_MUL, 2, 10, 0));
  DATAMUNGE_TRY(apply(user, NORM_SCALE_GRAD, NORM_SUM_LEADING, 8, 0, 0));
  if (!input_gradient)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(apply(user, 8, NORM_MUL_SCALAR, 2, 0, (double)rows));
  DATAMUNGE_TRY(apply(user, 8, NORM_SUB, 8, NORM_OFFSET_GRAD, 0));
  DATAMUNGE_TRY(apply(user, 10, NORM_MUL, 10, NORM_SCALE_GRAD, 0));
  DATAMUNGE_TRY(apply(user, 8, NORM_SUB, 8, 10, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_MUL, 1, 9, 0));
  DATAMUNGE_TRY(apply(user, 9, NORM_DIV_SCALAR, 9, 0, (double)rows));
  return apply(user, NORM_VALUE, NORM_MUL, 9, 8, 0);
}
