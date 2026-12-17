/** @file image_ops.c
 *  @brief Prepared separable resizing, crop sampling, and their adjoints. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/image_ops.h>
#include <datamunge/nn/parallel.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "dtype_impl.h"
#include "shape_impl.h"

/** @brief Two source locations and the interleaving weight on one axis. */
typedef struct Tap {
  int64_t lo, hi;
  float lerp;
  bool valid;
} Tap;

struct datamunge_nn_SamplePlan {
  int64_t input[3], output[3];
  int64_t* batch;
  Tap* y;
  Tap* x;
};

void datamunge_nn_sample_plan_free(const datamunge_nn_SamplePlan* p) {
  if (p) {
    datamunge_free(p->batch);
    datamunge_free(p->y);
    datamunge_free(p->x);
    datamunge_free((void*)p);
  }
}

void datamunge_nn_sample_plan_shape(const datamunge_nn_SamplePlan* p, bool output, int64_t shape[3]) {
  memcpy(shape, output ? p->output : p->input, sizeof p->input);
}

/** @brief Allocate tap arrays with symmetric cleanup on partial failure. */
static datamunge_status new_plan(
    const int64_t input[3], const int64_t output[3], bool crops, datamunge_nn_SamplePlan** out) {
  int64_t count;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(input, 3, &count));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(output, 3, &count));
  const int64_t groups = crops ? output[0] : 1;
  if ((uint64_t)groups > SIZE_MAX / sizeof(int64_t) ||
      (groups && ((uint64_t)output[1] > SIZE_MAX / sizeof(Tap) / (uint64_t)groups ||
                  (uint64_t)output[2] > SIZE_MAX / sizeof(Tap) / (uint64_t)groups)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "image sampling: plan extent overflow");
  datamunge_nn_SamplePlan* plan = datamunge_calloc(1, sizeof *plan);
  if (!plan)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "image sampling: plan allocation");
  memcpy(plan->input, input, sizeof plan->input);
  memcpy(plan->output, output, sizeof plan->output);
  if (groups) {
    if (crops)
      plan->batch = datamunge_alloc((size_t)groups * sizeof *plan->batch);
    plan->y = datamunge_alloc((size_t)groups * (size_t)output[1] * sizeof *plan->y);
    plan->x = datamunge_alloc((size_t)groups * (size_t)output[2] * sizeof *plan->x);
    if ((crops && !plan->batch) || !plan->y || !plan->x) {
      datamunge_nn_sample_plan_free(plan);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "image sampling: tap allocation");
    }
  }
  *out = plan;
  return DATAMUNGE_OK;
}

/** @brief Clamp floating-point coordinates to valid element indices before narrowing. */
static int64_t clamped_index(float position, int64_t end) {
  if (position <= 0) return 0;
  if (position >= 0x1p63f) return end;
  const int64_t index = (int64_t)position;
  return index < end ? index : end;
}

/** @brief Compute one axis of resize taps using Float32 coordinate arithmetic. */
static void resize_taps(Tap* taps, int64_t in, int64_t out, bool align, bool half_pixel, bool nearest) {
  const float scale = align && out > 1 ? (float)(in - 1) / (float)(out - 1) : (float)in / (float)out;
  for (int64_t i = 0; i < out; ++i) {
    const float fi = (float)i;
    float position = half_pixel ? (fi + 0.5f) * scale : fi * scale;
    if (nearest) {
      const int64_t index = clamped_index(align ? roundf(position) : floorf(position), in - 1);
      taps[i] = (Tap){index, index, 0, true};
    } else {
      if (half_pixel) position -= 0.5f;
      const float floor_position = floorf(position);
      taps[i] = (Tap){clamped_index(floor_position, in - 1), clamped_index(ceilf(position), in - 1),
                      position - floor_position, true};
    }
  }
}

datamunge_status datamunge_nn_resize_plan(
    int64_t images, int64_t in_height, int64_t in_width, int64_t out_height, int64_t out_width,
    bool align, bool half_pixel, bool nearest, datamunge_nn_SamplePlan** out) {
  if (align && half_pixel)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "align_corners and half_pixel_centers are mutually exclusive");
  if (out_height <= 0 || out_width <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "output size must be positive");
  if (in_height <= 0 || in_width <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empty input image");
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image sampling: missing plan result");

  datamunge_nn_SamplePlan* plan = NULL;
  DATAMUNGE_TRY(new_plan((int64_t[]){images, in_height, in_width},
                        (int64_t[]){images, out_height, out_width}, false, &plan));
  resize_taps(plan->y, in_height, out_height, align, half_pixel, nearest);
  resize_taps(plan->x, in_width, out_width, align, half_pixel, nearest);
  *out = plan;
  return DATAMUNGE_OK;
}

/** @brief Compute TF crop coordinates and mark missing or out-of-image samples. */
static Tap crop_tap(float a, float b, int64_t in, int64_t out, int64_t i, bool nearest) {
  const float scale = out > 1 ? (b - a) * (float)(in - 1) / (float)(out - 1) : 0.0f;
  const float pos = out > 1 ? a * (float)(in - 1) + (float)i * scale :
      (float)(0.5 * (a + b) * (double)(in - 1));
  if (!(pos >= 0 && pos <= (float)(in - 1)))
    return (Tap){0};
  if (nearest) {
    const int64_t index = clamped_index(roundf(pos), in - 1);
    return (Tap){index, index, 0, true};
  }
  const int64_t lo = clamped_index(floorf(pos), in - 1);
  return (Tap){lo, clamped_index(ceilf(pos), in - 1), pos - (float)lo, true};
}

datamunge_status datamunge_nn_crop_resize_plan(
    int64_t images, int64_t in_height, int64_t in_width, const float* boxes, const int64_t* indices,
    int64_t crops, int64_t out_height, int64_t out_width, bool nearest, datamunge_nn_SamplePlan** out) {
  if (!out || (crops && (!boxes || !indices)) || out_height < 1 || out_width < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "crop_and_resize: invalid plan arguments");
  if (crops < 0 || (uint64_t)crops > SIZE_MAX / (4 * sizeof(float)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "crop_and_resize: box extent overflow");
  for (int64_t b = 0; b < crops; ++b)
    if (indices[b] < 0 || indices[b] >= images)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "crop_and_resize: box index %" PRId64 " out of range [0, %" PRId64 ")",
                            indices[b], images);

  datamunge_nn_SamplePlan* plan = NULL;
  DATAMUNGE_TRY(new_plan((int64_t[]){images, in_height, in_width},
                        (int64_t[]){crops, out_height, out_width}, true, &plan));
  for (int64_t b = 0; b < crops; ++b) {
    const float* box = boxes + 4 * b;
    plan->batch[b] = indices[b];
    for (int64_t y = 0; y < out_height; ++y)
      plan->y[b * out_height + y] = crop_tap(box[0], box[2], in_height, out_height, y, nearest);
    for (int64_t x = 0; x < out_width; ++x)
      plan->x[b * out_width + x] = crop_tap(box[1], box[3], in_width, out_width, x, nearest);
  }
  *out = plan;
  return DATAMUNGE_OK;
}

/* Preserve the four additions at coincident taps and the original scatter order.
 * Each forward lerp is one fused multiply-add, as in TensorFlow's FMA builds: its
 * ResizeBilinear and CropAndResize references are reproduced bit for bit only so
 * (tests/cpp/nn_jpeg_tests.cpp, NnImageFolder.ResizeMatchesTensorFlow). FMA is also the
 * single-rounding, more accurate form; the explicit call keeps it compiler-independent. */
#define SAMPLE_KERNELS(KIND, T, FMA)                                                                   \
  static void forward_##KIND(const datamunge_nn_SamplePlan* p, int64_t channels,                         \
                            const T* source, T fill, T* restrict target) {                             \
    const int64_t h = p->input[1], w = p->input[2], oh = p->output[1], ow = p->output[2];                \
    for (int64_t b = 0; b < p->output[0]; ++b) {                                                         \
      const int64_t slot = p->batch ? b : 0;                                                            \
      const int64_t image = p->batch ? p->batch[b] : b;                                                 \
      const T* src = source && h && w ? source + image * h * w * channels : NULL;                       \
      for (int64_t y = 0; y < oh; ++y) {                                                                \
        const Tap ty = p->y[slot * oh + y];                                                             \
        for (int64_t x = 0; x < ow; ++x) {                                                              \
          const Tap tx = p->x[slot * ow + x];                                                           \
          if (!ty.valid || !tx.valid) {                                                                 \
            for (int64_t c = 0; c < channels; ++c) target[c] = fill;                                    \
          } else {                                                                                     \
            const T* tl = src + (ty.lo * w + tx.lo) * channels;                                         \
            const T* tr = src + (ty.lo * w + tx.hi) * channels;                                         \
            const T* bl = src + (ty.hi * w + tx.lo) * channels;                                         \
            const T* br = src + (ty.hi * w + tx.hi) * channels;                                         \
            const T xl = (T)tx.lerp, yl = (T)ty.lerp;                                                   \
            for (int64_t c = 0; c < channels; ++c) {                                                    \
              const T top = FMA(tr[c] - tl[c], xl, tl[c]);                                              \
              const T bottom = FMA(br[c] - bl[c], xl, bl[c]);                                           \
              target[c] = FMA(bottom - top, yl, top);                                                  \
            }                                                                                          \
          }                                                                                            \
          target += channels;                                                                          \
        }                                                                                              \
      }                                                                                                \
    }                                                                                                  \
  }                                                                                                    \
  static void adjoint_##KIND(const datamunge_nn_SamplePlan* p, int64_t channels,                         \
                            const T* source, T* restrict target) {                                     \
    const int64_t h = p->input[1], w = p->input[2], oh = p->output[1], ow = p->output[2];                \
    for (int64_t b = 0; b < p->output[0]; ++b) {                                                         \
      const int64_t slot = p->batch ? b : 0;                                                            \
      const int64_t image = p->batch ? p->batch[b] : b;                                                 \
      T* dst = target ? target + image * h * w * channels : NULL;                                       \
      for (int64_t y = 0; y < oh; ++y) {                                                                \
        const Tap ty = p->y[slot * oh + y];                                                             \
        if (!ty.valid) continue;                                                                        \
        const T* row = source + (b * oh + y) * ow * channels;                                           \
        const T yl = (T)ty.lerp;                                                                        \
        for (int64_t x = 0; x < ow; ++x) {                                                              \
          const Tap tx = p->x[slot * ow + x];                                                           \
          if (!tx.valid) continue;                                                                      \
          const T xl = (T)tx.lerp;                                                                      \
          const T wtl = (1 - yl) * (1 - xl), wtr = (1 - yl) * xl, wbl = yl * (1 - xl), wbr = yl * xl;    \
          const T* pixels = row + x * channels;                                                        \
          T* tl = dst + (ty.lo * w + tx.lo) * channels;                                                 \
          T* tr = dst + (ty.lo * w + tx.hi) * channels;                                                 \
          T* bl = dst + (ty.hi * w + tx.lo) * channels;                                                 \
          T* br = dst + (ty.hi * w + tx.hi) * channels;                                                 \
          for (int64_t c = 0; c < channels; ++c) {                                                      \
            tl[c] += pixels[c] * wtl;                                                                   \
            tr[c] += pixels[c] * wtr;                                                                   \
            bl[c] += pixels[c] * wbl;                                                                   \
            br[c] += pixels[c] * wbr;                                                                   \
          }                                                                                            \
        }                                                                                              \
      }                                                                                                \
    }                                                                                                  \
  }

SAMPLE_KERNELS(f32, float, fmaf)
SAMPLE_KERNELS(f64, double, fma)
#undef SAMPLE_KERNELS

/** @brief Validate packed input and output byte extents for either leg of the map. */
static datamunge_status sample_extents(
    const datamunge_nn_SamplePlan* p, int dtype, int64_t channels, size_t* in_bytes, size_t* out_bytes) {
  if (!p || channels < 0 || (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image sampling: invalid plan, channels or dtype");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  int64_t input = 0, output = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(
      (int64_t[]){p->input[0], p->input[1], p->input[2], channels}, 4, &input));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(
      (int64_t[]){p->output[0], p->output[1], p->output[2], channels}, 4, &output));
  if ((uint64_t)input > SIZE_MAX / width || (uint64_t)output > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "image sampling: byte extent overflow");
  *in_bytes = (size_t)input * width;
  *out_bytes = (size_t)output * width;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_sample_forward(
    const datamunge_nn_SamplePlan* p, int dtype, int64_t channels, const void* input, double fill, void* output) {
  size_t in_bytes = 0, out_bytes = 0;
  DATAMUNGE_TRY(sample_extents(p, dtype, channels, &in_bytes, &out_bytes));
  if (!out_bytes) return DATAMUNGE_OK;
  if ((in_bytes && !input) || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image sampling: missing storage");
  if (dtype == DATAMUNGE_NN_FLOAT32) forward_f32(p, channels, input, (float)fill, output);
  else forward_f64(p, channels, input, fill, output);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_sample_adjoint(
    const datamunge_nn_SamplePlan* p, int dtype, int64_t channels, const void* gradient, void* input_grad) {
  size_t in_bytes = 0, out_bytes = 0;
  DATAMUNGE_TRY(sample_extents(p, dtype, channels, &in_bytes, &out_bytes));
  if ((out_bytes && !gradient) || (in_bytes && !input_grad))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image sampling: missing gradient storage");
  if (!in_bytes) return DATAMUNGE_OK;
  memset(input_grad, 0, in_bytes);
  if (!out_bytes) return DATAMUNGE_OK;
  if (dtype == DATAMUNGE_NN_FLOAT32) adjoint_f32(p, channels, gradient, input_grad);
  else adjoint_f64(p, channels, gradient, input_grad);
  return DATAMUNGE_OK;
}

datamunge_nn_PointSampler datamunge_nn_normalized_sampler(
    int64_t height, int64_t width, bool align, bool nearest, bool border) {
  const double h = (double)height, w = (double)width;
  return (datamunge_nn_PointSampler){height, width, align ? (w - 1) / 2 : w / 2, (w - 1) / 2,
                                   align ? (h - 1) / 2 : h / 2, (h - 1) / 2, nearest, border};
}

/** @brief The shared packed point-kernel inputs and the selected derivative. */
typedef struct PointJob {
  const datamunge_nn_PointSampler* sampler;
  datamunge_nn_PointShape shape;
  const void *pixels, *grid, *gradient;
  void* output;
} PointJob;

/** @brief Only bilinear interpolation can have nonzero coordinate derivatives. */
static bool order_exists(const datamunge_nn_PointSampler* s, int ox, int oy) {
  return ox <= 1 && oy <= 1 && (!s->nearest || (!ox && !oy));
}

/* Keep the weighting and reduction arithmetic in the input dtype. */
#define POINT_KERNELS(KIND, T, FLOOR, ROUND)                                                            \
  typedef struct Axis_##KIND {                                                                          \
    int64_t offset[2];                                                                                  \
    T weight[2];                                                                                        \
  } Axis_##KIND;                                                                                        \
  typedef struct PointTaps_##KIND {                                                                     \
    int64_t pixel[4];                                                                                   \
    T weight[4];                                                                                        \
    int count;                                                                                          \
  } PointTaps_##KIND;                                                                                   \
  static Axis_##KIND axis_##KIND(T l, int order, T d) {                                                 \
    if (!order) return (Axis_##KIND){{0, 1}, {1 - l, l}};                                               \
    if (l == 0) return (Axis_##KIND){{-1, 1}, {-d / 2, d / 2}};                                         \
    return (Axis_##KIND){{0, 1}, {-d, d}};                                                              \
  }                                                                                                     \
  static inline void point_taps_##KIND(const datamunge_nn_PointSampler* s, T gx, T gy, int ox, int oy,  \
                                      PointTaps_##KIND* t) {                                            \
    t->count = 0;                                                                                       \
    if (!order_exists(s, ox, oy)) return;                                                               \
    const T w = (T)(s->width - 1), h = (T)(s->height - 1);                                              \
    T x = (T)s->ax * gx + (T)s->bx, y = (T)s->ay * gy + (T)s->by;                                       \
    T dx = (T)s->ax, dy = (T)s->ay;                                                                     \
    if (!isfinite(x) || !isfinite(y)) return;                                                           \
    if (s->border) {                                                                                    \
      if (x <= 0) { x = 0; dx = 0; } else if (x >= w) { x = w; dx = 0; }                                \
      if (y <= 0) { y = 0; dy = 0; } else if (y >= h) { y = h; dy = 0; }                                \
    }                                                                                                   \
    if (s->nearest) {                                                                                   \
      const T rx = ROUND(x), ry = ROUND(y);                                                             \
      if (rx < 0 || rx > w || ry < 0 || ry > h || rx >= 0x1p63 || ry >= 0x1p63) return;                 \
      const int64_t xx = (int64_t)rx, yy = (int64_t)ry;                                                 \
      if (xx >= s->width || yy >= s->height) return;                                                    \
      t->pixel[0] = yy * s->width + xx;                                                                 \
      t->weight[0] = 1;                                                                                 \
      t->count = 1;                                                                                     \
      return;                                                                                           \
    }                                                                                                   \
    const T fx = FLOOR(x), fy = FLOOR(y);                                                               \
    if (fx < -2 || fx > w + 1 || fy < -2 || fy > h + 1 || fx >= 0x1p63 || fy >= 0x1p63) return;         \
    const Axis_##KIND ax = axis_##KIND(x - fx, ox, dx), ay = axis_##KIND(y - fy, oy, dy);               \
    const int64_t x0 = (int64_t)fx, y0 = (int64_t)fy;                                                   \
    for (int a = 0; a < 2; ++a) {                                                                       \
      const int64_t yy = y0 + ay.offset[a];                                                             \
      if (yy < 0 || yy >= s->height) continue;                                                          \
      for (int b = 0; b < 2; ++b) {                                                                     \
        const int64_t xx = x0 + ax.offset[b];                                                           \
        if (xx < 0 || xx >= s->width) continue;                                                         \
        t->pixel[t->count] = yy * s->width + xx;                                                        \
        t->weight[t->count++] = ay.weight[a] * ax.weight[b];                                            \
      }                                                                                                 \
    }                                                                                                   \
    return;                                                                                             \
  }                                                                                                     \
  static datamunge_status points_forward_##KIND(void* data, int64_t first, int64_t last) {              \
    const PointJob* job = data;                                                                         \
    const datamunge_nn_PointSampler* s = job->sampler;                                                  \
    const datamunge_nn_PointShape d = job->shape;                                                       \
    const T* images = job->pixels;                                                                      \
    const T* grid = job->grid;                                                                          \
    T* restrict dst = job->output;                                                                      \
    const int64_t stride = s->height * s->width * d.channels;                                           \
    for (int64_t i = first; i < last; ++i) {                                                            \
      const T* image = images + (i / d.points) * stride;                                                \
      T* out = dst + i * d.channels;                                                                    \
      PointTaps_##KIND t;                                                                               \
      point_taps_##KIND(s, grid[2 * i], grid[2 * i + 1], d.dx, d.dy, &t);                               \
      for (int64_t c = 0; c < d.channels; ++c) out[c] = 0;                                              \
      for (int k = 0; k < t.count; ++k) {                                                               \
        const T* pixel = image + t.pixel[k] * d.channels;                                               \
        const T weight = t.weight[k];                                                                   \
        for (int64_t c = 0; c < d.channels; ++c) out[c] += weight * pixel[c];                           \
      }                                                                                                 \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                \
  }                                                                                                     \
  static datamunge_status points_adjoint_##KIND(void* data, int64_t first, int64_t last) {              \
    const PointJob* job = data;                                                                         \
    const datamunge_nn_PointSampler* s = job->sampler;                                                  \
    const datamunge_nn_PointShape d = job->shape;                                                       \
    const T* grad = job->gradient;                                                                      \
    const T* grid = job->grid;                                                                          \
    T* restrict dst = job->output;                                                                      \
    const int64_t stride = s->height * s->width * d.channels;                                           \
    for (int64_t n = first; n < last; ++n) {                                                            \
      T* image = dst + n * stride;                                                                      \
      for (int64_t i = n * d.points; i < (n + 1) * d.points; ++i) {                                     \
        const T* gv = grad + i * d.channels;                                                            \
        PointTaps_##KIND t;                                                                             \
        point_taps_##KIND(s, grid[2 * i], grid[2 * i + 1], d.dx, d.dy, &t);                             \
        for (int k = 0; k < t.count; ++k) {                                                             \
          T* pixel = image + t.pixel[k] * d.channels;                                                   \
          const T weight = t.weight[k];                                                                 \
          for (int64_t c = 0; c < d.channels; ++c) pixel[c] += weight * gv[c];                          \
        }                                                                                               \
      }                                                                                                 \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                \
  }                                                                                                     \
  static datamunge_status points_grid_##KIND(void* data, int64_t first, int64_t last) {                 \
    const PointJob* job = data;                                                                         \
    const datamunge_nn_PointSampler* s = job->sampler;                                                  \
    const datamunge_nn_PointShape d = job->shape;                                                       \
    const T* images = job->pixels;                                                                      \
    const T* grid = job->grid;                                                                          \
    const T* grad = job->gradient;                                                                      \
    T* restrict dst = job->output;                                                                      \
    const int64_t stride = s->height * s->width * d.channels;                                           \
    for (int64_t i = first; i < last; ++i) {                                                            \
      const T* image = images + (i / d.points) * stride;                                                \
      const T* gv = grad + i * d.channels;                                                              \
      for (int axis = 0; axis < 2; ++axis) {                                                            \
        PointTaps_##KIND t;                                                                             \
        point_taps_##KIND(s, grid[2 * i], grid[2 * i + 1],                                              \
                          d.dx + (axis == 0), d.dy + (axis == 1), &t);                                  \
        T acc = 0;                                                                                      \
        for (int k = 0; k < t.count; ++k) {                                                             \
          const T* pixel = image + t.pixel[k] * d.channels;                                             \
          T dot = 0;                                                                                    \
          for (int64_t c = 0; c < d.channels; ++c) dot += gv[c] * pixel[c];                             \
          acc += t.weight[k] * dot;                                                                     \
        }                                                                                               \
        dst[2 * i + axis] = acc;                                                                        \
      }                                                                                                 \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                \
  }

POINT_KERNELS(f32, float, floorf, nearbyintf)
POINT_KERNELS(f64, double, floor, nearbyint)
#undef POINT_KERNELS

/** @brief Prepare checked pixel, point and result extents for all point kernels. */
static datamunge_status point_extents(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape d,
    int64_t* pixels, int64_t* points, int64_t* samples) {
  if (!sampler || sampler->height < 1 || sampler->width < 1 ||
      !isfinite(sampler->ax) || !isfinite(sampler->ay) || !isfinite(sampler->bx) || !isfinite(sampler->by) ||
      d.dx < 0 || d.dy < 0 || d.dx == INT_MAX || d.dy == INT_MAX ||
      (d.dtype != DATAMUNGE_NN_FLOAT32 && d.dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point sampling: invalid layout or derivative");
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(
      (int64_t[]){d.images, sampler->height, sampler->width, d.channels}, 4, pixels));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline((int64_t[]){d.images, d.points, 2}, 3, points));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline((int64_t[]){d.images, d.points, d.channels}, 3, samples));
  const size_t width = datamunge_nn_dtype_size_inline(d.dtype);
  if ((uint64_t)*pixels > SIZE_MAX / width || (uint64_t)*points > SIZE_MAX / width ||
      (uint64_t)*samples > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "point sampling: byte extent overflow");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_points_sample(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape d,
    const void* pixels, const void* grid, void* output) {
  int64_t in = 0, points = 0, out = 0;
  DATAMUNGE_TRY(point_extents(sampler, d, &in, &points, &out));
  if (!out) return DATAMUNGE_OK;
  if (!pixels || !grid || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point sampling: missing storage");
  PointJob job = {sampler, d, pixels, grid, NULL, output};
  return datamunge_nn_parallel_for(0, points / 2, 32768,
      d.dtype == DATAMUNGE_NN_FLOAT32 ? points_forward_f32 : points_forward_f64, &job);
}

datamunge_status datamunge_nn_points_adjoint(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape d,
    const void* gradient, const void* grid, void* output) {
  int64_t in = 0, points = 0, out = 0;
  DATAMUNGE_TRY(point_extents(sampler, d, &in, &points, &out));
  if (!in) return DATAMUNGE_OK;
  if (!output || (out && (!gradient || !grid)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point sampling: missing storage");
  memset(output, 0, (size_t)in * datamunge_nn_dtype_size_inline(d.dtype));
  if (!out) return DATAMUNGE_OK;
  PointJob job = {sampler, d, NULL, grid, gradient, output};
  return datamunge_nn_parallel_for(0, d.images, 1,
      d.dtype == DATAMUNGE_NN_FLOAT32 ? points_adjoint_f32 : points_adjoint_f64, &job);
}

datamunge_status datamunge_nn_points_grid_gradient(
    const datamunge_nn_PointSampler* sampler, datamunge_nn_PointShape d,
    const void* pixels, const void* grid, const void* gradient, void* output) {
  int64_t in = 0, points = 0, out = 0;
  DATAMUNGE_TRY(point_extents(sampler, d, &in, &points, &out));
  if (!points) return DATAMUNGE_OK;
  if (!output || (out && (!pixels || !grid || !gradient)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point sampling: missing storage");
  if (!out) {
    memset(output, 0, (size_t)points * datamunge_nn_dtype_size_inline(d.dtype));
    return DATAMUNGE_OK;
  }
  PointJob job = {sampler, d, pixels, grid, gradient, output};
  return datamunge_nn_parallel_for(0, points / 2, 32768,
      d.dtype == DATAMUNGE_NN_FLOAT32 ? points_grid_f32 : points_grid_f64, &job);
}

/** @brief A normalized affine-grid target coordinate evaluated in double. */
static double affine_coordinate(int64_t i, int64_t n, bool align) {
  if (align) return n > 1 ? -1.0 + 2.0 * (double)i / (double)(n - 1) : 0.0;
  return (2.0 * (double)i + 1.0) / (double)n - 1.0;
}

datamunge_status datamunge_nn_affine_grid_base(
    int64_t height, int64_t width, bool align, int dtype, void* output) {
  if (!output || height < 1 || width < 1 || (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "affine_grid: invalid target grid arguments");
  int64_t elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline((int64_t[]){height, width, 3}, 3, &elements));
  if ((uint64_t)elements > SIZE_MAX / datamunge_nn_dtype_size_inline(dtype))
    return datamunge_error(DATAMUNGE_OVERFLOW, "affine_grid: target extent overflow");
  size_t i = 0;
  for (int64_t y = 0; y < height; ++y) {
    const double cy = affine_coordinate(y, height, align);
    for (int64_t x = 0; x < width; ++x) {
      const double cx = affine_coordinate(x, width, align);
      if (dtype == DATAMUNGE_NN_FLOAT32) {
        float* out = output;
        out[i++] = (float)cx;
        out[i++] = (float)cy;
        out[i++] = 1;
      } else {
        double* out = output;
        out[i++] = cx;
        out[i++] = cy;
        out[i++] = 1;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Resolve one padded stencil axis without overflowing its footprint. */
static datamunge_status deformable_axis(
    int64_t size, int64_t kernel, int64_t stride, int64_t padding, int64_t dilation, int64_t* out) {
  if (padding > INT64_MAX / 2 || size > INT64_MAX - 2 * padding ||
      (kernel - 1) > (INT64_MAX - 1) / dilation)
    return datamunge_error(DATAMUNGE_OVERFLOW, "deformable convolution: stencil extent overflow");
  const int64_t padded = size + 2 * padding;
  const int64_t footprint = dilation * (kernel - 1) + 1;
  if (padded < footprint)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "deformable convolution: kernel larger than the padded input");
  *out = (padded - footprint) / stride + 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_deformable_plan(
    int64_t height, int64_t width, int64_t kh, int64_t kw, int64_t stride,
    int64_t pad_h, int64_t pad_w, int64_t dilation, datamunge_nn_DeformablePlan* out) {
  if (kh < 1 || kw < 1 || stride < 1 || dilation < 1 || pad_h < 0 || pad_w < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "deformable convolution: kernel, stride and dilation must be positive, padding >= 0");
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "deformable convolution: missing plan result");
  datamunge_nn_DeformablePlan p = {kh, kw, stride, pad_h, pad_w, dilation, 0, 0, 0};
  DATAMUNGE_TRY(deformable_axis(height, kh, stride, pad_h, dilation, &p.height));
  DATAMUNGE_TRY(deformable_axis(width, kw, stride, pad_w, dilation, &p.width));
  if (kh > INT64_MAX / 2 / kw)
    return datamunge_error(DATAMUNGE_OVERFLOW, "deformable convolution: offset extent overflow");
  p.taps = kh * kw;
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_deformable_base(
    const datamunge_nn_DeformablePlan* p, int dtype, void* x, void* y) {
  if (!p || !x || !y || (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "deformable convolution: invalid coordinate storage");
  int64_t elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline((int64_t[]){p->height, p->width, p->taps}, 3, &elements));
  if ((uint64_t)elements > SIZE_MAX / datamunge_nn_dtype_size_inline(dtype))
    return datamunge_error(DATAMUNGE_OVERFLOW, "deformable convolution: coordinate extent overflow");
  size_t i = 0;
  for (int64_t row = 0; row < p->height; ++row)
    for (int64_t col = 0; col < p->width; ++col)
      for (int64_t k = 0; k < p->taps; ++k) {
        const double yy = (double)(row * p->stride - p->pad_h + p->dilation * (k / p->kernel_w));
        const double xx = (double)(col * p->stride - p->pad_w + p->dilation * (k % p->kernel_w));
        if (dtype == DATAMUNGE_NN_FLOAT32) {
          ((float*)x)[i] = (float)xx;
          ((float*)y)[i] = (float)yy;
        } else {
          ((double*)x)[i] = xx;
          ((double*)y)[i] = yy;
        }
        ++i;
      }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_space_depth_plan(
    const int64_t shape[4], int64_t b, bool to_space, bool crd,
    int64_t expanded[6], int64_t permutation[6], int64_t output[4]) {
  if (!shape || !expanded || !permutation || !output || b < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "space/depth: invalid layout or block size");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, 4, &count));
  const int64_t n = shape[0], h = shape[1], w = shape[2], c = shape[3];
  if (b > INT64_MAX / b)
    return datamunge_error(DATAMUNGE_OVERFLOW, "space/depth: block extent overflow");
  const int64_t square = b * b;
  if (to_space) {
    if (c % square)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "space/depth: block must divide channels");
    if (h > INT64_MAX / b || w > INT64_MAX / b)
      return datamunge_error(DATAMUNGE_OVERFLOW, "space/depth: output extent overflow");
    const int64_t channels = c / square;
    if (crd) {
      memcpy(expanded, (int64_t[]){n, h, w, channels, b, b}, 6 * sizeof *expanded);
      memcpy(permutation, (int64_t[]){0, 1, 4, 2, 5, 3}, 6 * sizeof *permutation);
    } else {
      memcpy(expanded, (int64_t[]){n, h, w, b, b, channels}, 6 * sizeof *expanded);
      memcpy(permutation, (int64_t[]){0, 1, 3, 2, 4, 5}, 6 * sizeof *permutation);
    }
    memcpy(output, (int64_t[]){n, h * b, w * b, channels}, 4 * sizeof *output);
  } else {
    if (h % b || w % b)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "space/depth: block must divide height and width");
    if (c > INT64_MAX / square)
      return datamunge_error(DATAMUNGE_OVERFLOW, "space/depth: output extent overflow");
    memcpy(expanded, (int64_t[]){n, h / b, b, w / b, b, c}, 6 * sizeof *expanded);
    if (crd) memcpy(permutation, (int64_t[]){0, 1, 3, 5, 2, 4}, 6 * sizeof *permutation);
    else memcpy(permutation, (int64_t[]){0, 1, 3, 2, 4, 5}, 6 * sizeof *permutation);
    memcpy(output, (int64_t[]){n, h / b, w / b, square * c}, 4 * sizeof *output);
  }
  return DATAMUNGE_OK;
}
