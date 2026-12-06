/** @file device_ops.c
 *  @brief Native CUDA inference dispatch, padding, concatenation and im2col GEMM. */
#include "device_ops.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include "../base/platform/atomic.h"

#include "../base/platform/thread.h"
#include "device_kernels_ptx.h"

/** @brief Shared inference kernel block width and temporary convolution budget. */
enum {
  THREADS = 256, /**< Threads per inference block. */
  PATCH_BUDGET =
      256 << 20 /**< Maximum preferred im2col workspace, except for a single large image. */
};

/** @brief Inference entries cached separately by precision. */
typedef enum Kernel {
  ADD,            /**< Trailing broadcast addition. */
  RELU,           /**< Rectified linear unit. */
  IM2COL,         /**< Unfolded convolution patches. */
  BATCH_NORM,     /**< Inference batch normalization. */
  GLOBAL_AVERAGE, /**< Spatial averaging. */
  COPY_BLOCK,     /**< Concatenation column-band copy. */
  PAD_CONSTANT,   /**< Constant padding. */
  MAX_POOL,       /**< Spatial maximum pooling. */
  KERNEL_COUNT    /**< Number of distinct entries for each precision. */
} Kernel;

/** @brief Stable PTX names before appending the numeric type. */
static const char* const entry_names[KERNEL_COUNT] = {
    "add",
    "relu",
    "im2col",
    "batch_norm",
    "global_average",
    "copy_block",
    "pad_constant",
    "max_pool"};

/** @brief Inference context and compiled programs, retained by the adapter. */
struct datamunge_nn_DeviceKernels {
  datamunge_compute_Context*          context; /**< Retained execution owner. */
  datamunge_mutex*                    mutex;   /**< Serializes access to the cache. */
  DATAMUNGE_ATOMIC(datamunge_compute_Program*) entries[KERNEL_COUNT]
                                             [2]; /**< Programs indexed by entry and precision. */
};

datamunge_status datamunge_nn_DeviceKernels_create(
    datamunge_compute_Context*   context,
    datamunge_nn_DeviceKernels** out) {
  if (!out || !context ||
      datamunge_compute_Context_device(context).backend != DATAMUNGE_COMPUTE_CUDA)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CUDA inference requires a CUDA context");
  datamunge_nn_DeviceKernels* kernels = datamunge_calloc(1, sizeof(*kernels));
  if (!kernels)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CUDA inference cache");
  const datamunge_status status = datamunge_mutex_create(&kernels->mutex);
  if (status != DATAMUNGE_OK) {
    datamunge_free(kernels);
    return status;
  }
  for (size_t i = 0; i < KERNEL_COUNT; ++i)
    for (size_t precision = 0; precision < 2; ++precision)
      atomic_init(&kernels->entries[i][precision], NULL);
  datamunge_compute_Context_retain(context);
  kernels->context = context;
  *out             = kernels;
  return DATAMUNGE_OK;
}

void datamunge_nn_DeviceKernels_free(datamunge_nn_DeviceKernels* kernels) {
  if (!kernels)
    return;
  for (size_t i = 0; i < KERNEL_COUNT; ++i)
    for (size_t precision = 0; precision < 2; ++precision)
      datamunge_compute_Program_release(
          atomic_load_explicit(&kernels->entries[i][precision], memory_order_relaxed));
  datamunge_compute_Context_release(kernels->context);
  datamunge_mutex_free(kernels->mutex);
  datamunge_free(kernels);
}

/** @brief Use the existing dtype size for the two supported precisions. */
static datamunge_status dtype_width(int dtype, size_t* out) {
  if (dtype != DATAMUNGE_NN_FLOAT32 && dtype != DATAMUNGE_NN_FLOAT64)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CUDA kernels need Float32 or Float64 input");
  *out = datamunge_nn_dtype_size(dtype);
  return DATAMUNGE_OK;
}

/** @brief Convert a packed byte buffer into its logical element count. */
static datamunge_status elements(int dtype, datamunge_compute_Buffer buffer, uint64_t* out) {
  size_t width = 0;
  DATAMUNGE_TRY(dtype_width(dtype, &width));
  if (buffer.size % width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "misaligned CUDA inference buffer size");
  *out = buffer.size / width;
  return DATAMUNGE_OK;
}

/** @brief Acquires a cached program or compiles it before publishing it to other calls. */
static datamunge_status program(
    datamunge_nn_DeviceKernels* kernels,
    Kernel                      kernel,
    int                         dtype,
    uint32_t                    buffers,
    uint32_t                    parameter_bytes,
    datamunge_compute_Program** out) {
  const bool                           f32  = dtype == DATAMUNGE_NN_FLOAT32;
  DATAMUNGE_ATOMIC(datamunge_compute_Program*)* slot = &kernels->entries[kernel][f32 ? 0 : 1];
  *out                                      = atomic_load_explicit(slot, memory_order_acquire);
  if (*out)
    return DATAMUNGE_OK;
  datamunge_mutex_lock(kernels->mutex);
  datamunge_status status = DATAMUNGE_OK;
  *out                    = atomic_load_explicit(slot, memory_order_relaxed);
  if (!*out) {
    char      entry[32];
    const int size = datamunge_text_snprintf(
        entry, sizeof(entry), "%s_%s", entry_names[kernel], f32 ? "f32" : "f64");
    const datamunge_compute_KernelSource source = {
        .entry           = entry,
        .entry_size      = (size_t)size,
        .ptx             = datamunge_nn_inference_ptx,
        .ptx_size        = sizeof(datamunge_nn_inference_ptx) - 1,
        .buffers         = buffers,
        .parameter_bytes = parameter_bytes,
        .local_size      = {THREADS, 1, 1}};
    status = datamunge_compute_program(kernels->context, &source, out);
    if (status == DATAMUNGE_OK)
      atomic_store_explicit(slot, *out, memory_order_release);
  }
  datamunge_mutex_unlock(kernels->mutex);
  return status;
}

/** @brief Dispatch one thread per element over a bounded two-dimensional grid. */
static datamunge_status launch(
    datamunge_nn_DeviceKernels*     kernels,
    Kernel                          kernel,
    int                             dtype,
    const datamunge_compute_Buffer* buffers,
    uint32_t                        length,
    const void*                     parameters,
    uint32_t                        bytes,
    uint64_t                        count) {
  if (!count)
    return DATAMUNGE_OK;
  if (!kernels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CUDA inference cache");
  datamunge_compute_Program* entry = NULL;
  DATAMUNGE_TRY(program(kernels, kernel, dtype, length, bytes, &entry));
  const uint64_t blocks = 1 + (count - 1) / THREADS;
  const uint64_t x      = blocks < 65535 ? blocks : 65535;
  const uint64_t y      = 1 + (blocks - 1) / x;
  if (y > 65535)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "%s: tensor too large for one native launch", entry_names[kernel]);
  const uint32_t grid[] = {(uint32_t)x, (uint32_t)y, 1};
  return datamunge_compute_dispatch(
      kernels->context, entry, buffers, length, parameters, bytes, grid);
}

/** @brief By-value parameter block shared by add and ReLU. */
typedef struct Elementwise {
  uint64_t count;  /**< Output elements. */
  uint64_t period; /**< Repeated operand's width for addition. */
} Elementwise;

/** @brief By-value im2col parameter block matching the shader ABI. */
typedef struct Patches {
  uint64_t count; /**< Output elements in all patch rows. */
  int64_t  h;     /**< Input height. */
  int64_t  w;     /**< Input width. */
  int64_t  c;     /**< Input channels. */
  int64_t  kh;    /**< Kernel height. */
  int64_t  kw;    /**< Kernel width. */
  int64_t  oh;    /**< Output height. */
  int64_t  ow;    /**< Output width. */
  int64_t  sh;    /**< Vertical stride. */
  int64_t  sw;    /**< Horizontal stride. */
  int64_t  dh;    /**< Vertical dilation. */
  int64_t  dw;    /**< Horizontal dilation. */
  int64_t  pt;    /**< Top padding. */
  int64_t  pl;    /**< Left padding. */
} Patches;

/** @brief By-value batch normalization parameters. */
typedef struct Normalize {
  uint64_t count;    /**< Output elements. */
  uint64_t channels; /**< Coefficients per channel axis. */
  double   epsilon;  /**< Variance regularization. */
} Normalize;

/** @brief By-value global spatial-average parameters. */
typedef struct Pool {
  uint64_t count;    /**< Output elements. */
  uint64_t pixels;   /**< Spatial positions per sample. */
  uint64_t channels; /**< Channels per pixel. */
} Pool;

/** @brief By-value column-band copy parameters. */
typedef struct Block {
  uint64_t count;   /**< Input elements. */
  uint64_t row;     /**< Input row width. */
  uint64_t out_row; /**< Output row width. */
  uint64_t offset;  /**< Band offset within an output row. */
} Block;

/** @brief By-value rank-four constant padding parameters. */
typedef struct Padding {
  uint64_t count;     /**< Output elements. */
  int64_t  out[4];    /**< Output axes, with leading singleton padding. */
  int64_t  in[4];     /**< Input axes, with leading singleton padding. */
  int64_t  before[4]; /**< Padding on the lower side of each axis. */
  double   value;     /**< Padding constant. */
} Padding;

/** @brief By-value NHWC max-pool parameters. */
typedef struct MaxPool {
  uint64_t count; /**< Output elements. */
  int64_t  h;     /**< Input height. */
  int64_t  w;     /**< Input width. */
  int64_t  c;     /**< Channels. */
  int64_t  kh;    /**< Window height. */
  int64_t  kw;    /**< Window width. */
  int64_t  oh;    /**< Output height. */
  int64_t  ow;    /**< Output width. */
  int64_t  sh;    /**< Vertical stride. */
  int64_t  sw;    /**< Horizontal stride. */
  int64_t  pt;    /**< Top padding. */
  int64_t  pl;    /**< Left padding. */
} MaxPool;
_Static_assert(
    sizeof(Elementwise) == 16 && sizeof(Patches) == 112 && sizeof(Normalize) == 24 &&
        sizeof(Pool) == 24 && sizeof(Block) == 32 && sizeof(Padding) == 112 &&
        sizeof(MaxPool) == 96,
    "CUDA inference ABI");

/** @brief Checked span product for buffer sizes and launch geometry. */
static datamunge_status multiply(size_t left, size_t right, size_t* out) {
  if (right && left > SIZE_MAX / right)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CUDA inference extent overflow");
  *out = left * right;
  return DATAMUNGE_OK;
}

/** @brief Verify a borrowed buffer exposes every byte the kernel will read or write. */
static datamunge_status require_size(datamunge_compute_Buffer buffer, size_t bytes) {
  if (buffer.size < bytes)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "CUDA inference buffer too small");
  return DATAMUNGE_OK;
}

/** @brief Calculate a packed byte size from nonnegative, representable extents. */
static datamunge_status span(size_t width, const int64_t* shape, size_t rank, size_t* bytes) {
  *bytes = width;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] < 0 || (uint64_t)shape[i] > SIZE_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA inference shape");
    DATAMUNGE_TRY(multiply(*bytes, (size_t)shape[i], bytes));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_device_add(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    datamunge_compute_Buffer    broadcast) {
  uint64_t count = 0, period = 0;
  DATAMUNGE_TRY(elements(dtype, out, &count));
  DATAMUNGE_TRY(elements(dtype, broadcast, &period));
  if (!count)
    return DATAMUNGE_OK;
  if (!period || count % period)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA broadcast period");
  DATAMUNGE_TRY(require_size(input, out.size));
  const Elementwise              parameters = {count, period};
  const datamunge_compute_Buffer buffers[]  = {input, broadcast, out};
  return launch(kernels, ADD, dtype, buffers, 3, &parameters, sizeof(parameters), count);
}

datamunge_status datamunge_nn_device_relu(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input) {
  uint64_t count = 0;
  DATAMUNGE_TRY(elements(dtype, out, &count));
  DATAMUNGE_TRY(require_size(input, out.size));
  const Elementwise              parameters = {count, count};
  const datamunge_compute_Buffer buffers[]  = {input, out};
  return launch(kernels, RELU, dtype, buffers, 2, &parameters, sizeof(parameters), count);
}

bool datamunge_nn_device_conv_pointwise(datamunge_nn_DeviceConvGeometry g) {
  return g.kh == 1 && g.kw == 1 && g.sh == 1 && g.sw == 1 && g.pt == 0 && g.pl == 0 &&
         g.oh == g.h && g.ow == g.w;
}

/** @brief Flatten the NHWC pixels and submit one GEMM without an intermediate buffer. */
static datamunge_status pointwise_conv(
    datamunge_compute_Context*      context,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_compute_Buffer        filter,
    datamunge_nn_DeviceConvGeometry g) {
  const int64_t spatial_shape[] = {g.n, g.h, g.w};
  size_t        rows            = 0;
  DATAMUNGE_TRY(span(1, spatial_shape, 3, &rows));
  if (g.c < 0 || g.o < 0 || (uint64_t)g.c > SIZE_MAX || (uint64_t)g.o > SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA convolution shape");
  if (!rows || !g.o)
    return DATAMUNGE_OK;
  const datamunge_compute_MatrixProduct product = {
      rows,
      (size_t)g.o,
      (size_t)g.c,
      dtype == DATAMUNGE_NN_FLOAT32 ? DATAMUNGE_COMPUTE_FLOAT32 : DATAMUNGE_COMPUTE_FLOAT64,
      0,
      0};
  return datamunge_compute_matmul(context, out, input, filter, &product);
}

/** @brief Byte and element geometry shared by convolution's packing and GEMM stages. */
typedef struct Convolution {
  size_t inner;        /**< Flattened filter size, also the number of columns in im2col. */
  size_t rows;         /**< Spatial positions per output image. */
  size_t chunk;        /**< Number of images per patch and GEMM submission. */
  size_t patch_bytes;  /**< Patch storage for one output image. */
  size_t input_bytes;  /**< Input bytes per image. */
  size_t output_bytes; /**< Output bytes per image. */
} Convolution;

/** @brief Resolve checked per-image geometry and preserve the original patch budget. */
static datamunge_status
convolution_geometry(datamunge_nn_DeviceConvGeometry g, size_t width, Convolution* plan) {
  const int64_t extents[] = {g.n, g.h, g.w, g.c, g.kh, g.kw, g.o, g.oh, g.ow};
  for (size_t i = 0; i < sizeof(extents) / sizeof(extents[0]); ++i)
    if (extents[i] < 0 || (uint64_t)extents[i] > SIZE_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA convolution shape");
  if (!g.kh || !g.kw || g.sh <= 0 || g.sw <= 0 || g.dh <= 0 || g.dw <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA convolution geometry");

  size_t kernel = 0, input = 0, output = 0;
  DATAMUNGE_TRY(multiply((size_t)g.kh, (size_t)g.kw, &kernel));
  DATAMUNGE_TRY(multiply(kernel, (size_t)g.c, &plan->inner));
  DATAMUNGE_TRY(multiply((size_t)g.oh, (size_t)g.ow, &plan->rows));
  DATAMUNGE_TRY(multiply((size_t)g.h, (size_t)g.w, &input));
  DATAMUNGE_TRY(multiply(input, (size_t)g.c, &input));
  DATAMUNGE_TRY(multiply(input, width, &plan->input_bytes));
  DATAMUNGE_TRY(multiply(plan->rows, (size_t)g.o, &output));
  DATAMUNGE_TRY(multiply(output, width, &plan->output_bytes));
  size_t patches = 0;
  DATAMUNGE_TRY(multiply(plan->rows, plan->inner, &patches));
  DATAMUNGE_TRY(multiply(patches, width, &plan->patch_bytes));

  const size_t images = plan->patch_bytes ? PATCH_BUDGET / plan->patch_bytes : 0;
  const size_t budget = images ? images : 1;
  plan->chunk         = budget < (size_t)g.n ? budget : (size_t)g.n;
  return DATAMUNGE_OK;
}

/** @brief Pack and multiply successive image batches, reusing the device workspace. */
static datamunge_status convolve(
    datamunge_compute_Context*      context,
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_compute_Buffer        filter,
    datamunge_compute_Buffer        patches,
    Convolution                     p,
    datamunge_nn_DeviceConvGeometry g) {
  for (size_t first = 0; first < (size_t)g.n;) {
    const size_t             remaining = (size_t)g.n - first;
    const size_t             images    = p.chunk < remaining ? p.chunk : remaining;
    datamunge_compute_Buffer source = {0}, target = {0};
    DATAMUNGE_TRY(datamunge_compute_Buffer_slice(
        input, first * p.input_bytes, images * p.input_bytes, &source));
    const uint64_t count      = images * p.rows * p.inner;
    const Patches  parameters = {
        count, g.h, g.w, g.c, g.kh, g.kw, g.oh, g.ow, g.sh, g.sw, g.dh, g.dw, g.pt, g.pl};
    const datamunge_compute_Buffer buffers[] = {source, patches};
    DATAMUNGE_TRY(
        launch(kernels, IM2COL, dtype, buffers, 2, &parameters, sizeof(parameters), count));
    DATAMUNGE_TRY(datamunge_compute_Buffer_slice(patches, 0, images * p.patch_bytes, &source));
    const datamunge_compute_MatrixProduct product = {
        images * p.rows,
        (size_t)g.o,
        p.inner,
        dtype == DATAMUNGE_NN_FLOAT32 ? DATAMUNGE_COMPUTE_FLOAT32 : DATAMUNGE_COMPUTE_FLOAT64,
        0,
        0};
    DATAMUNGE_TRY(datamunge_compute_Buffer_slice(
        out, first * p.output_bytes, images * p.output_bytes, &target));
    DATAMUNGE_TRY(datamunge_compute_matmul(context, target, source, filter, &product));
    first += images;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_device_conv2d(
    datamunge_compute_Context*      context,
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_compute_Buffer        filter,
    datamunge_nn_DeviceConvGeometry g) {
  if (g.groups != 1)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "conv2d: CUDA path supports ungrouped convolution only");
  if (!context || !datamunge_compute_Context_supports_matmul(context))
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "conv2d: this device has no GEMM (Context::matmul)");
  if (!out.size)
    return DATAMUNGE_OK;
  size_t      width = 0, input_bytes = 0, output_bytes = 0, filter_bytes = 0;
  Convolution p = {0};
  DATAMUNGE_TRY(dtype_width(dtype, &width));
  if (datamunge_nn_device_conv_pointwise(g))
    return pointwise_conv(context, dtype, out, input, filter, g);
  DATAMUNGE_TRY(convolution_geometry(g, width, &p));
  DATAMUNGE_TRY(multiply((size_t)g.n, p.input_bytes, &input_bytes));
  DATAMUNGE_TRY(multiply((size_t)g.n, p.output_bytes, &output_bytes));
  DATAMUNGE_TRY(multiply(p.inner, (size_t)g.o, &filter_bytes));
  DATAMUNGE_TRY(multiply(filter_bytes, width, &filter_bytes));
  DATAMUNGE_TRY(require_size(input, input_bytes));
  DATAMUNGE_TRY(require_size(out, output_bytes));
  DATAMUNGE_TRY(require_size(filter, filter_bytes));
  if (!output_bytes)
    return DATAMUNGE_OK;

  datamunge_compute_Buffer patches     = {0};
  size_t                   patch_bytes = 0;
  DATAMUNGE_TRY(multiply(p.chunk, p.patch_bytes, &patch_bytes));
  DATAMUNGE_TRY(datamunge_compute_allocate(context, patch_bytes, &patches));
  const datamunge_status status =
      convolve(context, kernels, dtype, out, input, filter, patches, p, g);
  datamunge_compute_Buffer_release(&patches);
  return status;
}

datamunge_status datamunge_nn_device_batch_norm(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    datamunge_compute_Buffer    gamma,
    datamunge_compute_Buffer    beta,
    datamunge_compute_Buffer    mean,
    datamunge_compute_Buffer    variance,
    uint64_t                    channels,
    double                      epsilon) {
  uint64_t count = 0;
  DATAMUNGE_TRY(elements(dtype, out, &count));
  if (!count)
    return DATAMUNGE_OK;
  if (!channels || count % channels)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA batch normalization channel count");
  DATAMUNGE_TRY(require_size(input, out.size));
  const size_t stat_bytes = (size_t)channels * (out.size / (size_t)count);
  DATAMUNGE_TRY(require_size(gamma, stat_bytes));
  DATAMUNGE_TRY(require_size(beta, stat_bytes));
  DATAMUNGE_TRY(require_size(mean, stat_bytes));
  DATAMUNGE_TRY(require_size(variance, stat_bytes));
  const Normalize                parameters = {count, channels, epsilon};
  const datamunge_compute_Buffer buffers[]  = {input, gamma, beta, mean, variance, out};
  return launch(kernels, BATCH_NORM, dtype, buffers, 6, &parameters, sizeof(parameters), count);
}

datamunge_status datamunge_nn_device_global_average(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    uint64_t                    height,
    uint64_t                    width,
    uint64_t                    channels) {
  uint64_t count = 0;
  DATAMUNGE_TRY(elements(dtype, out, &count));
  if (!count)
    return DATAMUNGE_OK;
  if (!channels || count % channels || width > SIZE_MAX || height > SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA spatial average geometry");
  size_t pixels = 0, bytes = 0;
  DATAMUNGE_TRY(multiply((size_t)width, (size_t)height, &pixels));
  DATAMUNGE_TRY(multiply(pixels, out.size, &bytes));
  DATAMUNGE_TRY(require_size(input, bytes));
  const Pool                     parameters = {count, pixels, channels};
  const datamunge_compute_Buffer buffers[]  = {input, out};
  return launch(kernels, GLOBAL_AVERAGE, dtype, buffers, 2, &parameters, sizeof(parameters), count);
}

datamunge_status datamunge_nn_device_concat_layout(
    const int64_t*                   shape,
    size_t                           rank,
    size_t                           axis,
    datamunge_nn_DeviceConcatLayout* out) {
  if (!shape || !out || axis >= rank)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA concat axis");
  size_t outer = 1, inner = 1, row = 0;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] < 0 || (uint64_t)shape[i] > SIZE_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA concat shape");
    if (i < axis)
      DATAMUNGE_TRY(multiply(outer, (size_t)shape[i], &outer));
    if (i > axis)
      DATAMUNGE_TRY(multiply(inner, (size_t)shape[i], &inner));
  }
  DATAMUNGE_TRY(multiply((size_t)shape[axis], inner, &row));
  *out = (datamunge_nn_DeviceConcatLayout){outer, inner, row};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_device_concat_copy(
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_nn_DeviceConcatLayout layout,
    uint64_t                        axis_size,
    uint64_t                        offset) {
  if (!layout.outer || !layout.inner || !axis_size)
    return DATAMUNGE_OK;
  const uint64_t lanes = layout.out_row / layout.inner;
  if (offset > lanes || axis_size > lanes - offset)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "CUDA concat block exceeds the output row");
  const uint64_t row = axis_size * layout.inner;
  if (layout.outer > SIZE_MAX || layout.out_row > SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CUDA inference extent overflow");
  size_t width = 0, count = 0, input_bytes = 0, output_bytes = 0;
  DATAMUNGE_TRY(dtype_width(dtype, &width));
  DATAMUNGE_TRY(multiply((size_t)row, (size_t)layout.outer, &count));
  DATAMUNGE_TRY(multiply(count, width, &input_bytes));
  DATAMUNGE_TRY(multiply((size_t)layout.outer, (size_t)layout.out_row, &output_bytes));
  DATAMUNGE_TRY(multiply(output_bytes, width, &output_bytes));
  DATAMUNGE_TRY(require_size(input, input_bytes));
  DATAMUNGE_TRY(require_size(out, output_bytes));
  const Block                    parameters = {count, row, layout.out_row, offset * layout.inner};
  const datamunge_compute_Buffer buffers[]  = {input, out};
  return launch(kernels, COPY_BLOCK, dtype, buffers, 2, &parameters, sizeof(parameters), count);
}

datamunge_status datamunge_nn_device_pad_shape(
    const int64_t* shape,
    size_t         rank,
    const int64_t* before,
    const int64_t* after,
    int64_t*       out_shape) {
  if (rank > 4)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "pad: CUDA constant padding supports rank <= 4");
  if (rank && (!shape || !before || !after || !out_shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CUDA pad shape");
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] < 0 || before[i] < 0 || after[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA pad extent");
    if (before[i] > INT64_MAX - shape[i] || after[i] > INT64_MAX - shape[i] - before[i])
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CUDA inference extent overflow");
    out_shape[i] = shape[i] + before[i] + after[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_device_pad_constant(
    datamunge_nn_DeviceKernels* kernels,
    int                         dtype,
    datamunge_compute_Buffer    out,
    datamunge_compute_Buffer    input,
    const int64_t*              shape,
    const int64_t*              out_shape,
    const int64_t*              before,
    size_t                      rank,
    double                      value) {
  if (rank > 4)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "pad: CUDA constant padding supports rank <= 4");
  if (rank && (!shape || !out_shape || !before))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CUDA pad shape");
  size_t width = 0, input_bytes = 0, output_bytes = 0;
  DATAMUNGE_TRY(dtype_width(dtype, &width));
  DATAMUNGE_TRY(span(width, shape, rank, &input_bytes));
  DATAMUNGE_TRY(span(width, out_shape, rank, &output_bytes));
  DATAMUNGE_TRY(require_size(input, input_bytes));
  DATAMUNGE_TRY(require_size(out, output_bytes));
  const uint64_t count = output_bytes / width;
  Padding parameters   = {.count = count, .out = {1, 1, 1, 1}, .in = {1, 1, 1, 1}, .value = value};
  for (size_t i = 0; i < rank; ++i) {
    if (out_shape[i] < shape[i] || before[i] < 0 || before[i] > out_shape[i] - shape[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA pad extent");
    const size_t axis       = 4 - rank + i;
    parameters.in[axis]     = shape[i];
    parameters.out[axis]    = out_shape[i];
    parameters.before[axis] = before[i];
  }
  const datamunge_compute_Buffer buffers[] = {input, out};
  return launch(kernels, PAD_CONSTANT, dtype, buffers, 2, &parameters, sizeof(parameters), count);
}

datamunge_status datamunge_nn_device_max_pool(
    datamunge_nn_DeviceKernels*     kernels,
    int                             dtype,
    datamunge_compute_Buffer        out,
    datamunge_compute_Buffer        input,
    datamunge_nn_DevicePoolGeometry g) {
  if (g.kh <= 0 || g.kw <= 0 || g.sh <= 0 || g.sw <= 0 || g.pt < 0 || g.pl < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CUDA pooling geometry");
  const int64_t input_shape[] = {g.n, g.h, g.w, g.c}, output_shape[] = {g.n, g.oh, g.ow, g.c};
  size_t        width = 0, input_bytes = 0, output_bytes = 0;
  DATAMUNGE_TRY(dtype_width(dtype, &width));
  DATAMUNGE_TRY(span(width, input_shape, 4, &input_bytes));
  DATAMUNGE_TRY(span(width, output_shape, 4, &output_bytes));
  DATAMUNGE_TRY(require_size(input, input_bytes));
  DATAMUNGE_TRY(require_size(out, output_bytes));
  const uint64_t count     = output_bytes / width;
  const MaxPool parameters = {count, g.h, g.w, g.c, g.kh, g.kw, g.oh, g.ow, g.sh, g.sw, g.pt, g.pl};
  const datamunge_compute_Buffer buffers[] = {input, out};
  return launch(kernels, MAX_POOL, dtype, buffers, 2, &parameters, sizeof(parameters), count);
}
