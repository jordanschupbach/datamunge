/** @file chunked_attention.c
 *  @brief Native CUDA attention transfers, launch geometry and result downloads. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/chunked_attention.h>
#include <datamunge/nn/detail/chunked_attention_ptx.h>
#include <datamunge/nn/host_storage.h>

#include <stdbool.h>
#include <string.h>

/** @brief CUDA device allocations used by one attention operation. */
typedef enum Buffer {
  QUERY,      /**< Input queries. */
  KEY,        /**< Input keys. */
  VALUE,      /**< Input values. */
  UPSTREAM,   /**< Input output adjoint. */
  OUTPUT,     /**< Weighted value sums. */
  MAXIMUM,    /**< Per-query running maximum. */
  NORMALIZER, /**< Per-query online normalization factor. */
  CORRECTION, /**< Per-query backward correction. */
  DQ,         /**< Gradient of query elements. */
  DK,         /**< Gradient of key elements. */
  DV,         /**< Gradient of value elements. */
  BUFFER_COUNT /**< Number of owned device buffers. */
} Buffer;

/** @brief CUDA block width and one-dimensional grid width. */
typedef struct Launch {
  uint32_t block; /**< Threads per block. */
  uint32_t grid;  /**< Number of blocks across all tiles. */
} Launch;

/** @brief Determine whether a nonempty host input fits the indexing used by the kernels. */
static bool valid_input(datamunge_cmat_f64 matrix) {
  return matrix.data && matrix.rows && matrix.cols && matrix.rows <= UINT32_MAX / matrix.cols &&
         matrix.rows <= SIZE_MAX / sizeof(double) / matrix.cols;
}

/** @brief Test whether a matrix's logical row-major data is already contiguous. */
static bool packed(size_t rows, size_t cols, ptrdiff_t row_stride, ptrdiff_t col_stride) {
  return (rows == 1 || (cols <= PTRDIFF_MAX && row_stride == (ptrdiff_t)cols)) &&
         (cols == 1 || col_stride == 1);
}

/** @brief Confirm a writable output has the required dimensions and packed layout. */
static bool valid_output(datamunge_mat_f64 output, datamunge_cmat_f64 shape) {
  return output.data && output.rows == shape.rows && output.cols == shape.cols &&
         packed(output.rows, output.cols, output.row_stride, output.col_stride);
}

/** @brief Accumulate one axis's positive or negative reach without signed overflow. */
static bool add_reach(size_t steps, ptrdiff_t stride, size_t* before, size_t* after) {
  if (!steps) return true;
  const size_t magnitude = stride < 0 ? (size_t)(-(stride + 1)) + 1 : (size_t)stride;
  size_t* distance = stride < 0 ? before : after;
  if (magnitude > ((size_t)PTRDIFF_MAX - *distance) / steps) return false;
  *distance += magnitude * steps;
  return true;
}

/** @brief Compute the bounded source span for the shared host packer. */
static datamunge_status input_bounds(datamunge_cmat_f64 matrix, size_t* before, size_t* bytes) {
  size_t after = 0;
  *before = 0;
  if (!add_reach(matrix.rows - 1, matrix.row_stride, before, &after) ||
      !add_reach(matrix.cols - 1, matrix.col_stride, before, &after) ||
      *before >= SIZE_MAX / sizeof(double) || after >= SIZE_MAX / sizeof(double) - *before)
    return datamunge_error(DATAMUNGE_OVERFLOW, "cuda_chunked_attention: input strides overflow");
  *bytes = (*before + after + 1) * sizeof(double);
  return DATAMUNGE_OK;
}

/** @brief Calculate block and grid sizes, including a partial last tile. */
static datamunge_status launch_geometry(uint32_t rows, uint32_t tile, Launch* out) {
  if (tile > rows) tile = rows;
  const uint32_t block = tile < 128 ? tile : 128;
  const uint32_t blocks_per_tile = 1 + (tile - 1) / block;
  const uint32_t tiles = 1 + (rows - 1) / tile;
  if (tiles > INT32_MAX / blocks_per_tile)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cuda_chunked_attention: tile grid exceeds the CUDA launch limit");
  *out = (Launch){block, tiles * blocks_per_tile};
  return DATAMUNGE_OK;
}

/** @brief Stage a host input in row-major order and upload it to the owning CUDA context. */
static datamunge_status upload(datamunge_compute_Context* context, datamunge_cmat_f64 matrix,
                                datamunge_compute_Buffer* buffer) {
  const size_t bytes = matrix.rows * matrix.cols * sizeof(double);
  DATAMUNGE_TRY(datamunge_compute_allocate(context, bytes, buffer));
  if (packed(matrix.rows, matrix.cols, matrix.row_stride, matrix.col_stride))
    return datamunge_compute_upload(context, *buffer, matrix.data, bytes);

  size_t before = 0, source_bytes = 0;
  DATAMUNGE_TRY(input_bounds(matrix, &before, &source_bytes));
  double* values = datamunge_alloc(bytes);
  if (!values) return datamunge_error(DATAMUNGE_NO_MEMORY, "packing CUDA attention input");
  const int64_t shape[] = {(int64_t)matrix.rows, (int64_t)matrix.cols};
  const int64_t strides[] = {(int64_t)matrix.row_stride, (int64_t)matrix.col_stride};
  const datamunge_nn_HostLayout layout = {source_bytes, strides, (int64_t)before};
  datamunge_status status = datamunge_nn_host_pack(
      matrix.data - (ptrdiff_t)before, layout, values, bytes, sizeof(double), shape, 2);
  if (status == DATAMUNGE_OK) status = datamunge_compute_upload(context, *buffer, values, bytes);
  datamunge_free(values);
  return status;
}

/** @brief Compile and dispatch one entry, releasing the program on every exit path. */
static datamunge_status launch(datamunge_compute_Context* context, const char* entry, Launch geometry,
                                const datamunge_compute_Buffer* buffers, uint32_t count, const uint32_t args[6]) {
  const uint32_t bytes = 6 * sizeof(args[0]);
  const datamunge_compute_KernelSource source = {
      .entry = entry, .entry_size = strlen(entry),
      .ptx = datamunge_nn_chunked_attention_ptx, .ptx_size = sizeof(datamunge_nn_chunked_attention_ptx) - 1,
      .buffers = count, .parameter_bytes = bytes, .local_size = {geometry.block, 1, 1}};
  datamunge_compute_Program* program = NULL;
  DATAMUNGE_TRY(datamunge_compute_program(context, &source, &program));
  const uint32_t grid[] = {geometry.grid, 1, 1};
  const datamunge_status status = datamunge_compute_dispatch(context, program, buffers, count, args, bytes, grid);
  datamunge_compute_Program_release(program);
  return status;
}

/** @brief Allocate intermediates and submit the original forward and two adjoint passes. */
static datamunge_status run(datamunge_compute_Context* context, const datamunge_cmat_f64 inputs[4],
                            const uint32_t args[6], Launch query, Launch key,
                            datamunge_compute_Buffer buffers[BUFFER_COUNT]) {
  for (size_t i = QUERY; i <= UPSTREAM; ++i) DATAMUNGE_TRY(upload(context, inputs[i], &buffers[i]));
  const size_t stats = (size_t)args[0] * sizeof(double);
  const size_t sizes[] = {buffers[UPSTREAM].size, stats, stats, stats,
                          buffers[QUERY].size, buffers[KEY].size, buffers[VALUE].size};
  for (size_t i = OUTPUT; i < BUFFER_COUNT; ++i)
    DATAMUNGE_TRY(datamunge_compute_allocate(context, sizes[i - OUTPUT], &buffers[i]));

  const datamunge_compute_Buffer forward[] = {
      buffers[QUERY], buffers[KEY], buffers[VALUE], buffers[OUTPUT], buffers[MAXIMUM], buffers[NORMALIZER]};
  DATAMUNGE_TRY(launch(context, "chunked_forward", query, forward, sizeof(forward) / sizeof(forward[0]), args));
  const datamunge_compute_Buffer query_gradient[] = {
      buffers[QUERY], buffers[KEY], buffers[VALUE], buffers[UPSTREAM], buffers[OUTPUT], buffers[MAXIMUM],
      buffers[NORMALIZER], buffers[DQ], buffers[CORRECTION]};
  DATAMUNGE_TRY(launch(context, "chunked_query_gradient", query,
      query_gradient, sizeof(query_gradient) / sizeof(query_gradient[0]), args));
  const datamunge_compute_Buffer key_value_gradient[] = {
      buffers[QUERY], buffers[KEY], buffers[VALUE], buffers[UPSTREAM], buffers[MAXIMUM],
      buffers[NORMALIZER], buffers[CORRECTION], buffers[DK], buffers[DV]};
  return launch(context, "chunked_key_value_gradient", key,
      key_value_gradient, sizeof(key_value_gradient) / sizeof(key_value_gradient[0]), args);
}

datamunge_status datamunge_nn_cuda_chunked_attention(
    datamunge_compute_Context* context, datamunge_cmat_f64 q, datamunge_cmat_f64 k,
    datamunge_cmat_f64 v, datamunge_cmat_f64 upstream, uint32_t query_tile, uint32_t key_tile,
    datamunge_nn_ChunkedAttentionResult result) {
  if (!context || datamunge_compute_Context_device(context).backend != DATAMUNGE_COMPUTE_CUDA ||
      !query_tile || !key_tile || !valid_input(q) || !valid_input(k) || !valid_input(v) ||
      !valid_input(upstream) || q.cols != k.cols || k.rows != v.rows ||
      upstream.rows != q.rows || upstream.cols != v.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "cuda_chunked_attention: expected CUDA and compatible nonempty CPU Float64 matrices");
  if (!valid_output(result.output, upstream) || !valid_output(result.dq, q) ||
      !valid_output(result.dk, k) || !valid_output(result.dv, v))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cuda_chunked_attention: invalid packed result views");
  const uint32_t args[] = {(uint32_t)q.rows, (uint32_t)k.rows, (uint32_t)q.cols,
                           (uint32_t)v.cols, query_tile, key_tile};
  Launch query = {0}, key = {0};
  DATAMUNGE_TRY(launch_geometry(args[0], query_tile, &query));
  DATAMUNGE_TRY(launch_geometry(args[1], key_tile, &key));

  const datamunge_cmat_f64 inputs[] = {q, k, v, upstream};
  datamunge_compute_Buffer buffers[BUFFER_COUNT] = {{0}};
  datamunge_status status = run(context, inputs, args, query, key, buffers);
  double* targets[] = {result.output.data, result.dq.data, result.dk.data, result.dv.data};
  const Buffer outputs[] = {OUTPUT, DQ, DK, DV};
  for (size_t i = 0; status == DATAMUNGE_OK && i < sizeof(outputs) / sizeof(outputs[0]); ++i) {
    const datamunge_compute_Buffer buffer = buffers[outputs[i]];
    status = datamunge_compute_download(context, targets[i], buffer, buffer.size);
  }
  for (size_t i = 0; i < BUFFER_COUNT; ++i) datamunge_compute_Buffer_release(&buffers[i]);
  return status;
}
