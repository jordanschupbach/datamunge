/** @file cuda_half_matmul.c
 *  @brief Pack host Float32 operands on CUDA and return an IEEE binary16-rounded product. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/cuda_half_matmul.h>
#include <stdbool.h>

/** @brief CUDA block width for both flat-index kernels. */
enum { BLOCK_SIZE = 128 /**< Number of threads in one CUDA block. */ };

/** @brief Convert one Float32 element per thread to packed IEEE binary16. */
static const char pack_ptx[] =
    "\n"
    ".version 6.4\n"
    ".target sm_53\n"
    ".address_size 64\n"
    ".visible .entry pack_half(\n"
    "  .param .u64 source,\n"
    "  .param .u64 destination,\n"
    "  .param .align 4 .b8 count[4]\n"
    ") {\n"
    "  .reg .pred %outside;\n"
    "  .reg .u32 %i, %block, %lane, %width, %n;\n"
    "  .reg .u64 %in, %out, %offset, %address;\n"
    "  .reg .f32 %value;\n"
    "  .reg .b16 %half;\n"
    "  mov.u32 %block, %ctaid.x;\n"
    "  mov.u32 %lane, %tid.x;\n"
    "  mov.u32 %width, %ntid.x;\n"
    "  mad.lo.u32 %i, %block, %width, %lane;\n"
    "  ld.param.u32 %n, [count];\n"
    "  setp.ge.u32 %outside, %i, %n;\n"
    "  @%outside bra DONE;\n"
    "  ld.param.u64 %in, [source];\n"
    "  ld.param.u64 %out, [destination];\n"
    "  mul.wide.u32 %offset, %i, 4;\n"
    "  add.u64 %address, %in, %offset;\n"
    "  ld.global.f32 %value, [%address];\n"
    "  cvt.rn.f16.f32 %half, %value;\n"
    "  mul.wide.u32 %offset, %i, 2;\n"
    "  add.u64 %address, %out, %offset;\n"
    "  st.global.b16 [%address], %half;\n"
    "DONE:\n"
    "  ret;\n"
    "}\n";

/** @brief One dot product per thread with Float32 FMA and binary16 rounding. */
static const char product_ptx[] =
    "\n"
    ".version 6.4\n"
    ".target sm_53\n"
    ".address_size 64\n"
    ".visible .entry half_product(\n"
    "  .param .u64 a,\n"
    "  .param .u64 b,\n"
    "  .param .u64 c,\n"
    "  .param .align 4 .b8 dims[16]\n"
    ") {\n"
    "  .reg .pred %outside, %transposed, %done;\n"
    "  .reg .u32 %i, %block, %lane, %width, %m, %n, %k, %transpose;\n"
    "  .reg .u32 %total, %row, %col, %step, %ai, %bi, %alt;\n"
    "  .reg .u64 %ap, %bp, %cp, %offset, %address;\n"
    "  .reg .b16 %av, %bv, %half;\n"
    "  .reg .f32 %x, %y, %acc, %rounded;\n"
    "  mov.u32 %block, %ctaid.x;\n"
    "  mov.u32 %lane, %tid.x;\n"
    "  mov.u32 %width, %ntid.x;\n"
    "  mad.lo.u32 %i, %block, %width, %lane;\n"
    "  ld.param.u32 %m, [dims];\n"
    "  ld.param.u32 %n, [dims+4];\n"
    "  ld.param.u32 %k, [dims+8];\n"
    "  ld.param.u32 %transpose, [dims+12];\n"
    "  mul.lo.u32 %total, %m, %n;\n"
    "  setp.ge.u32 %outside, %i, %total;\n"
    "  @%outside bra DONE;\n"
    "  ld.param.u64 %ap, [a];\n"
    "  ld.param.u64 %bp, [b];\n"
    "  ld.param.u64 %cp, [c];\n"
    "  div.u32 %row, %i, %n;\n"
    "  rem.u32 %col, %i, %n;\n"
    "  setp.ne.u32 %transposed, %transpose, 0;\n"
    "  mov.u32 %step, 0;\n"
    "  mov.f32 %acc, 0f00000000;\n"
    "LOOP:\n"
    "  mad.lo.u32 %ai, %row, %k, %step;\n"
    "  mad.lo.u32 %alt, %step, %m, %row;\n"
    "  selp.u32 %ai, %alt, %ai, %transposed;\n"
    "  mad.lo.u32 %bi, %step, %n, %col;\n"
    "  mul.wide.u32 %offset, %ai, 2;\n"
    "  add.u64 %address, %ap, %offset;\n"
    "  ld.global.b16 %av, [%address];\n"
    "  mul.wide.u32 %offset, %bi, 2;\n"
    "  add.u64 %address, %bp, %offset;\n"
    "  ld.global.b16 %bv, [%address];\n"
    "  cvt.f32.f16 %x, %av;\n"
    "  cvt.f32.f16 %y, %bv;\n"
    "  fma.rn.f32 %acc, %x, %y, %acc;\n"
    "  add.u32 %step, %step, 1;\n"
    "  setp.ge.u32 %done, %step, %k;\n"
    "  @!%done bra LOOP;\n"
    "  cvt.rn.f16.f32 %half, %acc;\n"
    "  cvt.f32.f16 %rounded, %half;\n"
    "  mul.wide.u32 %offset, %i, 4;\n"
    "  add.u64 %address, %cp, %offset;\n"
    "  st.global.f32 [%address], %rounded;\n"
    "DONE:\n"
    "  ret;\n"
    "}\n";

/** @brief Retained immutable CUDA execution state. */
struct datamunge_nn_CudaHalfMatmul {
  datamunge_compute_Context* context; /**< Owner of allocations and launches. */
  datamunge_compute_Program* pack;    /**< Float32 to binary16 conversion. */
  datamunge_compute_Program* product; /**< Binary16 matrix product returning rounded Float32. */
};

datamunge_status datamunge_nn_CudaHalfMatmul_create(
    datamunge_compute_Context*    context,
    datamunge_nn_CudaHalfMatmul** out) {
  if (!context || datamunge_compute_Context_device(context).backend != DATAMUNGE_COMPUTE_CUDA)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: a CUDA context is required");
  if (!out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: missing handle destination");
  datamunge_nn_CudaHalfMatmul* handle = datamunge_calloc(1, sizeof(*handle));
  if (!handle)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "CudaHalfMatmul: allocating CUDA programs");
  datamunge_compute_Context_retain(context);
  handle->context                           = context;
  const datamunge_compute_KernelSource pack = {
      .entry           = "pack_half",
      .entry_size      = sizeof("pack_half") - 1,
      .ptx             = pack_ptx,
      .ptx_size        = sizeof(pack_ptx) - 1,
      .buffers         = 2,
      .parameter_bytes = sizeof(uint32_t),
      .local_size      = {BLOCK_SIZE, 1, 1}};
  const datamunge_compute_KernelSource product = {
      .entry           = "half_product",
      .entry_size      = sizeof("half_product") - 1,
      .ptx             = product_ptx,
      .ptx_size        = sizeof(product_ptx) - 1,
      .buffers         = 3,
      .parameter_bytes = 4 * sizeof(uint32_t),
      .local_size      = {BLOCK_SIZE, 1, 1}};
  datamunge_status status = datamunge_compute_program(context, &pack, &handle->pack);
  if (status == DATAMUNGE_OK)
    status = datamunge_compute_program(context, &product, &handle->product);
  if (status != DATAMUNGE_OK) {
    datamunge_nn_CudaHalfMatmul_free(handle);
    return status;
  }
  *out = handle;
  return DATAMUNGE_OK;
}

void datamunge_nn_CudaHalfMatmul_free(datamunge_nn_CudaHalfMatmul* product) {
  if (!product)
    return;
  datamunge_compute_Program_release(product->product);
  datamunge_compute_Program_release(product->pack);
  datamunge_compute_Context_release(product->context);
  datamunge_free(product);
}

datamunge_status datamunge_nn_cuda_half_matmul_shape(
    size_t  a_rows,
    size_t  a_cols,
    size_t  b_rows,
    size_t  b_cols,
    int     transpose_a,
    size_t* rows,
    size_t* cols) {
  if (!a_rows || !a_cols || !b_rows || !b_cols || a_rows > UINT32_MAX / a_cols ||
      b_rows > UINT32_MAX / b_cols || (transpose_a ? a_rows : a_cols) != b_rows)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: expected compatible CPU Float32 matrices");
  const size_t result_rows = transpose_a ? a_cols : a_rows;
  if (result_rows > UINT32_MAX / b_cols)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: output exceeds CUDA flat indexing range");
  if (!rows || !cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: missing result dimensions");
  *rows = result_rows;
  *cols = b_cols;
  return DATAMUNGE_OK;
}

/** @brief Check packed row-major layout, ignoring strides on singleton axes. */
static bool packed(size_t rows, size_t cols, ptrdiff_t row_stride, ptrdiff_t col_stride) {
  return (rows == 1 || (row_stride >= 0 && (size_t)row_stride == cols)) &&
         (cols == 1 || col_stride == 1);
}

/** @brief Submit one thread per element, including a partial final block. */
static datamunge_status dispatch(
    datamunge_compute_Context*       context,
    const datamunge_compute_Program* program,
    const datamunge_compute_Buffer*  buffers,
    size_t                           num_buffers,
    const uint32_t*                  parameters,
    size_t                           parameter_bytes,
    uint32_t                         count) {
  const uint32_t groups[] = {1 + (count - 1) / BLOCK_SIZE, 1, 1};
  return datamunge_compute_dispatch(
      context, program, buffers, num_buffers, parameters, parameter_bytes, groups);
}

/** @brief Upload and convert one packed host operand. The caller owns the binary16 buffer. */
static datamunge_status pack_half(
    const datamunge_nn_CudaHalfMatmul* product,
    datamunge_cmat_f32                 matrix,
    datamunge_compute_Buffer*          packed_buffer) {
  const uint32_t           count  = (uint32_t)(matrix.rows * matrix.cols);
  const size_t             bytes  = (size_t)count * sizeof(float);
  datamunge_compute_Buffer source = {0};
  DATAMUNGE_TRY(datamunge_compute_allocate(product->context, bytes, &source));
  datamunge_status status =
      datamunge_compute_allocate(product->context, (size_t)count * sizeof(uint16_t), packed_buffer);
  if (status == DATAMUNGE_OK)
    status = datamunge_compute_upload(product->context, source, matrix.data, bytes);
  if (status == DATAMUNGE_OK) {
    const datamunge_compute_Buffer buffers[] = {source, *packed_buffer};
    status = dispatch(product->context, product->pack, buffers, 2, &count, sizeof(count), count);
  }
  datamunge_compute_Buffer_release(&source);
  return status;
}

/** @brief Allocate a device result, run the product and download the widened binary16 values. */
static datamunge_status multiply_half(
    const datamunge_nn_CudaHalfMatmul* product,
    datamunge_compute_Buffer           a,
    datamunge_compute_Buffer           b,
    uint32_t                           inner,
    int                                transpose_a,
    datamunge_mat_f32                  out) {
  const uint32_t           count      = (uint32_t)(out.rows * out.cols);
  const size_t             bytes      = (size_t)count * sizeof(float);
  datamunge_compute_Buffer device_out = {0};
  DATAMUNGE_TRY(datamunge_compute_allocate(product->context, bytes, &device_out));
  const datamunge_compute_Buffer buffers[] = {a, b, device_out};
  const uint32_t   parameters[] = {(uint32_t)out.rows, (uint32_t)out.cols, inner, transpose_a != 0};
  datamunge_status status       = dispatch(
      product->context, product->product, buffers, 3, parameters, sizeof(parameters), count);
  if (status == DATAMUNGE_OK)
    status = datamunge_compute_download(product->context, out.data, device_out, bytes);
  datamunge_compute_Buffer_release(&device_out);
  return status;
}

datamunge_status datamunge_nn_CudaHalfMatmul_multiply(
    const datamunge_nn_CudaHalfMatmul* product,
    datamunge_cmat_f32                 a,
    datamunge_cmat_f32                 b,
    int                                transpose_a,
    datamunge_mat_f32                  out) {
  if (!product)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: missing CUDA handle");
  size_t rows = 0, cols = 0;
  DATAMUNGE_TRY(datamunge_nn_cuda_half_matmul_shape(
      a.rows, a.cols, b.rows, b.cols, transpose_a, &rows, &cols));
  if (!a.data || !b.data || !packed(a.rows, a.cols, a.row_stride, a.col_stride) ||
      !packed(b.rows, b.cols, b.row_stride, b.col_stride))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: expected packed CPU Float32 operands");
  if (!out.data || out.rows != rows || out.cols != cols ||
      !packed(rows, cols, out.row_stride, out.col_stride))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: expected packed CPU Float32 output");
  if (a.rows * a.cols > SIZE_MAX / sizeof(float) || b.rows * b.cols > SIZE_MAX / sizeof(float) ||
      rows * cols > SIZE_MAX / sizeof(float))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CudaHalfMatmul: matrix byte size exceeds size_t");

  datamunge_compute_Buffer left = {0}, right = {0};
  datamunge_status         status = pack_half(product, a, &left);
  if (status == DATAMUNGE_OK)
    status = pack_half(product, b, &right);
  if (status == DATAMUNGE_OK)
    status = multiply_half(product, left, right, (uint32_t)b.rows, transpose_a, out);
  datamunge_compute_Buffer_release(&right);
  datamunge_compute_Buffer_release(&left);
  return status;
}
