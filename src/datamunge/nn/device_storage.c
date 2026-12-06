/** @file device_storage.c
 *  @brief Native CUDA/Vulkan tensor packing, scalar fills and padded allocation. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/device_storage.h>
#include <datamunge/nn/memory.h>
#include <stdbool.h>
#include <string.h>

#include "device_storage_impl.h"
#include "storage_shader.h"

/** @brief Push constants and CUDA by-value launch arguments. */
typedef struct StorageParameters {
  uint32_t bytes;    /**< Logical output bytes. */
  uint32_t width;    /**< Bytes per element. */
  uint32_t rank;     /**< Number of dimensions in the layout buffer. */
  uint32_t base;     /**< Source element offset. */
  uint32_t mode;     /**< Zero for packing or one for scalar fill. */
  uint32_t low;      /**< First four little-endian pattern bytes. */
  uint32_t high;     /**< Remaining four bytes of an eight-byte pattern. */
  uint32_t reserved; /**< ABI padding. */
} StorageParameters;

_Static_assert(sizeof(StorageParameters) == 32, "storage kernel argument layout");

/** @brief CUDA Driver PTX equivalent of the generated Vulkan packing and fill shader. */
static const char storage_ptx[] =
    ".version 6.0\n"
    ".target sm_50\n"
    ".address_size 64\n"
    ".visible .entry main(.param .u64 input,.param .u64 output,.param .u64 layout,.param .align 4 .b8 args[32]) {\n"
    ".reg .pred p<4>;\n"
    ".reg .b32 r<36>;\n"
    ".reg .b64 d<8>;\n"
    "ld.param.u64 d0,[input];ld.param.u64 d1,[output];ld.param.u64 d2,[layout];\n"
    "ld.param.u32 r0,[args];ld.param.u32 r1,[args+4];ld.param.u32 r2,[args+8];\n"
    "ld.param.u32 r3,[args+12];ld.param.u32 r4,[args+16];ld.param.u32 r5,[args+20];ld.param.u32 r6,[args+24];\n"
    "mov.u32 r24,%ctaid.y;mov.u32 r25,%nctaid.x;mov.u32 r26,%ctaid.x;\n"
    "mad.lo.u32 r24,r24,r25,r26;mov.u32 r25,%ntid.x;mov.u32 r26,%tid.x;\n"
    "mad.lo.u32 r7,r24,r25,r26;add.u32 r20,r0,3;shr.u32 r20,r20,2;\n"
    "setp.ge.u32 p0,r7,r20;@p0 bra done;\n"
    "shl.b32 r8,r7,2;mov.u32 r9,0;mov.u32 r11,0;\n"
    "byte_loop:\n"
    "add.u32 r10,r8,r9;setp.ge.u32 p0,r10,r0;@p0 bra store;\n"
    "rem.u32 r13,r10,r1;setp.eq.u32 p1,r4,1;@p1 bra fill;\n"
    "div.u32 r14,r10,r1;mov.u32 r15,r2;mov.u32 r19,r3;\n"
    "dimension_loop:\n"
    "setp.eq.u32 p0,r15,0;@p0 bra load;\n"
    "sub.u32 r15,r15,1;mul.wide.u32 d3,r15,8;add.u64 d3,d2,d3;\n"
    "ld.global.u32 r16,[d3];ld.global.u32 r17,[d3+4];\n"
    "rem.u32 r18,r14,r16;div.u32 r14,r14,r16;mad.lo.u32 r19,r18,r17,r19;bra dimension_loop;\n"
    "load:\n"
    "mad.lo.u32 r21,r19,r1,r13;cvt.u64.u32 d3,r21;add.u64 d3,d0,d3;\n"
    "ld.global.u8 r12,[d3];bra combine;\n"
    "fill:\n"
    "setp.lt.u32 p2,r13,4;selp.u32 r12,r5,r6,p2;and.b32 r22,r13,3;shl.b32 r22,r22,3;\n"
    "shr.u32 r12,r12,r22;and.b32 r12,r12,255;\n"
    "combine:\n"
    "shl.b32 r23,r9,3;shl.b32 r12,r12,r23;or.b32 r11,r11,r12;\n"
    "add.u32 r9,r9,1;setp.lt.u32 p0,r9,4;@p0 bra byte_loop;\n"
    "store:\n"
    "mul.wide.u32 d4,r7,4;add.u64 d4,d1,d4;st.global.u32 [d4],r11;\n"
    "done: ret;\n"
    "}";

datamunge_status datamunge_nn_storage_allocate(
    datamunge_compute_Context* context, size_t bytes, datamunge_compute_Buffer* out) {
  if (!context || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor storage: missing context or result");
  if (datamunge_compute_Context_device(context).backend != DATAMUNGE_COMPUTE_CPU) {
    if (bytes > UINT32_MAX - 3)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GPU tensor exceeds portable storage address range");
    bytes = (bytes + 3) & ~(size_t)3;
  }
  return datamunge_compute_allocate(context, bytes, out);
}

void datamunge_nn_storage_owner_charge(int64_t bytes, datamunge_nn_StorageOwner* out) {
  out->bytes = bytes;
  out->charged = true;
  datamunge_nn_note_storage_alloc(bytes);
}

void datamunge_nn_storage_owner_take(
    datamunge_compute_Buffer buffer, int64_t bytes, datamunge_nn_StorageOwner* out) {
  out->buffer = buffer;
  datamunge_nn_storage_owner_charge(bytes, out);
}

void datamunge_nn_storage_owner_release(datamunge_nn_StorageOwner* owner) {
  if (!owner->charged)
    return;
  datamunge_nn_note_storage_free(owner->bytes);
  owner->bytes = 0;
  owner->charged = false;
  if (owner->buffer.allocation) {
    datamunge_compute_Buffer_release(&owner->buffer);
  }
}

datamunge_status datamunge_nn_storage_transfer(
    datamunge_compute_Context* source_context, datamunge_compute_Buffer source, size_t offset,
    datamunge_compute_Context* target_context, datamunge_compute_Buffer target, size_t bytes) {
  if (!source_context || !target_context)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor transfer: missing context");
  if (bytes > target.size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tensor transfer: destination bounds");
  datamunge_compute_Buffer slice = {0};
  DATAMUNGE_TRY(datamunge_compute_Buffer_slice(source, offset, bytes, &slice));
  const bool source_cpu = datamunge_compute_Context_device(source_context).backend == DATAMUNGE_COMPUTE_CPU;
  const bool target_cpu = datamunge_compute_Context_device(target_context).backend == DATAMUNGE_COMPUTE_CPU;
  uint8_t* host = NULL;
  if (source_cpu) {
    DATAMUNGE_TRY(datamunge_compute_Buffer_host_data(slice, &host));
    return datamunge_compute_upload(target_context, target, host, bytes);
  }
  if (target_cpu) {
    DATAMUNGE_TRY(datamunge_compute_Buffer_host_data(target, &host));
    return datamunge_compute_download(source_context, host, slice, bytes);
  }
  if (bytes) {
    host = datamunge_alloc(bytes);
    if (!host)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "tensor transfer: host workspace");
  }
  datamunge_status status = datamunge_compute_download(source_context, host, slice, bytes);
  if (status == DATAMUNGE_OK)
    status = datamunge_compute_upload(target_context, target, host, bytes);
  datamunge_free(host);
  return status;
}

datamunge_status datamunge_nn_storage_program(
    datamunge_compute_Context* context, datamunge_compute_Program** out) {
  if (!context || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor storage: missing context or program result");
  const datamunge_compute_KernelSource source = {
      .entry = "main",
      .entry_size = 4,
      .spirv = storage_spirv,
      .spirv_words = sizeof storage_spirv / sizeof storage_spirv[0],
      .ptx = storage_ptx,
      .ptx_size = sizeof storage_ptx - 1,
      .buffers = 3,
      .parameter_bytes = sizeof(StorageParameters),
      .local_size = {64, 1, 1},
  };
  return datamunge_compute_program(context, &source, out);
}

/** @brief Check the shader word-write extent and supported element widths. */
static datamunge_status check_output(datamunge_compute_Buffer output, size_t bytes, size_t width) {
  if (width != 1 && width != 4 && width != 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor storage: unsupported element width");
  if (bytes % width || bytes > UINT32_MAX - 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tensor storage: invalid logical byte count");
  if (((bytes + 3) & ~(size_t)3) > output.size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tensor storage: destination requires word padding");
  return DATAMUNGE_OK;
}

/** @brief Submit a two-dimensional grid with up to 65535 workgroups per axis. */
static datamunge_status launch(
    datamunge_compute_Context* context, const datamunge_compute_Program* program,
    datamunge_compute_Buffer input, datamunge_compute_Buffer output, datamunge_compute_Buffer layout,
    const StorageParameters* args) {
  const uint32_t words = (args->bytes + 3) / 4;
  const uint32_t groups = (words + 63) / 64;
  const uint32_t x = groups < 65535 ? groups : 65535;
  const uint32_t grid[3] = {x, (groups + x - 1) / x, 1};
  const datamunge_compute_Buffer buffers[3] = {input, output, layout};
  return datamunge_compute_dispatch(context, program, buffers, 3, args, sizeof *args, grid);
}

/** @brief Validate every address the shader can reach before the device sees the layout. */
static datamunge_status pack_metadata(
    uint32_t* metadata, size_t rank, const int64_t* shape, const int64_t* strides,
    uint64_t expected, uint64_t capacity, int64_t offset) {
  if (offset < 0 || (uint64_t)offset >= capacity)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tensor storage: source offset out of range");
  uint64_t before = (uint64_t)offset, after = capacity - 1 - before;
  uint64_t elements = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] <= 0 || (uint64_t)shape[i] > expected / elements)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tensor storage: shape does not match logical byte count");
    const uint64_t dimension = (uint64_t)shape[i];
    const int64_t stride = strides[i];
    const uint64_t step = stride < 0 ? 0 - (uint64_t)stride : (uint64_t)stride;
    uint64_t* remaining = stride < 0 ? &before : &after;
    if (dimension > 1 && step > *remaining / (dimension - 1))
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tensor storage: source layout out of range");
    *remaining -= step * (dimension - 1);
    elements *= dimension;
    metadata[2 * i] = (uint32_t)dimension;
    metadata[2 * i + 1] = (uint32_t)stride;
  }
  if (elements != expected)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tensor storage: shape does not match logical byte count");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_storage_pack(
    datamunge_compute_Context* context, const datamunge_compute_Program* program,
    datamunge_compute_Buffer input, datamunge_compute_Buffer output, size_t bytes,
    size_t width, size_t rank, const int64_t* shape, const int64_t* strides, int64_t offset) {
  DATAMUNGE_TRY(check_output(output, bytes, width));
  if (!bytes)
    return DATAMUNGE_OK;
  if (!context || !program || !input.allocation || !output.allocation || (rank && (!shape || !strides)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor storage: missing pack arguments");
  if (rank > UINT32_MAX / (2 * sizeof(uint32_t)) || input.size > UINT32_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tensor storage: source or metadata exceeds portable extent");
  if (input.size % 4)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tensor storage: source requires word padding");
  if (input.allocation == output.allocation) {
    const size_t padded = (bytes + 3) & ~(size_t)3;
    const bool overlap = output.offset >= input.offset ? output.offset - input.offset < input.size
                                                       : input.offset - output.offset < padded;
    if (overlap)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor storage: source and destination overlap");
  }

  uint32_t local[32];
  const size_t metadata_bytes = rank * 2 * sizeof(uint32_t);
  uint32_t* metadata = metadata_bytes <= sizeof local ? local : datamunge_alloc(metadata_bytes);
  if (!metadata)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tensor storage: layout allocation");
  datamunge_compute_Buffer layout = {0};
  datamunge_status status = pack_metadata(metadata, rank, shape, strides, bytes / width, input.size / width, offset);
  if (status == DATAMUNGE_OK)
    status = datamunge_compute_allocate(context, metadata_bytes ? metadata_bytes : 4, &layout);
  if (status == DATAMUNGE_OK)
    status = datamunge_compute_upload(context, layout, metadata, metadata_bytes);
  if (status == DATAMUNGE_OK) {
    const StorageParameters args = {(uint32_t)bytes, (uint32_t)width, (uint32_t)rank, (uint32_t)offset, 0, 0, 0, 0};
    status = launch(context, program, input, output, layout, &args);
  }
  datamunge_compute_Buffer_release(&layout);
  if (metadata != local)
    datamunge_free(metadata);
  return status;
}

datamunge_status datamunge_nn_storage_fill(
    datamunge_compute_Context* context, const datamunge_compute_Program* program,
    datamunge_compute_Buffer output, size_t bytes, const void* pattern, size_t width) {
  const uint16_t endian = 1;
  if (*(const unsigned char*)&endian != 1)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "native tensor storage requires a little-endian GPU host");
  DATAMUNGE_TRY(check_output(output, bytes, width));
  if (!bytes)
    return DATAMUNGE_OK;
  if (!context || !program || !pattern || !output.allocation)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor storage: missing fill arguments");
  StorageParameters args = {(uint32_t)bytes, (uint32_t)width, 0, 0, 1, 0, 0, 0};
  memcpy(&args.low, pattern, width < 4 ? width : 4);
  if (width == 8)
    memcpy(&args.high, (const unsigned char*)pattern + 4, 4);
  return launch(context, program, output, output, output, &args);
}
