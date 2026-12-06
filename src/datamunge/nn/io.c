/** @file io.c
 *  @brief NumPy NPY encoding and NPZ archive processing. */
#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <datamunge/image/zlib_codec.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/array_io.h>
#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>

#include "dtype_impl.h"
#include "host_storage_impl.h"
#include "io_impl.h"
#include "shape_impl.h"

static const uint8_t magic[] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
static const char header_start[] = "{'descr': '";
static const char header_shape[] = "', 'fortran_order': False, 'shape': (";
static const char header_end[] = "), }";
static const char* const descriptions[] = {"|b1", "<i4", "<i8", "<f4", "<f8"};

/** @brief Read or write little-endian unsigned fields after verifying their range. */
static uint16_t get16(const uint8_t* p) {
  return (uint16_t)(p[0] | (uint16_t)p[1] << 8);
}
static uint32_t get32(const uint8_t* p) {
  return get16(p) | (uint32_t)get16(p + 2) << 16;
}
static uint64_t get64(const uint8_t* p) {
  return get32(p) | (uint64_t)get32(p + 4) << 32;
}
static void put16(uint8_t* p, uint16_t value) {
  p[0] = (uint8_t)value;
  p[1] = (uint8_t)(value >> 8);
}
static void put32(uint8_t* p, uint32_t value) {
  put16(p, (uint16_t)value);
  put16(p + 2, (uint16_t)(value >> 16));
}

/** @brief Check that a byte interval is contained in the document without wrapping. */
static bool has_bytes(size_t total, uint64_t offset, uint64_t count) {
  return offset <= total && count <= total - offset;
}

/** @brief Whether native element representations use little-endian byte order. */
static bool little_endian(void) {
  const uint16_t one = 1;
  return *(const unsigned char*)&one == 1;
}

/** @brief Reverse four bytes, with a portable path for other C17 compilers. */
static inline uint32_t reversed32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_bswap32(x);
#else
  return (x << 24) | ((x & UINT32_C(0xff00)) << 8) |
         ((x >> 8) & UINT32_C(0xff00)) | (x >> 24);
#endif
}

/** @brief Reverse eight bytes while preserving every representation bit. */
static inline uint64_t reversed64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_bswap64(x);
#else
  return (uint64_t)reversed32((uint32_t)x) << 32 | reversed32((uint32_t)(x >> 32));
#endif
}

/** @brief Convert elements of the supported widths, preserving all representation bits. */
static void swap_bytes(const uint8_t* input, uint8_t* output, size_t count, size_t width) {
  if (width == 8) {
    for (size_t i = 0; i < count; ++i) {
      uint64_t value;
      memcpy(&value, input + i * 8, 8);
      value = reversed64(value);
      memcpy(output + i * 8, &value, 8);
    }
  } else if (width == 4) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t value;
      memcpy(&value, input + i * 4, 4);
      value = reversed32(value);
      memcpy(output + i * 4, &value, 4);
    }
  } else if (width == 2) {
    for (size_t i = 0; i < count; ++i) {
      const uint8_t first = input[i * 2], second = input[i * 2 + 1];
      output[i * 2] = second;
      output[i * 2 + 1] = first;
    }
  } else if (input != output) {
    memcpy(output, input, count);
  }
}

datamunge_status datamunge_nn_io_pack_payload(
    const void* storage, datamunge_nn_TensorLayout layout, size_t start, bool packed,
    uint8_t* output, size_t bytes, size_t width, bool big_endian) {
  const bool swap = width > 1 && big_endian == little_endian();
  if (packed) {
    const uint8_t* input = (const uint8_t*)storage + start;
    if (swap) swap_bytes(input, output, bytes / width, width);
    else memcpy(output, input, bytes);
  } else {
    const datamunge_nn_HostLayout source = {layout.storage_bytes, layout.strides, layout.offset};
    DATAMUNGE_TRY(datamunge_nn_host_pack(storage, source, output, bytes, width, layout.shape, layout.rank));
    if (swap) swap_bytes(output, output, bytes / width, width);
  }
  return DATAMUNGE_OK;
}

/** @brief Byte length of the version-one header, payload and complete document. */
typedef struct WritePlan {
  size_t width, header, payload, size, source_start;
  bool packed;
} WritePlan;

/** @brief Obtain the number of decimal digits of a validated nonnegative dimension. */
static size_t digits(int64_t value) {
  size_t n = 1;
  while (value >= 10) {
    value /= 10;
    ++n;
  }
  return n;
}

/** @brief Validate host layout and measure the serialized document without staging the tensor. */
static datamunge_status plan_npy(const void* storage, datamunge_nn_TensorLayout layout, WritePlan* plan) {
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  if (!width)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "npy: unknown dtype");
  if (layout.rank && !layout.shape)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npy: missing shape");
  if (layout.rank > UINT16_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: header too long");
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(layout.shape, layout.rank, &count));
  size_t header = sizeof header_start - 1 + 3 + sizeof header_shape - 1 + sizeof header_end - 1 + 1;
  for (size_t i = 0; i < layout.rank; ++i)
    header += digits(layout.shape[i]) + (layout.rank == 1 ? 1 : 2 * (i + 1 < layout.rank));
  header = (10 + header + 63) / 64 * 64 - 10;
  if (header > UINT16_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: header too long");
  if ((uint64_t)count > (SIZE_MAX - 10 - header) / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "npy: output extent overflow");

  const datamunge_nn_HostLayout source = {layout.storage_bytes, layout.strides, layout.offset};
  size_t begin = 0, end = 0;
  if (count) {
    if (!storage)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npy: missing input storage");
    DATAMUNGE_TRY(datamunge_nn_view_interval(source, width, layout.shape, layout.rank, &begin, &end));
  }
  const bool packed = !layout.strides ||
      datamunge_nn_shape_is_contiguous_inline(layout.shape, layout.strides, layout.rank, false);
  const size_t payload = (size_t)count * width;
  *plan = (WritePlan){width, header, payload, 10 + header + payload, begin, packed};
  return DATAMUNGE_OK;
}

/** @brief Write a nonnegative dimension's decimal digits directly into the header. */
static size_t write_number(uint8_t* out, int64_t value) {
  const size_t n = digits(value);
  for (size_t i = n; i-- > 0;) {
    out[i] = (uint8_t)('0' + value % 10);
    value /= 10;
  }
  return n;
}

/** @brief Reverse the logical axes to pack a column-major view in one pass. */
static datamunge_status pack_fortran(
    const void* storage, datamunge_nn_TensorLayout layout, const WritePlan* plan,
    uint8_t* target, bool big_endian) {
  int64_t local[32];
  int64_t* workspace = layout.rank <= 16 ? local : datamunge_alloc(2 * layout.rank * sizeof *workspace);
  if (!workspace) return datamunge_error(DATAMUNGE_NO_MEMORY, "npy: Fortran stride workspace");
  int64_t* shape = workspace;
  int64_t* strides = shape + layout.rank;
  int64_t stride = 1;
  for (size_t i = 0; i < layout.rank; ++i) {
    const size_t axis = layout.rank - 1 - i;
    shape[i] = layout.shape[axis];
    strides[i] = layout.strides ? layout.strides[axis] : stride;
    if (!layout.strides) stride *= shape[i];
  }
  layout.shape = shape;
  layout.strides = strides;
  const bool packed = datamunge_nn_shape_is_contiguous_inline(shape, strides, layout.rank, false);
  const datamunge_status status = datamunge_nn_io_pack_payload(
      storage, layout, plan->source_start, packed, target, plan->payload, plan->width, big_endian);
  if (workspace != local) datamunge_free(workspace);
  return status;
}

/** @brief Write one planned document into its final position. */
static datamunge_status write_npy(
    const void* storage, datamunge_nn_TensorLayout layout, const WritePlan* plan, uint8_t* out,
    bool fortran_order, bool big_endian) {
  memcpy(out, magic, sizeof magic);
  out[6] = 1;
  out[7] = 0;
  put16(out + 8, (uint16_t)plan->header);
  uint8_t* header = out + 10;
  memcpy(header, header_start, sizeof header_start - 1);
  size_t at = sizeof header_start - 1;
  memcpy(header + at, descriptions[layout.dtype], 3);
  if (big_endian && plan->width > 1) header[at] = '>';
  at += 3;
  memcpy(header + at, header_shape, sizeof header_shape - 1);
  if (fortran_order) memcpy(header + at + sizeof "', 'fortran_order': " - 1, "True ", 5);
  at += sizeof header_shape - 1;
  for (size_t i = 0; i < layout.rank; ++i) {
    at += write_number(header + at, layout.shape[i]);
    if (layout.rank == 1 || i + 1 < layout.rank) header[at++] = ',';
    if (i + 1 < layout.rank) header[at++] = ' ';
  }
  memcpy(header + at, header_end, sizeof header_end - 1);
  at += sizeof header_end - 1;
  memset(header + at, ' ', plan->header - at - 1);
  header[plan->header - 1] = '\n';

  if (!plan->payload) return DATAMUNGE_OK;
  uint8_t* target = header + plan->header;
  if (fortran_order && layout.rank > 1)
    return pack_fortran(storage, layout, plan, target, big_endian);
  return datamunge_nn_io_pack_payload(
      storage, layout, plan->source_start, plan->packed, target, plan->payload, plan->width, big_endian);
}

datamunge_status datamunge_nn_encode_npy_ordered(
    const void* storage, datamunge_nn_TensorLayout layout, bool fortran_order, bool big_endian,
    datamunge_nn_BinaryBuffer buffer, void* user) {
  if (!buffer)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npy: missing output callback");
  WritePlan plan;
  DATAMUNGE_TRY(plan_npy(storage, layout, &plan));
  uint8_t* out = NULL;
  DATAMUNGE_TRY(buffer(user, plan.size, &out));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npy: missing output storage");
  return write_npy(storage, layout, &plan, out, fortran_order, big_endian);
}

datamunge_status datamunge_nn_encode_npy(
    const void* storage, datamunge_nn_TensorLayout layout, datamunge_nn_BinaryBuffer buffer, void* user) {
  return datamunge_nn_encode_npy_ordered(storage, layout, false, false, buffer, user);
}

/** @brief Read layout parsed from a bounded NPY header. */
typedef struct ReadPlan {
  int64_t* shape;
  int64_t local[8];
  size_t rank, capacity, item_size;
  char kind;
  bool big_endian, fortran;
} ReadPlan;

/** @brief Find a quoted header key, preferring the single-quoted form. */
static const char* key_position(datamunge_text header, const char* key, size_t length, char quote) {
  for (size_t i = 0; i + length + 2 <= header.size; ++i)
    if (header.data[i] == quote && header.data[i + length + 1] == quote &&
        memcmp(header.data + i + 1, key, length) == 0)
      return header.data + i + length + 2;
  return NULL;
}

/** @brief Find the first value byte after a named colon. */
static datamunge_status find_value(datamunge_text header, const char* key, const char** value) {
  const size_t length = strlen(key);
  const char* p = key_position(header, key, length, '\'');
  if (!p) p = key_position(header, key, length, '"');
  if (!p) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: missing key %s", key);
  const char* end = header.data + header.size;
  p = memchr(p, ':', (size_t)(end - p));
  if (!p) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: missing ':' after %s", key);
  for (++p; p < end && isspace((unsigned char)*p); ++p) {}
  *value = p;
  return DATAMUNGE_OK;
}

/** @brief Parse the unsigned decimal portion of an element descriptor. */
static bool descriptor_size(const char* p, const char* end, size_t* size) {
  while (p < end && isspace((unsigned char)*p)) ++p;
  const bool negative = p < end && *p == '-';
  if (p < end && (*p == '+' || *p == '-')) ++p;
  if (p == end || *p < '0' || *p > '9') return false;
  unsigned long value = 0;
  do {
    const unsigned digit = (unsigned)(*p++ - '0');
    if (value > (ULONG_MAX - digit) / 10) return false;
    value = 10 * value + digit;
  } while (p < end && *p >= '0' && *p <= '9');
  *size = (size_t)(negative ? 0UL - value : value);
  return true;
}

/** @brief Bound descriptive excerpts for error messages. */
static int excerpt(size_t length) {
  return (int)(length > 3072 ? 3072 : length);
}

/** @brief Append an axis length, expanding the shape buffer for large ranks. */
static datamunge_status add_axis(ReadPlan* plan, int64_t dim) {
  if (plan->rank == plan->capacity) {
    if (plan->capacity > SIZE_MAX / sizeof *plan->shape / 2)
      return datamunge_error(DATAMUNGE_OVERFLOW, "npy: shape extent overflow");
    const size_t capacity = plan->capacity * 2;
    int64_t* shape = plan->shape == plan->local ? datamunge_alloc(capacity * sizeof *shape) :
        datamunge_realloc(plan->shape, capacity * sizeof *shape);
    if (!shape)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "npy: shape workspace");
    if (plan->shape == plan->local)
      memcpy(shape, plan->local, plan->rank * sizeof *shape);
    plan->shape = shape;
    plan->capacity = capacity;
  }
  plan->shape[plan->rank++] = dim;
  return DATAMUNGE_OK;
}

/** @brief Parse the descriptor, order and shape in the original header language. */
static datamunge_status parse_header(datamunge_text header, ReadPlan* plan) {
  const char* limit = header.data + header.size;
  const char* p = limit;
  DATAMUNGE_TRY(find_value(header, "descr", &p));
  if (p == limit || (*p != '\'' && *p != '"'))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: descr is not a string");
  const char quote = *p++;
  const char* end = memchr(p, quote, (size_t)(limit - p));
  if (!end)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: unterminated descr");
  if (end - p < 3)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: unsupported descr '%.*s'",
                           excerpt((size_t)(end - p)), p);
  const char order = p[0];
  if (order != '<' && order != '|' && order != '>' && order != '=')
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: unsupported byte order in '%.*s'",
                           excerpt((size_t)(end - p)), p);
  plan->big_endian = order == '>' || (order == '=' && !little_endian());
  plan->kind = p[1];
  if (!descriptor_size(p + 2, end, &plan->item_size))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: unsupported descr '%.*s'",
                           excerpt((size_t)(end - p)), p);

  DATAMUNGE_TRY(find_value(header, "fortran_order", &p));
  if (limit - p >= 4 && memcmp(p, "True", 4) == 0)
    plan->fortran = true;
  else if (limit - p < 5 || memcmp(p, "False", 5) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: fortran_order is not True/False");

  DATAMUNGE_TRY(find_value(header, "shape", &p));
  if (p == limit || *p != '(')
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: shape is not a tuple");
  const char* inner = ++p;
  end = memchr(inner, ')', (size_t)(limit - inner));
  if (!end)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: unterminated shape");
  while (p < end) {
    while (p < end && (*p == ',' || isspace((unsigned char)*p))) ++p;
    if (p == end) break;
    if (*p < '0' || *p > '9')
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: malformed header: bad shape '(%.*s)'",
                             excerpt((size_t)(end - inner)), inner);
    int64_t dim = 0;
    do {
      const int digit = *p++ - '0';
      if (dim > (INT64_MAX - digit) / 10)
        return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "stoll");
      dim = dim * 10 + digit;
    } while (p < end && *p >= '0' && *p <= '9');
    DATAMUNGE_TRY(add_axis(plan, dim));
    if (p < end && *p == 'L') ++p;
  }
  return DATAMUNGE_OK;
}

/** @brief Choose the native representation for an NPY descriptor. */
static datamunge_status target_dtype(char kind, size_t width, datamunge_nn_DType* dtype) {
  if (kind == 'f' && (width == 4 || width == 8))
    *dtype = width == 4 ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
  else if (kind == 'i' && (width == 1 || width == 2 || width == 4 || width == 8))
    *dtype = width == 8 ? DATAMUNGE_NN_INT64 : DATAMUNGE_NN_INT32;
  else if (kind == 'u' && (width == 1 || width == 2 || width == 4))
    *dtype = width == 4 ? DATAMUNGE_NN_INT64 : DATAMUNGE_NN_INT32;
  else if (kind == 'b' && width == 1)
    *dtype = DATAMUNGE_NN_BOOL;
  else
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: unsupported element type '%c%zu'", kind, width);
  return DATAMUNGE_OK;
}

/** @brief Decode numeric representations in their stored order. */
static void decode_values(const uint8_t* data, uint8_t* output, size_t count, const ReadPlan* plan, size_t width) {
  const size_t item = plan->item_size;
  if (plan->kind == 'b') {
    for (size_t i = 0; i < count; ++i) output[i] = data[i] != 0;
  } else if (item == width) {
    if (plan->big_endian == little_endian()) swap_bytes(data, output, count, width);
    else memcpy(output, data, count * width);
  } else if (width == 8) {
    for (size_t i = 0; i < count; ++i) {
      const uint8_t* p = data + i * item;
      const int64_t v = plan->big_endian ? ((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
                                            (uint32_t)p[2] << 8 | p[3]) : get32(p);
      memcpy(output + i * width, &v, width);
    }
  } else {
    const int32_t sign = item == 1 ? 128 : 32768;
    for (size_t i = 0; i < count; ++i) {
      const uint8_t* p = data + i * item;
      const int32_t u = item == 1 ? p[0] : plan->big_endian ? ((int32_t)p[0] << 8 | p[1]) : get16(p);
      const int32_t v = plan->kind == 'i' ? (u ^ sign) - sign : u;
      memcpy(output + i * width, &v, width);
    }
  }
}

/** @brief Convert stored column-major values into the callback's row-major buffer. */
static datamunge_status decode_fortran(
    const uint8_t* input, uint8_t* output, size_t count, size_t width, const ReadPlan* plan) {
  int64_t local[8];
  int64_t* strides = plan->rank <= sizeof local / sizeof *local ? local :
      datamunge_alloc(plan->rank * sizeof *strides);
  if (!strides)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "npy: Fortran stride workspace");
  int64_t stride = 1;
  for (size_t i = 0; i < plan->rank; ++i) {
    strides[i] = stride;
    stride *= plan->shape[i];
  }
  const size_t bytes = count * width;
  uint8_t* staging = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (plan->item_size != width || plan->kind == 'b' || plan->big_endian == little_endian()) {
    staging = datamunge_alloc(bytes);
    if (!staging)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "npy: Fortran decode workspace");
    else {
      decode_values(input, staging, count, plan, width);
      input = staging;
    }
  }
  if (status == DATAMUNGE_OK) {
    const datamunge_nn_HostLayout source = {bytes, strides, 0};
    status = datamunge_nn_host_pack(input, source, output, bytes, width, plan->shape, plan->rank);
  }
  datamunge_free(staging);
  if (strides != local) datamunge_free(strides);
  return status;
}

/** @brief Format the original size-mismatch error with logical dimensions. */
static datamunge_status bad_payload(size_t bytes, const ReadPlan* plan) {
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, datamunge_text_of("["));
  for (size_t i = 0; i < plan->rank; ++i)
    datamunge_text_appendf(&text, "%s%" PRId64, i ? ", " : "", plan->shape[i]);
  datamunge_text_append(&text, datamunge_text_of("]"));
  const datamunge_status status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
      "npy: data size %zu does not match shape %s of %zu-byte elements", bytes,
      text.data ? text.data : "[]", plan->item_size);
  datamunge_text_buffer_free(&text);
  return status;
}

/** @brief Validate payload extent and decode into caller-supplied tensor storage. */
static datamunge_status decode_payload(
    const uint8_t* data, size_t size, const ReadPlan* plan,
    datamunge_text name, datamunge_nn_NpyDestination destination, void* user) {
  datamunge_nn_DType dtype = DATAMUNGE_NN_BOOL;
  DATAMUNGE_TRY(target_dtype(plan->kind, plan->item_size, &dtype));
  int64_t count = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(plan->shape, plan->rank, &count));
  if ((uint64_t)count > SIZE_MAX / plan->item_size || (size_t)count * plan->item_size != size)
    return bad_payload(size, plan);
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if ((uint64_t)count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "npy: decoded payload extent overflow");
  uint8_t* output = NULL;
  DATAMUNGE_TRY(destination(user, name, plan->shape, plan->rank, dtype, (size_t)count * width, &output));
  if (!count) return DATAMUNGE_OK;
  if (!output) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npy: missing decoded storage");
  if (plan->fortran && plan->rank > 1)
    return decode_fortran(data, output, (size_t)count, width, plan);
  decode_values(data, output, (size_t)count, plan, width);
  return DATAMUNGE_OK;
}

/** @brief Decode a complete NPY document with an optional archive member name. */
static datamunge_status decode_npy(
    const uint8_t* data, size_t size, datamunge_text name, datamunge_nn_NpyDestination destination, void* user) {
  if (!data || size < 10 || memcmp(data, magic, sizeof magic) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: bad magic");
  const int major = data[6];
  if (major < 1 || major > 3)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: unsupported format version %d", major);
  const size_t start = major == 1 ? 10 : 12;
  if (size < start)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: truncated header");
  const size_t length = major == 1 ? get16(data + 8) : get32(data + 8);
  if (length > size - start)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npy: truncated header");

  ReadPlan plan = {0};
  plan.shape = plan.local;
  plan.capacity = sizeof plan.local / sizeof *plan.local;
  datamunge_status status = parse_header(datamunge_text_n((const char*)data + start, length), &plan);
  if (status == DATAMUNGE_OK)
    status = decode_payload(data + start + length, size - start - length, &plan, name, destination, user);
  if (plan.shape != plan.local) datamunge_free(plan.shape);
  return status;
}

datamunge_status datamunge_nn_decode_npy(
    const uint8_t* data, size_t size, datamunge_nn_NpyDestination destination, void* user) {
  if (!destination)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npy: missing destination callback");
  return decode_npy(data, size, datamunge_text_n(NULL, 0), destination, user);
}

/** @brief ZIP signatures and fixed record sizes for NPZ archives. */
enum {
  ZIP_LOCAL = 0x04034b50, ZIP_DIRECTORY = 0x02014b50, ZIP_END = 0x06054b50,
  ZIP64_LOCATOR = 0x07064b50, ZIP64_END = 0x06064b50,
  LOCAL_BYTES = 30, CENTRAL_BYTES = 46, END_BYTES = 22
};

/** @brief Plan stored NPZ members and bound their combined extent before allocating. */
static datamunge_status plan_npz(
    const datamunge_nn_NpyArray* arrays, size_t count, WritePlan* plans, size_t* directory, size_t* size) {
  uint64_t local = 0, central = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_NpyArray* item = arrays + i;
    if (!item->name.size || !item->name.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "save_npz: empty array name");
    if (item->name.size > UINT16_MAX - 4)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "save_npz: member name too long");
    DATAMUNGE_TRY(plan_npy(item->storage, item->layout, plans + i));
    if (plans[i].size >= UINT32_MAX || local >= UINT32_MAX)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "save_npz: archives over 4 GiB (ZIP64) are not supported");
    local += (uint64_t)LOCAL_BYTES + item->name.size + 4 + plans[i].size;
    central += CENTRAL_BYTES + item->name.size + 4;
  }
  if (local + central >= UINT32_MAX || local + central + END_BYTES > SIZE_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "save_npz: too many members or too large for a non-ZIP64 archive");
  *directory = (size_t)local;
  *size = (size_t)(local + central + END_BYTES);
  return DATAMUNGE_OK;
}

/** @brief Sizes and checksum shared by a ZIP32 member's two directory records. */
typedef struct ZipEntry {
  uint32_t offset, packed, size, crc;
} ZipEntry;

/** @brief Write the local and central records using the selected storage method. */
static void write_member_headers(
    uint8_t* local, uint8_t* central, datamunge_text name, uint16_t method, ZipEntry entry) {
  const size_t name_size = name.size + 4;
  memset(local, 0, LOCAL_BYTES);
  put32(local, ZIP_LOCAL);
  put16(local + 4, 20);
  put16(local + 8, method);
  put16(local + 12, 0x21);
  put32(local + 14, entry.crc);
  put32(local + 18, entry.packed);
  put32(local + 22, entry.size);
  put16(local + 26, (uint16_t)name_size);
  memcpy(local + LOCAL_BYTES, name.data, name.size);
  memcpy(local + LOCAL_BYTES + name.size, ".npy", 4);

  memset(central, 0, CENTRAL_BYTES);
  put32(central, ZIP_DIRECTORY);
  put16(central + 4, 20);
  put16(central + 6, 20);
  put16(central + 10, method);
  put16(central + 14, 0x21);
  put32(central + 16, entry.crc);
  put32(central + 20, entry.packed);
  put32(central + 24, entry.size);
  put16(central + 28, (uint16_t)name_size);
  put32(central + 42, entry.offset);
  memcpy(central + CENTRAL_BYTES, local + LOCAL_BYTES, name_size);
}

/** @brief Finish a ZIP32 directory without a comment. */
static void write_archive_end(uint8_t* out, size_t central, size_t directory, size_t count) {
  uint8_t* end = out + central;
  memset(end, 0, END_BYTES);
  put32(end, ZIP_END);
  put16(end + 8, (uint16_t)count);
  put16(end + 10, (uint16_t)count);
  put32(end + 12, (uint32_t)(central - directory));
  put32(end + 16, (uint32_t)directory);
}

/** @brief Write an uncompressed archive directly into the caller's output. */
static datamunge_status write_npz(
    const datamunge_nn_NpyArray* arrays, size_t count, const WritePlan* plans,
    uint8_t* out, size_t directory) {
  size_t local = 0, central = directory;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_NpyArray* item = arrays + i;
    const size_t name_size = item->name.size + 4;
    uint8_t* payload = out + local + LOCAL_BYTES + name_size;
    DATAMUNGE_TRY(write_npy(item->storage, item->layout, plans + i, payload, false, false));
    const uint32_t crc = datamunge_image_crc32_update(0, payload, plans[i].size);
    const uint32_t size = (uint32_t)plans[i].size;
    write_member_headers(out + local, out + central, item->name, 0, (ZipEntry){(uint32_t)local, size, size, crc});

    local += LOCAL_BYTES + name_size + size;
    central += CENTRAL_BYTES + name_size;
  }
  write_archive_end(out, central, directory, count);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_encode_npz(
    const datamunge_nn_NpyArray* arrays, size_t count, datamunge_nn_BinaryBuffer buffer, void* user) {
  if (!buffer || (count && !arrays))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "save_npz: missing arrays or output callback");
  if (count > UINT16_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "save_npz: too many members or too large for a non-ZIP64 archive");
  WritePlan local[16];
  WritePlan* plans = count <= sizeof local / sizeof *local ? local : datamunge_alloc(count * sizeof *plans);
  if (!plans)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "save_npz: member workspace");

  size_t directory = 0, size = 0;
  uint8_t* out = NULL;
  datamunge_status status = plan_npz(arrays, count, plans, &directory, &size);
  if (status == DATAMUNGE_OK) status = buffer(user, size, &out);
  if (status == DATAMUNGE_OK) {
    status = out ? write_npz(arrays, count, plans, out, directory) :
        datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "save_npz: missing output storage");
  }
  if (plans != local) datamunge_free(plans);
  return status;
}

/** @brief Compare names by their complete byte strings, including embedded NUL bytes. */
static int compare_name(const void* lhs, const void* rhs) {
  const datamunge_text* a = lhs;
  const datamunge_text* b = rhs;
  const size_t shorter = a->size < b->size ? a->size : b->size;
  const int cmp = memcmp(a->data, b->data, shorter);
  return cmp ? cmp : (a->size > b->size) - (a->size < b->size);
}

datamunge_status datamunge_nn_validate_npz_names(const datamunge_nn_NpyArray* arrays, size_t count) {
  if (count == 0) return DATAMUNGE_OK;
  if (!arrays)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "save_npz: missing arrays or output callback");
  if (count > SIZE_MAX / sizeof(datamunge_nn_NpyArray))
    return datamunge_error(DATAMUNGE_OVERFLOW, "save_npz: too many array descriptors");
  for (size_t i = 0; i < count; ++i)
    if (!arrays[i].name.data || !arrays[i].name.size || arrays[i].name.size > UINT16_MAX - 4)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NPZ names must be nonempty, unique and at most65531 bytes");
  if (count == 1) return DATAMUNGE_OK;

  datamunge_text local[16];
  datamunge_text* names = count <= 16 ? local : datamunge_alloc(count * sizeof *names);
  if (!names) return datamunge_error(DATAMUNGE_NO_MEMORY, "save_npz: name workspace");
  for (size_t i = 0; i < count; ++i) names[i] = arrays[i].name;
  qsort(names, count, sizeof *names, compare_name);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 1; i < count; ++i) {
    if (names[i - 1].size == names[i].size && !memcmp(names[i - 1].data, names[i].data, names[i].size)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NPZ names must be nonempty, unique and at most65531 bytes");
      break;
    }
  }
  if (names != local) datamunge_free(names);
  return status;
}

/** @brief Staged compressed payload and its header fields until the final archive size is known. */
typedef struct CompressedMember {
  uint8_t* data;
  ZipEntry entry;
} CompressedMember;

/** @brief Render and compress the members while reusing a single NPY scratch buffer. */
static datamunge_status compress_members(
    const datamunge_nn_NpyArray* arrays, size_t count, CompressedMember* members,
    size_t* directory, size_t* bytes) {
  uint8_t* scratch = NULL;
  size_t capacity = 0;
  uint64_t local = 0, central = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < count; ++i) {
    WritePlan plan;
    status = plan_npy(arrays[i].storage, arrays[i].layout, &plan);
    if (status != DATAMUNGE_OK) break;
    if (plan.size >= UINT32_MAX || local >= UINT32_MAX) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "NPZ exceeds ZIP32 limits");
      break;
    }
    if (plan.size > capacity) {
      uint8_t* grown = datamunge_realloc(scratch, plan.size);
      if (!grown) {
        status = datamunge_error(DATAMUNGE_NO_MEMORY, "save_npz: NPY workspace");
        break;
      }
      scratch = grown;
      capacity = plan.size;
    }
    status = write_npy(arrays[i].storage, arrays[i].layout, &plan, scratch, false, false);
    if (status != DATAMUNGE_OK) break;
    size_t packed = 0;
    status = datamunge_image_deflate_compress(scratch, plan.size, 6, &members[i].data, &packed);
    if (status != DATAMUNGE_OK) break;
    if (packed >= UINT32_MAX) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "NPZ exceeds ZIP32 limits");
      break;
    }
    members[i].entry = (ZipEntry){
      (uint32_t)local, (uint32_t)packed, (uint32_t)plan.size, datamunge_image_crc32_update(0, scratch, plan.size)
    };
    local += (uint64_t)LOCAL_BYTES + arrays[i].name.size + 4 + packed;
    central += CENTRAL_BYTES + arrays[i].name.size + 4;
  }
  datamunge_free(scratch);
  if (status != DATAMUNGE_OK) return status;
  if (local + central >= UINT32_MAX || local + central + END_BYTES > SIZE_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "NPZ exceeds ZIP32 limits");
  *directory = (size_t)local;
  *bytes = (size_t)(local + central + END_BYTES);
  return DATAMUNGE_OK;
}

/** @brief Emit shared ZIP32 headers and copy each prepared compressed payload once. */
static void write_compressed_npz(
    const datamunge_nn_NpyArray* arrays, size_t count, const CompressedMember* members,
    uint8_t* out, size_t directory) {
  size_t central = directory;
  for (size_t i = 0; i < count; ++i) {
    const ZipEntry entry = members[i].entry;
    const size_t name_size = arrays[i].name.size + 4;
    uint8_t* local = out + entry.offset;
    write_member_headers(local, out + central, arrays[i].name, 8, entry);
    memcpy(local + LOCAL_BYTES + name_size, members[i].data, entry.packed);
    central += CENTRAL_BYTES + name_size;
  }
  write_archive_end(out, central, directory, count);
}

datamunge_status datamunge_nn_encode_npz_with_compression(
    const datamunge_nn_NpyArray* arrays, size_t count, bool compressed, datamunge_nn_BinaryBuffer buffer, void* user) {
  if (!buffer)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "save_npz: missing arrays or output callback");
  DATAMUNGE_TRY(datamunge_nn_validate_npz_names(arrays, count));
  if (!compressed || count == 0) return datamunge_nn_encode_npz(arrays, count, buffer, user);
  if (count > UINT16_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "NPZ exceeds ZIP32 limits");

  CompressedMember local[16] = {0};
  CompressedMember* members = count <= 16 ? local : datamunge_calloc(count, sizeof *members);
  if (!members) return datamunge_error(DATAMUNGE_NO_MEMORY, "save_npz: member workspace");
  size_t directory = 0, bytes = 0;
  datamunge_status status = compress_members(arrays, count, members, &directory, &bytes);
  uint8_t* out = NULL;
  if (status == DATAMUNGE_OK) status = buffer(user, bytes, &out);
  if (status == DATAMUNGE_OK) {
    if (out) write_compressed_npz(arrays, count, members, out, directory);
    else status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "save_npz: missing output storage");
  }
  for (size_t i = 0; i < count; ++i) datamunge_free(members[i].data);
  if (members != local) datamunge_free(members);
  return status;
}

/** @brief Report an archive error and optionally append the source file name. */
static datamunge_status archive_error(datamunge_text source, const char* format, ...) {
  char why[4096] = {0};
  va_list args;
  va_start(args, format);
  datamunge_text_vsnprintf(why, sizeof why, format, args);
  va_end(args);
  return source.size ?
      datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npz: %s (in '%.*s')", why, excerpt(source.size), source.data) :
      datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npz: %s", why);
}

/** @brief Find the central directory, including the ZIP64 offset and count when present. */
static datamunge_status archive_directory(
    const uint8_t* data, size_t size, datamunge_text source, uint64_t* offset, uint64_t* count) {
  if (size < END_BYTES)
    return archive_error(source, "file too small to be a ZIP archive");
  const size_t furthest = size - END_BYTES;
  const size_t lowest = furthest > UINT16_MAX ? furthest - UINT16_MAX : 0;
  size_t end = furthest;
  while (get32(data + end) != ZIP_END) {
    if (end == lowest)
      return archive_error(source, "no ZIP end-of-central-directory record");
    --end;
  }
  *count = get16(data + end + 10);
  *offset = get32(data + end + 16);
  if ((*count == UINT16_MAX || *offset == UINT32_MAX) && end >= 20 &&
      get32(data + end - 20) == ZIP64_LOCATOR) {
    const uint64_t record = get64(data + end - 12);
    if (!has_bytes(size, record, 56) || get32(data + (size_t)record) != ZIP64_END)
      return archive_error(source, "bad ZIP64 end record");
    *count = get64(data + (size_t)record + 32);
    *offset = get64(data + (size_t)record + 48);
  }
  return DATAMUNGE_OK;
}

/** @brief Verified directory metadata and a member's borrowed name. */
typedef struct Member {
  uint64_t packed_size, size, local;
  uint32_t crc;
  unsigned flags, method;
  datamunge_text name;
} Member;

/** @brief Advance the directory cursor and read ordered ZIP64 extra fields. */
static datamunge_status read_member(
    const uint8_t* data, size_t size, datamunge_text source, uint64_t* offset, Member* member) {
  if (!has_bytes(size, *offset, 4))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npz: truncated archive");
  const uint8_t* c = data + (size_t)*offset;
  if (get32(c) != ZIP_DIRECTORY)
    return archive_error(source, "bad central directory entry");
  if (!has_bytes(size, *offset, CENTRAL_BYTES))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npz: truncated archive");
  const size_t name = get16(c + 28), extra = get16(c + 30), comment = get16(c + 32);
  const size_t bytes = CENTRAL_BYTES + name + extra + comment;
  if (!has_bytes(size, *offset, bytes))
    return archive_error(source, "truncated central directory");

  Member entry = {
      .packed_size = get32(c + 20), .size = get32(c + 24), .local = get32(c + 42),
      .crc = get32(c + 16), .flags = get16(c + 8), .method = get16(c + 10),
      .name = datamunge_text_n((const char*)c + CENTRAL_BYTES, name)};
  const uint8_t* fields = c + CENTRAL_BYTES + name;
  for (size_t i = 0; extra - i >= 4;) {
    const unsigned id = get16(fields + i);
    const size_t field_size = get16(fields + i + 2);
    i += 4;
    if (field_size > extra - i)
      return archive_error(source, "truncated ZIP extra field");
    if (id == 1) {
      uint64_t* values[] = {&entry.size, &entry.packed_size, &entry.local};
      size_t next = i;
      for (size_t j = 0; j < sizeof values / sizeof *values; ++j)
        if (*values[j] == UINT32_MAX) {
          if (i + field_size - next < 8)
            return archive_error(source, "truncated ZIP64 extra field");
          *values[j] = get64(fields + next);
          next += 8;
        }
    }
    i += field_size;
  }
  *offset += bytes;
  *member = entry;
  return DATAMUNGE_OK;
}

/** @brief Locate and checksum a member, then hand its decoded tensor to the caller. */
static datamunge_status decode_member(
    const uint8_t* data, size_t size, datamunge_text source, Member member,
    datamunge_nn_NpyDestination destination, void* user) {
  const int n = excerpt(member.name.size);
  const char* name = member.name.data;
  if (member.flags & 1u)
    return archive_error(source, "encrypted member '%.*s'", n, name);
  if (!has_bytes(size, member.local, 4))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npz: truncated archive");
  const uint8_t* local = data + (size_t)member.local;
  if (get32(local) != ZIP_LOCAL)
    return archive_error(source, "bad local header for '%.*s'", n, name);
  if (!has_bytes(size, member.local, LOCAL_BYTES))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "npz: truncated archive");
  const size_t prefix = LOCAL_BYTES + (size_t)get16(local + 26) + get16(local + 28);
  if (!has_bytes(size, member.local, prefix) || !has_bytes(size, member.local + prefix, member.packed_size))
    return archive_error(source, "member '%.*s' runs past the end of the file", n, name);
  if (member.size > SIZE_MAX)
    return archive_error(source, "member '%.*s' exceeds the addressable size", n, name);

  const uint8_t* contents = local + prefix;
  uint8_t* expanded = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (member.method == 0) {
    if (member.packed_size != member.size)
      return archive_error(source, "stored member '%.*s' has mismatched sizes", n, name);
  } else if (member.method == 8) {
    size_t actual = 0;
    status = datamunge_image_deflate_decompress_limited(
        contents, (size_t)member.packed_size, (size_t)member.size, &expanded, &actual);
    if ((status == DATAMUNGE_OK && actual != member.size) ||
        (status == DATAMUNGE_RUNTIME_ERROR &&
         strcmp(datamunge_last_error(), "deflate_decompress: decompressed output exceeds max_output") == 0))
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                               "deflate_decompress: decompressed size does not match the expected size");
    contents = expanded;
  } else {
    return archive_error(source, "member '%.*s' uses unsupported compression method %u", n, name, member.method);
  }

  if (status == DATAMUNGE_OK) {
    if (datamunge_image_crc32_update(0, contents, (size_t)member.size) != member.crc)
      status = archive_error(source, "CRC-32 mismatch in member '%.*s'", n, name);
    else {
      datamunge_text key = member.name;
      if (key.size > 4 && memcmp(key.data + key.size - 4, ".npy", 4) == 0)
        key.size -= 4;
      status = decode_npy(contents, (size_t)member.size, key, destination, user);
      if (status == DATAMUNGE_RUNTIME_ERROR)
        status = archive_error(source, "%s in member '%.*s'", datamunge_last_error(), n, name);
    }
  }
  datamunge_free(expanded);
  return status;
}

datamunge_status datamunge_nn_decode_npz(
    const uint8_t* data, size_t size, datamunge_text source, datamunge_nn_NpyDestination destination, void* user) {
  if (!destination || (size && !data) || (source.size && !source.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "npz: missing archive or destination");
  uint64_t count = 0, offset = 0;
  DATAMUNGE_TRY(archive_directory(data, size, source, &offset, &count));
  for (uint64_t i = 0; i < count; ++i) {
    Member member = {0};
    DATAMUNGE_TRY(read_member(data, size, source, &offset, &member));
    DATAMUNGE_TRY(decode_member(data, size, source, member, destination, user));
  }
  return DATAMUNGE_OK;
}
