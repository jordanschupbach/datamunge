/** @file binary.c
 *  @brief Native bounded file access for binary data loaders. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#endif

#include <datamunge/base/alloc.h>
#include <datamunge/nn/binary.h>

#include "binary_impl.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

#if defined(_WIN32)
#define read_file(path) _wfopen((path), L"rb")
#define write_file(path) _wfopen((path), L"wb")
#define seek_file _fseeki64
#define tell_file _ftelli64
#else
#define read_file(path) fopen((path), "rb")
#define write_file(path) fopen((path), "wb")
#define seek_file fseeko
#define tell_file ftello
#endif

datamunge_status datamunge_nn_binary_read_into(
    const datamunge_nn_PathChar* path, size_t limit, datamunge_nn_BinaryBuffer buffer, void* userdata) {
  if (!path || !buffer)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary read: missing path or destination");
  FILE* file = read_file(path);
  if (!file)
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open");

  datamunge_status status = DATAMUNGE_OK;
  /* Buffered seeking may cache file contents before the destination callback. */
  if (setvbuf(file, NULL, _IONBF, 0) || seek_file(file, 0, SEEK_END)) {
    status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot open");
  } else {
    const intmax_t length = tell_file(file);
    if (length < 0 || (uintmax_t)length > limit) {
      status = datamunge_error(DATAMUNGE_IO_ERROR, "file exceeds byte limit:");
    } else {
      const size_t size = (size_t)length;
      uint8_t* data = NULL;
      status = buffer(userdata, size, &data);
      if (status == DATAMUNGE_OK) {
        if (size && !data)
          status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary read: missing destination");
        else if (seek_file(file, 0, SEEK_SET) || (size && fread(data, 1, size, file) != size))
          status = datamunge_error(DATAMUNGE_IO_ERROR, "short read:");
        else if (fgetc(file) != EOF)
          status = datamunge_error(DATAMUNGE_IO_ERROR, "file grew while reading:");
        else if (ferror(file))
          status = datamunge_error(DATAMUNGE_IO_ERROR, "short read:");
      }
    }
  }
  fclose(file);
  return status;
}

/** @brief Pending owned result of a native binary read. */
typedef struct BinaryResult {
  uint8_t* data;
  size_t size;
} BinaryResult;

/** @brief Allocate the destination after the size limit has been checked. */
static datamunge_status allocate_result(void* userdata, size_t size, uint8_t** out) {
  BinaryResult* result = userdata;
  result->data = datamunge_alloc(size);
  if (!result->data)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "binary read: allocation failed");
  result->size = size;
  *out = result->data;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_binary_read(
    const datamunge_nn_PathChar* path, size_t limit, uint8_t** data, size_t* size) {
  if (!data || !size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary read: missing result");
  BinaryResult result = {0};
  const datamunge_status status = datamunge_nn_binary_read_into(path, limit, allocate_result, &result);
  if (status != DATAMUNGE_OK) {
    datamunge_free(result.data);
    return status;
  }
  *data = result.data;
  *size = result.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_binary_read_stream(
    const datamunge_nn_PathChar* path, size_t limit, uint8_t** data, size_t* size) {
  if (!path || !data || !size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary read: missing path or result");
  FILE* file = read_file(path);
  if (!file)
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open");
  uint8_t block[16384];
  uint8_t* bytes = NULL;
  size_t used = 0, capacity = 0;
  datamunge_status status = DATAMUNGE_OK;
  while (used < limit) {
    const size_t left = limit - used;
    const size_t want = left < sizeof block ? left : sizeof block;
    const size_t got = fread(block, 1, want, file);
    if (got > capacity - used) {
      size_t grown = capacity <= limit / 2 ? capacity * 2 : limit;
      if (grown < used + got)
        grown = used + got;
      uint8_t* next = datamunge_realloc(bytes, grown);
      if (!next) {
        status = datamunge_error(DATAMUNGE_NO_MEMORY, "binary read: allocation failed");
        break;
      }
      bytes = next;
      capacity = grown;
    }
    if (got) {
      memcpy(bytes + used, block, got);
      used += got;
    }
    if (got < want)
      break;
  }
  if (status == DATAMUNGE_OK && used == limit && fgetc(file) != EOF)
    status = datamunge_error(DATAMUNGE_IO_ERROR, "file exceeds byte limit:");
  if (status == DATAMUNGE_OK && ferror(file))
    status = datamunge_error(DATAMUNGE_IO_ERROR, "short read:");
  fclose(file);
  if (status != DATAMUNGE_OK) {
    datamunge_free(bytes);
    return status;
  }
  *data = bytes;
  *size = used;
  return DATAMUNGE_OK;
}

datamunge_nn_BinaryWriteStatus datamunge_nn_binary_write_status(
    const datamunge_nn_PathChar* path, const uint8_t* data, size_t size) {
  if (!path || (size && !data))
    return DATAMUNGE_NN_BINARY_WRITE_INVALID;
  FILE* file = write_file(path);
  if (!file)
    return DATAMUNGE_NN_BINARY_WRITE_OPEN;
  const bool wrote = !size || fwrite(data, 1, size, file) == size;
  const bool closed = fclose(file) == 0;
  if (!wrote) return DATAMUNGE_NN_BINARY_WRITE_DATA;
  return closed ? DATAMUNGE_NN_BINARY_WRITTEN : DATAMUNGE_NN_BINARY_WRITE_CLOSE;
}

datamunge_status datamunge_nn_binary_write(
    const datamunge_nn_PathChar* path, const uint8_t* data, size_t size) {
  const datamunge_nn_BinaryWriteStatus status = datamunge_nn_binary_write_status(path, data, size);
  if (status == DATAMUNGE_NN_BINARY_WRITE_INVALID)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary write: missing path or data");
  if (status == DATAMUNGE_NN_BINARY_WRITE_OPEN)
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot write");
  if (status != DATAMUNGE_NN_BINARY_WRITTEN)
    return datamunge_error(DATAMUNGE_IO_ERROR, "failed writing");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_binary_product(size_t a, size_t b, size_t* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing dimension product output");
  if (b && a > SIZE_MAX / b)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dataset dimensions overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_binary_big_endian32(
    const uint8_t* data, size_t size, size_t offset, uint32_t* out) {
  if (offset > size || size - offset < 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated integer");
  if (!data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing integer input or output");
  const uint8_t* field = data + offset;
  *out = ((uint32_t)field[0] << 24) | ((uint32_t)field[1] << 16) | ((uint32_t)field[2] << 8) | field[3];
  return DATAMUNGE_OK;
}
