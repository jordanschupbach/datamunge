/** @file binary_test.c
 *  @brief Bounded binary I/O, changing file lengths and integer fields. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include <datamunge/base/alloc.h>
#include <datamunge/nn/binary.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif
#include "../check.h"

typedef struct ChangingFile {
  const datamunge_nn_PathChar* path;
  uint8_t destination[8];
  size_t new_size;
  size_t read_size;
} ChangingFile;

static datamunge_status change_length(void* userdata, size_t size, uint8_t** out) {
  ChangingFile* state = userdata;
  const uint8_t bytes[8] = {0};
  state->read_size = size;
  *out = state->destination;
  return datamunge_nn_binary_write(state->path, bytes, state->new_size);
}

int main(void) {
#if defined(_WIN32)
  wchar_t directory[MAX_PATH], path[MAX_PATH];
  const DWORD dir_length = GetTempPathW(MAX_PATH, directory);
  if (!dir_length || dir_length >= MAX_PATH || !GetTempFileNameW(directory, L"dmb", 0, path))
    return EXIT_FAILURE;
#else
  char path[] = "datamunge-binary-XXXXXX";
  const int file = mkstemp(path);
  if (file < 0)
    return EXIT_FAILURE;
  close(file);
#endif

  const uint8_t bytes[] = {1, 0, 255, 2};
  CHECK_OK(datamunge_nn_binary_write(path, bytes, sizeof bytes));
  uint8_t* read = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_nn_binary_read(path, sizeof bytes, &read, &size));
  CHECK(size == sizeof bytes && read && memcmp(read, bytes, size) == 0);
  datamunge_free(read);
  read = NULL;
  CHECK_STATUS(datamunge_nn_binary_read(path, sizeof bytes - 1, &read, &size), DATAMUNGE_IO_ERROR);
  CHECK(read == NULL && size == sizeof bytes);
  CHECK_OK(datamunge_nn_binary_read_stream(path, sizeof bytes, &read, &size));
  CHECK(size == sizeof bytes && read && memcmp(read, bytes, size) == 0);
  datamunge_free(read);
  read = NULL;
  CHECK_STATUS(datamunge_nn_binary_read_stream(path, sizeof bytes - 1, &read, &size), DATAMUNGE_IO_ERROR);
  CHECK(read == NULL && size == sizeof bytes);

  uint8_t large[20000];
  memset(large, 197, sizeof large);
  CHECK_OK(datamunge_nn_binary_write(path, large, sizeof large));
  CHECK_OK(datamunge_nn_binary_read_stream(path, sizeof large + 1, &read, &size));
  CHECK(size == sizeof large && read && memcmp(read, large, size) == 0);
  datamunge_free(read);
  read = NULL;
  CHECK_OK(datamunge_nn_binary_write(path, bytes, sizeof bytes));

  ChangingFile changing = {.path = path, .new_size = 8};
  CHECK_STATUS(datamunge_nn_binary_read_into(path, 8, change_length, &changing), DATAMUNGE_IO_ERROR);
  CHECK(changing.read_size == sizeof bytes && strcmp(datamunge_last_error(), "file grew while reading:") == 0);
  changing.new_size = 1;
  CHECK_STATUS(datamunge_nn_binary_read_into(path, 8, change_length, &changing), DATAMUNGE_IO_ERROR);
  CHECK(changing.read_size == 8 && strcmp(datamunge_last_error(), "short read:") == 0);
  CHECK_OK(datamunge_nn_binary_write(path, NULL, 0));
  CHECK_OK(datamunge_nn_binary_read(path, 0, &read, &size));
  CHECK(size == 0);
  datamunge_free(read);
  read = NULL;
  CHECK_OK(datamunge_nn_binary_read_stream(path, 0, &read, &size));
  CHECK(read == NULL && size == 0);
#if defined(_WIN32)
  CHECK(DeleteFileW(path));
#else
  CHECK(remove(path) == 0);
#endif
  CHECK_STATUS(datamunge_nn_binary_read(path, 8, &read, &size), DATAMUNGE_IO_ERROR);
  CHECK(strcmp(datamunge_last_error(), "cannot open") == 0);

  CHECK_OK(datamunge_nn_binary_product(4, 7, &size));
  CHECK(size == 28);
  CHECK_STATUS(datamunge_nn_binary_product(SIZE_MAX, 2, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(size == 28);
  uint32_t value = 0;
  CHECK_OK(datamunge_nn_binary_big_endian32(bytes, sizeof bytes, 0, &value));
  CHECK(value == UINT32_C(0x0100ff02));
  CHECK_STATUS(datamunge_nn_binary_big_endian32(bytes, sizeof bytes, SIZE_MAX, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(value == UINT32_C(0x0100ff02));
  return check_finish();
}
