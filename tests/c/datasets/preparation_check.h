/** @file preparation_check.h
 *  @brief File fixtures and a small NPZ observer for dataset preparation tests. */
#ifndef DATAMUNGE_DATASETS_PREPARATION_CHECK_H
#define DATAMUNGE_DATASETS_PREPARATION_CHECK_H

#include <datamunge/base/alloc.h>
#include <datamunge/datasets/assets.h>
#include <datamunge/nn/io.h>
#include "../../../src/datamunge/datasets/preparation/preparation_impl.h"
#include "../../../src/datamunge/datasets/staging.h"
#include "../check.h"
#ifdef _WIN32
#include <stdlib.h>
#endif

/** @brief Own one decoded prepared archive member. */
typedef struct PreparedMember {
  char name[40];               /**< Name before the .npy suffix. */
  int64_t shape[5];            /**< Decoded dimensions. */
  size_t rank;                 /**< Dimension count. */
  datamunge_nn_DType dtype;    /**< Native dtype. */
  uint8_t* bytes;              /**< Decoded packed storage. */
} PreparedMember;

/** @brief Own all members of the fixture archive. */
typedef struct PreparedArchive {
  PreparedMember members[20];  /**< Expected maximum fixture member count. */
  size_t count;                /**< Number of decoded members. */
} PreparedArchive;

/** @brief Create a uniquely named staging directory for one test executable. */
static inline datamunge_datasets_Staging* preparation_test_directory(char root[128]) {
  datamunge_datasets_Staging* stage = NULL;
#ifdef _WIN32
  CHECK_OK(datamunge_datasets_Staging_create(L"", DATAMUNGE_DATASETS_STAGE_PREPARE, NULL, &stage));
  if (stage) snprintf(root, 128, "%ls", datamunge_datasets_Staging_path(stage));
#else
  CHECK_OK(datamunge_datasets_Staging_create("", DATAMUNGE_DATASETS_STAGE_PREPARE, NULL, &stage));
  if (stage) snprintf(root, 128, "%s", datamunge_datasets_Staging_path(stage));
#endif
  return stage;
}

/** @brief Write one binary file fixture within the test directory. */
static inline bool preparation_write(const char* root, const char* name, const void* bytes, size_t size) {
  char path[256];
  snprintf(path, sizeof path, "%s/%s", root, name);
  FILE* file = fopen(path, "wb");
  if (!file) return false;
  const bool wrote = fwrite(bytes, 1, size, file) == size;
  return fclose(file) == 0 && wrote;
}

/** @brief Allocate output for one observed array. */
static inline datamunge_status capture_member(
    void* user, datamunge_text name, const int64_t* shape, size_t rank,
    datamunge_nn_DType dtype, size_t bytes, uint8_t** out) {
  PreparedArchive* archive = user;
  if (archive->count == sizeof archive->members / sizeof archive->members[0] ||
      rank > 5 || name.size >= sizeof archive->members[0].name)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unexpected prepared member");
  PreparedMember* member = &archive->members[archive->count++];
  memcpy(member->name, name.data, name.size);
  member->name[name.size] = '\0';
  if (rank) memcpy(member->shape, shape, rank * sizeof *shape);
  member->rank = rank;
  member->dtype = dtype;
  member->bytes = datamunge_alloc(bytes);
  if (!member->bytes) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate prepared fixture member");
  *out = member->bytes;
  return DATAMUNGE_OK;
}

/** @brief Decode an archive produced by the test. */
static inline datamunge_status preparation_read(const char* path, PreparedArchive* archive) {
  uint8_t* bytes = NULL;
  size_t size = 0;
#ifdef _WIN32
  wchar_t native[256];
  const size_t capacity = sizeof native / sizeof native[0];
  if (mbstowcs(native, path, capacity) >= capacity)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid preparation test path");
#else
  const char* native = path;
#endif
  DATAMUNGE_TRY(datamunge_nn_binary_read(native, 10 * 1024 * 1024, &bytes, &size));
  const datamunge_status status = datamunge_nn_decode_npz(
      bytes, size, datamunge_text_of(path), capture_member, archive);
  datamunge_free(bytes);
  return status;
}

/** @brief Release decoded fixture members. */
static inline void preparation_read_free(PreparedArchive* archive) {
  for (size_t i = 0; i < archive->count; ++i) datamunge_free(archive->members[i].bytes);
}

/** @brief Compare the archive digest before and after a failed preparation. */
static inline void preparation_unchanged(const char* path, const char* before) {
  char after[65];
  CHECK_OK(datamunge_datasets_file_digest(path, datamunge_text_of("sha256"), after));
  CHECK_STR(before, after);
}

#endif
