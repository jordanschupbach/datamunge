/** @file staging_test.c
 *  @brief Native staging lifecycle, recursive cleanup and no-follow behavior. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "../../../src/datamunge/datasets/staging.h"
#include "../check.h"
#include <stdbool.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#define PATH_VALUE(s) L##s
#define path_compare wcscmp
#define path_length wcslen
#define file_open(p, m) _wfopen((p), L##m)
#else
#include <sys/stat.h>
#include <unistd.h>
#define PATH_VALUE(s) s
#define path_compare strcmp
#define path_length strlen
#define file_open(p, m) fopen((p), (m))
#endif

/** @brief Join two short fixture paths, recording an unexpected capacity error. */
static void join(datamunge_nn_PathChar* out, size_t capacity,
                 const datamunge_nn_PathChar* parent, const datamunge_nn_PathChar* name) {
  const size_t prefix = path_length(parent), suffix = path_length(name);
  const bool fits = prefix + suffix + 2 <= capacity;
  CHECK(fits);
  if (!fits) {
    out[0] = 0;
    return;
  }
  memcpy(out, parent, prefix * sizeof *out);
  out[prefix] = '/';
  memcpy(out + prefix + 1, name, (suffix + 1) * sizeof *out);
}

/** @brief Check the existence of a native path. */
static bool exists(const datamunge_nn_PathChar* path) {
#ifdef _WIN32
  return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
#else
  struct stat info;
  return lstat(path, &info) == 0;
#endif
}

/** @brief Make a directory inside the owned test stage. */
static bool mkdir_test(const datamunge_nn_PathChar* path) {
#ifdef _WIN32
  return CreateDirectoryW(path, NULL) != 0;
#else
  return mkdir(path, 0700) == 0;
#endif
}

/** @brief Create the sentinel. */
static bool write_test(const datamunge_nn_PathChar* path) {
  FILE* file = file_open(path, "wb");
  if (!file) return false;
  const bool wrote = fputs("data", file) >= 0;
  return fclose(file) == 0 && wrote;
}

/** @brief Unpublished nested files disappear, but another stage survives. */
static void nested_cleanup(const datamunge_nn_PathChar* root) {
  datamunge_datasets_Staging *first = NULL, *second = NULL;
  CHECK_OK(datamunge_datasets_Staging_create(root, DATAMUNGE_DATASETS_STAGE_PREPARE, NULL, &first));
  CHECK_OK(datamunge_datasets_Staging_create(root, DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &second));
  if (first && second) {
    const datamunge_nn_PathChar* a = datamunge_datasets_Staging_path(first);
    const datamunge_nn_PathChar* b = datamunge_datasets_Staging_path(second);
    CHECK(exists(a) && exists(b) && path_compare(a, b) != 0);
    datamunge_nn_PathChar first_path[256], nested[256], file[256], sentinel[256];
#ifdef _WIN32
    swprintf(first_path, 256, L"%ls", a);
#else
    snprintf(first_path, sizeof first_path, "%s", a);
#endif
    join(nested, 256, a, PATH_VALUE("nested"));
    join(file, 256, nested, PATH_VALUE("unpublished"));
    join(sentinel, 256, b, PATH_VALUE("independent"));
    CHECK(mkdir_test(nested));
    CHECK(write_test(file));
    CHECK(write_test(sentinel));
#ifndef _WIN32
    char link[256];
    join(link, 256, a, "linked");
    CHECK(symlink("../", link) == 0);
#endif
    datamunge_datasets_Staging_free(first);
    first = NULL;
    CHECK(!exists(first_path) && !exists(nested) && !exists(file));
    CHECK(exists(sentinel));
  }
  datamunge_datasets_Staging_free(first);
  datamunge_datasets_Staging_free(second);
}

#ifndef _WIN32
/** @brief A moved directory and any replacement of its old name are preserved. */
static void replaced_root(const char* root) {
  datamunge_datasets_Staging* stage = NULL;
  CHECK_OK(datamunge_datasets_Staging_create(root, DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &stage));
  if (!stage) return;
  char old_path[256], moved[256];
  snprintf(old_path, sizeof old_path, "%s", datamunge_datasets_Staging_path(stage));
  join(moved, 256, root, "published");
  CHECK(rename(old_path, moved) == 0);
  CHECK(mkdir_test(old_path));
  datamunge_datasets_Staging_free(stage);
  CHECK(exists(old_path) && exists(moved));
}
#endif

int main(void) {
  datamunge_datasets_Staging* root = NULL;
  CHECK_OK(datamunge_datasets_Staging_create(PATH_VALUE(""), DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &root));
  if (root) {
    const datamunge_nn_PathChar* path = datamunge_datasets_Staging_path(root);
    nested_cleanup(path);
#ifndef _WIN32
    replaced_root(path);
#endif
    datamunge_datasets_Staging_free(root);
  }
  int error = 0;
  CHECK_STATUS(datamunge_datasets_Staging_create(PATH_VALUE("missing-staging-parent"), DATAMUNGE_DATASETS_STAGE_NATIVE,
                                                &error, &root), DATAMUNGE_IO_ERROR);
  CHECK(root == NULL && error != 0);
  return check_finish();
}
