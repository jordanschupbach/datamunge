/** @file download_test.c
 *  @brief Regression checks for local transfer, stable cache paths and IDX staging. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <datamunge/datasets/assets.h>
#include <datamunge/datasets/download.h>
#include "../../../src/datamunge/datasets/assets_impl.h"
#include "../check.h"
#include <stdlib.h>
#ifndef _WIN32
#include <sys/stat.h>
#endif

/** @brief Set a fixture-specific environment override. */
static int option(const char* name, const char* value) {
#ifdef _WIN32
  return _putenv_s(name, value);
#else
  return setenv(name, value, 1);
#endif
}

/** @brief Create or replace a small binary fixture. */
static bool write_fixture(const char* path, const void* bytes, size_t size) {
  FILE* file = fopen(path, "wb");
  if (!file) return false;
  const bool wrote = fwrite(bytes, 1, size, file) == size;
  return fclose(file) == 0 && wrote;
}

/** @brief Compare a complete small file with an expected byte string. */
static bool file_matches(const char* path, const char* expected) {
  FILE* file = fopen(path, "rb");
  if (!file) return false;
  char bytes[64];
  const size_t size = fread(bytes, 1, sizeof bytes, file);
  const bool matches = size == strlen(expected) && memcmp(bytes, expected, size) == 0;
  return fclose(file) == 0 && matches;
}

/** @brief Check registry sorting, unknown names, and root precedence. */
static void registry(const char* root) {
  char* home = NULL;
  CHECK(option("DATAMUNGE_DATA_DIR", root) == 0);
  CHECK(option("XDG_CACHE_HOME", "unused") == 0);
  CHECK_OK(datamunge_datasets_data_home(&home));
  CHECK_STR(home, root);
  datamunge_free(home);
  const char** names = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_datasets_downloadable(&names, &count));
  CHECK(count > 9);
  bool uci = false, karate = false;
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) CHECK(strcmp(names[i - 1], names[i]) < 0);
    if (strcmp(names[i], "uci_53") == 0) uci = true;
    if (strcmp(names[i], "karate_club") == 0) karate = true;
  }
  CHECK(uci && karate);
  datamunge_free(names);
  char* path = NULL;
  CHECK_STATUS(datamunge_datasets_fetch("imaginary", "", &path), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(path == NULL);
  CHECK_CONTAINS(datamunge_last_error(), "unknown downloadable dataset \"imaginary\"");
}

/** @brief Verify byte-for-byte local copies, checksums, offline refusal and the default asset transport. */
static void local_transfer(const char* root) {
  char source[768], target[768], bad[768], url[1024], asset[768];
  snprintf(source, sizeof source, "%s/source file.csv", root);
  snprintf(target, sizeof target, "%s/nested/copy.csv", root);
  snprintf(bad, sizeof bad, "%s/bad.csv", root);
  snprintf(asset, sizeof asset, "%s/asset.csv", root);
#ifdef _WIN32
  snprintf(url, sizeof url, "FiLe://localhost/%s/source%%20file.csv?unused#tag", root);
#else
  snprintf(url, sizeof url, "FiLe://localhost%s/source%%20file.csv?unused#tag", root);
#endif
  CHECK(write_fixture(source, "abc", 3));
  const datamunge_text md5 = datamunge_text_of("900150983cd24fb0d6963f7d28e17f72");
  CHECK(option("DATAMUNGE_DATA_OFFLINE", "") == 0);
  CHECK(option("DATAMUNGE_DATA_MIRROR", "") == 0);
  CHECK_OK(datamunge_datasets_download_file(url, target, md5));
  CHECK(file_matches(target, "abc"));
  CHECK_STATUS(datamunge_datasets_download_file(url, bad, datamunge_text_of("wrong")), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "checksum mismatch");
  CHECK(!file_matches(bad, "abc"));
  CHECK_OK(datamunge_datasets_fetch_asset(url, asset, md5, 3, datamunge_text_of(""), NULL, NULL));
  CHECK(file_matches(asset, "abc"));
  CHECK_STATUS(datamunge_datasets_download_file("file://otherhost/a", bad, md5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "unsupported file URL");
  CHECK_STATUS(datamunge_datasets_download_file("file:///a%00b", bad, md5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "encoded NUL");
  CHECK(option("DATAMUNGE_DATA_OFFLINE", "1") == 0);
  CHECK(write_fixture(target, "local edit", 10));
  CHECK_OK(datamunge_datasets_download_file("file:///missing", target, md5));
  CHECK(file_matches(target, "local edit"));
  CHECK_STATUS(datamunge_datasets_download_file(url, bad, md5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "DATAMUNGE_DATA_OFFLINE=1");
}

/** @brief Test a bounded gzip cache, including a failed checksum without publication. */
static void idx_cache(const char* root) {
  const unsigned char gzip[] = {
    0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 2, 0xff, 0x4b, 0xad, 0x48, 0xcc, 0x2d, 0xc8,
    0x49, 0x55, 0xf0, 0x74, 0x89, 0, 0, 0xf6, 0xc3, 0x3c, 0x43, 0x0b, 0, 0, 0};
  const char* const names[] = {
    "train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"};
  char path[768];
  for (size_t i = 0; i < 4; ++i) {
    snprintf(path, sizeof path, "%s/%s.gz", root, names[i]);
    CHECK(write_fixture(path, gzip, sizeof gzip));
  }
  char* dir = NULL;
  CHECK_OK(datamunge_datasets_fetch("mnist", root, &dir));
  CHECK_STR(dir, root);
  datamunge_free(dir);
  for (size_t i = 0; i < 4; ++i) {
    snprintf(path, sizeof path, "%s/%s", root, names[i]);
    CHECK(file_matches(path, "example IDX"));
  }
  CHECK(remove(path) == 0);
  snprintf(path, sizeof path, "%s/%s.gz", root, names[3]);
  CHECK(write_fixture(path, gzip, sizeof gzip - 1));
  CHECK_STATUS(datamunge_datasets_fetch("mnist", root, &dir), DATAMUNGE_RUNTIME_ERROR);
  CHECK(dir == NULL);
  CHECK_CONTAINS(datamunge_last_error(), "invalid gzip file");
  snprintf(path, sizeof path, "%s/%s", root, names[3]);
  CHECK(!file_matches(path, "example IDX"));
}

/** @brief Reject and retain a corrupted cached UCI file under both canonical and alias names. */
static void uci_cache(const char* root) {
  char path[768];
  snprintf(path, sizeof path, "%s/data.csv", root);
  CHECK(write_fixture(path, "wrong", 5));
  char* found = NULL;
  CHECK_STATUS(datamunge_datasets_fetch("uci_53", root, &found), DATAMUNGE_RUNTIME_ERROR);
  CHECK(found == NULL);
  CHECK_CONTAINS(datamunge_last_error(), "UCI dataset fingerprint mismatch");
  CHECK_STATUS(datamunge_datasets_fetch("uci_iris", root, &found), DATAMUNGE_RUNTIME_ERROR);
  CHECK(file_matches(path, "wrong"));
}

#ifndef _WIN32
/** @brief Test the curl argument vector without shell expansion or network access. */
static void process_checks(const char* root) {
  const char fake_curl[] =
      "#!/bin/sh\n"
      "while [ \"$#\" -gt 0 ]; do\n"
      " case \"$1\" in --output) out=$2; shift ;; --url) url=$2; shift ;; esac\n"
      " shift\n"
      "done\n"
      "case \"$url\" in\n"
      " 'https://example.test/source?x=foo&touch bad') printf abc > \"$out\" ;;\n"
      " *) exit 22 ;;\n"
      "esac\n";
  char exe[768], target[768], failed[768];
  snprintf(exe, sizeof exe, "%s/curl", root);
  snprintf(target, sizeof target, "%s/process output", root);
  snprintf(failed, sizeof failed, "%s/process failure", root);
  CHECK(write_fixture(exe, fake_curl, sizeof fake_curl - 1));
  CHECK(chmod(exe, 0700) == 0);
  CHECK(option("PATH", root) == 0);
  CHECK(option("DATAMUNGE_DATA_OFFLINE", "") == 0);
  CHECK_OK(datamunge_datasets_download_file("https://example.test/source?x=foo&touch bad", target,
                                            datamunge_text_of("")));
  CHECK(file_matches(target, "abc"));
  CHECK_STATUS(datamunge_datasets_download_file("https://example.test/failure", failed, datamunge_text_of("")),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "dataset download failed");
  CHECK(!file_matches(failed, "abc"));
  CHECK(remove(exe) == 0);
  CHECK_STATUS(datamunge_datasets_download_file("https://example.test/failure", failed, datamunge_text_of("")),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "cannot start curl");
}
#endif

int main(void) {
  datamunge_datasets_Staging* stage = NULL;
#ifdef _WIN32
  CHECK_OK(datamunge_datasets_Staging_create(L"", DATAMUNGE_DATASETS_STAGE_PREPARE, NULL, &stage));
#else
  CHECK_OK(datamunge_datasets_Staging_create("", DATAMUNGE_DATASETS_STAGE_PREPARE, NULL, &stage));
#endif
  if (!stage) return check_finish();
  char relative[128];
#ifdef _WIN32
  snprintf(relative, sizeof relative, "%ls", datamunge_datasets_Staging_path(stage));
#else
  snprintf(relative, sizeof relative, "%s", datamunge_datasets_Staging_path(stage));
#endif
#ifdef _WIN32
  char* root = _fullpath(NULL, relative, 0);
#else
  char* root = NULL;
  CHECK_OK(datamunge_datasets_absolute_path(relative, &root, NULL));
#endif
  CHECK(root != NULL && strlen(root) < 700);
  if (root && strlen(root) < 700) {
    registry(root);
    local_transfer(root);
    idx_cache(root);
    uci_cache(root);
#ifndef _WIN32
    process_checks(root);
#endif
  }
#ifdef _WIN32
  free(root);
#else
  datamunge_free(root);
#endif
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
