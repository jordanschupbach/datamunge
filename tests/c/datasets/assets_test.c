/** @file assets_test.c
 *  @brief File fingerprints, request validation and verified local transfers. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <datamunge/algorithms/md5.h>
#include <datamunge/algorithms/sha256.h>
#include <datamunge/datasets/assets.h>
#include <stdlib.h>
#include "../../../src/datamunge/datasets/assets_impl.h"
#include "../../../src/datamunge/datasets/staging.h"
#include "../check.h"

/** @brief Write a binary test fixture. */
static int save(const char* path, const char* bytes, size_t size) {
  FILE* file = fopen(path, "wb");
  if (!file) return 0;
  const int wrote = fwrite(bytes, 1, size, file) == size;
  return fclose(file) == 0 && wrote;
}

/** @brief Fixture transport with controllable contents and optional competing publication. */
typedef struct Transfer {
  const char* body;           /**< Bytes to write to the staging file. */
  const char* url;            /**< Expected source or mirror URL. */
  const char* competing_file; /**< Destination to write concurrently, or NULL. */
  int calls;                  /**< Number of transport calls made. */
} Transfer;

/** @brief Write the fixture contents and optionally simulate a competing caller. */
static datamunge_status transfer_asset(const char* url, const char* path, void* context) {
  Transfer* fixture = context;
  ++fixture->calls;
  CHECK_STR(url, fixture->url);
  if (fixture->competing_file)
    CHECK(save(fixture->competing_file, "unverified", 10));
  return save(path, fixture->body, strlen(fixture->body))
      ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_IO_ERROR, "cannot write fixture");
}

/** @brief Set an isolated environment variable used by this test executable. */
static int set_option(const char* key, const char* value) {
#ifdef _WIN32
  return _putenv_s(key, value);
#else
  return setenv(key, value, 1);
#endif
}

/** @brief Check cache hits, mirror routing, fingerprints and failed transfers. */
static void fetch_checks(const char* path, datamunge_text digest) {
  CHECK(remove(path) == 0);
  const char* url = "file:///unused/source";
  const datamunge_text dataset = datamunge_text_of("data");
  Transfer fixture = {"abc", url, NULL, 0};
  CHECK(set_option("DATAMUNGE_DATA_OFFLINE", "1") == 0);
  CHECK(set_option("DATAMUNGE_DATA_MIRROR", "") == 0);
  CHECK_STATUS(datamunge_datasets_fetch_asset(url, path, digest, 3, dataset, transfer_asset, &fixture),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "offline dataset cache miss: ");
  CHECK(fixture.calls == 0);
  CHECK(set_option("DATAMUNGE_DATA_OFFLINE", "") == 0);
  CHECK(set_option("DATAMUNGE_DATA_MIRROR", "file:///mirror") == 0);
  fixture.url = "file:///mirror/data/test.bin";
  fixture.body = "bad";
  CHECK_STATUS(datamunge_datasets_fetch_asset(url, path, digest, 3, dataset, transfer_asset, &fixture),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "source fingerprint mismatch");
  CHECK_STATUS(datamunge_datasets_verify_asset(path, digest, 3), DATAMUNGE_IO_ERROR);
  CHECK(fixture.calls == 1);
  fixture.body = "abc";
  CHECK_OK(datamunge_datasets_fetch_asset(url, path, digest, 3, dataset, transfer_asset, &fixture));
  CHECK_OK(datamunge_datasets_verify_asset(path, digest, 3));
  CHECK(fixture.calls == 2);
  CHECK(set_option("DATAMUNGE_DATA_OFFLINE", "1") == 0);
  CHECK_OK(datamunge_datasets_fetch_asset(url, path, digest, 3, dataset, NULL, NULL));
  CHECK(remove(path) == 0);
  CHECK(set_option("DATAMUNGE_DATA_OFFLINE", "") == 0);
  fixture.competing_file = path;
  CHECK_STATUS(datamunge_datasets_fetch_asset(url, path, digest, 3, dataset, transfer_asset, &fixture),
               DATAMUNGE_RUNTIME_ERROR);
  char contents[16] = {0};
  FILE* file = fopen(path, "rb");
  CHECK(file != NULL);
  if (file) {
    CHECK(fread(contents, 1, sizeof contents - 1, file) == 10);
    CHECK(fclose(file) == 0);
    CHECK_STR(contents, "unverified");
  }
}

int main(void) {
  const datamunge_text md5 = datamunge_text_of("md5"), sha = datamunge_text_of("sha256");
  const datamunge_text abc_md5 = datamunge_text_of("900150983cd24fb0d6963f7d28e17f72");
  const datamunge_text abc_sha = datamunge_text_of("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK_OK(datamunge_datasets_validate_asset_request(abc_sha, datamunge_text_of("cora")));
  CHECK_OK(datamunge_datasets_validate_asset_request(abc_md5, datamunge_text_of("")));
  CHECK_STATUS(datamunge_datasets_validate_asset_request(abc_sha, datamunge_text_of("a/../b")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_validate_asset_request(datamunge_text_of("abcd"), datamunge_text_of("cora")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_validate_asset_request(
      datamunge_text_of("900150983CD24FB0D6963F7D28E17F72"), datamunge_text_of("cora")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_datasets_validate_archive_path(datamunge_text_of("a//./b")));
  CHECK_OK(datamunge_datasets_validate_archive_path(datamunge_text_of("a/..hidden")));
  CHECK_STATUS(datamunge_datasets_validate_archive_path(datamunge_text_of("a//../b")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "archive traversal: a//../b");
  CHECK_STATUS(datamunge_datasets_validate_archive_path(datamunge_text_of("/absolute")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_validate_archive_path(datamunge_text_of("C:/absolute")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_validate_archive_path(datamunge_text_of("a\\b")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_validate_archive_path(datamunge_text_n("a\0b", 3)), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_datasets_Staging* stage = NULL;
#ifdef _WIN32
  CHECK_OK(datamunge_datasets_Staging_create(L"", DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &stage));
#else
  CHECK_OK(datamunge_datasets_Staging_create("", DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &stage));
#endif
  if (!stage) return check_finish();
  char path[128];
#ifdef _WIN32
  snprintf(path, sizeof path, "%ls/test.bin", datamunge_datasets_Staging_path(stage));
#else
  snprintf(path, sizeof path, "%s/test.bin", datamunge_datasets_Staging_path(stage));
#endif
  char actual[65], expected[65];
  CHECK(save(path, "abc", 3));
  CHECK_OK(datamunge_datasets_file_digest(path, md5, actual));
  CHECK_STR(actual, abc_md5.data);
  CHECK_OK(datamunge_datasets_file_digest(path, sha, actual));
  CHECK_STR(actual, abc_sha.data);
  CHECK_OK(datamunge_datasets_verify_asset(path, abc_md5, 3));
  CHECK_OK(datamunge_datasets_verify_asset(path, abc_sha, 0));
  CHECK_STATUS(datamunge_datasets_verify_asset(path, abc_md5, 4), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "source fingerprint mismatch");
  CHECK_STATUS(datamunge_datasets_file_digest(path, datamunge_text_of("sha1"), actual), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_file_digest(".", sha, actual), DATAMUNGE_IO_ERROR);
  CHECK(save(path, "", 0));
  CHECK_OK(datamunge_datasets_file_digest(path, md5, actual));
  CHECK_STR(actual, "d41d8cd98f00b204e9800998ecf8427e");
  CHECK_STATUS(datamunge_datasets_verify_asset(path, abc_sha, 0), DATAMUNGE_RUNTIME_ERROR);

  char block[65537];
  for (size_t i = 0; i < sizeof block; ++i) block[i] = (char)(i % 251);
  CHECK(save(path, block, sizeof block));
  CHECK_OK(datamunge_algorithms_sha256_hex(block, sizeof block, expected));
  CHECK_OK(datamunge_datasets_file_digest(path, sha, actual));
  CHECK_STR(actual, expected);
  CHECK_OK(datamunge_algorithms_md5_hex(datamunge_text_n(block, sizeof block), expected));
  CHECK_OK(datamunge_datasets_file_digest(path, md5, actual));
  CHECK_STR(actual, expected);
  fetch_checks(path, abc_sha);
  datamunge_datasets_Staging_free(stage);
  CHECK_STATUS(datamunge_datasets_file_digest(path, sha, actual), DATAMUNGE_IO_ERROR);
  return check_finish();
}
