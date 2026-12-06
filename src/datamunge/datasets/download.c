/** @file download.c
 *  @brief Native dataset transfer, verified cache resolution and image dataset unpacking. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
/** @brief Request regular-file descriptor and permission APIs on POSIX. */
#define _POSIX_C_SOURCE 200809L
#endif
#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
/** @brief Preserve full offsets and file lengths on 32-bit POSIX builds. */
#define _FILE_OFFSET_BITS 64
#endif
#include "download_impl.h"
#include "archive_reader_impl.h"
#include "network_data_impl.h"
#include "rebot_sources.h"
#include "uci_sources.h"
#include "../base/platform/process.h"

#include <datamunge/base/alloc.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

/** @brief A staged dataset operation, including its path within the temporary directory. */
typedef struct DownloadStage {
  datamunge_datasets_Staging* owner; /**< Owns unpublished files. */
  char* path;                       /**< Path to the staged file or directory. */
} DownloadStage;

/** @brief Release the stage and any unpublished files. */
static void release_stage(DownloadStage stage) {
  datamunge_datasets_Staging_free(stage.owner);
  datamunge_free(stage.path);
}

/** @brief Read an ASCII hexadecimal digit or return -1. */
static int hex_digit(unsigned char ch) {
  if (ch >= '0' && ch <= '9') return ch - '0';
  if (ch >= 'A' && ch <= 'F') return 10 + ch - 'A';
  if (ch >= 'a' && ch <= 'f') return 10 + ch - 'a';
  return -1;
}

/** @brief Decode a local file URL, leaving other schemes for curl. */
static datamunge_status file_url_path(const char* url, char** local) {
  *local = NULL;
  const char scheme[] = "file://";
  for (size_t i = 0; i < sizeof scheme - 1; ++i) {
    unsigned char ch = (unsigned char)url[i];
    if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch + ('a' - 'A'));
    if (ch != (unsigned char)scheme[i]) return DATAMUNGE_OK;
  }
  const char* from = url + sizeof scheme - 1;
  if (strncmp(from, "localhost/", 10) == 0) from += 9;
  if (*from != '/')
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unsupported file URL (only local file:///path is allowed): %s", url);
  char* path = datamunge_alloc(strlen(from) + 1);
  if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate local dataset path");
  size_t end = 0;
  while (*from && *from != '?' && *from != '#') {
    int high, low;
    if (*from == '%' && from[1] && from[2] &&
        (high = hex_digit((unsigned char)from[1])) >= 0 &&
        (low = hex_digit((unsigned char)from[2])) >= 0) {
      const int decoded = high * 16 + low;
      if (!decoded) {
        datamunge_free(path);
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unsupported file URL (encoded NUL): %s", url);
      }
      path[end++] = (char)decoded;
      from += 3;
    } else {
      path[end++] = *from++;
    }
  }
  path[end] = '\0';
#ifdef _WIN32
  if (end >= 3 && path[0] == '/' && path[2] == ':') memmove(path, path + 1, end);
#endif
  *local = path;
  return DATAMUNGE_OK;
}

/** @brief Copy a local regular file into the stage with bounded memory. */
static datamunge_status copy_local(const char* url, const char* path, const char* file, size_t max_bytes) {
  uint64_t size;
  FILE* input = datamunge_datasets_open_regular(path, &size);
  if (!input)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "dataset download failed: %s is not a readable local file", url);
  if (max_bytes && size > max_bytes) {
    fclose(input);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "dataset download failed: %s is larger than %zu bytes",
                           url, max_bytes);
  }
  FILE* output = fopen(file, "wb");
  int error = output ? 0 : errno;
  uint64_t total = 0;
  if (output) {
    unsigned char block[65536];
    size_t count;
    while ((count = fread(block, 1, sizeof block, input)) != 0) {
      if (max_bytes && count > max_bytes - total) {
        error = EFBIG;
        break;
      }
      if (fwrite(block, 1, count, output) != count) {
        error = errno ? errno : EIO;
        break;
      }
      total += count;
    }
    if (!error && ferror(input)) error = errno ? errno : EIO;
#ifndef _WIN32
    struct stat info;
    if (!error && (fstat(fileno(input), &info) != 0 || fchmod(fileno(output), info.st_mode & 0777) != 0))
      error = errno;
#endif
    if (fclose(output) != 0 && !error) error = errno ? errno : EIO;
  }
  fclose(input);
  if (error == EFBIG && max_bytes)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "dataset download failed: %s is larger than %zu bytes",
                           url, max_bytes);
  return error ? datamunge_error(DATAMUNGE_RUNTIME_ERROR, "dataset download failed: cannot copy %s: %s",
                                 url, strerror(error)) : DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_transfer(const char* url, const char* file, size_t max_bytes) {
  char* local = NULL;
  DATAMUNGE_TRY(file_url_path(url, &local));
  if (local) {
    const datamunge_status status = copy_local(url, local, file, max_bytes);
    datamunge_free(local);
    return status;
  }
  char limit[32];
  if (max_bytes) datamunge_text_snprintf(limit, sizeof limit, "%zu", max_bytes);
  char* argv[] = {"curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                  "--connect-timeout", "20", "--max-time", "1800", "--proto", "=https,http,file",
                  "--proto-redir", "=https,http", "--output", (char*)file, "--url", (char*)url,
                  max_bytes ? "--max-filesize" : NULL, max_bytes ? limit : NULL, NULL};
  int code = -1;
  const datamunge_process_result result = datamunge_process_run(argv, &code);
  if (result == DATAMUNGE_PROCESS_EXITED && code == 0) return DATAMUNGE_OK;
#ifdef _WIN32
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "dataset download failed (curl exit %d): %s", code, url);
#else
  if (result == DATAMUNGE_PROCESS_START_FAILED)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot start curl to download datasets; install curl and retry");
  if (result == DATAMUNGE_PROCESS_WAIT_FAILED)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot wait for dataset download");
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                         "dataset download failed: %s (check the network connection, or place the "
                         "file at %s in the dataset directory yourself)", url, datamunge_datasets_path_basename(file));
#endif
}

/** @brief Report an offline cache miss using the public downloader diagnostic. */
static datamunge_status require_online(const char* missing) {
  const char* offline = getenv("DATAMUNGE_DATA_OFFLINE");
  return offline && strcmp(offline, "1") == 0
      ? datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                        "dataset file %s is missing and downloads are disabled by DATAMUNGE_DATA_OFFLINE=1", missing)
      : DATAMUNGE_OK;
}

/** @brief Download and check an optional MD5 using the canonical file digest implementation. */
static datamunge_status download_verified(const char* url, const char* file, datamunge_text md5) {
  DATAMUNGE_TRY(datamunge_datasets_transfer(url, file, 0));
  if (!md5.size) return DATAMUNGE_OK;
  char actual[65];
  DATAMUNGE_TRY(datamunge_datasets_file_digest(file, datamunge_text_of("md5"), actual));
  if (md5.size != 32 || memcmp(md5.data, actual, 32) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "checksum mismatch for %s; the download was discarded", url);
  return DATAMUNGE_OK;
}

/** @brief Create a stage next to a target, using that file's basename inside it. */
static datamunge_status stage_for_target(
    const char* target, DownloadStage* stage, datamunge_datasets_AssetFsError report) {
  const char* leaf = datamunge_datasets_path_basename(target);
  char* parent = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(leaf == target ? datamunge_text_of(".")
      : datamunge_text_n(target, (size_t)(leaf - target)), &parent));
  const datamunge_status status = datamunge_datasets_download_stage(parent, leaf, &stage->owner, &stage->path, report);
  datamunge_free(parent);
  return status;
}

/** @brief Stage and publish one file whose destination is currently missing. */
static datamunge_status download_missing(
    const char* url, const char* destination, datamunge_text md5, datamunge_datasets_AssetFsError report) {
  DownloadStage stage = {0};
  datamunge_status status = stage_for_target(destination, &stage, report);
  if (status == DATAMUNGE_OK) status = download_verified(url, stage.path, md5);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_publish_cached(stage.path, destination, report);
  release_stage(stage);
  return status;
}

datamunge_status datamunge_datasets_download_file_with_errors(
    const char* url, const char* destination, datamunge_text md5, datamunge_datasets_AssetFsError report) {
  if (!url || !destination || (md5.size && !md5.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing dataset URL, destination or digest");
  bool cached;
  DATAMUNGE_TRY(datamunge_datasets_is_regular(destination, &cached, report));
  if (cached) return DATAMUNGE_OK;
  DATAMUNGE_TRY(require_online(destination));
  return download_missing(url, destination, md5, report);
}

datamunge_status datamunge_datasets_download_file(const char* url, const char* destination, datamunge_text md5) {
  return datamunge_datasets_download_file_with_errors(url, destination, md5, NULL);
}

/** @brief Pinned remote source descriptor with an MD5 fingerprint. */
typedef struct Remote {
  const char* url; /**< Upstream URL. */
  const char* md5; /**< Required lowercase MD5. */
} Remote;

/** @brief Diamonds CSV at the original pinned ggplot2 revision. */
static const Remote diamonds = {
    "https://raw.githubusercontent.com/tidyverse/ggplot2/4c678917393c807090f8c1168ac8d6483390a529/data-raw/diamonds.csv",
    "4d3d1d4bbad5e0806dbaec425cf90196"};

/** @brief 1990 census housing CSV at the pinned training-data revision. */
static const Remote housing = {
    "https://raw.githubusercontent.com/ageron/handson-ml2/aa555aa16b9d0af6c84e67c7757f3317d05acb12/datasets/housing/housing.csv",
    "d1c47305887e2252bf1ccbd74ff159a6"};

/** @brief Norvig's three original puzzle collections. */
static const Remote sudoku[] = {
    {"https://norvig.com/easy50.txt", "a0111712232d314f72683d55ccfcc092"},
    {"https://norvig.com/top95.txt", "3dd7cba557d55fc0df8cbf9817e06d15"},
    {"https://norvig.com/hardest.txt", "2d25727dd1d99775c1a5339cf64000ce"}};

/** @brief Shared filenames of the four decompressed IDX arrays. */
static const char* const idx_names[] = {
    "train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"};

/** @brief Fingerprints of the gzipped MNIST IDX arrays. */
static const char* const mnist_md5[] = {
    "f68b3c2dcbeaaa9fbdd348bbdeb94873", "d53e105ee54ea40749a09fcbcd1e9432",
    "9fb629c4189551a2d022fa330f9573f3", "ec29112dd5afa0611ce80d1b7f02629c"};

/** @brief Fingerprints of the gzipped Fashion-MNIST IDX arrays. */
static const char* const fashion_md5[] = {
    "8d4fb7e6c68d591d4c3dfef9ec88bf0d", "25c81989df183df01b3e8a0aad5dffbe",
    "bef4ecab320f06d8554ea6380940ec79", "bb300cfdad3c16e7a12a480ee83cd310"};

/** @brief Resolve the effective URL, preserving the legacy mirror basename layout. */
static datamunge_status source_url(const char* dataset, const char* original, char** url) {
  const char* mirror = getenv("DATAMUNGE_DATA_MIRROR");
  if (!mirror || !*mirror) return datamunge_text_dup(datamunge_text_of(original), url);
  const char* base = strrchr(original, '/');
  datamunge_text_buffer text = {0};
  datamunge_text_appendf(&text, "%s%s%s/%s", mirror, mirror[strlen(mirror) - 1] == '/' ? "" : "/",
                         dataset, base ? base + 1 : original);
  return datamunge_text_take(&text, url);
}

/** @brief Ensure a legacy cache file exists, verifying pinned bytes on new transfers. */
static datamunge_status ensure_file(
    const char* dataset, Remote remote, const char* target, datamunge_datasets_AssetFsError report) {
  bool cached;
  DATAMUNGE_TRY(datamunge_datasets_is_regular(target, &cached, report));
  if (cached) return DATAMUNGE_OK;
  DATAMUNGE_TRY(require_online(target));
  char* url = NULL;
  DATAMUNGE_TRY(source_url(dataset, remote.url, &url));
  fprintf(stderr, "datamunge: downloading %s from %s\n", dataset, url);
  const datamunge_status status = download_missing(url, target, datamunge_text_of(remote.md5), report);
  datamunge_free(url);
  return status;
}

/** @brief Remap changed or unreadable pinned files to the dataset-specific diagnostic. */
static datamunge_status verify_pinned(const char* path, const char* sha, uint64_t size, const char* kind) {
  const datamunge_status status = datamunge_datasets_verify_asset(path, datamunge_text_of(sha), size);
  if (status == DATAMUNGE_OK || status == DATAMUNGE_NO_MEMORY) return status;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s fingerprint mismatch: %s", kind, path);
}

/** @brief Verify the existing pinned file or stage, check and publish its remote source. */
static datamunge_status ensure_pinned(
    const char* dataset, const char* original, const char* target, const char* sha, uint64_t size, size_t max_bytes,
    const char* kind, datamunge_datasets_AssetFsError report) {
  bool cached;
  DATAMUNGE_TRY(datamunge_datasets_is_regular(target, &cached, report));
  if (cached) return verify_pinned(target, sha, size, kind);
  DATAMUNGE_TRY(require_online(target));
  char* url = NULL;
  DownloadStage stage = {0};
  datamunge_status status = source_url(dataset, original, &url);
  if (status == DATAMUNGE_OK) status = stage_for_target(target, &stage, report);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_transfer(url, stage.path, max_bytes);
  if (status == DATAMUNGE_OK) status = verify_pinned(stage.path, sha, size, kind);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_publish_cached(stage.path, target, report);
  if (status == DATAMUNGE_OK) status = verify_pinned(target, sha, size, kind);
  release_stage(stage);
  datamunge_free(url);
  return status;
}

/** @brief Preserve pinned asset paths and fingerprints for the DevArm cache. */
static datamunge_status ensure_rebot(const char* dir, datamunge_datasets_AssetFsError report) {
  const datamunge_datasets_RebotManifest* manifest = datamunge_datasets_rebot_manifest();
  for (size_t i = 0; i < manifest->count; ++i) {
    const datamunge_datasets_RebotSource* asset = &manifest->files[i];
    char* target = NULL;
    DATAMUNGE_TRY(datamunge_datasets_join_path(dir, datamunge_text_of(asset->path), &target));
    datamunge_text_buffer original = {0};
    datamunge_text_appendf(&original, "https://raw.githubusercontent.com/Seeed-Projects/reBot-DevArm/%s/%s",
                           manifest->revision, asset->path);
    datamunge_status status = original.failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate DevArm source URL")
        : ensure_pinned("rebot_devarm", original.data, target, asset->sha256, asset->size, 0, "DevArm asset", report);
    datamunge_text_buffer_free(&original);
    datamunge_free(target);
    if (status != DATAMUNGE_OK) return status;
  }
  return DATAMUNGE_OK;
}

/** @brief Stream an IDX gzip member into its staging file. */
static datamunge_status decompress_idx(const char* input, const char* output) {
  uint64_t size = 0;
  FILE* source = datamunge_datasets_open_regular(input, &size);
  if (!source) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot read dataset file %s", input);
  FILE* file = NULL;
  datamunge_datasets_ArchiveStream* stream = NULL;
  datamunge_status status = datamunge_datasets_ArchiveStream_open(datamunge_datasets_read_file_at, source, 0, size,
                                                                  DATAMUNGE_DATASETS_ARCHIVE_GZIP, &stream);
  if (status == DATAMUNGE_OK) {
    file = fopen(output, "wb");
    if (!file) status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot write dataset file %s", output);
  } else if (status != DATAMUNGE_NO_MEMORY) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid gzip file %s", input);
  }
  if (file) {
    unsigned char block[65536];
    uint64_t expanded = 0;
    for (;;) {
      size_t count;
      status = datamunge_datasets_ArchiveStream_read(stream, block, sizeof block, &count);
      if (status != DATAMUNGE_OK) {
        if (status != DATAMUNGE_NO_MEMORY)
          status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid gzip file %s", input);
        break;
      }
      if (!count) break;
      // The original IDX cache expected one gzip member with a 32-bit expanded size.
      if (count > UINT32_MAX - expanded) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid gzip file %s", input);
        break;
      }
      expanded += count;
      if (fwrite(block, 1, count, file) != count) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot write dataset file %s", output);
        break;
      }
    }
    if (fclose(file) != 0 && status == DATAMUNGE_OK)
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot write dataset file %s", output);
  }
  datamunge_datasets_ArchiveStream_free(stream);
  fclose(source);
  return status;
}

/** @brief Ensure one decompressed IDX file, reusing preexisting gzip bytes if present. */
static datamunge_status ensure_idx_file(
    const char* dir, const char* dataset, const char* base, const char* name, const char* md5,
    datamunge_datasets_AssetFsError report) {
  char* plain = NULL;
  char* gzip = NULL;
  DownloadStage stage = {0};
  DATAMUNGE_TRY(datamunge_datasets_join_path(dir, datamunge_text_of(name), &plain));
  bool cached;
  datamunge_status status = datamunge_datasets_is_regular(plain, &cached, report);
  if (status == DATAMUNGE_OK && !cached) {
    char compressed[48];
    datamunge_text_snprintf(compressed, sizeof compressed, "%s.gz", name);
    status = datamunge_datasets_join_path(dir, datamunge_text_of(compressed), &gzip);
    char url[160];
    datamunge_text_snprintf(url, sizeof url, "%s%s", base, compressed);
    if (status == DATAMUNGE_OK) status = ensure_file(dataset, (Remote){url, md5}, gzip, report);
    if (status == DATAMUNGE_OK)
      status = datamunge_datasets_download_stage(dir, name, &stage.owner, &stage.path, report);
    if (status == DATAMUNGE_OK) status = decompress_idx(gzip, stage.path);
    if (status == DATAMUNGE_OK) status = datamunge_datasets_publish_cached(stage.path, plain, report);
  }
  release_stage(stage);
  datamunge_free(gzip);
  datamunge_free(plain);
  return status;
}

/** @brief Ensure all IDX files for the selected MNIST-format dataset. */
static datamunge_status ensure_idx(
    const char* dir, const char* dataset, bool fashion, datamunge_datasets_AssetFsError report) {
  const char* base = fashion
      ? "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
      : "https://ossci-datasets.s3.amazonaws.com/mnist/";
  const char* const* md5 = fashion ? fashion_md5 : mnist_md5;
  for (size_t i = 0; i < sizeof idx_names / sizeof idx_names[0]; ++i)
    DATAMUNGE_TRY(ensure_idx_file(dir, dataset, base, idx_names[i], md5[i], report));
  return DATAMUNGE_OK;
}

/** @brief CIFAR-10's six uncompressed batches. */
static const char* const cifar10_files[] = {
    "data_batch_1.bin", "data_batch_2.bin", "data_batch_3.bin",
    "data_batch_4.bin", "data_batch_5.bin", "test_batch.bin"};

/** @brief CIFAR-100's two uncompressed batches. */
static const char* const cifar100_files[] = {"train.bin", "test.bin"};

/** @brief Publish one already extracted CIFAR member under its historical flat filename. */
static datamunge_status publish_cifar_member(
    const char* stage, const char* member, const char* target, datamunge_datasets_AssetFsError report) {
  char* file = NULL;
  DATAMUNGE_TRY(datamunge_datasets_join_path(stage, datamunge_text_of(member), &file));
  const datamunge_status status = datamunge_datasets_publish_cached(file, target, report);
  datamunge_free(file);
  return status;
}

/** @brief Fetch the pinned CIFAR archive, extract the expected files and publish the complete batches. */
static datamunge_status ensure_cifar(const char* dir, bool cifar100, datamunge_datasets_AssetFsError report) {
  const char* const* files = cifar100 ? cifar100_files : cifar10_files;
  const size_t count = cifar100 ? sizeof cifar100_files / sizeof cifar100_files[0]
                                : sizeof cifar10_files / sizeof cifar10_files[0];
  const char* dataset = cifar100 ? "cifar100" : "cifar10";
  const char* folder = cifar100 ? "cifar-100-binary" : "cifar-10-batches-bin";
  const char* archive = cifar100 ? "cifar-100-binary.tar.gz" : "cifar-10-binary.tar.gz";
  const char* md5 = cifar100 ? "03b5dce01913d631647c71ecec9e9cb8" : "c32a1d4ab5d03f1284b67883e8d87530";
  char* target[6] = {0};
  char* archive_path = NULL;
  char* url = NULL;
  DownloadStage stage = {0};
  datamunge_status status = DATAMUNGE_OK;
  bool all_cached = true;
  for (size_t i = 0; i < count; ++i) {
    status = datamunge_datasets_join_path(dir, datamunge_text_of(files[i]), &target[i]);
    if (status != DATAMUNGE_OK) goto done;
    bool cached = false;
    status = datamunge_datasets_is_regular(target[i], &cached, report);
    if (status != DATAMUNGE_OK) goto done;
    all_cached = all_cached && cached;
  }
  if (all_cached) goto done;
  status = require_online(target[0]);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_datasets_download_stage(dir, "", &stage.owner, &stage.path, report);
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_join_path(stage.path, datamunge_text_of(archive), &archive_path);
  if (status != DATAMUNGE_OK) goto done;
  char original[96];
  datamunge_text_snprintf(original, sizeof original, "https://www.cs.toronto.edu/~kriz/%s", archive);
  const char* mirror = getenv("DATAMUNGE_DATA_MIRROR");
  const bool try_toronto = !cifar100 && (!mirror || !*mirror);
  if (try_toronto)
    status = datamunge_text_dup(
        datamunge_text_of("https://storage.googleapis.com/mirror.tensorflow.org/www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"), &url);
  else
    status = source_url(dataset, original, &url);
  if (status != DATAMUNGE_OK) goto done;
  fprintf(stderr, "datamunge: downloading %s (~160 MB) from %s\n", dataset, url);
  status = download_verified(url, archive_path, datamunge_text_of(md5));
  if ((status == DATAMUNGE_RUNTIME_ERROR || status == DATAMUNGE_IO_ERROR) && try_toronto) {
    fprintf(stderr, "datamunge: mirror failed, trying %s\n", original);
    status = download_verified(original, archive_path, datamunge_text_of(md5));
  }
  if (status != DATAMUNGE_OK) goto done;
  char member[6][64];
  datamunge_text requested[6];
  for (size_t i = 0; i < count; ++i) {
    datamunge_text_snprintf(member[i], sizeof member[i], "%s/%s", folder, files[i]);
    requested[i] = datamunge_text_of(member[i]);
  }
  status = datamunge_datasets_extract_archive_with_errors(
      archive_path, stage.path, requested, count, 256ULL * 1024 * 1024, report);
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    status = publish_cifar_member(stage.path, member[i], target[i], report);
done:
  release_stage(stage);
  datamunge_free(archive_path);
  datamunge_free(url);
  for (size_t i = 0; i < count; ++i) datamunge_free(target[i]);
  return status;
}

/** @brief Cache directory and filesystem error adapter for the native karate sequence. */
typedef struct KarateCache {
  const char* directory;                  /**< Absolute normalized cache path. */
  datamunge_datasets_AssetFsError report; /**< Optional adapter. */
} KarateCache;

/** @brief Fetch and verify the original karate archive. */
static datamunge_status acquire_karate_archive(void* context, const datamunge_datasets_KarateSource* source) {
  const KarateCache* cache = context;
  char* archive = NULL;
  DATAMUNGE_TRY(datamunge_datasets_join_path(cache->directory, datamunge_text_of(source->archive_name), &archive));
  const datamunge_status status = datamunge_datasets_fetch_asset_with_errors(
      source->url, archive, datamunge_text_of(source->archive_sha), source->archive_bytes,
      datamunge_text_of("karate_club"), NULL, NULL, cache->report);
  datamunge_free(archive);
  return status;
}

/** @brief Check the digest of one previously extracted karate member. */
static datamunge_status verify_karate_member(void* context, const char* name, const char* sha, bool* exists) {
  const KarateCache* cache = context;
  char* path = NULL;
  DATAMUNGE_TRY(datamunge_datasets_join_path(cache->directory, datamunge_text_of(name), &path));
  datamunge_status status = datamunge_datasets_path_exists(path, exists, cache->report);
  if (status == DATAMUNGE_OK && *exists) {
    char actual[65];
    status = datamunge_datasets_file_digest(path, datamunge_text_of("sha256"), actual);
    if (status == DATAMUNGE_OK && strcmp(actual, sha) != 0)
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "karate_club: changed cached member %s", path);
  }
  datamunge_free(path);
  return status;
}

/** @brief Extract the two pinned members using the bounded native archive reader. */
static datamunge_status extract_karate_archive(void* context, const datamunge_datasets_KarateSource* source) {
  const KarateCache* cache = context;
  char* archive = NULL;
  DATAMUNGE_TRY(datamunge_datasets_join_path(cache->directory, datamunge_text_of(source->archive_name), &archive));
  const datamunge_text names[] = {datamunge_text_of(source->graph_name), datamunge_text_of(source->readme_name)};
  const datamunge_status status = datamunge_datasets_extract_archive_with_errors(
      archive, cache->directory, names, 2, source->unpacked_limit, cache->report);
  datamunge_free(archive);
  return status;
}

#ifndef _WIN32
/** @brief Normalize an absolute POSIX path lexically, as in the historical karate cache API. */
static void normalize_absolute(char* path) {
  size_t used = 1;
  const char* input = path + 1;
  bool trailing = false;
  while (*input) {
    while (*input == '/') ++input;
    if (!*input) break;
    const char* end = input;
    while (*end && *end != '/') ++end;
    const size_t num = (size_t)(end - input);
    trailing = *end == '/';
    if (num == 1 && input[0] == '.') {
      trailing = true;
    } else if (num == 2 && input[0] == '.' && input[1] == '.') {
      while (used > 1 && path[used - 1] != '/') --used;
      if (used > 1) --used;
      trailing = true;
    } else {
      if (used > 1) path[used++] = '/';
      memmove(path + used, input, num);
      used += num;
    }
    input = end;
  }
  if (trailing && used > 1) path[used++] = '/';
  path[used] = '\0';
}
#endif

datamunge_status datamunge_datasets_fetch_karate_cache(
    const char* directory, char** out, datamunge_datasets_AssetFsError report) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing karate cache output");
  *out = NULL;
  if (!directory) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing karate cache directory");
  char* root = NULL;
  DATAMUNGE_TRY(datamunge_datasets_absolute_path(directory, &root, report));
#ifndef _WIN32
  normalize_absolute(root);
#endif
  KarateCache cache = {root, report};
  const datamunge_datasets_KarateCacheOps ops = {acquire_karate_archive, verify_karate_member, extract_karate_archive};
  const datamunge_status status = datamunge_datasets_karate_prepare(&ops, &cache);
  if (status == DATAMUNGE_OK) *out = root;
  else datamunge_free(root);
  return status;
}

datamunge_status datamunge_datasets_data_home(char** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing dataset cache output");
  *out = NULL;
  const char* dir = getenv("DATAMUNGE_DATA_DIR");
  if (dir && *dir) return datamunge_text_dup(datamunge_text_of(dir), out);
  dir = getenv("XDG_CACHE_HOME");
  if (dir && *dir) return datamunge_datasets_join_path(dir, datamunge_text_of("datamunge/datasets"), out);
  dir = getenv("HOME");
  if (dir && *dir) return datamunge_datasets_join_path(dir, datamunge_text_of(".cache/datamunge/datasets"), out);
#ifdef _WIN32
  dir = getenv("LOCALAPPDATA");
  if (dir && *dir) return datamunge_datasets_join_path(dir, datamunge_text_of("datamunge/datasets"), out);
#endif
  return datamunge_text_dup(datamunge_text_of("build/datasets"), out);
}

/** @brief Dataset categories used in the native dispatch. */
typedef enum Builtin {
  HOUSING,       /**< California housing table. */
  CIFAR10,       /**< CIFAR-10 binary batches. */
  CIFAR100,      /**< CIFAR-100 binary batches. */
  DIAMONDS,      /**< Diamonds table. */
  FASHION_MNIST, /**< Fashion-MNIST IDX files. */
  KARATE_CLUB,   /**< Original karate GML graph archive. */
  MNIST,         /**< MNIST IDX files. */
  REBOT,        /**< DevArm mesh and manifest cache. */
  SUDOKU,        /**< Norvig's collections. */
  UNKNOWN        /**< Unregistered dataset name. */
} Builtin;

/** @brief Canonical spellings in Builtin enumeration order. */
static const char* const builtin_names[] = {
    "california_housing", "cifar10", "cifar100", "diamonds", "fashion_mnist",
    "karate_club", "mnist", "rebot_devarm", "sudoku"};

/** @brief Compare two borrowed names in ASCII lexicographic order. */
static int sort_names(const void* first, const void* second) {
  return strcmp(*(const char* const*)first, *(const char* const*)second);
}

datamunge_status datamunge_datasets_downloadable(const char*** names, size_t* count) {
  if (names) *names = NULL;
  if (count) *count = 0;
  if (!names || !count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing downloadable dataset output");
  size_t uci_count = 0;
  const datamunge_datasets_UciSource* uci = datamunge_datasets_uci_sources(&uci_count);
  const size_t total = UNKNOWN + uci_count;
  const char** list = datamunge_calloc(total, sizeof *list);
  if (!list) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate downloadable dataset list");
  memcpy(list, builtin_names, sizeof builtin_names);
  for (size_t i = 0; i < uci_count; ++i) list[UNKNOWN + i] = uci[i].name;
  qsort(list, total, sizeof *list, sort_names);
  *names = list;
  *count = total;
  return DATAMUNGE_OK;
}

/** @brief Resolve the user-provided cache directory or the default for a canonical name. */
static datamunge_status resolve_directory(const char* directory, const char* name, char** out) {
  if (*directory) return datamunge_text_dup(datamunge_text_of(directory), out);
  char* cache = NULL;
  DATAMUNGE_TRY(datamunge_datasets_data_home(&cache));
  const datamunge_status status = datamunge_datasets_join_path(cache, datamunge_text_of(name), out);
  datamunge_free(cache);
  return status;
}

/** @brief Populate a directory-returning dataset. */
static datamunge_status ensure_directory_dataset(
    Builtin builtin, const char* name, const char* dir, datamunge_datasets_AssetFsError report) {
  switch (builtin) {
    case REBOT:
      return ensure_rebot(dir, report);
    case MNIST:
    case FASHION_MNIST:
      return ensure_idx(dir, name, builtin == FASHION_MNIST, report);
    case CIFAR10:
    case CIFAR100:
      return ensure_cifar(dir, builtin == CIFAR100, report);
    case SUDOKU:
      for (size_t i = 0; i < sizeof sudoku / sizeof sudoku[0]; ++i) {
        const char* leaf = strrchr(sudoku[i].url, '/') + 1;
        char* target = NULL;
        DATAMUNGE_TRY(datamunge_datasets_join_path(dir, datamunge_text_of(leaf), &target));
        const datamunge_status status = ensure_file(name, sudoku[i], target, report);
        datamunge_free(target);
        if (status != DATAMUNGE_OK) return status;
      }
      return DATAMUNGE_OK;
    default:
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "invalid directory dataset dispatch");
  }
}

datamunge_status datamunge_datasets_fetch_with_errors(
    const char* name, const char* directory, char** out, datamunge_datasets_AssetFsError report) {
  if (out) *out = NULL;
  if (!name || !directory || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing dataset name, directory or output");
  const datamunge_datasets_UciSource* uci = datamunge_datasets_find_uci(datamunge_text_of(name));
  Builtin builtin = UNKNOWN;
  if (!uci) {
    for (int i = 0; i < UNKNOWN; ++i)
      if (strcmp(name, builtin_names[i]) == 0) {
        builtin = (Builtin)i;
        break;
      }
    if (builtin == UNKNOWN)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown downloadable dataset \"%s\"; see datasets::downloadable()", name);
  }
  char* dir = NULL;
  DATAMUNGE_TRY(resolve_directory(directory, uci ? uci->name : name, &dir));
  datamunge_status status;
  if (uci || builtin == DIAMONDS || builtin == HOUSING) {
    const char* leaf = uci ? "data.csv" : builtin == DIAMONDS ? "diamonds.csv" : "california_housing.csv";
    char* file = NULL;
    status = datamunge_datasets_join_path(dir, datamunge_text_of(leaf), &file);
    if (status == DATAMUNGE_OK) {
      if (uci)
        status = ensure_pinned(uci->name, uci->url, file, uci->sha256, uci->bytes, uci->bytes, "UCI dataset", report);
      else
        status = ensure_file(name, builtin == DIAMONDS ? diamonds : housing, file, report);
    }
    if (status == DATAMUNGE_OK) *out = file;
    else datamunge_free(file);
  } else if (builtin == KARATE_CLUB) {
    status = datamunge_datasets_fetch_karate_cache(dir, out, report);
  } else {
    status = ensure_directory_dataset(builtin, name, dir, report);
    if (status == DATAMUNGE_OK) {
      *out = dir;
      dir = NULL;
    }
  }
  datamunge_free(dir);
  return status;
}

datamunge_status datamunge_datasets_fetch(const char* name, const char* directory, char** out) {
  return datamunge_datasets_fetch_with_errors(name, directory, out, NULL);
}
