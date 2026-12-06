/** @file assets.c
 *  @brief Native dataset fingerprinting, validation and archive extraction. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
/** @brief Request the POSIX descriptor and stream APIs. */
#define _POSIX_C_SOURCE 200809L
#endif
#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
/** @brief Preserve file sizes above the 32-bit offset range. */
#define _FILE_OFFSET_BITS 64
#endif
#include "assets_impl.h"
#include "archive_reader_impl.h"
#include "download_impl.h"
#include "staging.h"

#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/algorithms/md5.h>
#include <datamunge/algorithms/sha256.h>
#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/containers.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

/** @brief Compare an entire bounded name with a literal. */
static bool matches(datamunge_text name, const char* literal) {
  return name.data && name.size == strlen(literal) && memcmp(name.data, literal, name.size) == 0;
}

/** @brief Check the spelling of a lowercase SHA-256 or MD5 digest. */
static bool digest_valid(datamunge_text digest) {
  if (!digest.data || (digest.size != 32 && digest.size != 64)) return false;
  for (size_t i = 0; i < digest.size; ++i) {
    const char ch = digest.data[i];
    if ((ch < '0' || ch > '9') && (ch < 'a' || ch > 'f')) return false;
  }
  return true;
}

datamunge_status datamunge_datasets_validate_asset_request(datamunge_text digest, datamunge_text dataset) {
  if (!digest_valid(digest))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected lowercase SHA256 or MD5 digest");
  if (!dataset.size) return DATAMUNGE_OK;
  if (!dataset.data || matches(dataset, ".") || matches(dataset, "..") ||
      memchr(dataset.data, 0, dataset.size) ||
      memchr(dataset.data, '/', dataset.size) || memchr(dataset.data, '\\', dataset.size) ||
      memchr(dataset.data, ':', dataset.size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid mirror dataset name");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_validate_archive_path(datamunge_text name) {
  const int shown = name.size > INT_MAX ? INT_MAX : (int)name.size;
  if (!name.data || !name.size || name.data[0] == '/' || memchr(name.data, 0, name.size) ||
      memchr(name.data, '\\', name.size) || memchr(name.data, ':', name.size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unsafe archive path: %.*s",
                           shown, name.data ? name.data : "");
  for (size_t start = 0; start < name.size;) {
    size_t end = start;
    while (end < name.size && name.data[end] != '/') ++end;
#ifdef _WIN32
    if (end > start && (name.data[end - 1] == ' ' || name.data[end - 1] == '.') &&
        !(end - start == 1 && name.data[start] == '.') &&
        !(end - start == 2 && memcmp(name.data + start, "..", 2) == 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unsafe archive path: %.*s", shown, name.data);
#endif
    if (end - start == 2 && memcmp(name.data + start, "..", 2) == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "archive traversal: %.*s", shown, name.data);
    if (end == name.size) break;
    start = end + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Open a regular file and measure the same descriptor used for hashing. */
FILE* datamunge_datasets_open_regular(const char* path, uint64_t* size) {
#ifdef _WIN32
  const int fd = _open(path, _O_RDONLY | _O_BINARY | _O_NOINHERIT);
  if (fd < 0) return NULL;
  struct _stat64 info;
  if (_fstat64(fd, &info) == 0 && (info.st_mode & _S_IFMT) == _S_IFREG && info.st_size >= 0) {
    FILE* file = _fdopen(fd, "rb");
    if (file) {
      *size = (uint64_t)info.st_size;
      return file;
    }
  }
  _close(fd);
#else
  const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) return NULL;
  struct stat info;
  if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= 0) {
    FILE* file = fdopen(fd, "rb");
    if (file) {
      *size = (uint64_t)info.st_size;
      return file;
    }
  }
  close(fd);
#endif
  return NULL;
}

/** @brief Read exactly one sequential SHA-256 block or report a short input stream. */
static datamunge_status read_sha(void* user, size_t offset, char* data, size_t size) {
  (void)offset;
  return fread(data, 1, size, (FILE*)user) == size ? DATAMUNGE_OK : DATAMUNGE_IO_ERROR;
}

/** @brief Compute MD5 from exactly the indicated number of bytes. */
static datamunge_status read_md5(FILE* file, size_t bytes, char out[65]) {
  char block[65536];
  datamunge_algorithms_MD5Context context;
  datamunge_algorithms_MD5Context_init(&context);
  while (bytes) {
    const size_t size = bytes < sizeof block ? bytes : sizeof block;
    if (fread(block, 1, size, file) != size) return DATAMUNGE_IO_ERROR;
    datamunge_algorithms_MD5Context_update(&context, block, size);
    bytes -= size;
  }
  uint8_t digest[DATAMUNGE_MD5_DIGEST_SIZE];
  datamunge_algorithms_MD5Context_final(&context, digest);
  datamunge_algorithms_md5_digest_hex(digest, out);
  return DATAMUNGE_OK;
}

/** @brief Measure and hash a file, optionally checking the length before reading. */
static datamunge_status fingerprint(const char* path, bool sha, uint64_t bytes, char out[65]) {
  if (!path || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing file digest path or output");
  uint64_t actual = 0;
  FILE* file = datamunge_datasets_open_regular(path, &actual);
  if (!file) return datamunge_error(DATAMUNGE_IO_ERROR, "cannot hash %s", path);
  datamunge_status status;
  if (bytes && actual != bytes)
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "source fingerprint mismatch: %s", path);
  else if (actual > SIZE_MAX)
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "file digest exceeds size capacity");
  else
    status = sha ? datamunge_algorithms_sha256_stream_hex((size_t)actual, read_sha, file, out)
                 : read_md5(file, (size_t)actual, out);
  fclose(file);
  if (status == DATAMUNGE_IO_ERROR) return datamunge_error(status, "digest read failed: %s", path);
  return status;
}

datamunge_status datamunge_datasets_file_digest(const char* path, datamunge_text algorithm, char out[65]) {
  const bool sha = matches(algorithm, "sha256");
  if (!sha && !matches(algorithm, "md5"))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected sha256 or md5");
  return fingerprint(path, sha, 0, out);
}

datamunge_status datamunge_datasets_verify_asset(const char* path, datamunge_text digest, uint64_t bytes) {
  if (!digest_valid(digest))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected lowercase SHA256 or MD5 digest");
  char computed[65];
  DATAMUNGE_TRY(fingerprint(path, digest.size == 64, bytes, computed));
  if (!matches(digest, computed))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "source fingerprint mismatch: %s", path);
  return DATAMUNGE_OK;
}

/** @brief Append a path component, keeping the parent's absolute spelling. */
datamunge_status datamunge_datasets_join_path(const char* parent, datamunge_text name, char** out) {
  const size_t length = strlen(parent);
  if (length > SIZE_MAX - 2 || name.size > SIZE_MAX - length - 2)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "extraction path is too long");
  char* path = datamunge_alloc(length + name.size + 2);
  if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate extraction path");
  memcpy(path, parent, length);
  size_t end = length;
  if (length && parent[length - 1] != '/'
#ifdef _WIN32
      && parent[length - 1] != '\\'
#endif
  ) path[end++] = '/';
  memcpy(path + end, name.data, name.size);
  path[end + name.size] = '\0';
  *out = path;
  return DATAMUNGE_OK;
}

/** @brief Record or translate a native filesystem failure. */
static datamunge_status asset_fs_error(
    datamunge_datasets_AssetFsError report, const char* operation,
    const char* first, const char* second, int code) {
  if (report) return report(operation, first, second, code);
  if (second)
    return datamunge_error(DATAMUNGE_IO_ERROR, "%s: %s -> %s (system error %d)", operation, first, second, code);
  return datamunge_error(DATAMUNGE_IO_ERROR, "%s: %s (system error %d)", operation, first, code);
}

/** @brief Resolve a path against the current directory without following symlinks. */
datamunge_status datamunge_datasets_absolute_path(
    const char* directory, char** out, datamunge_datasets_AssetFsError report) {
  if (!*directory)
    return asset_fs_error(report, "cannot make absolute path", directory, NULL,
#ifdef _WIN32
                               ERROR_INVALID_PARAMETER);
#else
                               EINVAL);
#endif
#ifdef _WIN32
  const DWORD capacity = GetFullPathNameA(directory, 0, NULL, NULL);
  if (!capacity) return asset_fs_error(report, "cannot make absolute path", directory, NULL, (int)GetLastError());
  char* absolute = datamunge_alloc(capacity);
  if (!absolute) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate extraction directory");
  const DWORD actual = GetFullPathNameA(directory, capacity, absolute, NULL);
  if (!actual || actual >= capacity) {
    const int error = actual ? ERROR_INSUFFICIENT_BUFFER : (int)GetLastError();
    datamunge_free(absolute);
    return asset_fs_error(report, "cannot make absolute path", directory, NULL, error);
  }
  *out = absolute;
  return DATAMUNGE_OK;
#else
  if (directory[0] == '/') return datamunge_text_dup(datamunge_text_of(directory), out);
  for (size_t capacity = 256; capacity <= SIZE_MAX / 2; capacity *= 2) {
    char* cwd = datamunge_alloc(capacity);
    if (!cwd) break;
    if (getcwd(cwd, capacity)) {
      const datamunge_status status = datamunge_datasets_join_path(cwd, datamunge_text_of(directory), out);
      datamunge_free(cwd);
      return status;
    }
    const int error = errno;
    datamunge_free(cwd);
    if (error != ERANGE)
      return asset_fs_error(report, "cannot make absolute path", directory, NULL, error);
  }
  return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate extraction directory");
#endif
}

/** @brief Recognize a separator in a native path. */
static bool path_separator(char ch) {
#ifdef _WIN32
  if (ch == '\\') return true;
#endif
  return ch == '/';
}

/** @brief Locate the first component after a POSIX root, drive root or network share. */
static char* first_component(char* path) {
#ifdef _WIN32
  if (path_separator(path[0]) && path_separator(path[1])) {
    char* component = path + 2;
    for (int i = 0; i < 2; ++i) {
      while (*component && !path_separator(*component)) ++component;
      if (*component) ++component;
    }
    return component;
  }
  return path + 3;
#else
  return path + 1;
#endif
}

/** @brief Inspect one existing path or create one directory, rejecting links first. */
static datamunge_status check_component(
    const char* path, bool create, bool reject_links, datamunge_datasets_AssetFsError report) {
#ifdef _WIN32
  DWORD attributes = GetFileAttributesA(path);
  int create_error = ERROR_ALREADY_EXISTS;
  if (create && attributes == INVALID_FILE_ATTRIBUTES) {
    if (CreateDirectoryA(path, NULL)) return DATAMUNGE_OK;
    create_error = (int)GetLastError();
    attributes = GetFileAttributesA(path);
  }
  if (reject_links && attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "symlink in extraction path: %s", path);
  if (!create && attributes == INVALID_FILE_ATTRIBUTES) {
    const DWORD error = GetLastError();
    if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND && error != ERROR_DIRECTORY)
      return asset_fs_error(report, "symlink_status", path, NULL, (int)error);
  }
  if (create && (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY)))
    return asset_fs_error(report, "cannot create directories", path, NULL, create_error);
#else
  struct stat info;
  int status = reject_links ? lstat(path, &info) : stat(path, &info);
  int error = status != 0 ? errno : ENOTDIR;
  if (create && status != 0 && error == ENOENT) {
    if (mkdir(path, 0777) == 0) return DATAMUNGE_OK;
    error = errno;
    status = reject_links ? lstat(path, &info) : stat(path, &info);
  }
  if (reject_links && status == 0 && S_ISLNK(info.st_mode))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "symlink in extraction path: %s", path);
  if (!create && status != 0 && error != ENOENT && error != ENOTDIR)
    return asset_fs_error(report, "symlink_status", path, NULL, error);
  if (create && (status != 0 || !S_ISDIR(info.st_mode)))
    return asset_fs_error(report, "cannot create directories", path, NULL, error);
#endif
  return DATAMUNGE_OK;
}

/** @brief Inspect every component, optionally creating its parents or the complete path. */
static datamunge_status walk_destination(
    char* path, bool create, bool leaf, bool reject_links, datamunge_datasets_AssetFsError report) {
  char* component = first_component(path);
  while (*component) {
    while (path_separator(*component)) ++component;
    if (!*component) break;
    while (*component && !path_separator(*component)) ++component;
    const char separator = *component;
    if (!separator && !leaf) break;
    *component = '\0';
    const datamunge_status status = check_component(path, create, reject_links, report);
    *component = separator;
    if (status != DATAMUNGE_OK) return status;
  }
  return DATAMUNGE_OK;
}

/** @brief Create a temporary directory and obtain the path of a staged file inside it. */
static datamunge_status stage_asset_path(
    const char* root, datamunge_text name, datamunge_datasets_StagingKind kind,
    datamunge_datasets_Staging** stage, char** temp, datamunge_datasets_AssetFsError report) {
  int error = 0;
#ifdef _WIN32
  const int size = MultiByteToWideChar(CP_ACP, MB_ERR_INVALID_CHARS, root, -1, NULL, 0);
  if (size <= 0 || (size_t)size > SIZE_MAX / sizeof(wchar_t))
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot encode extraction path: %s", root);
  wchar_t* parent = datamunge_alloc((size_t)size * sizeof *parent);
  if (!parent) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate extraction path");
  const int encoded = MultiByteToWideChar(CP_ACP, MB_ERR_INVALID_CHARS, root, -1, parent, size);
  const datamunge_status status = encoded
      ? datamunge_datasets_Staging_create(parent, kind, &error, stage)
      : datamunge_error(DATAMUNGE_IO_ERROR, "cannot encode extraction path: %s", root);
  datamunge_free(parent);
  if (status == DATAMUNGE_IO_ERROR && error)
    return asset_fs_error(report, "cannot create directory", root, NULL, error);
  DATAMUNGE_TRY(status);
  const wchar_t* staging = datamunge_datasets_Staging_path(*stage);
  const int bytes = WideCharToMultiByte(CP_ACP, 0, staging, -1, NULL, 0, NULL, NULL);
  if (bytes <= 0) return datamunge_error(DATAMUNGE_IO_ERROR, "cannot encode staging path");
  char* path = datamunge_alloc((size_t)bytes);
  if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate staging path");
  const datamunge_status joined = WideCharToMultiByte(CP_ACP, 0, staging, -1, path, bytes, NULL, NULL)
      ? datamunge_datasets_join_path(path, name, temp)
      : datamunge_error(DATAMUNGE_IO_ERROR, "cannot encode staging path");
  datamunge_free(path);
  return joined;
#else
  const datamunge_status status = datamunge_datasets_Staging_create(root, kind, &error, stage);
  if (status == DATAMUNGE_IO_ERROR && error)
    return asset_fs_error(report, "cannot create directory", root, NULL, error);
  DATAMUNGE_TRY(status);
  return datamunge_datasets_join_path(datamunge_datasets_Staging_path(*stage), name, temp);
#endif
}

/** @brief Read an exact archive range from the opened file. */
datamunge_status datamunge_datasets_read_file_at(void* context, uint64_t offset, unsigned char* out, size_t size) {
  FILE* file = context;
#ifdef _WIN32
  const int seek = _fseeki64(file, (int64_t)offset, SEEK_SET);
#else
  const int seek = fseeko(file, (off_t)offset, SEEK_SET);
#endif
  if (seek != 0 || fread(out, 1, size, file) != size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unexpected end of file");
  return DATAMUNGE_OK;
}

/** @brief Add context to a native reader error, preserving its status. */
static datamunge_status archive_error(datamunge_status status, const char* format, const char* archive) {
  if (status != DATAMUNGE_RUNTIME_ERROR) return status;
  char detail[4096];
  snprintf(detail, sizeof detail, "%s", datamunge_last_error());
  return datamunge_error(status, format, archive, detail);
}

/** @brief Atomically publish a completed staged file. */
datamunge_status datamunge_datasets_replace_file(const char* temp, const char* target, datamunge_datasets_AssetFsError report) {
#ifdef _WIN32
  if (MoveFileExA(temp, target, MOVEFILE_REPLACE_EXISTING)) return DATAMUNGE_OK;
  const int error = (int)GetLastError();
#else
  if (rename(temp, target) == 0) return DATAMUNGE_OK;
  const int error = errno;
#endif
  return asset_fs_error(report, "cannot rename", temp, target, error);
}

/** @brief Copy one decoded member through a fixed-size staging buffer and publish it. */
static datamunge_status write_archive_member(
    datamunge_datasets_ArchiveReader* reader, const char* archive, char* target, const char* temp,
    uint64_t max_bytes, uint64_t* total, datamunge_datasets_AssetFsError report) {
  DATAMUNGE_TRY(walk_destination(target, false, true, true, report));
  DATAMUNGE_TRY(walk_destination(target, true, false, true, report));
  FILE* file = fopen(temp, "wb");
  if (!file) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "archive output failed: %s", target);
  datamunge_status status = DATAMUNGE_OK;
  unsigned char buffer[65536];
  for (;;) {
    size_t size = 0;
    status = datamunge_datasets_ArchiveReader_read(reader, buffer, sizeof buffer, &size);
    if (status != DATAMUNGE_OK) {
      status = archive_error(status, "archive decode/checksum failed in %s: %s", archive);
      break;
    }
    if (!size) break;
    if (size > max_bytes - *total) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "archive expansion limit exceeded");
      break;
    }
    *total += size;
    if (fwrite(buffer, 1, size, file) != size) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "archive output failed: %s", target);
      break;
    }
  }
  if (fclose(file) != 0 && status == DATAMUNGE_OK)
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "archive output failed: %s", target);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_datasets_replace_file(temp, target, report);
}

/** @brief Sorted requested name and whether a matching regular file was found. */
typedef struct RequestedMember {
  datamunge_text name; /**< Exact bytes borrowed from the caller. */
  bool seen;           /**< Whether the archive supplied this name. */
} RequestedMember;

/** @brief Compare names in the byte order used by the C++ string set. */
static int compare_names(datamunge_text a, datamunge_text b) {
  const size_t common = a.size < b.size ? a.size : b.size;
  const int order = common ? memcmp(a.data, b.data, common) : 0;
  return order ? order : (a.size > b.size) - (a.size < b.size);
}

/** @brief Order requested names for validation and binary search. */
static int compare_members(const void* a, const void* b) {
  return compare_names(((const RequestedMember*)a)->name, ((const RequestedMember*)b)->name);
}

/** @brief Hash exact member bytes for the all-members duplicate check. */
static datamunge_status hash_member(const void* value, size_t* hash, void* context) {
  (void)context;
  *hash = (size_t)datamunge_algorithms_fnv1a_64(*(const datamunge_text*)value);
  return DATAMUNGE_OK;
}

/** @brief Compare stored and borrowed keys in the all-members set. */
static datamunge_status equal_member(const void* a, const void* b, int* equal, void* context) {
  (void)context;
  *equal = compare_names(*(const datamunge_text*)a, *(const datamunge_text*)b) == 0;
  return DATAMUNGE_OK;
}

/** @brief Release a copied member key. */
static void free_member(void* value, void* context) {
  (void)context;
  datamunge_free((void*)((datamunge_text*)value)->data);
}

/** @brief Mark a name in the all-members set, copying only new names. */
static datamunge_status mark_member(datamunge_dstruct_AssociativeArray* seen, datamunge_text name, bool* duplicate) {
  void* found = NULL;
  DATAMUNGE_TRY(datamunge_dstruct_AssociativeArray_find(seen, &name, &found));
  *duplicate = found != NULL;
  if (*duplicate) return DATAMUNGE_OK;
  char* owned = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(name, &owned));
  datamunge_text key = datamunge_text_n(owned, name.size);
  unsigned char present = 1;
  const datamunge_status status = datamunge_dstruct_AssociativeArray_insert_or_assign(seen, &key, &present);
  if (status != DATAMUNGE_OK) datamunge_free(owned);
  return status;
}

/** @brief Apply selection rules and publish complete files in archive order. */
static datamunge_status extract_members(
    datamunge_datasets_ArchiveReader* reader, const char* archive, const char* root, const char* temp,
    RequestedMember* wanted, size_t count, datamunge_dstruct_AssociativeArray* seen, uint64_t max_bytes,
    datamunge_datasets_AssetFsError report) {
  uint64_t total = 0;
  for (;;) {
    datamunge_datasets_ArchiveEntry entry;
    bool found = false;
    const datamunge_status next = datamunge_datasets_ArchiveReader_next(reader, &entry, &found);
    if (next != DATAMUNGE_OK) return archive_error(next, "invalid archive %s: %s", archive);
    if (!found) break;
    if (!entry.name.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "archive entry has no name");
    DATAMUNGE_TRY(datamunge_datasets_validate_archive_path(entry.name));
    RequestedMember probe = {entry.name, false};
    RequestedMember* member = count ? bsearch(&probe, wanted, count, sizeof *wanted, compare_members) : NULL;
    if (count && !member) continue;
    if (entry.kind == DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY) continue;
    const int length = entry.name.size > INT_MAX ? INT_MAX : (int)entry.name.size;
    if (entry.kind == DATAMUNGE_DATASETS_ARCHIVE_SYMLINK || entry.kind == DATAMUNGE_DATASETS_ARCHIVE_HARDLINK)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "archive link: %.*s", length, entry.name.data);
    bool duplicate = false;
    if (entry.kind == DATAMUNGE_DATASETS_ARCHIVE_REGULAR) {
      if (member) {
        duplicate = member->seen;
        member->seen = true;
      } else {
        DATAMUNGE_TRY(mark_member(seen, entry.name, &duplicate));
      }
    }
    if (duplicate || entry.kind != DATAMUNGE_DATASETS_ARCHIVE_REGULAR)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "duplicate or nonregular archive member: %.*s",
                             length, entry.name.data);
    char* target = NULL;
    DATAMUNGE_TRY(datamunge_datasets_join_path(root, entry.name, &target));
    const datamunge_status status = write_archive_member(reader, archive, target, temp, max_bytes, &total, report);
    datamunge_free(target);
    if (status != DATAMUNGE_OK) return status;
  }
  for (size_t i = 0; i < count; ++i)
    if (!wanted[i].seen)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "missing archive member: %.*s",
                             (int)wanted[i].name.size, wanted[i].name.data);
  return DATAMUNGE_OK;
}

/** @brief Validate requests in lexical order, with duplicate diagnostics taking precedence. */
static datamunge_status prepare_members(const datamunge_text* members, RequestedMember* wanted, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!members[i].data && members[i].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing requested member name");
    wanted[i].name = members[i];
  }
  qsort(wanted, count, sizeof *wanted, compare_members);
  for (size_t i = 1; i < count; ++i)
    if (compare_names(wanted[i - 1].name, wanted[i].name) == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "duplicate requested member");
  for (size_t i = 0; i < count; ++i) {
    if (wanted[i].name.size > INT_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "requested archive name is too long");
    DATAMUNGE_TRY(datamunge_datasets_validate_archive_path(wanted[i].name));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_extract_archive_with_errors(
    const char* archive, const char* directory, const datamunge_text* members,
    size_t count, uint64_t max_bytes, datamunge_datasets_AssetFsError report) {
  if (!archive || !directory || (count && !members))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive, destination or members");
  RequestedMember* wanted = count ? datamunge_calloc(count, sizeof *wanted) : NULL;
  if (count && !wanted) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate requested archive names");
  char* root = NULL;
  char* temp = NULL;
  datamunge_datasets_Staging* stage = NULL;
  FILE* file = NULL;
  datamunge_datasets_ArchiveReader* reader = NULL;
  datamunge_dstruct_AssociativeArray* seen = NULL;
  datamunge_status status = count ? prepare_members(members, wanted, count) : DATAMUNGE_OK;
  if (status == DATAMUNGE_OK) status = datamunge_datasets_absolute_path(directory, &root, report);
  if (status == DATAMUNGE_OK) status = walk_destination(root, false, true, true, report);
  if (status == DATAMUNGE_OK) status = walk_destination(root, true, true, true, report);
  if (status == DATAMUNGE_OK) status = stage_asset_path(root, datamunge_text_of("member"), DATAMUNGE_DATASETS_STAGE_NATIVE,
                                                       &stage, &temp, report);
  if (status != DATAMUNGE_OK) goto done;
  uint64_t size = 0;
  file = datamunge_datasets_open_regular(archive, &size);
  if (!file) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot open archive: %s", archive);
    goto done;
  }
  status = datamunge_datasets_ArchiveReader_open(datamunge_datasets_read_file_at, file, size, archive, &reader);
  if (status != DATAMUNGE_OK) {
    if (!strstr(datamunge_last_error(), archive))
      status = archive_error(status, "cannot open archive %s: %s", archive);
    goto done;
  }
  if (!count) {
    const datamunge_dstruct_ElementType key = {sizeof(datamunge_text), 0, NULL, NULL, NULL, free_member, NULL};
    const datamunge_dstruct_ElementType value = {sizeof(unsigned char), 0, NULL, NULL, NULL, NULL, NULL};
    status = datamunge_dstruct_AssociativeArray_create(&key, &value, 1021, hash_member, equal_member, NULL, &seen);
    if (status != DATAMUNGE_OK) goto done;
  }
  status = extract_members(reader, archive, root, temp, wanted, count, seen, max_bytes, report);
done:
  datamunge_dstruct_AssociativeArray_free(seen);
  datamunge_datasets_ArchiveReader_free(reader);
  if (file) fclose(file);
  datamunge_datasets_Staging_free(stage);
  datamunge_free(temp);
  datamunge_free(root);
  datamunge_free(wanted);
  return status;
}

datamunge_status datamunge_datasets_extract_archive(
    const char* archive, const char* directory, const datamunge_text* members,
    size_t count, uint64_t max_bytes) {
  return datamunge_datasets_extract_archive_with_errors(archive, directory, members, count, max_bytes, NULL);
}

/** @brief Check for an existing path, optionally requiring a regular file. */
static datamunge_status query_path(
    const char* path, bool require_regular, bool* present, datamunge_datasets_AssetFsError report) {
#ifdef _WIN32
  struct _stat64 info;
  const int result = _stat64(path, &info);
  *present = result == 0 && (!require_regular || (info.st_mode & _S_IFMT) == _S_IFREG);
#else
  struct stat info;
  const int result = stat(path, &info);
  *present = result == 0 && (!require_regular || S_ISREG(info.st_mode));
#endif
  if (result == 0 || errno == ENOENT || errno == ENOTDIR) return DATAMUNGE_OK;
#ifdef _WIN32
  const int error = errno == EACCES ? ERROR_ACCESS_DENIED : ERROR_INVALID_NAME;
#else
  const int error = errno;
#endif
  return asset_fs_error(report, "status", path, NULL, error);
}

datamunge_status datamunge_datasets_path_exists(const char* path, bool* exists, datamunge_datasets_AssetFsError report) {
  return query_path(path, false, exists, report);
}

datamunge_status datamunge_datasets_is_regular(
    const char* path, bool* regular, datamunge_datasets_AssetFsError report) {
  return query_path(path, true, regular, report);
}

/** @brief Publish a new cache entry or verify the file published by a racing caller. */
static datamunge_status publish_download(
    const char* temp, const char* target, datamunge_text digest, uint64_t bytes,
    datamunge_datasets_AssetFsError report) {
#ifdef _WIN32
  if (MoveFileExA(temp, target, 0)) return DATAMUNGE_OK;
  const DWORD error = GetLastError();
  if (error == ERROR_ALREADY_EXISTS || error == ERROR_FILE_EXISTS)
    return datamunge_datasets_verify_asset(target, digest, bytes);
  return asset_fs_error(report, "cannot rename", temp, target, (int)error);
#else
  if (link(temp, target) == 0) return DATAMUNGE_OK;
  const int error = errno;
  if (error == EEXIST) return datamunge_datasets_verify_asset(target, digest, bytes);
  if (error != EPERM && error != EOPNOTSUPP && error != ENOTSUP && error != ENOSYS && error != EMLINK)
    return asset_fs_error(report, "cannot rename", temp, target, error);
  /* A volume without hard links can still atomically rename verified bytes. */
  bool exists = false;
  DATAMUNGE_TRY(datamunge_datasets_path_exists(target, &exists, report));
  return exists ? datamunge_datasets_verify_asset(target, digest, bytes) : datamunge_datasets_replace_file(temp, target, report);
#endif
}

/** @brief Reject a transfer callback's link or special file before publishing it. */
static bool regular_transfer(const char* path) {
#ifdef _WIN32
  const DWORD attributes = GetFileAttributesA(path);
  return attributes != INVALID_FILE_ATTRIBUTES &&
         !(attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DEVICE));
#else
  struct stat info;
  return lstat(path, &info) == 0 && S_ISREG(info.st_mode);
#endif
}

/** @brief Point to the final path component of an absolute asset destination. */
const char* datamunge_datasets_path_basename(const char* target) {
  const char* name = target;
  for (const char* p = target; *p; ++p)
    if (path_separator(*p)) name = p + 1;
  return name;
}

/** @brief Construct the mirror URL when a mirror and dataset are both supplied. */
static datamunge_status asset_mirror_url(
    const char* mirror, datamunge_text dataset, const char* name, datamunge_text_buffer* url) {
  datamunge_text_append(url, datamunge_text_of(mirror));
  datamunge_text_append(url, datamunge_text_of("/"));
  datamunge_text_append(url, dataset);
  datamunge_text_append(url, datamunge_text_of("/"));
  datamunge_text_append(url, datamunge_text_of(name));
  if (url->failed) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate asset mirror URL");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_fetch_asset_with_errors(
    const char* url, const char* destination, datamunge_text digest, uint64_t bytes, datamunge_text dataset,
    datamunge_datasets_AssetTransfer transfer, void* context, datamunge_datasets_AssetFsError report) {
  if (!url || !destination)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing asset URL or destination");
  DATAMUNGE_TRY(datamunge_datasets_validate_asset_request(digest, dataset));
  bool exists = false;
  DATAMUNGE_TRY(datamunge_datasets_path_exists(destination, &exists, report));
  if (exists) return datamunge_datasets_verify_asset(destination, digest, bytes);
  const char* offline = getenv("DATAMUNGE_DATA_OFFLINE");
  if (offline && strcmp(offline, "1") == 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "offline dataset cache miss: %s", destination);

  char* target = NULL;
  DATAMUNGE_TRY(datamunge_datasets_absolute_path(destination, &target, report));
  char* parent = NULL;
  char* temp = NULL;
  datamunge_datasets_Staging* stage = NULL;
  datamunge_text_buffer mirror_url = {0};
  const char* basename = datamunge_datasets_path_basename(target);
  datamunge_status status = datamunge_text_dup(datamunge_text_n(target, (size_t)(basename - target)), &parent);
  if (status == DATAMUNGE_OK) status = walk_destination(parent, true, true, false, report);
  if (status == DATAMUNGE_OK)
    status = stage_asset_path(parent, datamunge_text_of("download"), DATAMUNGE_DATASETS_STAGE_NATIVE,
                              &stage, &temp, report);
  if (status != DATAMUNGE_OK) goto done;

  const char* mirror = getenv("DATAMUNGE_DATA_MIRROR");
  if (mirror && *mirror && dataset.size) {
    status = asset_mirror_url(mirror, dataset, basename, &mirror_url);
    if (status != DATAMUNGE_OK) goto done;
    url = mirror_url.data;
  }
  status = transfer ? transfer(url, temp, context) : datamunge_datasets_transfer(url, temp, 0);
  if (status == DATAMUNGE_OK && !regular_transfer(temp))
    status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot hash %s", temp);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_verify_asset(temp, digest, bytes);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_path_exists(target, &exists, report);
  if (status == DATAMUNGE_OK)
    status = exists ? datamunge_datasets_verify_asset(target, digest, bytes)
                    : publish_download(temp, target, digest, bytes, report);
done:
  datamunge_text_buffer_free(&mirror_url);
  datamunge_datasets_Staging_free(stage);
  datamunge_free(temp);
  datamunge_free(parent);
  datamunge_free(target);
  return status;
}

datamunge_status datamunge_datasets_fetch_asset(
    const char* url, const char* destination, datamunge_text digest, uint64_t bytes, datamunge_text dataset,
    datamunge_datasets_AssetTransfer transfer, void* context) {
  return datamunge_datasets_fetch_asset_with_errors(url, destination, digest, bytes, dataset, transfer, context, NULL);
}

datamunge_status datamunge_datasets_download_stage(
    const char* directory, const char* leaf, datamunge_datasets_Staging** stage, char** path,
    datamunge_datasets_AssetFsError report) {
  char* root = NULL;
  DATAMUNGE_TRY(datamunge_datasets_absolute_path(directory, &root, report));
  datamunge_status status = walk_destination(root, true, true, false, report);
  if (status == DATAMUNGE_OK)
    status = stage_asset_path(root, datamunge_text_of(leaf), DATAMUNGE_DATASETS_STAGE_PREPARE, stage, path, report);
  datamunge_free(root);
  return status;
}

datamunge_status datamunge_datasets_publish_cached(
    const char* from, const char* to, datamunge_datasets_AssetFsError report) {
  bool regular;
  DATAMUNGE_TRY(datamunge_datasets_is_regular(to, &regular, report));
  if (regular) return DATAMUNGE_OK;
#ifdef _WIN32
  if (MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING)) return DATAMUNGE_OK;
  const int error = (int)GetLastError();
#else
  if (rename(from, to) == 0) return DATAMUNGE_OK;
  const int error = errno;
#endif
  return datamunge_datasets_is_regular(to, &regular, NULL) == DATAMUNGE_OK && regular
      ? DATAMUNGE_OK : asset_fs_error(report, "publish dataset", from, to, error);
}
