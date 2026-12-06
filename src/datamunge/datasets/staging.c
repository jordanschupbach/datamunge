/** @file staging.c
 *  @brief Native staging directories and scoped cleanup on POSIX and Windows. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
/** @brief Request directory-descriptor filesystem operations. */
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__linux__) && !defined(_GNU_SOURCE)
/** @brief Enable search-only directory descriptors on Linux. */
#define _GNU_SOURCE
#endif

#include "staging.h"
#include "../base/platform/atomic.h"
#include "../base/platform/clock.h"
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <inttypes.h>
#include <stdbool.h>
#include <string.h>

#ifdef _WIN32
/** @brief Exclude unused Win32 subsystems. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#else
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/** @brief Distinguish concurrently created candidates within the same clock tick. */
static DATAMUNGE_ATOMIC(uint64_t) staging_serial;

/** @brief An owned path and platform-specific directory identity. */
struct datamunge_datasets_Staging {
  datamunge_nn_PathChar* path; /**< Native path returned to callers. */
#ifdef _WIN32
  HANDLE directory;           /**< Handle used to keep the root identity live. */
#else
  int parent_fd;              /**< Anchors path lookup and removal despite working directory changes. */
  int directory_fd;           /**< Owns the original staging directory. */
  char name[64];              /**< Candidate name relative to parent_fd. */
#endif
};

/** @brief Make a process-unique candidate basename from a clock sample and counter. */
static void candidate(char name[64], datamunge_datasets_StagingKind kind) {
  const uint64_t serial = atomic_fetch_add_explicit(&staging_serial, 1, memory_order_relaxed);
  const char* prefix = kind == DATAMUNGE_DATASETS_STAGE_PREPARE ? ".prepare-" : ".native-";
  datamunge_text_snprintf(name, 64, "%s%" PRIu64 "-%" PRIu64, prefix, datamunge_clock_monotonic_ns(), serial);
}

#ifdef _WIN32
/** @brief Append one Win32 path component, allowing drive-relative parents. */
static wchar_t* append_path(const wchar_t* root, const wchar_t* name) {
  const size_t length = wcslen(root), tail = wcslen(name);
  const bool separator = length && root[length - 1] != L'/' && root[length - 1] != L'\\' &&
                         !(length == 2 && root[1] == L':');
  if (length > SIZE_MAX / sizeof(wchar_t) - tail - 2) return NULL;
  wchar_t* path = (wchar_t*)datamunge_alloc((length + (size_t)separator + tail + 1) * sizeof *path);
  if (!path) return NULL;
  wmemcpy(path, root, length);
  if (separator) path[length] = L'\\';
  wmemcpy(path + length + (size_t)separator, name, tail + 1);
  return path;
}

/** @brief Open the named directory itself, without resolving a reparse point. */
static HANDLE open_directory(const wchar_t* path) {
  return CreateFileW(path, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                     NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
}

/** @brief Verify that the named directory still denotes the original staging root. */
static bool same_directory(HANDLE original, const wchar_t* path) {
  HANDLE named = open_directory(path);
  if (named == INVALID_HANDLE_VALUE) return false;
  BY_HANDLE_FILE_INFORMATION a, b;
  const bool matches = GetFileInformationByHandle(original, &a) && GetFileInformationByHandle(named, &b) &&
                       !(b.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
                       a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
                       a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
  CloseHandle(named);
  return matches;
}

/** @brief Remove a Win32 tree without traversing junctions or symbolic links. */
static void remove_tree(const wchar_t* path, DWORD attributes) {
  if (!(attributes & FILE_ATTRIBUTE_DIRECTORY)) {
    DeleteFileW(path);
    return;
  }
  if (!(attributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
    wchar_t* pattern = append_path(path, L"*");
    if (!pattern) return;
    WIN32_FIND_DATAW entry;
    HANDLE search = FindFirstFileW(pattern, &entry);
    datamunge_free(pattern);
    if (search != INVALID_HANDLE_VALUE) {
      do {
        if (wcscmp(entry.cFileName, L".") == 0 || wcscmp(entry.cFileName, L"..") == 0) continue;
        wchar_t* child = append_path(path, entry.cFileName);
        if (child) {
          DWORD attributes_now = GetFileAttributesW(child);
          if (attributes_now != INVALID_FILE_ATTRIBUTES) remove_tree(child, attributes_now);
          datamunge_free(child);
        }
      } while (FindNextFileW(search, &entry));
      FindClose(search);
    }
  }
  RemoveDirectoryW(path);
}

/** @brief Create and retain a unique Windows root. */
static datamunge_status create_directory(
    const wchar_t* parent, datamunge_datasets_StagingKind kind, datamunge_datasets_Staging* stage, int* native_error) {
  for (int attempt = 0; attempt < 100; ++attempt) {
    char name[64];
    wchar_t wide[64];
    candidate(name, kind);
    size_t length = strlen(name);
    for (size_t i = 0; i <= length; ++i) wide[i] = (wchar_t)name[i];
    wchar_t* path = append_path(parent, wide);
    if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate staging path");
    if (CreateDirectoryW(path, NULL)) {
      HANDLE directory = open_directory(path);
      if (directory != INVALID_HANDLE_VALUE) {
        stage->path = path;
        stage->directory = directory;
        return DATAMUNGE_OK;
      }
      const DWORD error = GetLastError();
      RemoveDirectoryW(path);
      datamunge_free(path);
      if (native_error) *native_error = (int)error;
      return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open native staging directory");
    }
    const DWORD error = GetLastError();
    datamunge_free(path);
    if (error == ERROR_ALREADY_EXISTS || error == ERROR_FILE_EXISTS) continue;
    if (native_error) *native_error = (int)error;
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot create native staging directory");
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot create native staging directory");
}
#else
/** @brief Append a basename to the original POSIX parent spelling. */
static char* append_path(const char* root, const char* name) {
  const size_t length = strlen(root), tail = strlen(name);
  const bool separator = length && root[length - 1] != '/';
  if (length > SIZE_MAX - tail - 2) return NULL;
  char* path = (char*)datamunge_alloc(length + (size_t)separator + tail + 1);
  if (!path) return NULL;
  memcpy(path, root, length);
  if (separator) path[length] = '/';
  memcpy(path + length + (size_t)separator, name, tail + 1);
  return path;
}

/** @brief Check that the directory name still identifies the owned directory. */
static bool same_directory(int original, int parent, const char* name) {
  struct stat a, b;
  return fstat(original, &a) == 0 && fstatat(parent, name, &b, AT_SYMLINK_NOFOLLOW) == 0 &&
         a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

/** @brief Clean up children below an anchored directory descriptor, consuming the descriptor. */
static void remove_contents(int fd) {
  DIR* folder = fdopendir(fd);
  if (!folder) {
    close(fd);
    return;
  }
  struct dirent* entry;
  while ((entry = readdir(folder))) {
    const char* name = entry->d_name;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
    if (unlinkat(fd, name, 0) == 0) continue;
    const int sub = openat(fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (sub < 0) continue;
    const int walk = fcntl(sub, F_DUPFD_CLOEXEC, 0);
    if (walk >= 0) remove_contents(walk);
    if (same_directory(sub, fd, name)) unlinkat(fd, name, AT_REMOVEDIR);
    close(sub);
  }
  closedir(folder);
}

/** @brief Open the POSIX parent and create a unique entry relative to it. */
static datamunge_status create_directory(
    const char* parent, datamunge_datasets_StagingKind kind, datamunge_datasets_Staging* stage, int* native_error) {
  int flags = O_DIRECTORY | O_CLOEXEC;
#if defined(O_SEARCH)
  flags |= O_SEARCH;
#elif defined(O_PATH)
  flags |= O_PATH;
#else
  flags |= O_RDONLY;
#endif
  stage->parent_fd = open(*parent ? parent : ".", flags);
  if (stage->parent_fd < 0) {
    if (native_error) *native_error = errno;
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open native staging parent %s", parent);
  }
  for (int attempt = 0; attempt < 100; ++attempt) {
    candidate(stage->name, kind);
    char* path = append_path(parent, stage->name);
    if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate staging path");
    if (mkdirat(stage->parent_fd, stage->name, 0777) == 0) {
      stage->directory_fd = openat(stage->parent_fd, stage->name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (stage->directory_fd >= 0) {
        stage->path = path;
        return DATAMUNGE_OK;
      }
      const int error = errno;
      unlinkat(stage->parent_fd, stage->name, AT_REMOVEDIR);
      datamunge_free(path);
      if (native_error) *native_error = error;
      return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open native staging directory");
    }
    const int error = errno;
    datamunge_free(path);
    if (error == EEXIST) continue;
    if (native_error) *native_error = error;
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot create native staging directory");
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cannot create native staging directory");
}
#endif

datamunge_status datamunge_datasets_Staging_create(
    const datamunge_nn_PathChar* parent, datamunge_datasets_StagingKind kind, int* native_error,
    datamunge_datasets_Staging** out) {
  if (native_error) *native_error = 0;
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing staging output");
  *out = NULL;
  if (!parent) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing staging parent");
  if ((unsigned)kind > DATAMUNGE_DATASETS_STAGE_PREPARE)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid staging filename prefix");
  datamunge_datasets_Staging* stage = (datamunge_datasets_Staging*)datamunge_calloc(1, sizeof *stage);
  if (!stage) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate staging directory handle");
#ifdef _WIN32
  stage->directory = INVALID_HANDLE_VALUE;
#else
  stage->parent_fd = stage->directory_fd = -1;
#endif
  const datamunge_status status = create_directory(parent, kind, stage, native_error);
  if (status == DATAMUNGE_OK) *out = stage;
  else datamunge_datasets_Staging_free(stage);
  return status;
}

const datamunge_nn_PathChar* datamunge_datasets_Staging_path(const datamunge_datasets_Staging* stage) {
  return stage ? stage->path : NULL;
}

void datamunge_datasets_Staging_free(datamunge_datasets_Staging* stage) {
  if (!stage) return;
#ifdef _WIN32
  if (stage->directory != INVALID_HANDLE_VALUE) {
    if (same_directory(stage->directory, stage->path)) remove_tree(stage->path, FILE_ATTRIBUTE_DIRECTORY);
    CloseHandle(stage->directory);
  }
#else
  if (stage->directory_fd >= 0) {
    if (same_directory(stage->directory_fd, stage->parent_fd, stage->name)) {
      const int walk = fcntl(stage->directory_fd, F_DUPFD_CLOEXEC, 0);
      if (walk >= 0) remove_contents(walk);
      if (same_directory(stage->directory_fd, stage->parent_fd, stage->name))
        unlinkat(stage->parent_fd, stage->name, AT_REMOVEDIR);
    }
    close(stage->directory_fd);
  }
  if (stage->parent_fd >= 0) close(stage->parent_fd);
#endif
  datamunge_free(stage->path);
  datamunge_free(stage);
}
