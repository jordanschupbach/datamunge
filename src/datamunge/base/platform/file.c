/** @file file.c
 *  @brief Binary file operations with native path encoding.
 */
#include "file.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <errno.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <limits.h>
#include <windows.h>
#endif

datamunge_status datamunge_file_open_write(datamunge_text path, FILE** out) {
  *out = NULL;
#ifdef _WIN32
  if (path.size > INT_MAX) return DATAMUNGE_LENGTH_ERROR;
#else
  if (path.size == SIZE_MAX) return DATAMUNGE_LENGTH_ERROR;
#endif
  if (!path.data || !path.size || memchr(path.data, 0, path.size))
    return DATAMUNGE_IO_ERROR;
#ifdef _WIN32
  const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data, (int)path.size, NULL, 0);
  if (size <= 0) return DATAMUNGE_IO_ERROR;
  wchar_t stack[256];
  wchar_t* name = stack;
  const size_t length = (size_t)size + 1;
  if (length > SIZE_MAX / sizeof(*name)) return DATAMUNGE_LENGTH_ERROR;
  if (length > sizeof(stack) / sizeof(*stack)) {
    name = datamunge_alloc(length * sizeof(*name));
    if (!name) return DATAMUNGE_NO_MEMORY;
  }
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data, (int)path.size, name, size) == size) {
    name[size] = L'\0';
    *out = _wfopen(name, L"wb");
  }
#else
  char stack[512];
  char* name = stack;
  if (path.size >= sizeof(stack)) {
    name = datamunge_alloc(path.size + 1);
    if (!name) return DATAMUNGE_NO_MEMORY;
  }
  memcpy(name, path.data, path.size);
  name[path.size] = '\0';
  *out = fopen(name, "wb");
#endif
  if (name != stack) datamunge_free(name);
  return *out ? DATAMUNGE_OK : DATAMUNGE_IO_ERROR;
}

datamunge_status datamunge_file_read_all(const char* path, const char* who, unsigned char** bytes, size_t* size) {
  *bytes = NULL;
  *size = 0;
  FILE* f = fopen(path, "rb");
  if (!f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: cannot open %s", who, path);
  size_t cap = 0, n = 0;
  unsigned char* buf = NULL;
  for (;;) {
    if (n == cap) {
      const size_t next = cap ? cap * 2 : 65536;
      unsigned char* p = next > cap ? (unsigned char*)datamunge_realloc(buf, next) : NULL;
      if (!p) {
        datamunge_free(buf);
        fclose(f);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who);
      }
      buf = p;
      cap = next;
    }
    const size_t got = fread(buf + n, 1, cap - n, f);
    n += got;
    if (got == 0) break;
  }
  if (ferror(f)) {
    const int error = errno;
    datamunge_free(buf);
    fclose(f);
    errno = error;
    return datamunge_error(DATAMUNGE_IO_ERROR, "%s: error reading %s: %s", who, path, strerror(error));
  }
  fclose(f);
  *bytes = buf;
  *size = n;
  return DATAMUNGE_OK;
}
