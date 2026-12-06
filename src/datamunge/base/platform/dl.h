/** @file dl.h
 *  @brief Private portability layer: loading shared libraries at run time.
 *
 *  Library-internal (not installed). dlopen/dlsym or LoadLibrary/GetProcAddress.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_DL_H
#define DATAMUNGE_BASE_PLATFORM_DL_H

#include <datamunge/base/status.h>

/** @brief Try to open an optional library without changing the last-error message.
 *  @param name The library name or path.
 *  @return A handle released with datamunge_dl_close(), or NULL if loading failed. */
void* datamunge_dl_try_open(const char* name);

#ifndef _WIN32
/** @brief Borrow the POSIX loader diagnostic for this thread and clear its pending error.
 *  @return Diagnostic valid until a later loader call, or NULL. */
const char* datamunge_dl_error(void);
#endif

/** @brief Opens a shared library by file name or path.
 *  @param name The library, e.g. "libX11.so.6".
 *  @param out Receives the handle, released with datamunge_dl_close().
 *  @return DATAMUNGE_OK, or DATAMUNGE_UNSUPPORTED with the loader's message. */
datamunge_status datamunge_dl_open(const char* name, void** out);

/** @brief Looks up a function in an open library.
 *  @param library A handle from datamunge_dl_open().
 *  @param symbol The symbol name.
 *  @return The address, or NULL when missing (not recorded as an error). */
void (*datamunge_dl_symbol(void* library, const char* symbol))(void);

/** @brief Closes a library (NULL is ignored). */
void datamunge_dl_close(void* library);

#endif /* DATAMUNGE_BASE_PLATFORM_DL_H */
