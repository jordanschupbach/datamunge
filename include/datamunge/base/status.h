/** @file status.h
 *  @brief Status codes and the per-thread last-error message used by every fallible C function.
 *
 *  A fallible function returns a datamunge_status and delivers its results through
 *  out-parameters. On failure it records a message, readable with datamunge_last_error() on the
 *  same thread until the next failure. Success leaves the message untouched.
 *
 *  The codes mirror the exceptions of the C++ API one to one, so the C++ wrappers rethrow the
 *  same exception type (see datamunge/base/bridge.hpp).
 */
#ifndef DATAMUNGE_BASE_STATUS_H
#define DATAMUNGE_BASE_STATUS_H

#include <stdarg.h>

#include "export.h"

DATAMUNGE_C_BEGIN

/** @brief Result of a fallible C API call. */
typedef enum datamunge_status {
  DATAMUNGE_OK = 0,               /**< Success. */
  DATAMUNGE_INVALID_ARGUMENT = 1, /**< A bad argument (C++: std::invalid_argument). */
  DATAMUNGE_LENGTH_ERROR = 2,     /**< Sizes do not match or are too large (C++: std::length_error). */
  DATAMUNGE_OUT_OF_RANGE = 3,     /**< An index or key outside the valid range (C++: std::out_of_range). */
  DATAMUNGE_OVERFLOW = 4,         /**< Arithmetic overflow (C++: std::overflow_error). */
  DATAMUNGE_RUNTIME_ERROR = 5,    /**< A failure detected at run time (C++: std::runtime_error). */
  DATAMUNGE_LOGIC_ERROR = 6,      /**< A call made in the wrong state (C++: std::logic_error). */
  DATAMUNGE_NO_MEMORY = 7,        /**< Allocation failed (C++: std::bad_alloc). */
  DATAMUNGE_IO_ERROR = 8,         /**< A file or stream operation failed (C++: std::runtime_error). */
  DATAMUNGE_UNSUPPORTED = 9,      /**< Not available in this build or platform (C++: std::runtime_error). */
  DATAMUNGE_DOMAIN_ERROR = 10,    /**< An argument outside a function's mathematical domain (C++: std::domain_error). */
  DATAMUNGE_UNDERFLOW_ERROR = 11  /**< A result lost to floating-point underflow (C++: std::underflow_error). */
} datamunge_status;

/** @brief Stable name of a status code, such as "invalid_argument"; "unknown" for other values.
 *  @param status A status code.
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_status_name(datamunge_status status);

/** @brief The message of the most recent failure on the calling thread.
 *  @return A NUL-terminated string valid until the next failure on this thread; "" if none. */
DATAMUNGE_C_API const char* datamunge_last_error(void);

/** @brief Records a failure message for the calling thread and returns @p status.
 *
 *  Library code reports errors as `return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "...");`.
 *  Callbacks passed to the library may use it too. Long messages are truncated (4 KiB).
 *  Numbers are formatted as in the C locale ('.' decimal separator), see datamunge_text_vsnprintf().
 *  @param status The failure code to return (DATAMUNGE_OK records nothing).
 *  @param format printf-style format of the message.
 *  @return @p status. */
DATAMUNGE_C_API datamunge_status datamunge_error(datamunge_status status, const char* format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

/** @brief datamunge_error() taking a va_list.
 *  @param status The failure code to return.
 *  @param format printf-style format of the message.
 *  @param args The format arguments.
 *  @return @p status. */
DATAMUNGE_C_API datamunge_status datamunge_verror(datamunge_status status, const char* format, va_list args);

/** @brief Clears the calling thread's last-error message. */
DATAMUNGE_C_API void datamunge_clear_error(void);

DATAMUNGE_C_END

/** @brief Returns from the enclosing function when @p expr is not DATAMUNGE_OK. */
#define DATAMUNGE_TRY(expr)                        \
  do {                                             \
    datamunge_status datamunge_try_status_ = (expr); \
    if (datamunge_try_status_ != DATAMUNGE_OK)     \
      return datamunge_try_status_;                \
  } while (0)

#endif /* DATAMUNGE_BASE_STATUS_H */
