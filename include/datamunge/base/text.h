/** @file text.h
 *  @brief Text passed into and out of the C API.
 *
 *  Inputs are datamunge_text views (pointer + byte length, not necessarily NUL-terminated),
 *  matching std::string_view in the C++ API. Outputs are NUL-terminated UTF-8 strings the
 *  caller releases with datamunge_free(), usually built with a datamunge_text_buffer.
 *
 *  Numbers in text are locale-independent: every formatting function here (the text buffer's
 *  appendf, datamunge_text_snprintf(), datamunge_text_format_double(), and datamunge_error()
 *  messages) writes '.' as the decimal separator, and datamunge_text_strtod() reads '.' and
 *  never ',', whatever `setlocale(LC_NUMERIC, ...)` or `uselocale()` selected. This matches
 *  the C++ API, whose streams use the classic locale. Plain printf/strtod follow LC_NUMERIC;
 *  library code formats and parses numbers only through these functions.
 */
#ifndef DATAMUNGE_BASE_TEXT_H
#define DATAMUNGE_BASE_TEXT_H

#include <stdarg.h>
#include <stddef.h>
#include <string.h>

#include "export.h"
#include "status.h"

DATAMUNGE_C_BEGIN

/** @brief A borrowed run of bytes (UTF-8 text); `data` may be NULL when `size` is 0. */
typedef struct datamunge_text {
  const char* data; /**< First byte. */
  size_t size;      /**< Number of bytes. */
} datamunge_text;

/** @brief Views a NUL-terminated string (NULL gives an empty view).
 *  @param s The string.
 *  @return A view of its bytes, excluding the terminator. */
DATAMUNGE_C_INLINE datamunge_text datamunge_text_of(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = s ? strlen(s) : 0;
  return t;
}

/** @brief Views @p size bytes at @p data.
 *  @param data First byte.
 *  @param size Number of bytes.
 *  @return The view. */
DATAMUNGE_C_INLINE datamunge_text datamunge_text_n(const char* data, size_t size) {
  datamunge_text t;
  t.data = data;
  t.size = size;
  return t;
}

/** @brief Copies @p text into a new NUL-terminated string.
 *  @param text The bytes to copy.
 *  @param out Receives the copy, released with datamunge_free().
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_text_dup(datamunge_text text, char** out);

/** @brief A growable output string. Zero-initialise it (`datamunge_text_buffer b = {0};`). */
typedef struct datamunge_text_buffer {
  char* data;      /**< NUL-terminated contents (NULL until something is appended). */
  size_t size;     /**< Bytes used, excluding the terminator. */
  size_t capacity; /**< Bytes allocated. */
  int failed;      /**< Non-zero once an append ran out of memory; later appends are ignored. */
} datamunge_text_buffer;

/** @brief Appends bytes.
 *  @param buffer The buffer.
 *  @param text The bytes to append. */
DATAMUNGE_C_API void datamunge_text_append(datamunge_text_buffer* buffer, datamunge_text text);

/** @brief Appends printf-formatted text, numbers as in the C locale (see
 *         datamunge_text_vsnprintf()).
 *  @param buffer The buffer.
 *  @param format printf-style format. */
DATAMUNGE_C_API void datamunge_text_appendf(datamunge_text_buffer* buffer, const char* format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

/** @brief datamunge_text_appendf() taking a va_list (numbers as in the C locale).
 *  @param buffer The buffer.
 *  @param format printf-style format.
 *  @param args The format arguments. */
DATAMUNGE_C_API void datamunge_text_vappendf(datamunge_text_buffer* buffer, const char* format, va_list args);

/** @brief Hands over the contents and resets the buffer.
 *  @param buffer The buffer.
 *  @param out Receives the NUL-terminated string ("" if nothing was appended), released with
 *             datamunge_free(); NULL on failure.
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY if any append failed (the buffer is freed). */
DATAMUNGE_C_API datamunge_status datamunge_text_take(datamunge_text_buffer* buffer, char** out);

/** @brief Releases the buffer's memory without handing it over.
 *  @param buffer The buffer (reset to empty). */
DATAMUNGE_C_API void datamunge_text_buffer_free(datamunge_text_buffer* buffer);

/** @brief snprintf() that formats numbers as in the C locale, whatever the current locale.
 *
 *  Accepts the C17 conversions (`d i o u x X c s p n % e E f F g G a A`) with flags
 *  `- + space # 0`, widths, precisions (`*` included) and length modifiers
 *  `hh h l ll j z t L`. The floating conversions always use '.' as the radix character; the
 *  POSIX grouping flag `'` is accepted and ignored (the C locale has no grouping). Positional
 *  arguments (`%1$d`) are not supported.
 *  @param buffer Receives the NUL-terminated text, truncated to fit (may be NULL if @p size is 0).
 *  @param size Buffer size in bytes.
 *  @param format printf-style format.
 *  @return The full text length (excluding the terminator), or a negative value for an invalid
 *          format, a result longer than INT_MAX, or a failed allocation. */
DATAMUNGE_C_API int datamunge_text_snprintf(char* buffer, size_t size, const char* format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;

/** @brief datamunge_text_snprintf() taking a va_list.
 *  @param buffer Receives the NUL-terminated text, truncated to fit (may be NULL if @p size is 0).
 *  @param size Buffer size in bytes.
 *  @param format printf-style format.
 *  @param args The format arguments.
 *  @return The full text length, or a negative value on error. */
DATAMUNGE_C_API int datamunge_text_vsnprintf(char* buffer, size_t size, const char* format, va_list args);

/** @brief strtod() that reads '.' as the decimal separator, whatever the current locale.
 *
 *  Same contract as C17 strtod(): skips leading white space (" \t\n\v\f\r"), accepts the
 *  decimal and hexadecimal forms, "inf"/"infinity"/"nan"/"nan(...)" in any case, sets
 *  `errno = ERANGE` on overflow and underflow (otherwise leaves errno alone), and stores the
 *  first unparsed byte in `*end` (@p text itself when nothing converts). A ',' (or the
 *  locale's own separator) is never part of the number: under de_DE "1,5" parses as 1 with
 *  `*end` at the ','. In a locale whose separator is not '.' a long number is copied to the
 *  heap; if that allocation fails the result is 0 with `*end = text` (and errno = ENOMEM
 *  where the platform defines it).
 *  @param text NUL-terminated input.
 *  @param end Receives the end of the parsed number (may be NULL).
 *  @return The value. */
DATAMUNGE_C_API double datamunge_text_strtod(const char* text, char** end);

/** @brief Parse a float directly using '.' regardless of the current locale.
 *  Follows strtof() rounding and range behavior, including subnormal values.
 *  @param text NUL-terminated input.
 *  @param end Receives the first unparsed byte, or may be NULL.
 *  @return The single-precision value.
 *  @par Example
 *  @code
 *  const float value = datamunge_text_strtof("1.25", NULL); // 1.25f
 *  @endcode
 *  @see datamunge_text_strtod() */
DATAMUNGE_C_API float datamunge_text_strtof(const char* text, char** end);

/** @brief Shortest round-trip text of @p value ("NaN", "Inf", "-Inf" for non-finite values),
 *  choosing fixed or scientific notation like std::to_chars (fixed on a tie). Locale-independent
 *  ('.' as the decimal separator).
 *  @param value The number.  @param buffer Receives the NUL-terminated text (truncated to fit).
 *  @param size Buffer size (32 is always enough).
 *  @return The full text length. */
DATAMUNGE_C_API size_t datamunge_text_format_double(double value, char* buffer, size_t size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BASE_TEXT_H */
