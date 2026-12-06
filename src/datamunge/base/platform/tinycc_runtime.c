/** @file tinycc_runtime.c
 *  @brief Windows TinyCC CRT adapter for the missing atan2l symbol.
 */
#if defined(__TINYC__) && defined(_WIN32)
#include "tinycc_runtime.h"
/** @brief UCRT formatting entry; option bit 1 requests C99 snprintf return values. */
extern int __cdecl __stdio_common_vsprintf(unsigned long long options, char* buffer, size_t size,
                                          const char* format, void* locale, va_list arguments);
int datamunge_tinycc_vsnprintf(char* buffer, size_t size, const char* format, va_list arguments) {
  return __stdio_common_vsprintf(2, buffer, size, format, NULL, arguments);
}
int datamunge_tinycc_snprintf(char* buffer, size_t size, const char* format, ...) {
  va_list arguments;
  va_start(arguments, format);
  const int count = datamunge_tinycc_vsnprintf(buffer, size, format, arguments);
  va_end(arguments);
  return count;
}
/** @brief Windows long double is double-width; use the identical-precision CRT atan2. */
long double atan2l(long double y, long double x) { return atan2((double)y, (double)x); }
#endif
