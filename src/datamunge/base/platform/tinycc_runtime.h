/** @file tinycc_runtime.h
 *  @brief Windows TinyCC math declarations matching the Windows double-width long double ABI.
 *
 *  Force-included only for Windows TinyCC. The UCRT supplies C99 math omitted
 *  from the legacy msvcrt runtime and TinyCC's header declarations.
 */
#ifndef DATAMUNGE_BASE_PLATFORM_TINYCC_RUNTIME_H
#define DATAMUNGE_BASE_PLATFORM_TINYCC_RUNTIME_H
#if defined(__TINYC__) && defined(_WIN32)
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdarg.h>
/** @brief C99 snprintf semantics and standard inf/nan/exponent spelling via the UCRT. */
int datamunge_tinycc_snprintf(char* buffer, size_t size, const char* format, ...);
/** @brief va_list counterpart of the private Windows formatter adapter. */
int datamunge_tinycc_vsnprintf(char* buffer, size_t size, const char* format, va_list arguments);
#define snprintf datamunge_tinycc_snprintf
#define vsnprintf datamunge_tinycc_vsnprintf
extern long double erfl(long double value);
extern long double erfcl(long double value);
/* TinyCC's shared float.h advertises x87 precision on Windows even though its
 * PE target implements long double as double, matching the Windows CRT ABI. */
_Static_assert(sizeof(long double) == sizeof(double), "Windows long double ABI");
#undef LDBL_MANT_DIG
#undef LDBL_DIG
#undef LDBL_EPSILON
#undef LDBL_MIN_EXP
#undef LDBL_MIN
#undef LDBL_MIN_10_EXP
#undef LDBL_MAX_EXP
#undef LDBL_MAX
#undef LDBL_MAX_10_EXP
#define LDBL_MANT_DIG DBL_MANT_DIG
#define LDBL_DIG DBL_DIG
#define LDBL_EPSILON DBL_EPSILON
#define LDBL_MIN_EXP DBL_MIN_EXP
#define LDBL_MIN DBL_MIN
#define LDBL_MIN_10_EXP DBL_MIN_10_EXP
#define LDBL_MAX_EXP DBL_MAX_EXP
#define LDBL_MAX DBL_MAX
#define LDBL_MAX_10_EXP DBL_MAX_10_EXP
#undef DECIMAL_DIG
#undef LDBL_DECIMAL_DIG
#define DECIMAL_DIG 17
#define LDBL_DECIMAL_DIG 17
#if defined(DBL_TRUE_MIN)
#undef LDBL_TRUE_MIN
#define LDBL_TRUE_MIN DBL_TRUE_MIN
#endif
#if defined(DBL_HAS_SUBNORM)
#undef LDBL_HAS_SUBNORM
#define LDBL_HAS_SUBNORM DBL_HAS_SUBNORM
#endif
#endif
#endif
