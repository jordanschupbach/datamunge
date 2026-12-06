/** @file export.h
 *  @brief Linkage macros shared by every datamunge C header.
 *
 *  Every C header wraps its declarations in DATAMUNGE_C_BEGIN / DATAMUNGE_C_END so it can be
 *  included from C++ as well as C, and marks each exported function DATAMUNGE_C_API.
 */
#ifndef DATAMUNGE_BASE_EXPORT_H
#define DATAMUNGE_BASE_EXPORT_H

#ifdef __cplusplus
#define DATAMUNGE_C_BEGIN extern "C" {
#define DATAMUNGE_C_END }
#else
#define DATAMUNGE_C_BEGIN
#define DATAMUNGE_C_END
#endif

/* Only datamunge_c defines the C API symbols. Its callers need no dllimport for functions
 * because the C API exports no data. */
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(DATAMUNGE_C_BUILDING)
#if defined(__TINYC__)
/* TinyCC's __declspec alias comes from _mingw.h, not the compiler itself.
 * Public headers must also work before any Windows CRT header is included. */
#define DATAMUNGE_C_API __attribute__((dllexport))
#else
#define DATAMUNGE_C_API __declspec(dllexport)
#endif
#else
#define DATAMUNGE_C_API
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define DATAMUNGE_C_API __attribute__((visibility("default")))
#else
#define DATAMUNGE_C_API
#endif

/** @brief Static-inline helper functions in public headers (hot accessors, view builders). */
#if defined(__cplusplus)
#define DATAMUNGE_C_INLINE inline
#else
#define DATAMUNGE_C_INLINE static inline
#endif

#endif /* DATAMUNGE_BASE_EXPORT_H */
