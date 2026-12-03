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

/* The same objects go into libdatamunge_c and libdatamunge, so only the building side marks
 * symbols; callers need no dllimport for functions (the C API exports no data). */
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(DATAMUNGE_C_BUILDING)
#define DATAMUNGE_C_API __declspec(dllexport)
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
