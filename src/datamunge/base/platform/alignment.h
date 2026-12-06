/** @file alignment.h
 *  @brief Fundamental allocation alignment, including MSVC's C library fallback. */
#ifndef DATAMUNGE_PLATFORM_ALIGNMENT_H
#define DATAMUNGE_PLATFORM_ALIGNMENT_H

#include <stddef.h>

#if defined(_MSC_VER) && !defined(__clang__)
/** @brief MSVC C omits max_align_t; these cover its fundamental scalar alignments. */
typedef union datamunge_max_align_t {
  long double floating; /**< Maximum floating-point alignment. */
  long long integer;    /**< Maximum integer alignment. */
  void* pointer;        /**< Object pointer alignment. */
} datamunge_max_align_t;
#else
/** @brief The C library's maximum fundamental alignment. */
typedef max_align_t datamunge_max_align_t;
#endif

#endif
