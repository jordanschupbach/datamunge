/** @file prefix_code_types.h
 *  @brief Shared emitted-word boundaries for the native prefix codecs.
 *
 *  C++: datamunge/algorithms/prefix_code_types.hpp (PrefixWordSpan) holds the same fields; the C
 *  ports of the prefix codecs (Shannon-Fano, Shannon-Fano-Elias, ...) use this struct.
 */
#ifndef DATAMUNGE_ALGORITHMS_PREFIX_CODE_TYPES_H
#define DATAMUNGE_ALGORITHMS_PREFIX_CODE_TYPES_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One complete codeword emission in its producing bit stream. */
typedef struct datamunge_algorithms_PrefixWordSpan {
  size_t symbol; /**< Nonnegative alphabet index. */
  size_t begin;  /**< Inclusive logical bit offset. */
  size_t end;    /**< Exclusive word-end offset. */
} datamunge_algorithms_PrefixWordSpan;

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PREFIX_CODE_TYPES_H */
