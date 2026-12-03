/** @file byte_histogram.h
 *  @brief Counts of byte values in equal-width groups over [0, 255].
 *
 *  C++: datamunge/algorithms/byte_histogram.hpp wraps this API (datamunge::algorithms::byte_histogram).
 */
#ifndef DATAMUNGE_ALGORITHMS_BYTE_HISTOGRAM_H
#define DATAMUNGE_ALGORITHMS_BYTE_HISTOGRAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Counts the unsigned byte values of @p bytes in @p bins groups of width 256 / bins.
 *  @param bytes Arbitrary bytes.
 *  @param bins Positive divisor of 256.
 *  @param counts Receives @p bins counts (caller buffer).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("byte_histogram: bins must divide 256"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_byte_histogram(datamunge_text bytes, size_t bins, size_t* counts);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BYTE_HISTOGRAM_H */
