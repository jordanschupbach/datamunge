/** @file string_metrics.h
 *  @brief Fixed-width byte string comparison (Hamming distance).
 *
 *  C++: datamunge/algorithms/string_metrics.hpp wraps this API
 *  (datamunge::algorithms::hamming_distance).
 *
 *  Reference: R. W. Hamming (1950), Error Detecting and Error Correcting Codes, Bell System
 *  Technical Journal 29(2), 147-160.
 */
#ifndef DATAMUNGE_ALGORITHMS_STRING_METRICS_H
#define DATAMUNGE_ALGORITHMS_STRING_METRICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Counts unequal byte positions of two equal-length byte strings.
 *
 *  Bytes (including NUL) are compared literally; two empty strings give zero.
 *  @param a First byte string.
 *  @param b Second byte string, of the same length.
 *  @param[out] out Number of unequal positions.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("hamming_distance: strings must have equal length") when
 *          the lengths differ; DATAMUNGE_OK otherwise. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming_distance(datamunge_text a, datamunge_text b,
                                                                       size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STRING_METRICS_H */
