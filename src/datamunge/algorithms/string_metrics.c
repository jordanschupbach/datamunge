/** @file string_metrics.c
 *  @brief Hamming distance of byte strings (C port of string_metrics.cpp). */
#include <datamunge/algorithms/string_metrics.h>

datamunge_status datamunge_algorithms_hamming_distance(datamunge_text a, datamunge_text b, size_t* out) {
  if (a.size != b.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamming_distance: strings must have equal length");
  size_t d = 0;
  for (size_t i = 0; i < a.size; ++i)
    if (a.data[i] != b.data[i]) ++d;
  *out = d;
  return DATAMUNGE_OK;
}
