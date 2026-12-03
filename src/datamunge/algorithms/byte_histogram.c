/** @file byte_histogram.c
 *  @brief Equal-width byte-value histogram. */
#include <datamunge/algorithms/byte_histogram.h>

datamunge_status datamunge_algorithms_byte_histogram(datamunge_text bytes, size_t bins, size_t* counts) {
  if (!bins || bins > 256 || 256 % bins) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "byte_histogram: bins must divide 256");
  for (size_t b = 0; b < bins; ++b) counts[b] = 0;
  const size_t width = 256 / bins;
  for (size_t i = 0; i < bytes.size; ++i) ++counts[(unsigned char)bytes.data[i] / width];
  return DATAMUNGE_OK;
}
