/** @file model_read_util.c
 *  @brief Shared CAD loader path operations.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "model_read_util.h"

datamunge_text datamunge_cad_model_directory(datamunge_text path) {
  for (size_t end = path.size; end > 0; --end) {
    const char byte = path.data[end - 1];
    if (byte == '/' || byte == '\\') return datamunge_text_n(path.data, end);
  }
  return datamunge_text_n(path.data, 0);
}
