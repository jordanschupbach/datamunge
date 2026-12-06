/** @file model_read_util.h
 *  @brief Byte-oriented reads and path slicing shared by CAD model importers.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_READ_UTIL_H
#define DATAMUNGE_CAD_DETAIL_MODEL_READ_UTIL_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reads an unsigned little-endian 16-bit field from two readable bytes. */
DATAMUNGE_C_INLINE uint16_t datamunge_cad_model_u16(const unsigned char* bytes) {
  return (uint16_t)(bytes[0] | ((uint16_t)bytes[1] << 8));
}

/** @brief Reads an unsigned little-endian 32-bit field from four readable bytes. */
DATAMUNGE_C_INLINE uint32_t datamunge_cad_model_u32(const unsigned char* bytes) {
  return (uint32_t)datamunge_cad_model_u16(bytes) |
         ((uint32_t)datamunge_cad_model_u16(bytes + 2) << 16);
}

/** @brief Reads an IEEE binary32 value from four little-endian bytes. */
DATAMUNGE_C_INLINE float datamunge_cad_model_f32(const unsigned char* bytes) {
  const uint32_t bits = datamunge_cad_model_u32(bytes);
  float value;
  memcpy(&value, &bits, sizeof(bits));
  return value;
}

/** @brief Checks whether a strided table fits the file without size arithmetic overflow. */
DATAMUNGE_C_INLINE int datamunge_cad_model_range(size_t size, size_t offset,
                                               size_t count, size_t stride) {
  return offset <= size && stride && count <= (size - offset) / stride;
}

/** @brief Borrows the prefix through the last slash or backslash, or an empty view.
 *  @param path Borrowed path bytes.
 *  @return A view into the same input storage.
 */
DATAMUNGE_C_API datamunge_text datamunge_cad_model_directory(datamunge_text path);

DATAMUNGE_C_END

#endif
