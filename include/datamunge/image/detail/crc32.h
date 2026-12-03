/** @file crc32.h
 *  @brief Reflected CRC-32 (IEEE 802.3, polynomial 0xEDB88320): the checksum of PNG chunks
 *         (PNG spec Annex D), zlib's crc32(), gzip and ZIP.
 *
 *  C++: datamunge/image/detail/crc32.hpp wraps this API (image::detail::crc32_update).
 */
#ifndef DATAMUNGE_IMAGE_DETAIL_CRC32_H
#define DATAMUNGE_IMAGE_DETAIL_CRC32_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The 256-entry lookup table of the bit-reversed polynomial 0xEDB88320. */
DATAMUNGE_C_API const uint32_t* datamunge_image_crc32_table(void);

/** @brief CRC-32 of @p data, continuing from a previous checksum @p crc (0 starts a new one), so a
 *         message can be checksummed in pieces.
 *  @param crc Checksum of the preceding bytes, or 0.
 *  @param data Bytes (may be NULL when @p length is 0).  @param length Byte count.
 *  @return The updated checksum. */
DATAMUNGE_C_API uint32_t datamunge_image_crc32_update(uint32_t crc, const unsigned char* data, size_t length);

DATAMUNGE_C_END

#endif /* DATAMUNGE_IMAGE_DETAIL_CRC32_H */
