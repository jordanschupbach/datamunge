/** @file base64.h
 *  @brief Private base64 encoder for embedded CAD assets.
 */
#ifndef DATAMUNGE_CAD_DETAIL_BASE64_H
#define DATAMUNGE_CAD_DETAIL_BASE64_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Encodes standard base64 with '=' padding and no line breaks.
 *  @param data Borrowed source bytes, or NULL if @p size is zero.
 *  @param size Number of source bytes.
 *  @param out Receives a NUL-terminated string on success, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing input or output,
 *          DATAMUNGE_LENGTH_ERROR if the result cannot fit in size_t,
 *          or DATAMUNGE_NO_MEMORY if allocation fails.
 *  @par References
 *  - RFC 4648, section 4, https://www.rfc-editor.org/rfc/rfc4648#section-4
 *  @see C++: base64.hpp
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_base64_encode(
    const unsigned char* data, size_t size, char** out);

DATAMUNGE_C_END

#endif
