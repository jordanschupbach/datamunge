/** @file binary.h
 *  @brief Bounded binary file I/O and checked loader arithmetic. */
#ifndef DATAMUNGE_NN_BINARY_H
#define DATAMUNGE_NN_BINARY_H

#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Native path character, wide on Windows and byte-sized elsewhere. */
#if defined(_WIN32)
typedef wchar_t datamunge_nn_PathChar;
#else
typedef char datamunge_nn_PathChar;
#endif

/** @brief Provide writable storage once the length of a binary file is known.
 *  @param userdata Caller state.
 *  @param size Required byte count, possibly zero.
 *  @param out Receives the destination, which may be null for a zero size.
 *  @return DATAMUNGE_OK or an allocation or caller error. */
typedef datamunge_status (*datamunge_nn_BinaryBuffer)(
    void* userdata, size_t size, uint8_t** out);

/** @brief Read a binary file of known length into caller-supplied storage.
 *  Checks the size before obtaining the destination and detects short reads
 *  and trailing data beyond the initial length.
 *  @param path NUL-terminated native file path.
 *  @param limit Maximum permitted length in bytes.
 *  @param buffer Callback providing writable storage for exactly that length.
 *  @param userdata State passed to buffer.
 *  @return DATAMUNGE_OK or an I/O, callback or argument error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_read_into(
    const datamunge_nn_PathChar* path, size_t limit, datamunge_nn_BinaryBuffer buffer, void* userdata);

/** @brief Read a binary file into a newly allocated buffer.
 *  @param path NUL-terminated native file path.
 *  @param limit Maximum permitted length in bytes.
 *  @param data On success receives the owned bytes, released with datamunge_free().
 *  @param size On success receives the number of bytes.
 *  @return DATAMUNGE_OK or an I/O, allocation or argument error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_read(
    const datamunge_nn_PathChar* path, size_t limit, uint8_t** data, size_t* size);

/** @brief Read through end-of-file, including from a nonseekable path such as a named pipe.
 *  @param path NUL-terminated native file path.
 *  @param limit Maximum permitted length in bytes. A byte beyond the limit reports an I/O error.
 *  @param data Receives the owned bytes on success, possibly null for empty input. Release with datamunge_free().
 *  @param size Receives the byte count on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or DATAMUNGE_IO_ERROR.
 *  @par Example
 *  @code{.c}
 *  uint8_t* bytes;
 *  size_t size;
 *  if (datamunge_nn_binary_read_stream(path, 1048576, &bytes, &size) == DATAMUNGE_OK)
 *    datamunge_free(bytes);
 *  @endcode
 *  @see datamunge_nn_binary_read() */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_read_stream(
    const datamunge_nn_PathChar* path, size_t limit, uint8_t** data, size_t* size);

/** @brief Replace a file with exactly the supplied bytes.
 *  @param path NUL-terminated native file path.
 *  @param data Borrowed data, which may be null for a zero size.
 *  @param size Number of bytes.
 *  @return DATAMUNGE_OK or an I/O or argument error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_write(
    const datamunge_nn_PathChar* path, const uint8_t* data, size_t size);

/** @brief Multiply two loader dimensions with overflow detection.
 *  @param a First dimension.
 *  @param b Second dimension.
 *  @param out Receives the product on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_product(size_t a, size_t b, size_t* out);

/** @brief Read an unsigned 32-bit big-endian field.
 *  @param data Borrowed bytes.
 *  @param size Number of bytes accessible from data.
 *  @param offset Starting byte of the field.
 *  @param out Receives the decoded number on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_binary_big_endian32(
    const uint8_t* data, size_t size, size_t offset, uint32_t* out);

DATAMUNGE_C_END
#endif
