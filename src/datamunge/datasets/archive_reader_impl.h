/** @file archive_reader_impl.h
 *  @brief Native bounded range, DEFLATE and gzip streams used by archive readers. */
#ifndef DATAMUNGE_DATASETS_ARCHIVE_READER_IMPL_H
#define DATAMUNGE_DATASETS_ARCHIVE_READER_IMPL_H

#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Read exactly one requested byte range from the underlying archive.
 *  @param context Caller-owned archive state.
 *  @param offset Absolute offset in bytes.
 *  @param out Receives size bytes.
 *  @param size Byte count to read.
 *  @return DATAMUNGE_OK or a caller I/O error. */
typedef datamunge_status (*datamunge_datasets_ArchiveReadAt)(
    void* context, uint64_t offset, unsigned char* out, size_t size);

/** @brief Interpret a bounded input range as stored bytes or compressed data. */
typedef enum datamunge_datasets_ArchiveCodec {
  DATAMUNGE_DATASETS_ARCHIVE_RAW,    /**< Byte-for-byte reads. */
  DATAMUNGE_DATASETS_ARCHIVE_DEFLATE, /**< RFC 1951 raw DEFLATE. */
  DATAMUNGE_DATASETS_ARCHIVE_GZIP     /**< RFC 1952 members with CRC-32 and ISIZE. */
} datamunge_datasets_ArchiveCodec;

/** @brief Own buffered input and decoder state, borrowing the underlying archive. */
typedef struct datamunge_datasets_ArchiveStream datamunge_datasets_ArchiveStream;

/** @brief Open a bounded stream and validate a gzip header when applicable.
 *  @param read Callback for absolute archive reads.
 *  @param context Borrowed callback state, live until the stream is freed.
 *  @param offset First byte of the range.
 *  @param length Number of bytes in the range.
 *  @param codec How to interpret the input.
 *  @param out Receives the owning stream on success, NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY,
 *          DATAMUNGE_RUNTIME_ERROR for malformed gzip, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ArchiveStream_open(
    datamunge_datasets_ArchiveReadAt read, void* context, uint64_t offset, uint64_t length,
    datamunge_datasets_ArchiveCodec codec, datamunge_datasets_ArchiveStream** out);

/** @brief Read or decode up to size bytes, with a short successful read only at EOF.
 *
 *  Gzip members are verified and concatenated in order. An error exhausts
 *  the stream. On error the caller discards the output buffer.
 *  @param stream Owning stream.
 *  @param out Caller storage of at least size bytes.
 *  @param size Requested output length.
 *  @param got Receives the actual length on success, or zero on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR
 *          for malformed compression, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ArchiveStream_read(
    datamunge_datasets_ArchiveStream* stream, unsigned char* out, size_t size, size_t* got);

/** @brief Release the stream and its buffers without closing the caller's archive.
 *  @param stream Owned stream, or NULL. */
DATAMUNGE_C_API void datamunge_datasets_ArchiveStream_free(datamunge_datasets_ArchiveStream* stream);

/** @brief Kind of archive member as stored in the archive. */
typedef enum datamunge_datasets_ArchiveKind {
  DATAMUNGE_DATASETS_ARCHIVE_REGULAR,   /**< Ordinary file. */
  DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY, /**< Directory entry. */
  DATAMUNGE_DATASETS_ARCHIVE_SYMLINK,   /**< Symbolic link. */
  DATAMUNGE_DATASETS_ARCHIVE_HARDLINK,  /**< Hard link. */
  DATAMUNGE_DATASETS_ARCHIVE_OTHER      /**< Unsupported member type. */
} datamunge_datasets_ArchiveKind;

/** @brief Borrowed metadata of the current archive member. */
typedef struct datamunge_datasets_ArchiveEntry {
  datamunge_text name;                  /**< Stored name, valid until the next member or release. */
  datamunge_datasets_ArchiveKind kind;   /**< Type from the container. */
  uint64_t size;                        /**< Expanded byte count. */
} datamunge_datasets_ArchiveEntry;

/** @brief Native archive container reader. */
typedef struct datamunge_datasets_ArchiveReader datamunge_datasets_ArchiveReader;

/** @brief Detect and open an archive from bounded random-access input.
 *  @param read Callback providing exact file ranges.
 *  @param context Borrowed callback state.
 *  @param size File size in bytes.
 *  @param name File name used in open diagnostics.
 *  @param out Receives the owning reader, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY,
 *          DATAMUNGE_RUNTIME_ERROR, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ArchiveReader_open(
    datamunge_datasets_ArchiveReadAt read, void* context, uint64_t size, const char* name,
    datamunge_datasets_ArchiveReader** out);

/** @brief Advance to a ZIP or tar member. See datamunge_datasets_ArchiveTar_next().
 *  @param reader Open reader.
 *  @param entry Receives the current member metadata.
 *  @param found Receives false at end of archive.
 *  @return The same statuses as datamunge_datasets_ArchiveTar_next(). */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ArchiveReader_next(
    datamunge_datasets_ArchiveReader* reader, datamunge_datasets_ArchiveEntry* entry, bool* found);

/** @brief Stream and checksum a member's bytes.
 *  @param reader Open reader.
 *  @param out Caller storage of at least size bytes.
 *  @param size Requested length.
 *  @param got Actual count, zero after verification at end of member or on error.
 *  @return The same statuses as datamunge_datasets_ArchiveTar_read(), with runtime errors
 *          also covering unaccepted ZIP methods and checksums. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_ArchiveReader_read(
    datamunge_datasets_ArchiveReader* reader, unsigned char* out, size_t size, size_t* got);

/** @brief Return the detected archive format.
 *  @param reader Open reader, or NULL.
 *  @return Static format name, or NULL for no reader. */
DATAMUNGE_C_API const char* datamunge_datasets_ArchiveReader_format(const datamunge_datasets_ArchiveReader* reader);

/** @brief Release buffered archive state without closing the caller's input.
 *  @param reader Owned archive, or NULL. */
DATAMUNGE_C_API void datamunge_datasets_ArchiveReader_free(datamunge_datasets_ArchiveReader* reader);

DATAMUNGE_C_END
#endif
