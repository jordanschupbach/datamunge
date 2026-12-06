/** @file tfrecord.h
 *  @brief TFRecord framing and tf.Example encoding. C++: tfrecord.hpp. */
#ifndef DATAMUNGE_NN_TFRECORD_H
#define DATAMUNGE_NN_TFRECORD_H

#include <datamunge/base/text.h>
#include <datamunge/nn/binary.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Reflected CRC-32C with initial and final complements.
 *  @param data Borrowed bytes, possibly NULL when size is zero.
 *  @param size Number of bytes.
 *  @return Castagnoli checksum, zero for empty input.
 *  @par Example
 *  @code{.c}
 *  uint32_t crc = datamunge_nn_crc32c((const uint8_t*)"123456789", 9);
 *  @endcode */
DATAMUNGE_C_API uint32_t datamunge_nn_crc32c(const uint8_t* data, size_t size);

/** @brief Rotate and offset the CRC-32C as required by TFRecord.
 *  @param data Borrowed bytes, possibly NULL when size is zero.
 *  @param size Number of bytes.
 *  @return Masked CRC-32C.
 *  @par Example
 *  @code{.c}
 *  uint32_t crc = datamunge_nn_tfrecord_masked_crc(NULL, 0);
 *  @endcode */
DATAMUNGE_C_API uint32_t datamunge_nn_tfrecord_masked_crc(const uint8_t* data, size_t size);

/** @brief Check an exact TFRecord compression name.
 *  @param compression Empty, GZIP or ZLIB.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_tfrecord_validate_compression(datamunge_text_of("GZIP"));
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tfrecord_validate_compression(datamunge_text compression);

/** @brief Write the low width bytes of an integer in little-endian order.
 *  @param output Writable buffer of width bytes.
 *  @param value Integer to encode.
 *  @param width Byte count from zero through eight.
 *  @par Example
 *  @code{.c}
 *  uint8_t word[4];
 *  datamunge_nn_tfrecord_put_le(word, 42, 4);
 *  @endcode */
DATAMUNGE_C_API void datamunge_nn_tfrecord_put_le(uint8_t* output, uint64_t value, size_t width);

/** @brief Decode a little-endian integer.
 *  @param input Readable buffer of width bytes.
 *  @param width Byte count from zero through eight.
 *  @return Decoded integer.
 *  @par Example
 *  @code{.c}
 *  const uint8_t word[] = {42, 0};
 *  uint64_t value = datamunge_nn_tfrecord_get_le(word, 2);
 *  @endcode */
DATAMUNGE_C_API uint64_t datamunge_nn_tfrecord_get_le(const uint8_t* input, size_t width);

/** @brief Compress one stream as a deterministic gzip member.
 *  @param input Borrowed raw bytes.
 *  @param size Number of bytes.
 *  @param out Receives an allocated member, released with datamunge_free().
 *  @param out_size Receives the compressed size.
 *  @return DATAMUNGE_OK or an argument, size or allocation error.
 *  @par Example
 *  @code{.c}
 *  uint8_t* compressed = NULL;
 *  size_t size = 0;
 *  datamunge_nn_tfrecord_gzip((const uint8_t*)"sample", 6, &compressed, &size);
 *  datamunge_free(compressed);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tfrecord_gzip(
    const uint8_t* input, size_t size, uint8_t** out, size_t* out_size);

/** @brief Inflate one gzip member and check its exact size and CRC-32.
 *  @param input Borrowed gzip bytes.
 *  @param size Number of bytes.
 *  @param out Receives an allocated buffer, released with datamunge_free().
 *  @param out_size Receives the decompressed size.
 *  @return DATAMUNGE_OK or an argument, compression or allocation error.
 *  @par Example
 *  @code{.c}
 *  uint8_t* bytes = NULL;
 *  size_t size = 0;
 *  datamunge_nn_tfrecord_gunzip(member, member_size, &bytes, &size);
 *  datamunge_free(bytes);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tfrecord_gunzip(
    const uint8_t* input, size_t size, uint8_t** out, size_t* out_size);

/** @brief Receive one validated frame, including zero-length records.
 *  @param context User state.
 *  @param record Payload bytes, borrowed for this call.
 *  @return DATAMUNGE_OK to continue or an error to stop decoding. */
typedef datamunge_status (*datamunge_nn_TfRecordVisitor)(void* context, datamunge_text record);

/** @brief Replace a file with framed TFRecord payloads.
 *  @param path NUL-terminated native path, with an existing parent directory.
 *  @param records Borrowed arbitrary payloads in output order.
 *  @param count Number of records, possibly zero.
 *  @param compression Empty, GZIP or ZLIB, applied to the whole stream.
 *  @return DATAMUNGE_OK or an argument, size, allocation or I/O error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text payload[] = {datamunge_text_of("sample")};
 *  datamunge_nn_tfrecord_write(path, payload, 1, datamunge_text_of("GZIP"));
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tfrecord_write(
    const datamunge_nn_PathChar* path, const datamunge_text* records, size_t count, datamunge_text compression);

/** @brief Read a file of at most 512 MiB, then validate checksums as frames are delivered.
 *  @param path NUL-terminated native path.
 *  @param compression Empty, GZIP or ZLIB. This option is explicit.
 *  @param visitor Called in file order for each validated frame. A later invalid
 *                 frame can fail after earlier callbacks have run.
 *  @param context User state passed to visitor.
 *  @return DATAMUNGE_OK or an argument, compression, frame, allocation, callback or I/O error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_tfrecord_read(path, datamunge_text_of("GZIP"), record_visitor, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tfrecord_read(
    const datamunge_nn_PathChar* path, datamunge_text compression, datamunge_nn_TfRecordVisitor visitor, void* context);

/** @brief Encode one unsigned protobuf varint.
 *  @param output Writable buffer with capacity for ten bytes.
 *  @param value Value to encode.
 *  @return Number of bytes written.
 *  @par Example
 *  @code{.c}
 *  uint8_t wire[10];
 *  size_t width = datamunge_nn_protobuf_write_varint(wire, 300);
 *  @endcode */
DATAMUNGE_C_API size_t datamunge_nn_protobuf_write_varint(uint8_t* output, uint64_t value);

/** @brief Read one protobuf varint and advance the borrowed cursor.
 *  @param input Borrowed protobuf bytes.
 *  @param at Position of the next unread byte.
 *  @param out Receives the integer.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  size_t at = 0;
 *  uint64_t value;
 *  datamunge_nn_protobuf_read_varint(datamunge_text_n("\xac\x02", 2), &at, &value);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_protobuf_read_varint(datamunge_text input, size_t* at, uint64_t* out);

/** @brief Read a length-delimited protobuf field.
 *  @param input Borrowed protobuf bytes.
 *  @param at Position of the next unread byte.
 *  @param out Receives a view into input.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  size_t at = 0;
 *  datamunge_text value;
 *  datamunge_nn_protobuf_read_bytes(datamunge_text_n("\x01" "x", 2), &at, &value);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_protobuf_read_bytes(datamunge_text input, size_t* at, datamunge_text* out);

/** @brief Skip a protobuf wire value of type 0, 1, 2 or 5.
 *  @param input Borrowed protobuf bytes.
 *  @param at Position of the next unread byte.
 *  @param wire Wire type to skip.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  size_t at = 0;
 *  datamunge_nn_protobuf_skip(datamunge_text_n("\x01", 1), &at, 0);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_protobuf_skip(datamunge_text input, size_t* at, int wire);

/** @brief Active list types used in a tf.Example feature. */
typedef enum datamunge_nn_FeatureListKind {
  DATAMUNGE_NN_FEATURE_LIST_BYTES = 1, /**< Repeated byte strings. */
  DATAMUNGE_NN_FEATURE_LIST_FLOAT = 2, /**< Repeated IEEE binary32 values. */
  DATAMUNGE_NN_FEATURE_LIST_INT64 = 3  /**< Repeated signed Int64 values. */
} datamunge_nn_FeatureListKind;

/** @brief Borrowed active list from a tf.Example feature. */
typedef struct datamunge_nn_FeatureView {
  int kind;          /**< A datamunge_nn_FeatureListKind code. */
  size_t count;      /**< Number of elements. */
  const void* values; /**< Packed datamunge_text, float or int64_t elements according to kind. */
} datamunge_nn_FeatureView;

/** @brief A key and its borrowed feature list. */
typedef struct datamunge_nn_ExampleEntry {
  datamunge_text key;               /**< Exact key bytes. */
  datamunge_nn_FeatureView feature; /**< Selected feature list. */
} datamunge_nn_ExampleEntry;

/** @brief Receive a feature by key, or a dense feature in schema order.
 *  @param context User state.
 *  @param key Exact key bytes, borrowed until callback return.
 *  @param feature Borrowed list, or NULL for an absent key with a caller-supplied default.
 *  @return DATAMUNGE_OK to continue or an error to stop. */
typedef datamunge_status (*datamunge_nn_ExampleVisitor)(
    void* context, datamunge_text key, const datamunge_nn_FeatureView* feature);

/** @brief Encode a tf.Example with deterministically ordered feature keys.
 *  @param entries Borrowed entries in strictly ascending key order.
 *  @param count Number of entries, possibly zero.
 *  @param buffer Callback providing writable output bytes.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK or an argument, size or buffer error.
 *  @par Example
 *  @code{.c}
 *  const int64_t label[] = {7};
 *  const datamunge_nn_ExampleEntry row = {datamunge_text_of("label"), {DATAMUNGE_NN_FEATURE_LIST_INT64, 1, label}};
 *  datamunge_nn_serialize_example(&row, 1, buffer, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_serialize_example(
    const datamunge_nn_ExampleEntry* entries, size_t count, datamunge_nn_BinaryBuffer buffer, void* context);

/** @brief Decode one feature, accepting packed or unpacked numeric lists.
 *  The last supported oneof member wins, and an empty feature defaults to an empty Float32 list.
 *  @param bytes Borrowed Feature payload.
 *  @param visitor Receives a feature with an empty key.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK or a format, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_parse_feature(datamunge_text_of(""), feature_visitor, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_parse_feature(
    datamunge_text bytes, datamunge_nn_ExampleVisitor visitor, void* context);

/** @brief Decode an Example map and visit its entries in byte-sorted key order.
 *  Later duplicate keys replace earlier ones. Supported unknown fields are skipped.
 *  @param bytes Borrowed complete Example.
 *  @param visitor Receives each surviving entry after format validation.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK or a format, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_parse_example(datamunge_text_of(""), feature_visitor, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_parse_example(
    datamunge_text bytes, datamunge_nn_ExampleVisitor visitor, void* context);

/** @brief Type, length and missing-value policy of a fixed-length schema entry. */
typedef struct datamunge_nn_DenseSpec {
  datamunge_text key; /**< Exact feature name. */
  int kind;          /**< Expected list code. */
  int64_t size;      /**< Expected count for a present feature. */
  bool has_default;  /**< An absent key is reported to the caller for default substitution. */
} datamunge_nn_DenseSpec;

/** @brief Decode fixed-length features and deliver them in schema order.
 *  A present feature must match both kind and size. The visitor supplies defaults
 *  for absent optional fields.
 *  @param bytes Borrowed complete Example.
 *  @param specs Borrowed schema entries in requested order.
 *  @param count Number of schema entries.
 *  @param visitor Receives the selected feature or NULL for an allowed missing key.
 *  @param context Caller state.
 *  @return DATAMUNGE_OK or a format, schema, allocation or callback error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_DenseSpec spec = {datamunge_text_of("label"), DATAMUNGE_NN_FEATURE_LIST_INT64, 1, true};
 *  datamunge_nn_parse_single_example(datamunge_text_of(""), &spec, 1, feature_visitor, context);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_parse_single_example(
    datamunge_text bytes, const datamunge_nn_DenseSpec* specs, size_t count,
    datamunge_nn_ExampleVisitor visitor, void* context);

DATAMUNGE_C_END
#endif
