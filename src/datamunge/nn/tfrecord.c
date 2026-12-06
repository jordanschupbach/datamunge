/** @file tfrecord.c
 *  @brief Native TFRecord framing, compression, and tf.Example wire operations. */
#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <datamunge/image/zlib_codec.h>
#include <datamunge/nn/tfrecord.h>

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

/** @brief Reflected CRC table for the Castagnoli polynomial 0x82f63b78. */
static const uint32_t crc32c_table[256] = {
  0x00000000u, 0xf26b8303u, 0xe13b70f7u, 0x1350f3f4u, 0xc79a971fu, 0x35f1141cu, 0x26a1e7e8u, 0xd4ca64ebu,
  0x8ad958cfu, 0x78b2dbccu, 0x6be22838u, 0x9989ab3bu, 0x4d43cfd0u, 0xbf284cd3u, 0xac78bf27u, 0x5e133c24u,
  0x105ec76fu, 0xe235446cu, 0xf165b798u, 0x030e349bu, 0xd7c45070u, 0x25afd373u, 0x36ff2087u, 0xc494a384u,
  0x9a879fa0u, 0x68ec1ca3u, 0x7bbcef57u, 0x89d76c54u, 0x5d1d08bfu, 0xaf768bbcu, 0xbc267848u, 0x4e4dfb4bu,
  0x20bd8edeu, 0xd2d60dddu, 0xc186fe29u, 0x33ed7d2au, 0xe72719c1u, 0x154c9ac2u, 0x061c6936u, 0xf477ea35u,
  0xaa64d611u, 0x580f5512u, 0x4b5fa6e6u, 0xb93425e5u, 0x6dfe410eu, 0x9f95c20du, 0x8cc531f9u, 0x7eaeb2fau,
  0x30e349b1u, 0xc288cab2u, 0xd1d83946u, 0x23b3ba45u, 0xf779deaeu, 0x05125dadu, 0x1642ae59u, 0xe4292d5au,
  0xba3a117eu, 0x4851927du, 0x5b016189u, 0xa96ae28au, 0x7da08661u, 0x8fcb0562u, 0x9c9bf696u, 0x6ef07595u,
  0x417b1dbcu, 0xb3109ebfu, 0xa0406d4bu, 0x522bee48u, 0x86e18aa3u, 0x748a09a0u, 0x67dafa54u, 0x95b17957u,
  0xcba24573u, 0x39c9c670u, 0x2a993584u, 0xd8f2b687u, 0x0c38d26cu, 0xfe53516fu, 0xed03a29bu, 0x1f682198u,
  0x5125dad3u, 0xa34e59d0u, 0xb01eaa24u, 0x42752927u, 0x96bf4dccu, 0x64d4cecfu, 0x77843d3bu, 0x85efbe38u,
  0xdbfc821cu, 0x2997011fu, 0x3ac7f2ebu, 0xc8ac71e8u, 0x1c661503u, 0xee0d9600u, 0xfd5d65f4u, 0x0f36e6f7u,
  0x61c69362u, 0x93ad1061u, 0x80fde395u, 0x72966096u, 0xa65c047du, 0x5437877eu, 0x4767748au, 0xb50cf789u,
  0xeb1fcbadu, 0x197448aeu, 0x0a24bb5au, 0xf84f3859u, 0x2c855cb2u, 0xdeeedfb1u, 0xcdbe2c45u, 0x3fd5af46u,
  0x7198540du, 0x83f3d70eu, 0x90a324fau, 0x62c8a7f9u, 0xb602c312u, 0x44694011u, 0x5739b3e5u, 0xa55230e6u,
  0xfb410cc2u, 0x092a8fc1u, 0x1a7a7c35u, 0xe811ff36u, 0x3cdb9bddu, 0xceb018deu, 0xdde0eb2au, 0x2f8b6829u,
  0x82f63b78u, 0x709db87bu, 0x63cd4b8fu, 0x91a6c88cu, 0x456cac67u, 0xb7072f64u, 0xa457dc90u, 0x563c5f93u,
  0x082f63b7u, 0xfa44e0b4u, 0xe9141340u, 0x1b7f9043u, 0xcfb5f4a8u, 0x3dde77abu, 0x2e8e845fu, 0xdce5075cu,
  0x92a8fc17u, 0x60c37f14u, 0x73938ce0u, 0x81f80fe3u, 0x55326b08u, 0xa759e80bu, 0xb4091bffu, 0x466298fcu,
  0x1871a4d8u, 0xea1a27dbu, 0xf94ad42fu, 0x0b21572cu, 0xdfeb33c7u, 0x2d80b0c4u, 0x3ed04330u, 0xccbbc033u,
  0xa24bb5a6u, 0x502036a5u, 0x4370c551u, 0xb11b4652u, 0x65d122b9u, 0x97baa1bau, 0x84ea524eu, 0x7681d14du,
  0x2892ed69u, 0xdaf96e6au, 0xc9a99d9eu, 0x3bc21e9du, 0xef087a76u, 0x1d63f975u, 0x0e330a81u, 0xfc588982u,
  0xb21572c9u, 0x407ef1cau, 0x532e023eu, 0xa145813du, 0x758fe5d6u, 0x87e466d5u, 0x94b49521u, 0x66df1622u,
  0x38cc2a06u, 0xcaa7a905u, 0xd9f75af1u, 0x2b9cd9f2u, 0xff56bd19u, 0x0d3d3e1au, 0x1e6dcdeeu, 0xec064eedu,
  0xc38d26c4u, 0x31e6a5c7u, 0x22b65633u, 0xd0ddd530u, 0x0417b1dbu, 0xf67c32d8u, 0xe52cc12cu, 0x1747422fu,
  0x49547e0bu, 0xbb3ffd08u, 0xa86f0efcu, 0x5a048dffu, 0x8ecee914u, 0x7ca56a17u, 0x6ff599e3u, 0x9d9e1ae0u,
  0xd3d3e1abu, 0x21b862a8u, 0x32e8915cu, 0xc083125fu, 0x144976b4u, 0xe622f5b7u, 0xf5720643u, 0x07198540u,
  0x590ab964u, 0xab613a67u, 0xb831c993u, 0x4a5a4a90u, 0x9e902e7bu, 0x6cfbad78u, 0x7fab5e8cu, 0x8dc0dd8fu,
  0xe330a81au, 0x115b2b19u, 0x020bd8edu, 0xf0605beeu, 0x24aa3f05u, 0xd6c1bc06u, 0xc5914ff2u, 0x37faccf1u,
  0x69e9f0d5u, 0x9b8273d6u, 0x88d28022u, 0x7ab90321u, 0xae7367cau, 0x5c18e4c9u, 0x4f48173du, 0xbd23943eu,
  0xf36e6f75u, 0x0105ec76u, 0x12551f82u, 0xe03e9c81u, 0x34f4f86au, 0xc69f7b69u, 0xd5cf889du, 0x27a40b9eu,
  0x79b737bau, 0x8bdcb4b9u, 0x988c474du, 0x6ae7c44eu, 0xbe2da0a5u, 0x4c4623a6u, 0x5f16d052u, 0xad7d5351u,
};

uint32_t datamunge_nn_crc32c(const uint8_t* data, size_t size) {
  uint32_t crc = UINT32_MAX;
  for (size_t i = 0; i < size; ++i) crc = crc32c_table[(crc ^ data[i]) & 255u] ^ (crc >> 8);
  return crc ^ UINT32_MAX;
}

/** @brief Mask a TFRecord checksum in its unsigned 32-bit representation. */
static uint32_t masked_crc(const uint8_t* data, size_t size) {
  const uint32_t crc = datamunge_nn_crc32c(data, size);
  return ((crc >> 15) | (crc << 17)) + UINT32_C(0xa282ead8);
}

uint32_t datamunge_nn_tfrecord_masked_crc(const uint8_t* data, size_t size) {
  return masked_crc(data, size);
}

/** @brief Store an integer of a known byte width. */
static void put_le(uint8_t* output, uint64_t value, size_t width) {
  for (size_t i = 0; i < width; ++i) output[i] = (uint8_t)(value >> (8 * i));
}

/** @brief Read an integer of a checked byte width. */
static uint64_t get_le(const uint8_t* input, size_t width) {
  uint64_t value = 0;
  for (size_t i = 0; i < width; ++i) value |= (uint64_t)input[i] << (8 * i);
  return value;
}

void datamunge_nn_tfrecord_put_le(uint8_t* output, uint64_t value, size_t width) {
  put_le(output, value, width);
}

uint64_t datamunge_nn_tfrecord_get_le(const uint8_t* input, size_t width) {
  return get_le(input, width);
}

/** @brief Native selection of a whole-stream compression wrapper. */
typedef enum Compression { TF_PLAIN, TF_GZIP, TF_ZLIB } Compression;

/** @brief Look up a supported case-sensitive wrapper name. */
static datamunge_status compression_kind(datamunge_text name, Compression* out) {
  if (name.size == 0) *out = TF_PLAIN;
  else if (name.size == 4 && name.data && memcmp(name.data, "GZIP", 4) == 0) *out = TF_GZIP;
  else if (name.size == 4 && name.data && memcmp(name.data, "ZLIB", 4) == 0) *out = TF_ZLIB;
  else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TFRecord compression must be empty, GZIP or ZLIB");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tfrecord_validate_compression(datamunge_text compression) {
  Compression kind;
  return compression_kind(compression, &kind);
}

datamunge_status datamunge_nn_tfrecord_gzip(const uint8_t* input, size_t size, uint8_t** out, size_t* out_size) {
  if (!out || !out_size || (!input && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid GZIP TFRecord buffers");
  uint8_t* deflated = NULL;
  size_t compressed = 0;
  DATAMUNGE_TRY(datamunge_image_deflate_compress(input, size, 6, &deflated, &compressed));
  static const uint8_t header[] = {0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255};
  uint8_t* member = compressed <= SIZE_MAX - 18 ? datamunge_alloc(compressed + 18) : NULL;
  if (!member) {
    datamunge_free(deflated);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate GZIP TFRecord member");
  }
  memcpy(member, header, sizeof header);
  memcpy(member + sizeof header, deflated, compressed);
  datamunge_free(deflated);
  put_le(member + sizeof header + compressed, datamunge_image_crc32_update(0, input, size), 4);
  put_le(member + sizeof header + compressed + 4, (uint32_t)size, 4);
  *out = member;
  *out_size = compressed + 18;
  return DATAMUNGE_OK;
}

/** @brief Add gzip context without passing the thread-local error buffer back as an alias. */
static datamunge_status gzip_inflate_error(void) {
  char message[256];
  const char* error = datamunge_last_error();
  if (strcmp(error, "deflate_decompress: decompressed output exceeds max_output") == 0)
    error = "deflate_decompress: decompressed size does not match the expected size";
  snprintf(message, sizeof message, "%s", error);
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GZIP TFRecord: %s", message);
}

datamunge_status datamunge_nn_tfrecord_gunzip(const uint8_t* input, size_t size, uint8_t** out, size_t* out_size) {
  if (!out || !out_size || (!input && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid GZIP TFRecord buffers");
  if (size < 18 || input[0] != 0x1f || input[1] != 0x8b || input[2] != 8)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GZIP TFRecord: bad header");
  const unsigned flags = input[3];
  const size_t trailer = size - 8;
  size_t at = 10;
  if (flags & 4u) at += 2 + (size_t)get_le(input + at, 2);
  for (unsigned bit = 8u; bit <= 16u; bit <<= 1) {
    if (!(flags & bit)) continue;
    const uint8_t* stop = at < trailer ? memchr(input + at, 0, trailer - at) : NULL;
    if (!stop) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GZIP TFRecord: truncated stream");
    at = (size_t)(stop - input) + 1;
  }
  if ((flags & 2u) && at <= SIZE_MAX - 2) at += 2;
  if (at > trailer) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GZIP TFRecord: truncated stream");
  const uint32_t crc = (uint32_t)get_le(input + trailer, 4);
  const size_t expected = (size_t)get_le(input + trailer + 4, 4);
  size_t output_size = 0;
  uint8_t* bytes = NULL;
  const datamunge_status status =
      datamunge_image_deflate_decompress_limited(input + at, trailer - at, expected, &bytes, &output_size);
  if (status == DATAMUNGE_RUNTIME_ERROR) return gzip_inflate_error();
  if (status != DATAMUNGE_OK) return status;
  if (output_size != expected) {
    datamunge_free(bytes);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "GZIP TFRecord: deflate_decompress: decompressed size does not match the expected size");
  }
  if (datamunge_image_crc32_update(0, bytes, output_size) != crc) {
    datamunge_free(bytes);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GZIP TFRecord: CRC-32 mismatch");
  }
  *out = bytes;
  *out_size = output_size;
  return DATAMUNGE_OK;
}

/** @brief Check a size-delimited byte view before reading it. */
static bool readable(datamunge_text text) {
  return text.data || !text.size;
}

/** @brief Validate framed length and calculate the required output bytes. */
static datamunge_status frame_size(const datamunge_text* records, size_t count, size_t* size) {
  if ((count && !records) || count > SIZE_MAX / sizeof *records)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid TFRecord payload list");
  *size = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!readable(records[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing TFRecord payload");
    if (*size > SIZE_MAX - 16 || records[i].size > SIZE_MAX - 16 - *size)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "TFRecord stream size overflow");
    *size += 16 + records[i].size;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tfrecord_write(
    const datamunge_nn_PathChar* path, const datamunge_text* records, size_t count, datamunge_text compression) {
  Compression kind = TF_PLAIN;
  DATAMUNGE_TRY(compression_kind(compression, &kind));
  size_t size = 0;
  DATAMUNGE_TRY(frame_size(records, count, &size));
  uint8_t* plain = datamunge_alloc(size);
  if (!plain) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate TFRecord stream");
  uint8_t* dest = plain;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_text record = records[i];
    put_le(dest, record.size, 8);
    put_le(dest + 8, masked_crc(dest, 8), 4);
    if (record.size) memcpy(dest + 12, record.data, record.size);
    put_le(dest + 12 + record.size, masked_crc((const uint8_t*)record.data, record.size), 4);
    dest += 16 + record.size;
  }

  uint8_t* compressed = NULL;
  size_t compressed_size = 0;
  datamunge_status status = DATAMUNGE_OK;
  if (kind == TF_GZIP) status = datamunge_nn_tfrecord_gzip(plain, size, &compressed, &compressed_size);
  if (kind == TF_ZLIB) status = datamunge_image_zlib_compress(plain, size, 6, &compressed, &compressed_size);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_binary_write(path, compressed ? compressed : plain, compressed ? compressed_size : size);
  datamunge_free(compressed);
  datamunge_free(plain);
  return status;
}

/** @brief Validate frame lengths and checksums before reporting each payload. */
static datamunge_status read_frames(
    const uint8_t* input, size_t size, datamunge_nn_TfRecordVisitor visitor, void* context) {
  for (size_t at = 0; at < size;) {
    if (size - at < 12) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated TFRecord length header");
    if (masked_crc(input + at, 8) != get_le(input + at + 8, 4))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "corrupted TFRecord length (CRC-32C mismatch)");
    const uint64_t length = get_le(input + at, 8);
    at += 12;
    if (size - at < 4 || length > size - at - 4)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated TFRecord payload");
    const size_t length_bytes = (size_t)length;
    if (masked_crc(input + at, length_bytes) != get_le(input + at + length_bytes, 4))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "corrupted TFRecord payload (CRC-32C mismatch)");
    DATAMUNGE_TRY(visitor(context, datamunge_text_n((const char*)input + at, length_bytes)));
    at += length_bytes + 4;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tfrecord_read(
    const datamunge_nn_PathChar* path, datamunge_text compression,
    datamunge_nn_TfRecordVisitor visitor, void* context) {
  Compression kind = TF_PLAIN;
  DATAMUNGE_TRY(compression_kind(compression, &kind));
  if (!visitor) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing TFRecord visitor");
  uint8_t* input = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(datamunge_nn_binary_read(path, 512u * 1024u * 1024u, &input, &size));
  uint8_t* decoded = NULL;
  size_t decoded_size = 0;
  datamunge_status status = DATAMUNGE_OK;
  if (kind == TF_GZIP) status = datamunge_nn_tfrecord_gunzip(input, size, &decoded, &decoded_size);
  if (kind == TF_ZLIB)
    status = datamunge_image_zlib_decompress_limited(
        input, size, DATAMUNGE_IMAGE_DEFAULT_MAX_INFLATE_OUTPUT, &decoded, &decoded_size);
  if (status == DATAMUNGE_OK)
    status = read_frames(decoded ? decoded : input, decoded ? decoded_size : size, visitor, context);
  datamunge_free(decoded);
  datamunge_free(input);
  return status;
}

/** @brief Emit an unsigned varint and return the cursor just beyond it. */
static uint8_t* write_varint(uint8_t* at, uint64_t value) {
  while (value >= 128) {
    *at++ = (uint8_t)((value & 127u) | 128u);
    value >>= 7;
  }
  *at++ = (uint8_t)value;
  return at;
}

size_t datamunge_nn_protobuf_write_varint(uint8_t* output, uint64_t value) {
  return (size_t)(write_varint(output, value) - output);
}

/** @brief Decode a varint, retaining the legacy interpretation of the tenth byte. */
static datamunge_status read_varint(datamunge_text input, size_t* at, uint64_t* out) {
  uint64_t value = 0;
  for (unsigned shift = 0; shift < 64; shift += 7) {
    if (*at >= input.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: truncated varint");
    const uint8_t b = (uint8_t)input.data[(*at)++];
    value |= (uint64_t)(b & 127u) << shift;
    if (!(b & 128u)) {
      *out = value;
      return DATAMUNGE_OK;
    }
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: varint too long");
}

datamunge_status datamunge_nn_protobuf_read_varint(datamunge_text input, size_t* at, uint64_t* out) {
  if (!readable(input) || !at || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid protobuf reader");
  return read_varint(input, at, out);
}

/** @brief Borrow the contents of one checked length-delimited field. */
static datamunge_status read_bytes(datamunge_text input, size_t* at, datamunge_text* out) {
  uint64_t length = 0;
  DATAMUNGE_TRY(read_varint(input, at, &length));
  if (length > input.size - *at) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: truncated field");
  *out = datamunge_text_n(input.data + *at, (size_t)length);
  *at += (size_t)length;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_protobuf_read_bytes(datamunge_text input, size_t* at, datamunge_text* out) {
  if (!readable(input) || !at || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid protobuf reader");
  return read_bytes(input, at, out);
}

/** @brief Consume the value of a supported unknown field without copying it. */
static datamunge_status skip_field(datamunge_text input, size_t* at, int wire) {
  switch (wire) {
    case 0: {
      uint64_t ignored;
      DATAMUNGE_TRY(read_varint(input, at, &ignored));
      break;
    }
    case 1:
      if (*at <= SIZE_MAX - 8) *at += 8;
      else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: truncated field");
      break;
    case 2: {
      datamunge_text ignored = {0};
      DATAMUNGE_TRY(read_bytes(input, at, &ignored));
      break;
    }
    case 5:
      if (*at <= SIZE_MAX - 4) *at += 4;
      else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: truncated field");
      break;
    default: return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: unsupported wire type");
  }
  if (*at > input.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: truncated field");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_protobuf_skip(datamunge_text input, size_t* at, int wire) {
  if (!readable(input) || !at) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid protobuf reader");
  return skip_field(input, at, wire);
}

/** @brief Compare keys using unsigned byte order, as C++ string keys are ordered. */
static int compare_keys(datamunge_text a, datamunge_text b) {
  const size_t common = a.size < b.size ? a.size : b.size;
  const int result = common ? memcmp(a.data, b.data, common) : 0;
  return result ? result : (a.size > b.size) - (a.size < b.size);
}

/** @brief Return the byte width of an unsigned varint. */
static size_t varint_size(uint64_t value) {
  size_t bytes = 1;
  while (value >= 128) {
    value >>= 7;
    ++bytes;
  }
  return bytes;
}

/** @brief Add a serialized length without allowing wraparound. */
static datamunge_status add_length(size_t* current, size_t increase) {
  if (increase > SIZE_MAX - *current)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tf.Example: serialized size overflow");
  *current += increase;
  return DATAMUNGE_OK;
}

/** @brief Add the exact encoded size of a length-delimited protobuf field. */
static datamunge_status add_delimited(size_t* current, uint64_t tag, size_t size) {
  DATAMUNGE_TRY(add_length(current, varint_size(tag) + varint_size(size)));
  return add_length(current, size);
}

/** @brief Write a length-delimited header before its known-size payload. */
static uint8_t* write_header(uint8_t* cursor, uint64_t tag, size_t size) {
  return write_varint(write_varint(cursor, tag), size);
}

/** @brief Write one length-delimited field with a borrowed byte payload. */
static uint8_t* write_bytes(uint8_t* cursor, uint64_t tag, datamunge_text text) {
  cursor = write_header(cursor, tag, text.size);
  if (text.size) memcpy(cursor, text.data, text.size);
  return cursor + text.size;
}

/** @brief Sizes needed for direct serialization of one map entry. */
typedef struct WireSizes {
  size_t entry;   /**< Encoded map entry length. */
  size_t feature; /**< Length of its feature value. */
  size_t list;    /**< Length of the selected list message. */
  size_t packed;  /**< Length of the packed numeric field, if present. */
} WireSizes;

/** @brief Construct the length-delimited oneof tag from a legacy feature kind. */
static uint64_t feature_tag(int kind) {
  return ((uint64_t)kind << 3) | 2u;
}

/** @brief Validate and size a map entry before supplying the writing buffer. */
static datamunge_status entry_sizes(const datamunge_nn_ExampleEntry* entry, WireSizes* sizes) {
  *sizes = (WireSizes){0};
  const datamunge_nn_FeatureView f = entry->feature;
  if (!readable(entry->key) || (f.count && !f.values))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid tf.Example feature buffers");
  if (f.kind == DATAMUNGE_NN_FEATURE_LIST_BYTES) {
    if (f.count > SIZE_MAX / sizeof(datamunge_text))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tf.Example: serialized size overflow");
    const datamunge_text* bytes = f.values;
    for (size_t i = 0; i < f.count; ++i) {
      if (!readable(bytes[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing tf.Example bytes");
      DATAMUNGE_TRY(add_delimited(&sizes->list, 10, bytes[i].size));
    }
  } else if (f.kind == DATAMUNGE_NN_FEATURE_LIST_FLOAT) {
    if (f.count > SIZE_MAX / 4) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tf.Example: serialized size overflow");
    sizes->packed = f.count * 4;
  } else {
    if (f.count > SIZE_MAX / sizeof(int64_t))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tf.Example: serialized size overflow");
    const int64_t* values = f.values;
    for (size_t i = 0; i < f.count; ++i) DATAMUNGE_TRY(add_length(&sizes->packed, varint_size((uint64_t)values[i])));
  }
  if (sizes->packed) DATAMUNGE_TRY(add_delimited(&sizes->list, 10, sizes->packed));
  DATAMUNGE_TRY(add_delimited(&sizes->feature, feature_tag(f.kind), sizes->list));
  DATAMUNGE_TRY(add_delimited(&sizes->entry, 10, entry->key.size));
  return add_delimited(&sizes->entry, 18, sizes->feature);
}

/** @brief Emit a pre-sized map entry in the deterministic wire order. */
static uint8_t* write_entry(uint8_t* cursor, const datamunge_nn_ExampleEntry* entry, WireSizes size) {
  const datamunge_nn_FeatureView f = entry->feature;
  cursor = write_bytes(write_header(cursor, 10, size.entry), 10, entry->key);
  cursor = write_header(cursor, 18, size.feature);
  cursor = write_header(cursor, feature_tag(f.kind), size.list);
  if (f.kind == DATAMUNGE_NN_FEATURE_LIST_BYTES) {
    const datamunge_text* values = f.values;
    for (size_t i = 0; i < f.count; ++i) cursor = write_bytes(cursor, 10, values[i]);
  } else if (size.packed) {
    cursor = write_header(cursor, 10, size.packed);
    if (f.kind == DATAMUNGE_NN_FEATURE_LIST_FLOAT) {
      const float* values = f.values;
      for (size_t i = 0; i < f.count; ++i) {
        uint32_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        put_le(cursor, bits, 4);
        cursor += 4;
      }
    } else {
      const int64_t* values = f.values;
      for (size_t i = 0; i < f.count; ++i) cursor = write_varint(cursor, (uint64_t)values[i]);
    }
  }
  return cursor;
}

datamunge_status datamunge_nn_serialize_example(
    const datamunge_nn_ExampleEntry* entries, size_t count, datamunge_nn_BinaryBuffer buffer, void* context) {
  if (!buffer || (count && !entries) || count > SIZE_MAX / sizeof *entries || count > SIZE_MAX / sizeof(WireSizes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid tf.Example output or entry list");
  WireSizes local[24];
  WireSizes* sizes = count <= sizeof local / sizeof *local ? local : datamunge_alloc(count * sizeof *sizes);
  if (!sizes) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tf.Example size plan");
  datamunge_status status = DATAMUNGE_OK;
  size_t features = 0;
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i) {
    status = entry_sizes(&entries[i], &sizes[i]);
    if (status != DATAMUNGE_OK) break;
    if (i && compare_keys(entries[i - 1].key, entries[i].key) >= 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: keys must be strictly ordered");
      break;
    }
    status = add_delimited(&features, 10, sizes[i].entry);
  }
  size_t size = 0;
  if (status == DATAMUNGE_OK) status = add_delimited(&size, 10, features);
  uint8_t* out = NULL;
  if (status == DATAMUNGE_OK) status = buffer(context, size, &out);
  if (status == DATAMUNGE_OK && !out)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing tf.Example output buffer");
  if (status == DATAMUNGE_OK) {
    uint8_t* cursor = write_header(out, 10, features);
    for (size_t i = 0; i < count; ++i) cursor = write_entry(cursor, &entries[i], sizes[i]);
  }
  if (sizes != local) datamunge_free(sizes);
  return status;
}

/** @brief Decoding workspace for one active list, with local storage for short features. */
typedef struct ParsedFeature {
  void* heap;     /**< Large active list, released before changing type. */
  size_t count;   /**< Number of decoded elements. */
  size_t capacity;/**< Current heap capacity. */
  int kind;       /**< Active list code, zero for the default empty Float32 list. */
  union {
    datamunge_text bytes[2];
    float floats[8];
    int64_t ints[4];
  } local;        /**< Storage for small feature lists. */
} ParsedFeature;

/** @brief Release an active list and reset its kind to the default. */
static void free_feature(ParsedFeature* feature) {
  if (feature->heap) datamunge_free(feature->heap);
  feature->heap = NULL;
  feature->capacity = 0;
  feature->count = 0;
  feature->kind = 0;
}

/** @brief Reuse local or already allocated storage for one homogeneous list. */
static datamunge_status feature_extend(ParsedFeature* f, size_t added, void* small, size_t local_count,
                                       size_t width, void** dest) {
  if (added > SIZE_MAX / width - f->count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tf.Example: decoded list too large");
  const size_t total = f->count + added;
  if (total <= local_count && !f->heap) {
    *dest = (char*)small + f->count * width;
  } else {
    if (total > f->capacity) {
      const size_t limit = SIZE_MAX / width;
      size_t capacity = f->capacity ? f->capacity : local_count;
      while (capacity < total) capacity = capacity <= limit / 2 ? 2 * capacity : limit;
      void* expanded = datamunge_realloc(f->heap, capacity * width);
      if (!expanded) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tf.Example feature list");
      if (!f->heap) memcpy(expanded, small, f->count * width);
      f->heap = expanded;
      f->capacity = capacity;
    }
    *dest = (char*)f->heap + f->count * width;
  }
  f->count = total;
  return DATAMUNGE_OK;
}

/** @brief Borrow a parsed feature for the duration of its visitor. */
static datamunge_nn_FeatureView feature_view(const ParsedFeature* f) {
  const int kind = f->kind ? f->kind : DATAMUNGE_NN_FEATURE_LIST_FLOAT;
  const void* data = f->heap;
  if (!data) {
    if (kind == DATAMUNGE_NN_FEATURE_LIST_BYTES) data = f->local.bytes;
    else if (kind == DATAMUNGE_NN_FEATURE_LIST_FLOAT) data = f->local.floats;
    else data = f->local.ints;
  }
  return (datamunge_nn_FeatureView){kind, f->count, data};
}

/** @brief Read and place a packed Float32 sequence without changing bit patterns. */
static datamunge_status decode_floats(datamunge_text packed, ParsedFeature* f) {
  const size_t count = packed.size / 4;
  void* dest = NULL;
  DATAMUNGE_TRY(feature_extend(f, count, f->local.floats, 8, sizeof(float), &dest));
  float* values = dest;
  for (size_t i = 0; i < count; ++i) {
    const uint32_t bits = (uint32_t)get_le((const uint8_t*)packed.data + 4 * i, 4);
    memcpy(&values[i], &bits, sizeof bits);
  }
  return DATAMUNGE_OK;
}

/** @brief Convert the unsigned wire representation to signed Int64 without narrowing overflow. */
static int64_t signed_word(uint64_t bits) {
  return bits <= INT64_MAX ? (int64_t)bits : -1 - (int64_t)(UINT64_MAX - bits);
}

/** @brief Read and place one protobuf int64, retaining both signed endpoints. */
static datamunge_status decode_int(datamunge_text bytes, size_t* at, ParsedFeature* f) {
  uint64_t bits = 0;
  DATAMUNGE_TRY(read_varint(bytes, at, &bits));
  void* dest = NULL;
  DATAMUNGE_TRY(feature_extend(f, 1, f->local.ints, 4, sizeof(int64_t), &dest));
  *(int64_t*)dest = signed_word(bits);
  return DATAMUNGE_OK;
}

/** @brief Reserve a packed integer list once, using each terminating byte to count a value. */
static datamunge_status decode_ints(datamunge_text packed, ParsedFeature* f) {
  size_t count = 0;
  for (size_t i = 0; i < packed.size; ++i)
    count += (uint8_t)packed.data[i] < 128u;
  void* dest = NULL;
  DATAMUNGE_TRY(feature_extend(f, count, f->local.ints, 4, sizeof(int64_t), &dest));
  int64_t* next = dest;
  for (size_t cursor = 0; cursor < packed.size;) {
    const uint8_t byte = (uint8_t)packed.data[cursor];
    if (byte < 128u) {
      *next++ = byte;
      ++cursor;
    } else {
      uint64_t bits = 0;
      DATAMUNGE_TRY(read_varint(packed, &cursor, &bits));
      *next++ = signed_word(bits);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Decode one repeated field in the currently selected Feature list. */
static datamunge_status decode_list_value(datamunge_text list, size_t* at, int wire, ParsedFeature* f) {
  if (f->kind == DATAMUNGE_NN_FEATURE_LIST_BYTES) {
    if (wire != 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: bad bytes_list");
    datamunge_text text = {0};
    DATAMUNGE_TRY(read_bytes(list, at, &text));
    void* dest = NULL;
    DATAMUNGE_TRY(feature_extend(f, 1, f->local.bytes, 2, sizeof(datamunge_text), &dest));
    *(datamunge_text*)dest = text;
  } else if (f->kind == DATAMUNGE_NN_FEATURE_LIST_FLOAT) {
    datamunge_text packed = {0};
    if (wire == 2) {
      DATAMUNGE_TRY(read_bytes(list, at, &packed));
      if (packed.size % 4)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: bad packed float_list");
    } else if (wire == 5) {
      if (list.size - *at < 4)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: truncated float");
      packed = datamunge_text_n(list.data + *at, 4);
      *at += 4;
    } else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: bad float_list");
    return decode_floats(packed, f);
  } else if (wire == 0) {
    return decode_int(list, at, f);
  } else if (wire == 2) {
    datamunge_text packed = {0};
    DATAMUNGE_TRY(read_bytes(list, at, &packed));
    return decode_ints(packed, f);
  } else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tf.Example: bad int64_list");
  return DATAMUNGE_OK;
}

/** @brief Decode one Feature payload while retaining its last supported oneof field. */
static datamunge_status decode_feature(datamunge_text bytes, ParsedFeature* f) {
  for (size_t at = 0; at < bytes.size;) {
    uint64_t tag = 0;
    DATAMUNGE_TRY(read_varint(bytes, &at, &tag));
    const uint32_t field = (uint32_t)(tag >> 3);
    const int wire = (int)(tag & 7);
    if (field < 1 || field > 3 || wire != 2) {
      DATAMUNGE_TRY(skip_field(bytes, &at, wire));
      continue;
    }
    if (f->kind != (int)field) free_feature(f);
    f->kind = (int)field;
    f->count = 0;
    datamunge_text list = {0};
    DATAMUNGE_TRY(read_bytes(bytes, &at, &list));
    for (size_t cursor = 0; cursor < list.size;) {
      uint64_t item = 0;
      DATAMUNGE_TRY(read_varint(list, &cursor, &item));
      const int lwire = (int)(item & 7);
      if ((uint32_t)(item >> 3) == 1) {
        DATAMUNGE_TRY(decode_list_value(list, &cursor, lwire, f));
      } else {
        DATAMUNGE_TRY(skip_field(list, &cursor, lwire));
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parse_feature(
    datamunge_text bytes, datamunge_nn_ExampleVisitor visitor, void* context) {
  if (!readable(bytes) || !visitor)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid tf.Example input or visitor");
  ParsedFeature f = {0};
  datamunge_status status = decode_feature(bytes, &f);
  if (status == DATAMUNGE_OK) {
    const datamunge_nn_FeatureView view = feature_view(&f);
    status = visitor(context, datamunge_text_of(""), &view);
  }
  free_feature(&f);
  return status;
}

/** @brief One map entry, retaining its original position for last-wins duplicate handling. */
typedef struct ParsedEntry {
  datamunge_text key;      /**< Borrowed key from the encoded input. */
  size_t order;            /**< Index in the wire stream. */
  ParsedFeature feature;   /**< Owned decoded list. */
} ParsedEntry;

/** @brief Temporary map storage before the output visitor runs. */
typedef struct ParsedExample {
  ParsedEntry* entries;   /**< Heap or local entries. */
  size_t count;           /**< Number of initialized entries. */
  size_t capacity;        /**< Total allocated entries. */
  ParsedEntry local[8];   /**< Storage for small maps. */
} ParsedExample;

/** @brief Release every decoded list and any heap entry buffer. */
static void free_example(ParsedExample* map) {
  for (size_t i = 0; i < map->count; ++i) free_feature(&map->entries[i].feature);
  if (map->entries != map->local) datamunge_free(map->entries);
}

/** @brief Open a new map entry and decode its key and value fields. */
static datamunge_status decode_entry(datamunge_text payload, ParsedExample* map) {
  if (map->count == map->capacity) {
    const size_t limit = SIZE_MAX / sizeof(ParsedEntry);
    if (map->capacity == limit)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tf.Example: decoded map too large");
    const size_t capacity = map->capacity <= limit / 2 ? 2 * map->capacity : limit;
    ParsedEntry* heap = map->entries == map->local ? NULL : map->entries;
    ParsedEntry* expanded = datamunge_realloc(heap, capacity * sizeof *expanded);
    if (!expanded) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tf.Example map entries");
    if (!heap) memcpy(expanded, map->local, map->count * sizeof *expanded);
    map->entries = expanded;
    map->capacity = capacity;
  }
  ParsedEntry* entry = &map->entries[map->count];
  *entry = (ParsedEntry){.key = datamunge_text_of(""), .order = map->count};
  ++map->count;
  for (size_t at = 0; at < payload.size;) {
    uint64_t tag = 0;
    DATAMUNGE_TRY(read_varint(payload, &at, &tag));
    if (tag == 10) DATAMUNGE_TRY(read_bytes(payload, &at, &entry->key));
    else if (tag == 18) {
      datamunge_text value = {0};
      DATAMUNGE_TRY(read_bytes(payload, &at, &value));
      free_feature(&entry->feature);
      DATAMUNGE_TRY(decode_feature(value, &entry->feature));
    } else DATAMUNGE_TRY(skip_field(payload, &at, (int)(tag & 7)));
  }
  return DATAMUNGE_OK;
}

/** @brief Order keys by bytes and repeated keys by their wire position. */
static int compare_entries(const void* a, const void* b) {
  const ParsedEntry* x = a;
  const ParsedEntry* y = b;
  const int keys = compare_keys(x->key, y->key);
  return keys ? keys : (x->order > y->order) - (x->order < y->order);
}

/** @brief Decode the Example and Features envelopes and sort only noncanonical input. */
static datamunge_status decode_example(datamunge_text bytes, ParsedExample* map) {
  map->entries = map->local;
  map->capacity = sizeof map->local / sizeof *map->local;
  for (size_t at = 0; at < bytes.size;) {
    uint64_t tag = 0;
    DATAMUNGE_TRY(read_varint(bytes, &at, &tag));
    if (tag != 10) {
      DATAMUNGE_TRY(skip_field(bytes, &at, (int)(tag & 7)));
      continue;
    }
    datamunge_text field = {0};
    DATAMUNGE_TRY(read_bytes(bytes, &at, &field));
    for (size_t cursor = 0; cursor < field.size;) {
      uint64_t item = 0;
      DATAMUNGE_TRY(read_varint(field, &cursor, &item));
      if (item != 10) {
        DATAMUNGE_TRY(skip_field(field, &cursor, (int)(item & 7)));
        continue;
      }
      datamunge_text entry = {0};
      DATAMUNGE_TRY(read_bytes(field, &cursor, &entry));
      DATAMUNGE_TRY(decode_entry(entry, map));
    }
  }
  for (size_t i = 1; i < map->count; ++i)
    if (compare_keys(map->entries[i - 1].key, map->entries[i].key) > 0) {
      qsort(map->entries, map->count, sizeof *map->entries, compare_entries);
      break;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_parse_example(
    datamunge_text bytes, datamunge_nn_ExampleVisitor visitor, void* context) {
  if (!readable(bytes) || !visitor)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid tf.Example input or visitor");
  ParsedExample map = {0};
  datamunge_status status = decode_example(bytes, &map);
  for (size_t i = 0; i < map.count && status == DATAMUNGE_OK; ++i) {
    const ParsedEntry* entry = &map.entries[i];
    if (i + 1 < map.count && compare_keys(entry->key, map.entries[i + 1].key) == 0) continue;
    const datamunge_nn_FeatureView f = feature_view(&entry->feature);
    status = visitor(context, entry->key, &f);
  }
  free_example(&map);
  return status;
}

/** @brief Find the last entry for a key in the ordered map. */
static const ParsedEntry* find_entry(const ParsedExample* map, datamunge_text key) {
  size_t lo = 0, hi = map->count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (compare_keys(map->entries[mid].key, key) <= 0) lo = mid + 1;
    else hi = mid;
  }
  return lo && compare_keys(map->entries[lo - 1].key, key) == 0 ? &map->entries[lo - 1] : NULL;
}

/** @brief Validate a requested dense feature and report its value or absence. */
static datamunge_status visit_dense(
    const ParsedExample* map, datamunge_nn_DenseSpec spec, datamunge_nn_ExampleVisitor visitor, void* context) {
  if (!readable(spec.key)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing tf.Example feature name");
  const int n = spec.key.size > INT_MAX ? INT_MAX : (int)spec.key.size;
  const char* name = spec.key.data ? spec.key.data : "";
  const ParsedEntry* entry = find_entry(map, spec.key);
  const bool embedded_nul = spec.key.size && memchr(name, 0, spec.key.size);
  if (!entry) {
    if (spec.has_default) return visitor(context, spec.key, NULL);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Feature: %.*s%s", n, name,
                           embedded_nul ? "" : " (data type) is required but could not be found.");
  }
  const datamunge_nn_FeatureView f = feature_view(&entry->feature);
  if (f.kind != spec.kind)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Feature: %.*s%s", n, name,
                           embedded_nul ? "" : " has the wrong data type");
  if (spec.size < 0 || f.count != (uint64_t)spec.size) {
    if (embedded_nul) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Feature: %.*s", n, name);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Feature: %.*s has %zu values, expected %" PRId64, n, name, f.count, spec.size);
  }
  return visitor(context, spec.key, &f);
}

datamunge_status datamunge_nn_parse_single_example(
    datamunge_text bytes, const datamunge_nn_DenseSpec* specs, size_t count,
    datamunge_nn_ExampleVisitor visitor, void* context) {
  if (!readable(bytes) || !visitor || (count && !specs) || count > SIZE_MAX / sizeof *specs)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid tf.Example input or dense schema");
  ParsedExample map = {0};
  datamunge_status status = decode_example(bytes, &map);
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i)
    status = visit_dense(&map, specs[i], visitor, context);
  free_example(&map);
  return status;
}
