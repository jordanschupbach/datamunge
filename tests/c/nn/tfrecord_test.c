/** @file tfrecord_test.c
 *  @brief Native TFRecord checksums and files, and exact tf.Example wire behavior. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/tfrecord.h>

#include "../check.h"

/** @brief Fixed output for native serialization. */
typedef struct WireOutput {
  uint8_t data[256]; /**< Writable wire bytes. */
  size_t size;       /**< Size requested by the serializer. */
} WireOutput;

/** @brief Supply the expected wire buffer without a second allocation. */
static datamunge_status wire_buffer(void* context, size_t size, uint8_t** out) {
  WireOutput* wire = context;
  if (size > sizeof wire->data) return DATAMUNGE_LENGTH_ERROR;
  wire->size = size;
  *out = wire->data;
  return DATAMUNGE_OK;
}

/** @brief Observe feature order, kinds and representative values. */
typedef struct SeenFeatures {
  char names[16];    /**< First byte of each key, or zero for an empty key. */
  int kind[16];      /**< Active kinds, or zero when a default is requested. */
  int64_t number[16];/**< First Int64, or first Float32 bit pattern. */
  size_t size[16];   /**< Length of each received list. */
  size_t count;      /**< Number of callbacks. */
} SeenFeatures;

/** @brief Copy the metadata and one value before the borrowed callback data expires. */
static datamunge_status see_feature(void* context, datamunge_text key, const datamunge_nn_FeatureView* f) {
  SeenFeatures* seen = context;
  const size_t i = seen->count++;
  if (i >= 16) return DATAMUNGE_LENGTH_ERROR;
  seen->names[i] = key.size ? key.data[0] : '\0';
  if (f) {
    seen->kind[i] = f->kind;
    seen->size[i] = f->count;
    if (f->count && f->kind == DATAMUNGE_NN_FEATURE_LIST_INT64) seen->number[i] = ((const int64_t*)f->values)[0];
    if (f->count && f->kind == DATAMUNGE_NN_FEATURE_LIST_FLOAT) {
      uint32_t bits;
      memcpy(&bits, f->values, sizeof bits);
      seen->number[i] = bits;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Check known bytes, duplicates, schema defaults and malformed field precedence. */
static void check_protobuf(void) {
  uint8_t varint[10] = {0};
  CHECK(datamunge_nn_protobuf_write_varint(varint, UINT64_MAX) == 10);
  const datamunge_text var = datamunge_text_n((const char*)varint, 10);
  uint64_t word = 0;
  size_t at = 0;
  CHECK_OK(datamunge_nn_protobuf_read_varint(var, &at, &word));
  CHECK(word == UINT64_MAX && at == 10);
  varint[9] = 128;
  at = 0;
  CHECK_STATUS(datamunge_nn_protobuf_read_varint(var, &at, &word), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tf.Example: varint too long");

  const int64_t labels[] = {7};
  const datamunge_nn_ExampleEntry input = {{"label",5},{DATAMUNGE_NN_FEATURE_LIST_INT64,1,labels}};
  WireOutput wire = {0};
  CHECK_OK(datamunge_nn_serialize_example(&input, 1, wire_buffer, &wire));
  const uint8_t expected[] = {10,16,10,14,10,5,'l','a','b','e','l',18,5,26,3,10,1,7};
  CHECK(wire.size == sizeof expected && memcmp(wire.data, expected, sizeof expected) == 0);

  const uint8_t unknown[] = {8,0,25,0,0,0,0,0,0,0,0,37,0,0,0,0};
  memcpy(wire.data + wire.size, unknown, sizeof unknown);
  wire.size += sizeof unknown;
  memcpy(wire.data + wire.size, expected, sizeof expected);
  wire.size += sizeof expected;
  wire.data[wire.size - 1] = 11;
  SeenFeatures seen = {0};
  const datamunge_text serialized = datamunge_text_n((const char*)wire.data, wire.size);
  CHECK_OK(datamunge_nn_parse_example(serialized, see_feature, &seen));
  CHECK(seen.count == 1 && seen.kind[0] == DATAMUNGE_NN_FEATURE_LIST_INT64 && seen.number[0] == 11);
  const datamunge_nn_DenseSpec specs[] = {
      {{"missing",7},DATAMUNGE_NN_FEATURE_LIST_BYTES,9,true},
      {{"label",5},DATAMUNGE_NN_FEATURE_LIST_INT64,1,false}};
  seen = (SeenFeatures){0};
  CHECK_OK(datamunge_nn_parse_single_example(serialized, specs, 2, see_feature, &seen));
  CHECK(seen.count == 2 && seen.kind[0] == 0 && seen.names[0] == 'm' && seen.number[1] == 11);
  datamunge_nn_DenseSpec wrong = specs[1];
  wrong.size = -2;
  CHECK_STATUS(datamunge_nn_parse_single_example(serialized, &wrong, 1, see_feature, &seen), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Feature: label has 1 values, expected -2");

  const uint8_t feature[] = {26,2,8,9,18,11,13,0,0,0,128,10,4,0,0,128,63};
  seen = (SeenFeatures){0};
  CHECK_OK(datamunge_nn_parse_feature(datamunge_text_n((const char*)feature, sizeof feature), see_feature, &seen));
  CHECK(seen.count == 1 && seen.kind[0] == DATAMUNGE_NN_FEATURE_LIST_FLOAT &&
        seen.size[0] == 2 && seen.number[0] == UINT32_C(0x80000000));
  CHECK_STATUS(datamunge_nn_parse_feature(datamunge_text_n((const char*)feature, sizeof feature - 2), see_feature, &seen),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tf.Example: truncated field");
}

/** @brief Exercise heap-backed maps and lists after last-wins map sorting. */
static void check_large_example(void) {
  const char names[] = "abcdefghijkl";
  int64_t integers[24] = {INT64_MIN, INT64_MAX};
  datamunge_nn_ExampleEntry entries[12];
  for (size_t i = 0; i < 12; ++i)
    entries[i] = (datamunge_nn_ExampleEntry){{names + i, 1}, {DATAMUNGE_NN_FEATURE_LIST_INT64, 0, NULL}};
  entries[11].feature = (datamunge_nn_FeatureView){DATAMUNGE_NN_FEATURE_LIST_INT64, 24, integers};
  WireOutput original = {0}, later = {0};
  CHECK_OK(datamunge_nn_serialize_example(entries, 12, wire_buffer, &original));
  const datamunge_nn_ExampleEntry extra = {{"b", 1}, {DATAMUNGE_NN_FEATURE_LIST_INT64, 1, (int64_t[]){317}}};
  CHECK_OK(datamunge_nn_serialize_example(&extra, 1, wire_buffer, &later));
  CHECK(original.size + later.size <= sizeof original.data);
  if (original.size + later.size <= sizeof original.data) {
    memcpy(original.data + original.size, later.data, later.size);
    SeenFeatures seen = {0};
    CHECK_OK(datamunge_nn_parse_example(
        datamunge_text_n((const char*)original.data, original.size + later.size), see_feature, &seen));
    CHECK(seen.count == 12 && memcmp(seen.names, names, 12) == 0);
    CHECK(seen.size[1] == 1 && seen.number[1] == 317);
    CHECK(seen.size[11] == 24 && seen.number[11] == INT64_MIN);
  }
}

/** @brief Count delivered records and parse exact empty and embedded-NUL payloads. */
static datamunge_status see_record(void* context, datamunge_text payload) {
  size_t* seen = context;
  CHECK((*seen == 0 && payload.size == 0) ||
        (*seen == 1 && payload.size == 3 && memcmp(payload.data, "a\0b", 3) == 0));
  ++*seen;
  return DATAMUNGE_OK;
}

/** @brief Check all wrappers and corruption diagnostics. */
static void check_file(void) {
#if defined(_WIN32)
  const datamunge_nn_PathChar path[] = L"tfrecord-c-native.bin";
#else
  const datamunge_nn_PathChar path[] = "tfrecord-c-native.bin";
#endif
  const datamunge_text records[] = {{NULL,0}, {"a\0b",3}};
  const char* const modes[] = {"", "GZIP", "ZLIB"};
  for (size_t i = 0; i < 3; ++i) {
    const datamunge_text compression = datamunge_text_of(modes[i]);
    CHECK_OK(datamunge_nn_tfrecord_write(path, records, 2, compression));
    size_t seen = 0;
    CHECK_OK(datamunge_nn_tfrecord_read(path, compression, see_record, &seen));
    CHECK(seen == 2);
  }
  CHECK_OK(datamunge_nn_tfrecord_write(path, records, 2, datamunge_text_of("")));
  uint8_t* data = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_nn_binary_read(path, 512, &data, &size));
  CHECK(size == 35);
  if (size == 35) {
    data[28] ^= 1;
    CHECK_OK(datamunge_nn_binary_write(path, data, size));
    size_t seen = 0;
    CHECK_STATUS(datamunge_nn_tfrecord_read(path, datamunge_text_of(""), see_record, &seen), DATAMUNGE_RUNTIME_ERROR);
    CHECK(seen == 1);
    CHECK_STR(datamunge_last_error(), "corrupted TFRecord payload (CRC-32C mismatch)");
  }
  datamunge_free(data);
  remove("tfrecord-c-native.bin");

  size = 0;
  CHECK_OK(datamunge_nn_tfrecord_gzip((const uint8_t*)"payload", 7, &data, &size));
  uint8_t* out = NULL;
  size_t written = 0;
  CHECK_OK(datamunge_nn_tfrecord_gunzip(data, size, &out, &written));
  CHECK(written == 7 && memcmp(out, "payload", 7) == 0);
  datamunge_free(out);
  if (size >= 18) {
    data[size - 8] ^= 1;
    CHECK_STATUS(datamunge_nn_tfrecord_gunzip(data, size, &out, &written), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "GZIP TFRecord: CRC-32 mismatch");
    data[size - 4] = 6;
    CHECK_STATUS(datamunge_nn_tfrecord_gunzip(data, size, &out, &written), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "GZIP TFRecord: deflate_decompress: decompressed size does not match the expected size");
  }
  datamunge_free(data);
}

int main(void) {
  CHECK(datamunge_nn_crc32c((const uint8_t*)"123456789", 9) == UINT32_C(0xe3069283));
  CHECK(datamunge_nn_tfrecord_masked_crc(NULL, 0) == UINT32_C(0xa282ead8));
  CHECK_STATUS(datamunge_nn_tfrecord_validate_compression(datamunge_text_of("gzip")), DATAMUNGE_INVALID_ARGUMENT);
  check_protobuf();
  check_large_example();
  check_file();
  return check_finish();
}
