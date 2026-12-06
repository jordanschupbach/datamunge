/** @file io_test.c
 *  @brief Native NumPy encoders, dtype conversion, and archive range checks. */
#include <datamunge/nn/io.h>
#include "../check.h"

typedef struct Bytes {
  uint8_t data[2048];
  size_t size;
} Bytes;

typedef struct Array {
  uint8_t values[256];
  int64_t shape[16];
  char name[32];
  size_t rank, bytes, count;
  datamunge_nn_DType dtype;
} Array;

/** @brief Provide fixed storage for a small encoded document. */
static datamunge_status encoded(void* user, size_t size, uint8_t** out) {
  Bytes* b = user;
  if (size > sizeof b->data)
    return DATAMUNGE_LENGTH_ERROR;
  b->size = size;
  *out = b->data;
  return DATAMUNGE_OK;
}

/** @brief Capture layout, member name and tensor contents for assertions. */
static datamunge_status decoded(void* user, datamunge_text name, const int64_t* shape, size_t rank,
                               datamunge_nn_DType dtype, size_t bytes, uint8_t** out) {
  Array* a = user;
  if (rank > 16 || name.size >= sizeof a->name || bytes > sizeof a->values)
    return DATAMUNGE_LENGTH_ERROR;
  memcpy(a->shape, shape, rank * sizeof *shape);
  if (name.size) memcpy(a->name, name.data, name.size);
  a->name[name.size] = 0;
  a->rank = rank;
  a->dtype = dtype;
  a->bytes = bytes;
  ++a->count;
  *out = a->values;
  return DATAMUNGE_OK;
}

/** @brief Build a hand-written NPY header and attach a raw payload. */
static Bytes fixture(unsigned version, const char* header, const uint8_t* data, size_t bytes) {
  Bytes file = {.data = {0x93, 'N', 'U', 'M', 'P', 'Y'}};
  const size_t start = version == 1 ? 10 : 12;
  const size_t length = strlen(header);
  file.data[6] = (uint8_t)version;
  file.data[8] = (uint8_t)length;
  file.data[9] = (uint8_t)(length >> 8);
  memcpy(file.data + start, header, length);
  if (bytes) memcpy(file.data + start + length, data, bytes);
  file.size = start + length + bytes;
  return file;
}

int main(void) {
  /* The first logical element is in the middle of a reversed, sparse view. */
  const int64_t storage[] = {3, 4, 9007199254740993LL, 6, -7, 8};
  const int64_t shape[] = {3}, strides[] = {-2};
  const datamunge_nn_TensorLayout layout = {shape, strides, 1, 4, sizeof storage, DATAMUNGE_NN_INT64};
  Bytes file = {0};
  Array output = {0};
  CHECK_OK(datamunge_nn_encode_npy(storage, layout, encoded, &file));
  CHECK(file.size % 64 == 24 && file.data[6] == 1);
  CHECK_OK(datamunge_nn_decode_npy(file.data, file.size, decoded, &output));
  CHECK(output.dtype == DATAMUNGE_NN_INT64 && output.rank == 1 && output.shape[0] == 3);
  CHECK(memcmp(output.values, (int64_t[]){-7, 9007199254740993LL, 3}, 24) == 0);
  CHECK_STATUS(datamunge_nn_decode_npy(file.data, file.size - 1, decoded, &output), DATAMUNGE_RUNTIME_ERROR);

  const Bytes fortran = fixture(2, "{'descr': '>i2', 'fortran_order': True, 'shape': (2, 3), }",
                                (uint8_t[]){0xff,0xff, 0,3, 0,1, 0,4, 0,2, 0,5}, 12);
  CHECK_OK(datamunge_nn_decode_npy(fortran.data, fortran.size, decoded, &output));
  CHECK(output.dtype == DATAMUNGE_NN_INT32 && output.rank == 2 && output.shape[0] == 2 && output.shape[1] == 3);
  CHECK(memcmp(output.values, (int32_t[]){-1, 1, 2, 3, 4, 5}, 24) == 0);
  const Bytes narrow = fixture(3, "{\"descr\": '<u4', 'fortran_order': False, 'shape': (1, 1, 1, 1, 1, 1, 1, 1, 1), }",
                               (uint8_t[]){0xff,0xff,0xff,0xff}, 4);
  CHECK_OK(datamunge_nn_decode_npy(narrow.data, narrow.size, decoded, &output));
  CHECK(output.rank == 9 && output.dtype == DATAMUNGE_NN_INT64);
  CHECK(memcmp(output.values, (int64_t[]){UINT32_MAX}, 8) == 0);
  const Bytes bad = fixture(1, "{'descr': '<i8', 'fortran_order': False, 'shape': (2305843009213693952,), }", NULL, 0);
  CHECK_STATUS(datamunge_nn_decode_npy(bad.data, bad.size, decoded, &output), DATAMUNGE_RUNTIME_ERROR);

  const datamunge_nn_NpyArray members[] = {
    {{"layer/weights", 13}, storage, layout},
    {{"mask", 4}, (uint8_t[]){0, 1, 1}, {shape, NULL, 1, 0, 3, DATAMUNGE_NN_BOOL}}
  };
  CHECK_OK(datamunge_nn_encode_npz(members, 2, encoded, &file));
  output.count = 0;
  CHECK_OK(datamunge_nn_decode_npz(file.data, file.size, datamunge_text_n(NULL, 0), decoded, &output));
  CHECK(output.count == 2 && strcmp(output.name, "mask") == 0 && output.dtype == DATAMUNGE_NN_BOOL);
  CHECK(memcmp(output.values, (uint8_t[]){0, 1, 1}, 3) == 0);
  file.data[64] ^= 1;
  CHECK_STATUS(datamunge_nn_decode_npz(file.data, file.size, datamunge_text_of("weights.npz"), decoded, &output),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(strstr(datamunge_last_error(), "CRC-32 mismatch") && strstr(datamunge_last_error(), "weights.npz"));
  file.data[64] ^= 1;
  /* A corrupted directory offset must be rejected before reading any header field. */
  memset(file.data + file.size - 6, 0xff, 4);
  CHECK_STATUS(datamunge_nn_decode_npz(file.data, file.size, datamunge_text_n(NULL, 0), decoded, &output),
               DATAMUNGE_RUNTIME_ERROR);
  const uint8_t zip64_offset[] = {
    0x50,0x4b,0x06,0x07, 0,0,0,0, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff, 1,0,0,0,
    0x50,0x4b,0x05,0x06, 0,0,0,0, 0,0,0xff,0xff, 0,0,0,0, 0xff,0xff,0xff,0xff, 0,0
  };
  CHECK_STATUS(datamunge_nn_decode_npz(zip64_offset, sizeof zip64_offset, datamunge_text_n(NULL, 0), decoded, &output),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(strcmp(datamunge_last_error(), "npz: bad ZIP64 end record") == 0);
  CHECK_OK(datamunge_nn_encode_npz(NULL, 0, encoded, &file));
  output.count = 0;
  CHECK_OK(datamunge_nn_decode_npz(file.data, file.size, datamunge_text_n(NULL, 0), decoded, &output));
  CHECK(output.count == 0 && file.size == 22);
  return check_finish();
}
