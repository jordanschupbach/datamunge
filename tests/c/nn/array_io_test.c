/** @file array_io_test.c
 *  @brief Ordered NPY bytes, shared ZIP32 headers, and IDX conversion from host views. */
#include <datamunge/nn/array_io.h>

#include "../check.h"

/** @brief Fixed space for the small test documents and decoded members. */
typedef struct Samples {
  uint8_t bytes[4096];
  size_t  size;
  int32_t decoded[16];
  size_t  members;
} Samples;

/** @brief Supply the encoder's output storage. */
static datamunge_status output_bytes(void* user, size_t size, uint8_t** out) {
  Samples* samples = user;
  if (size > sizeof samples->bytes)
    return DATAMUNGE_LENGTH_ERROR;
  samples->size = size;
  *out          = samples->bytes;
  return DATAMUNGE_OK;
}

/** @brief Supply storage for a two-by-three Int32 tensor. */
static datamunge_status destination(
    void*              user,
    datamunge_text     name,
    const int64_t*     shape,
    size_t             rank,
    datamunge_nn_DType dtype,
    size_t             size,
    uint8_t**          out) {
  Samples* samples = user;
  if (rank != 2 || shape[0] != 2 || shape[1] != 3 || dtype != DATAMUNGE_NN_INT32 || size != 24)
    return DATAMUNGE_INVALID_ARGUMENT;
  if (name.size) {
    const char* expected = samples->members == 0 ? "group/x" : "y";
    if (name.size != strlen(expected) || memcmp(name.data, expected, name.size))
      return DATAMUNGE_INVALID_ARGUMENT;
  }
  ++samples->members;
  *out = (uint8_t*)samples->decoded;
  return DATAMUNGE_OK;
}

/** @brief A callback error must be returned after freeing any compression workspace. */
static datamunge_status refuse_document(void* user, size_t size, uint8_t** out) {
  (void)user;
  (void)size;
  (void)out;
  return DATAMUNGE_LENGTH_ERROR;
}

int main(void) {
  Samples                   samples    = {0};
  const int32_t             data[]     = {120, 1, 2, 3, 4, 5, 6, 121};
  const int64_t             shape[]    = {2, 3};
  const int64_t             reversed[] = {3, -1};
  datamunge_nn_TensorLayout view       = {shape, reversed, 2, 3, sizeof data, DATAMUNGE_NN_INT32};
  CHECK_OK(datamunge_nn_encode_npy_ordered(data, view, true, true, output_bytes, &samples));
  const size_t header = 10 + (size_t)samples.bytes[8] + ((size_t)samples.bytes[9] << 8);
  CHECK(header % 64 == 0 && header + 24 == samples.size);
  CHECK(memcmp(samples.bytes + 10, "{'descr': '>i4', 'fortran_order': True ,", 38) == 0);
  const uint8_t fortran[] = {0, 0, 0, 3, 0, 0, 0, 6, 0, 0, 0, 2,
                             0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0, 4};
  CHECK(memcmp(samples.bytes + header, fortran, sizeof fortran) == 0);
  CHECK_OK(datamunge_nn_decode_npy(samples.bytes, samples.size, destination, &samples));
  const int32_t reversed_expected[] = {3, 2, 1, 6, 5, 4};
  CHECK(memcmp(samples.decoded, reversed_expected, sizeof reversed_expected) == 0);

  view.strides = NULL;
  view.offset  = 1;
  CHECK_OK(datamunge_nn_encode_npy_ordered(data, view, true, true, output_bytes, &samples));
  const uint8_t packed_fortran[] = {0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 2,
                                    0, 0, 0, 5, 0, 0, 0, 3, 0, 0, 0, 6};
  CHECK(memcmp(samples.bytes + header, packed_fortran, sizeof packed_fortran) == 0);

  datamunge_nn_NpyArray members[] = {
      {datamunge_text_of("group/x"), data, view}, {datamunge_text_of("y"), data, view}};
  CHECK_OK(datamunge_nn_encode_npz_with_compression(members, 2, true, output_bytes, &samples));
  CHECK(samples.bytes[8] == 8 && samples.bytes[9] == 0);
  samples.members = 0;
  CHECK_OK(datamunge_nn_decode_npz(
      samples.bytes, samples.size, (datamunge_text){0}, destination, &samples));
  CHECK(samples.members == 2);
  CHECK(memcmp(samples.decoded, data + 1, 24) == 0);
  CHECK_STATUS(
      datamunge_nn_encode_npz_with_compression(members, 2, true, refuse_document, NULL),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_nn_encode_npz_with_compression(NULL, 0, true, output_bytes, &samples));
  CHECK(samples.size == 22 && samples.bytes[2] == 5 && samples.bytes[3] == 6);
  CHECK_OK(datamunge_nn_encode_npz_with_compression(members, 2, false, output_bytes, &samples));
  CHECK(samples.bytes[8] == 0);
  members[1].name = members[0].name;
  CHECK_STATUS(
      datamunge_nn_encode_npz_with_compression(members, 2, false, output_bytes, &samples),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_encode_npz_with_compression(members, 2, true, output_bytes, &samples),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_encode_npz(members, 2, output_bytes, &samples));
  const char nul_a[] = {'a', 0, 'b'}, nul_b[] = {'a', 0, 'c'};
  members[0].name = datamunge_text_n(nul_a, sizeof nul_a);
  members[1].name = datamunge_text_n(nul_b, sizeof nul_b);
  CHECK_OK(datamunge_nn_validate_npz_names(members, 2));

  view.offset  = 3;
  view.strides = reversed;
  CHECK_OK(datamunge_nn_encode_idx(data, view, true, output_bytes, &samples));
  const uint8_t idx[] = {0, 0, 8, 2, 0, 0, 0, 2, 0, 0, 0, 3, 3, 2, 1, 6, 5, 4};
  CHECK(samples.size == sizeof idx && memcmp(samples.bytes, idx, sizeof idx) == 0);
  CHECK_OK(datamunge_nn_encode_idx(data, view, false, output_bytes, &samples));
  CHECK(samples.size == 36 && samples.bytes[2] == 12);
  CHECK(memcmp(samples.bytes + 12, (uint8_t[]){0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1}, 12) == 0);
  CHECK_STATUS(
      datamunge_nn_encode_idx(
          (double[]){0.25},
          (datamunge_nn_TensorLayout){(int64_t[]){1}, NULL, 1, 0, 8, DATAMUNGE_NN_FLOAT64},
          true,
          output_bytes,
          &samples),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_encode_idx(
          NULL,
          (datamunge_nn_TensorLayout){(int64_t[]){0}, NULL, 1, 0, 0, DATAMUNGE_NN_FLOAT32},
          false,
          output_bytes,
          &samples),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "IDX dimensions require positive UINT32 values");
  return check_finish();
}
