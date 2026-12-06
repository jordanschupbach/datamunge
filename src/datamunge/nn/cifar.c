/** @file cifar.c
 *  @brief Raw CIFAR label checks, planar-to-NHWC conversion and bounded file reads. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/cifar.h>

/** @brief Pixel counts of one CIFAR color plane and one complete image. */
enum { CIFAR_PLANE = 32 * 32, CIFAR_PIXELS = 3 * CIFAR_PLANE };

/** @brief Validate complete records and report an addressable output count. */
static datamunge_status check_records(
    const datamunge_nn_CifarFile* files, size_t file_count, size_t labels, size_t* out) {
  const size_t record = CIFAR_PIXELS + labels;
  size_t count = 0;
  for (size_t f = 0; f < file_count; ++f) {
    const datamunge_nn_CifarFile file = files[f];
    if (!file.data || !file.size || file.size % record)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "incomplete or empty CIFAR records");
    if (file.size / record > SIZE_MAX - count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CIFAR record count overflow");
    count += file.size / record;
    for (size_t offset = 0; offset < file.size; offset += record)
      if (file.data[offset] >= (labels == 2 ? 20 : 10) || (labels == 2 && file.data[offset + 1] >= 100))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CIFAR label out of range");
  }
  size_t pixels = 0;
  DATAMUNGE_TRY(datamunge_nn_binary_product(count, CIFAR_PIXELS, &pixels));
  if (pixels > INT32_MAX || pixels > SIZE_MAX / sizeof(int32_t))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CIFAR tensor too large");
  *out = count;
  return DATAMUNGE_OK;
}

/** @brief Widen and interleave the three input planes into an NHWC image. */
static void decode_pixels(const uint8_t* restrict source, int32_t* restrict output) {
  const uint8_t* red = source;
  const uint8_t* green = source + CIFAR_PLANE;
  const uint8_t* blue = source + 2 * CIFAR_PLANE;
  for (size_t i = 0; i < CIFAR_PLANE; ++i) {
    output[3 * i] = red[i];
    output[3 * i + 1] = green[i];
    output[3 * i + 2] = blue[i];
  }
}

datamunge_status datamunge_nn_cifar_parse(
    const datamunge_nn_CifarFile* files, size_t file_count, int kind, datamunge_nn_CifarBuffer buffer, void* context) {
  if (!files || !file_count || file_count > SIZE_MAX / sizeof *files ||
      (kind != DATAMUNGE_NN_CIFAR_10 && kind != DATAMUNGE_NN_CIFAR_100))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "need CIFAR files and valid format");
  const size_t labels = kind == DATAMUNGE_NN_CIFAR_100 ? 2 : 1;
  const size_t record = CIFAR_PIXELS + labels;
  size_t count = 0;
  DATAMUNGE_TRY(check_records(files, file_count, labels, &count));
  if (!buffer) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CIFAR output callback");
  datamunge_nn_CifarDataset output = {0};
  DATAMUNGE_TRY(buffer(context, count, (datamunge_nn_Cifar)kind, &output));
  if (!output.images || !output.labels || (labels == 2 && !output.coarse_labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CIFAR output buffer");
  size_t row = 0;
  for (size_t f = 0; f < file_count; ++f) {
    const datamunge_nn_CifarFile file = files[f];
    for (size_t offset = 0; offset < file.size; offset += record, ++row) {
      const uint8_t* source = file.data + offset;
      output.labels[row] = source[labels - 1];
      if (labels == 2) output.coarse_labels[row] = source[0];
      decode_pixels(source + labels, output.images + row * CIFAR_PIXELS);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_cifar_load(
    const datamunge_nn_PathChar* const* paths, size_t path_count, int kind,
    datamunge_nn_CifarBuffer buffer, void* context, size_t* failed_path) {
  if (failed_path) *failed_path = SIZE_MAX;
  if (!paths || !path_count || path_count > SIZE_MAX / sizeof(datamunge_nn_CifarFile))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "need CIFAR files and valid format");
  datamunge_nn_CifarFile local[8];
  datamunge_nn_CifarFile* files = path_count <= 8 ? local : datamunge_alloc(path_count * sizeof *files);
  if (!files) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CIFAR file list");

  datamunge_status status = DATAMUNGE_OK;
  size_t opened = 0;
  for (; opened < path_count; ++opened) {
    uint8_t* bytes = NULL;
    size_t size = 0;
    status = datamunge_nn_binary_read(paths[opened], 512u * 1024u * 1024u, &bytes, &size);
    if (status != DATAMUNGE_OK) {
      if (failed_path) *failed_path = opened;
      break;
    }
    files[opened] = (datamunge_nn_CifarFile){bytes, size};
  }
  if (status == DATAMUNGE_OK) status = datamunge_nn_cifar_parse(files, path_count, kind, buffer, context);
  for (size_t i = 0; i < opened; ++i) datamunge_free((void*)files[i].data);
  if (files != local) datamunge_free(files);
  return status;
}
