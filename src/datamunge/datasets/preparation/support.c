/** @file support.c
 *  @brief Shared native metadata parsing and atomic NPZ output for report datasets. */
#include "support_impl.h"

#include <datamunge/base/alloc.h>
#include <datamunge/nn/image_io.h>
#include <datamunge/nn/image_ops.h>
#include <errno.h>
#include <stdlib.h>

datamunge_status datamunge_datasets_prepare_path(const char* root, const char* leaf, char** out) {
  if (leaf[0] == '/'
#ifdef _WIN32
      || leaf[0] == '\\' || (leaf[0] && leaf[1] == ':')
#endif
     )
    return datamunge_text_dup(datamunge_text_of(leaf), out);
  return datamunge_datasets_join_path(root, datamunge_text_of(leaf), out);
}

/** @brief Read a complete source file with optional space for a terminating byte. */
static datamunge_status read_source(
    const char* root, const char* leaf, bool terminated, uint8_t** out, size_t* bytes) {
  *out = NULL;
  *bytes = 0;
  char* path = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_path(root, leaf, &path));
  uint64_t size = 0;
  FILE* file = datamunge_datasets_open_regular(path, &size);
  datamunge_status status = DATAMUNGE_OK;
  if (!file) {
    status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot read %s", path);
  } else if (size > SIZE_MAX - (size_t)terminated) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "source size exceeds capacity: %s", path);
  } else {
    uint8_t* data = datamunge_alloc((size_t)size + (size_t)terminated);
    if (!data) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate source data: %s", path);
    } else if (fread(data, 1, (size_t)size, file) != (size_t)size || fgetc(file) != EOF || ferror(file)) {
      status = datamunge_error(DATAMUNGE_IO_ERROR, "read failed: %s", path);
    } else if (terminated && memchr(data, 0, (size_t)size)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "metadata contains NUL bytes: %s", path);
    } else {
      if (terminated) data[size] = 0;
      *out = data;
      *bytes = (size_t)size;
    }
    if (status != DATAMUNGE_OK) datamunge_free(data);
  }
  if (file) fclose(file);
  datamunge_free(path);
  return status;
}

datamunge_status datamunge_datasets_prepare_bytes(
    const char* root, const char* leaf, uint8_t** out, size_t* size) {
  return read_source(root, leaf, false, out, size);
}

datamunge_status datamunge_datasets_prepare_text(const char* root, const char* leaf, char** out) {
  uint8_t* data = NULL;
  size_t size = 0;
  const datamunge_status status = read_source(root, leaf, true, &data, &size);
  *out = (char*)data;
  return status;
}

char* datamunge_datasets_prepare_line(char** text) {
  char* line = *text;
  if (!*line) return NULL;
  char* end = strchr(line, '\n');
  if (!end) {
    *text = line + strlen(line);
  } else {
    *end = '\0';
    *text = end + 1;
  }
  return line;
}

/** @brief Recognize whitespace used by the original prepared metadata format. */
static bool space(char ch) {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

char* datamunge_datasets_prepare_token(char** text) {
  char* start = *text;
  while (space(*start)) ++start;
  if (!*start) {
    *text = start;
    return NULL;
  }
  char* end = start;
  while (*end && !space(*end)) ++end;
  if (*end) *end++ = '\0';
  *text = end;
  return start;
}

bool datamunge_datasets_prepare_int32(char** text, int32_t* result) {
  const char* token = datamunge_datasets_prepare_token(text);
  if (!token) return false;
  char* end = NULL;
  errno = 0;
  const long value = strtol(token, &end, 10);
  if (errno == ERANGE || end == token || *end || value < INT32_MIN || value > INT32_MAX) return false;
  *result = (int32_t)value;
  return true;
}

/** @brief Owned output of one complete NPZ encoding. */
typedef struct ArchiveBytes {
  uint8_t* data; /**< Contiguous archive bytes. */
  size_t size;   /**< Number of bytes. */
} ArchiveBytes;

/** @brief Allocate the disjoint buffer used by the encoder. */
static datamunge_status allocate_archive(void* context, size_t size, uint8_t** out) {
  ArchiveBytes* archive = context;
  archive->data = datamunge_alloc(size);
  if (!archive->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate prepared NPZ archive");
  archive->size = size;
  *out = archive->data;
  return DATAMUNGE_OK;
}

/** @brief Write the encoded output in a private stage next to the final file. */
static datamunge_status save_archive(const char* path, ArchiveBytes bytes) {
  char* parent = NULL;
  char* temp = NULL;
  datamunge_datasets_Staging* stage = NULL;
  const char* leaf = datamunge_datasets_path_basename(path);
  DATAMUNGE_TRY(datamunge_text_dup(leaf == path ? datamunge_text_of(".")
       : datamunge_text_n(path, (size_t)(leaf - path)), &parent));
  datamunge_status status = datamunge_datasets_download_stage(parent, leaf, &stage, &temp, NULL);
  if (status == DATAMUNGE_OK) {
    FILE* file = fopen(temp, "wb");
    if (!file) {
      status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot open '%s' for writing", path);
    } else {
      const bool written = fwrite(bytes.data, 1, bytes.size, file) == bytes.size;
      if (fclose(file) != 0 || !written)
        status = datamunge_error(DATAMUNGE_IO_ERROR, "failed writing '%s'", path);
    }
  }
  if (status == DATAMUNGE_OK) status = datamunge_datasets_replace_file(temp, path, NULL);
  datamunge_datasets_Staging_free(stage);
  datamunge_free(temp);
  datamunge_free(parent);
  return status;
}

datamunge_status datamunge_datasets_prepare_npz(
    const char* root, const char* leaf, const datamunge_nn_NpyArray* arrays, size_t count) {
  char* path = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_path(root, leaf, &path));
  ArchiveBytes bytes = {0};
  datamunge_status status = datamunge_nn_encode_npz(arrays, count, allocate_archive, &bytes);
  if (status == DATAMUNGE_OK) status = save_archive(path, bytes);
  datamunge_free(bytes.data);
  datamunge_free(path);
  return status;
}

datamunge_status datamunge_datasets_prepare_resize(
    const uint8_t* pixels, int width, int height, int channels, int side, bool scale_before, float* output) {
  if (!pixels || !output || width < 1 || height < 1 || channels < 1 || channels > 4 || side < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid preparation image dimensions");
  size_t count, bytes, output_count;
  DATAMUNGE_TRY(datamunge_nn_binary_product((size_t)width, (size_t)height, &count));
  DATAMUNGE_TRY(datamunge_nn_binary_product(count, (size_t)channels, &count));
  DATAMUNGE_TRY(datamunge_nn_binary_product(count, sizeof(float), &bytes));
  DATAMUNGE_TRY(datamunge_nn_binary_product((size_t)side, (size_t)side, &output_count));
  DATAMUNGE_TRY(datamunge_nn_binary_product(output_count, (size_t)channels, &output_count));
  float* input = datamunge_alloc(bytes);
  if (!input) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate preparation image samples");
  const int dtype = DATAMUNGE_NN_FLOAT32;
  datamunge_nn_SamplePlan* plan = NULL;
  datamunge_status status = datamunge_nn_image_from_u8(pixels, count, dtype, input);
  if (status == DATAMUNGE_OK && scale_before)
    for (size_t i = 0; i < count; ++i) input[i] /= 255.0f;
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_resize_plan(1, height, width, side, side, false, false, false, &plan);
  if (status == DATAMUNGE_OK) status = datamunge_nn_sample_forward(plan, dtype, channels, input, 0.0, output);
  datamunge_nn_sample_plan_free(plan);
  datamunge_free(input);
  if (status == DATAMUNGE_OK && !scale_before)
    for (size_t i = 0; i < output_count; ++i) output[i] /= 255.0f;
  return status;
}
