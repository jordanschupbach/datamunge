/** @file multilabel_data.c
 *  @brief Native image resizing and category-presence ingress for COCO128. */
#include <datamunge/nn/multilabel_data.h>

#include <datamunge/base/alloc.h>
#include <datamunge/image/read_image.h>
#include <datamunge/nn/index.h>
#include <datamunge/nn/io.h>
#include <errno.h>
#include <limits.h>
#include "../datasets/preparation/support_impl.h"
#include "dtype_impl.h"

datamunge_status datamunge_nn_multilabel_read_row(
    const char* directory, int32_t id, const int32_t* categories, size_t count,
    float* rgb, float* labels) {
  if (!directory || !rgb || !labels || (count && !categories))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aligned nonempty multilabel image metadata required");
  if (id < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonnegative COCO image ID required");
  char leaf[24];
  datamunge_text_snprintf(leaf, sizeof leaf, "%012d.jpg", (int)id);
  char* path = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_path(directory, leaf, &path));
  uint8_t* pixels = NULL;
  int width, height, channels;
  datamunge_status status = datamunge_image_read_image(path, &pixels, &width, &height, &channels);
  const int read_error = errno;
  datamunge_free(path);
  errno = read_error;
  if (status == DATAMUNGE_OK && channels != 1 && channels != 3)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grayscale or RGB observed image required");
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_prepare_resize(
        pixels, width, height, channels, DATAMUNGE_NN_MULTILABEL_SIDE, true, rgb);
  datamunge_free(pixels);
  if (status != DATAMUNGE_OK) return status;
  if (channels == 1)
    for (size_t i = DATAMUNGE_NN_MULTILABEL_PIXELS / 3; i-- > 0;) {
      const float gray = rgb[i];
      rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = gray;
    }
  memset(labels, 0, DATAMUNGE_NN_MULTILABEL_CLASSES * sizeof *labels);
  for (size_t i = 0; i < count; ++i) {
    if (categories[i] < 0 || categories[i] >= DATAMUNGE_NN_MULTILABEL_CLASSES)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "COCO category outside0..79");
    labels[categories[i]] = 1.0f;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_multilabel_validate_rgb(const float* rgb, size_t samples) {
  if (!rgb && samples)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid multilabel image tensors");
  for (size_t i = 0; i < samples; ++i)
    if (!(rgb[i] >= 0.0f && rgb[i] <= 1.0f))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid multilabel image tensors");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_multilabel_summary(
    const void* labels, int dtype, size_t rows, size_t classes,
    float* weights, float* prior, bool* has_multiple) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!classes || !width || (rows && !labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary multilabel target matrix required");
  if (classes > SIZE_MAX / width || rows > SIZE_MAX / (classes * width) || rows > INT64_MAX - 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "multilabel matrix extent overflow");
  size_t* counts = NULL;
  if (weights || prior) {
    if (classes > SIZE_MAX / sizeof *counts)
      return datamunge_error(DATAMUNGE_OVERFLOW, "multilabel category extent overflow");
    counts = datamunge_alloc(classes * sizeof *counts);
    if (!counts) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate multilabel category counts");
    memset(counts, 0, classes * sizeof *counts);
  }
  bool multiple = false;
  const unsigned char* cell = labels;
  for (size_t i = 0; i < rows; ++i) {
    size_t positive = 0;
    for (size_t j = 0; j < classes; ++j, cell += width) {
      const double value = datamunge_nn_dtype_read_f64_inline(cell, dtype);
      if (value == 1.0) {
        ++positive;
        if (counts) ++counts[j];
      } else if (value != 0.0) {
        datamunge_free(counts);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary multilabel target matrix required");
      }
    }
    multiple |= positive > 1;
  }
  if (has_multiple) *has_multiple = multiple;
  if (counts)
    for (size_t j = 0; j < classes; ++j) {
      const float numerator = (float)((uint64_t)counts[j] + 1);
      if (prior) prior[j] = numerator / (float)((uint64_t)rows + 2);
      if (weights) {
        const float ratio = (float)((uint64_t)(rows - counts[j]) + 1) / numerator;
        weights[j] = ratio < 1.0f ? 1.0f : ratio > 20.0f ? 20.0f : ratio;
      }
    }
  datamunge_free(counts);
  return DATAMUNGE_OK;
}

void datamunge_nn_MultilabelData_free(datamunge_nn_MultilabelData* data) {
  if (!data) return;
  datamunge_free(data->rgb);
  datamunge_free(data->labels);
  datamunge_free(data->ids);
  *data = (datamunge_nn_MultilabelData){0};
}

void datamunge_nn_MultilabelSplits_free(datamunge_nn_MultilabelSplits* splits) {
  if (!splits) return;
  datamunge_nn_MultilabelData_free(&splits->fit);
  datamunge_nn_MultilabelData_free(&splits->validation);
  datamunge_nn_MultilabelData_free(&splits->test);
}

/** @brief Retain one recognized array and its geometry until validation. */
typedef struct MultilabelMember {
  uint8_t* storage; /**< Owned packed host storage. */
  int64_t shape[4]; /**< First four axis sizes. */
  size_t rank; /**< Original dimension count. */
  datamunge_nn_DType dtype; /**< Decoded native dtype. */
} MultilabelMember;

/** @brief Archive fields in RGB, category labels, ID order for each split. */
static const char* const multilabel_keys[3][3] = {
  {"fit_rgb", "fit_labels", "fit_ids"},
  {"validation_rgb", "validation_labels", "validation_ids"},
  {"test_rgb", "test_labels", "test_ids"}
};

/** @brief State owned by the NPZ destination for the nine recognized fields and other members. */
typedef struct MultilabelArchive {
  MultilabelMember members[3][3]; /**< Recognized fields, with the last occurrence taking precedence. */
  uint8_t* other; /**< Temporary storage used to decode and verify an unrelated member. */
  size_t other_bytes; /**< Capacity of the temporary storage. */
} MultilabelArchive;

/** @brief Allocate one member's decoded storage and record geometry for recognized names. */
static datamunge_status multilabel_destination(
    void* user, datamunge_text name, const int64_t* shape, size_t rank, datamunge_nn_DType dtype,
    size_t bytes, uint8_t** out) {
  MultilabelArchive* archive = user;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j) {
      const char* key = multilabel_keys[i][j];
      if (name.size != strlen(key) || memcmp(name.data, key, name.size) != 0) continue;
      MultilabelMember* member = &archive->members[i][j];
      datamunge_free(member->storage);
      member->storage = datamunge_alloc(bytes ? bytes : 1);
      if (!member->storage)
        return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate multilabel archive array");
      if (rank) memcpy(member->shape, shape, (rank < 4 ? rank : 4) * sizeof *shape);
      member->rank = rank;
      member->dtype = dtype;
      *out = member->storage;
      return DATAMUNGE_OK;
    }
  if (bytes > archive->other_bytes) {
    datamunge_free(archive->other);
    archive->other = datamunge_alloc(bytes);
    if (!archive->other)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate multilabel archive scratch");
    archive->other_bytes = bytes;
  }
  *out = archive->other;
  return DATAMUNGE_OK;
}

/** @brief Validate geometry and values before adding a split's source IDs to the fixed registry. */
static datamunge_status validate_multilabel_split(
    const MultilabelMember members[3], size_t expected, int32_t* seen, size_t* seen_count) {
  const MultilabelMember* rgb = &members[0];
  const MultilabelMember* labels = &members[1];
  const MultilabelMember* ids = &members[2];
  if (!rgb->storage || !labels->storage || !ids->storage)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
  if (labels->rank != 2 || labels->shape[1] < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary multilabel target matrix required");
  bool multiple;
  DATAMUNGE_TRY(datamunge_nn_multilabel_summary(
      labels->storage, labels->dtype, (size_t)labels->shape[0], (size_t)labels->shape[1], NULL, NULL, &multiple));
  const int64_t rows = rgb->shape[0];
  if (rgb->rank != 4 || rows < 1 || rgb->shape[1] != DATAMUNGE_NN_MULTILABEL_SIDE ||
      rgb->shape[2] != DATAMUNGE_NN_MULTILABEL_SIDE || rgb->shape[3] != 3 ||
      rgb->dtype != DATAMUNGE_NN_FLOAT32 || labels->dtype != DATAMUNGE_NN_FLOAT32 ||
      labels->shape[0] != rows || labels->shape[1] != DATAMUNGE_NN_MULTILABEL_CLASSES ||
      ids->dtype != DATAMUNGE_NN_INT32 || ids->rank != 1 || ids->shape[0] != rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid multilabel image tensors");
  DATAMUNGE_TRY(datamunge_nn_multilabel_validate_rgb(
      (const float*)rgb->storage, (size_t)rows * DATAMUNGE_NN_MULTILABEL_PIXELS));
  if ((size_t)rows != expected || !multiple)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected split size and genuine multi-object images required");
  const int32_t* source = (const int32_t*)ids->storage;
  for (size_t i = 0; i < expected; ++i) {
    for (size_t j = 0; j < *seen_count; ++j)
      if (source[i] == seen[j])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multilabel source IDs overlap");
    seen[(*seen_count)++] = source[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_multilabel_load(
    const datamunge_nn_PathChar* path, datamunge_text source, datamunge_nn_MultilabelSplits* out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing multilabel archive path or result");
  uint8_t* bytes = NULL;
  size_t size = 0;
  datamunge_status status = datamunge_nn_binary_read(path, SIZE_MAX, &bytes, &size);
  if (status == DATAMUNGE_IO_ERROR && source.data && source.size <= INT_MAX) {
    const bool cannot_open = strcmp(datamunge_last_error(), "cannot open") == 0;
    return datamunge_error(status, cannot_open ? "cannot open '%.*s' for reading" : "failed reading '%.*s'",
                           (int)source.size, source.data);
  }
  if (status != DATAMUNGE_OK) return status;
  MultilabelArchive archive = {0};
  status = datamunge_nn_decode_npz(bytes, size, source, multilabel_destination, &archive);
  datamunge_free(bytes);
  const size_t expected[3] = {80, 24, 24};
  int32_t seen[128];
  size_t seen_count = 0;
  for (size_t i = 0; i < 3 && status == DATAMUNGE_OK; ++i)
    status = validate_multilabel_split(archive.members[i], expected[i], seen, &seen_count);
  if (status == DATAMUNGE_OK) {
    datamunge_nn_MultilabelData* split[3] = {&out->fit, &out->validation, &out->test};
    for (size_t i = 0; i < 3; ++i)
      *split[i] = (datamunge_nn_MultilabelData){(float*)archive.members[i][0].storage,
          (float*)archive.members[i][1].storage, (int32_t*)archive.members[i][2].storage, expected[i]};
  } else {
    for (size_t i = 0; i < 3; ++i)
      for (size_t j = 0; j < 3; ++j) datamunge_free(archive.members[i][j].storage);
  }
  datamunge_free(archive.other);
  return status;
}

datamunge_status datamunge_nn_multilabel_resolve_rows(
    int64_t extent, const size_t* rows, size_t count, int64_t* out) {
  if (extent < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multilabel tensor needs a batch axis");
  if (!rows && count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multilabel row indices are missing");
  for (size_t i = 0; i < count; ++i)
    if (rows[i] >= (uint64_t)extent)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multilabel row out of bounds");
  if (out)
    for (size_t i = 0; i < count; ++i) out[i] = (int64_t)rows[i];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_MultilabelData_rows(
    const datamunge_nn_MultilabelData* batch, const size_t* rows, size_t count,
    datamunge_nn_MultilabelData* out) {
  if (!batch || !out || batch == out || (batch->rows && (!batch->rgb || !batch->labels || !batch->ids)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing multilabel row buffers");
  if (batch->rows > INT64_MAX || count > SIZE_MAX / (DATAMUNGE_NN_MULTILABEL_PIXELS * sizeof(float)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "multilabel row extent overflow");
  DATAMUNGE_TRY(datamunge_nn_multilabel_resolve_rows((int64_t)batch->rows, rows, count, NULL));
  datamunge_nn_MultilabelData result = {0};
  if (!count) {
    *out = result;
    return DATAMUNGE_OK;
  }
  int64_t* indices = datamunge_alloc(count * sizeof *indices);
  if (!indices) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate multilabel row indices");
  datamunge_status status = datamunge_nn_multilabel_resolve_rows((int64_t)batch->rows, rows, count, indices);
  if (status == DATAMUNGE_OK) {
    result.rgb = datamunge_alloc(count * DATAMUNGE_NN_MULTILABEL_PIXELS * sizeof *result.rgb);
    result.labels = datamunge_alloc(count * DATAMUNGE_NN_MULTILABEL_CLASSES * sizeof *result.labels);
    result.ids = datamunge_alloc(count * sizeof *result.ids);
    if (!result.rgb || !result.labels || !result.ids)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate multilabel output rows");
  }
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_gather_blocks(batch->rgb, result.rgb, 1, batch->rows,
        DATAMUNGE_NN_MULTILABEL_PIXELS, indices, count, sizeof *result.rgb);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_gather_blocks(batch->labels, result.labels, 1, batch->rows,
        DATAMUNGE_NN_MULTILABEL_CLASSES, indices, count, sizeof *result.labels);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_gather_blocks(batch->ids, result.ids, 1, batch->rows,
        1, indices, count, sizeof *result.ids);
  datamunge_free(indices);
  if (status != DATAMUNGE_OK) {
    datamunge_nn_MultilabelData_free(&result);
    return status;
  }
  result.rows = count;
  *out = result;
  return DATAMUNGE_OK;
}
