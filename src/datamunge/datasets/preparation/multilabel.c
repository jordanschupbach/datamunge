/** @file multilabel.c
 *  @brief Prepare the checked COCO128 source images and independent category-presence targets. */
#include "preparation_impl.h"
#include "support_impl.h"

#include <datamunge/base/alloc.h>
#include <datamunge/nn/multilabel_data.h>

/** @brief Geometry and row census for the fit, validation and test archives. */
enum {
  FIT_ROWS = 80,       /**< Number of fit images. */
  HELDOUT_ROWS = 24,   /**< Number of images per held-out split. */
  ROW_COUNT = FIT_ROWS + 2 * HELDOUT_ROWS, /**< Total number of images. */
  SPLIT_COUNT = 3      /**< Number of ordered splits. */
};

/** @brief Parsed source ID and original category list. */
typedef struct SourceRow {
  int32_t id; /**< Original COCO image ID. */
  int32_t categories[DATAMUNGE_NN_MULTILABEL_CLASSES]; /**< Annotation categories, possibly repeated. */
  size_t count; /**< Number of listed annotation categories. */
} SourceRow;

/** @brief Required split name, capacity and output archive fields. */
typedef struct SplitSpec {
  const char* name; /**< Split token in source metadata. */
  size_t rows; /**< Required image count. */
  const char* fields[3]; /**< RGB, labels and ID members in archive order. */
} SplitSpec;

/** @brief Split layout in the original archive order. */
static const SplitSpec splits[SPLIT_COUNT] = {
    {"fit", FIT_ROWS, {"fit_rgb", "fit_labels", "fit_ids"}},
    {"validation", HELDOUT_ROWS, {"validation_rgb", "validation_labels", "validation_ids"}},
    {"test", HELDOUT_ROWS, {"test_rgb", "test_labels", "test_ids"}}};

/** @brief Parse rows, keeping source order inside each split and checking global provenance. */
static datamunge_status read_rows(char* text, SourceRow rows[ROW_COUNT]) {
  const size_t offsets[] = {0, FIT_ROWS, FIT_ROWS + HELDOUT_ROWS};
  size_t counts[SPLIT_COUNT] = {0};
  const char* token;
  while ((token = datamunge_datasets_prepare_token(&text)) != NULL) {
    size_t split = 0;
    while (split < SPLIT_COUNT && strcmp(splits[split].name, token) != 0) ++split;
    int32_t id, count;
    if (!datamunge_datasets_prepare_int32(&text, &id) || !datamunge_datasets_prepare_int32(&text, &count))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid row metadata stream");
    if (split == SPLIT_COUNT || count < 0 || count > DATAMUNGE_NN_MULTILABEL_CLASSES)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid split/category-count metadata");
    if (id < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonnegative COCO image ID required");
    if (counts[split] == splits[split].rows)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected split size and genuine multi-object images required");
    for (size_t s = 0; s < SPLIT_COUNT; ++s)
      for (size_t i = 0; i < counts[s]; ++i)
        if (rows[offsets[s] + i].id == id)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multilabel source IDs overlap");
    SourceRow* row = &rows[offsets[split] + counts[split]++];
    row->id = id;
    row->count = (size_t)count;
    for (size_t i = 0; i < row->count; ++i)
      if (!datamunge_datasets_prepare_int32(&text, &row->categories[i]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated category metadata");
  }
  for (size_t s = 0; s < SPLIT_COUNT; ++s) {
    if (!counts[s]) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
    if (counts[s] != splits[s].rows)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected split size and genuine multi-object images required");
  }
  return DATAMUNGE_OK;
}

/** @brief Decode a split and verify that it contains a multi-category observation. */
static datamunge_status prepare_split(
    const char* images, const SourceRow* rows, const SplitSpec* split, float* rgb, float* labels) {
  for (size_t i = 0; i < split->rows; ++i)
    DATAMUNGE_TRY(datamunge_nn_multilabel_read_row(images, rows[i].id, rows[i].categories, rows[i].count,
        rgb + i * DATAMUNGE_NN_MULTILABEL_PIXELS, labels + i * DATAMUNGE_NN_MULTILABEL_CLASSES));
  DATAMUNGE_TRY(datamunge_nn_multilabel_validate_rgb(rgb, split->rows * DATAMUNGE_NN_MULTILABEL_PIXELS));
  bool has_multiple;
  DATAMUNGE_TRY(datamunge_nn_multilabel_summary(labels, DATAMUNGE_NN_FLOAT32, split->rows,
      DATAMUNGE_NN_MULTILABEL_CLASSES, NULL, NULL, &has_multiple));
  if (!has_multiple)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected split size and genuine multi-object images required");
  return DATAMUNGE_OK;
}

/** @brief Decode the original images and publish nine ordered arrays after all checks pass. */
static datamunge_status prepare_rows(const char* root, const char* images, const SourceRow rows[ROW_COUNT]) {
  float* data = datamunge_alloc(ROW_COUNT * (DATAMUNGE_NN_MULTILABEL_PIXELS +
      DATAMUNGE_NN_MULTILABEL_CLASSES) * sizeof(float));
  if (!data) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate multilabel samples");
  float* rgb = data;
  float* labels = rgb + ROW_COUNT * DATAMUNGE_NN_MULTILABEL_PIXELS;
  datamunge_nn_NpyArray arrays[SPLIT_COUNT * 3];
  int64_t rgb_shape[SPLIT_COUNT][4];
  int64_t label_shape[SPLIT_COUNT][2];
  int32_t ids[ROW_COUNT];
  for (size_t i = 0; i < ROW_COUNT; ++i) ids[i] = rows[i].id;
  size_t offset = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < SPLIT_COUNT; ++i) {
    const SplitSpec* split = &splits[i];
    float* split_rgb = rgb + offset * DATAMUNGE_NN_MULTILABEL_PIXELS;
    float* split_labels = labels + offset * DATAMUNGE_NN_MULTILABEL_CLASSES;
    status = prepare_split(images, rows + offset, split, split_rgb, split_labels);
    if (status != DATAMUNGE_OK) break;
    rgb_shape[i][0] = label_shape[i][0] = (int64_t)split->rows;
    rgb_shape[i][1] = rgb_shape[i][2] = DATAMUNGE_NN_MULTILABEL_SIDE;
    rgb_shape[i][3] = 3;
    label_shape[i][1] = DATAMUNGE_NN_MULTILABEL_CLASSES;
    arrays[3 * i] = (datamunge_nn_NpyArray){datamunge_text_of(split->fields[0]), split_rgb,
        {rgb_shape[i], NULL, 4, 0, split->rows * DATAMUNGE_NN_MULTILABEL_PIXELS * sizeof(float), DATAMUNGE_NN_FLOAT32}};
    arrays[3 * i + 1] = (datamunge_nn_NpyArray){datamunge_text_of(split->fields[1]), split_labels,
        {label_shape[i], NULL, 2, 0, split->rows * DATAMUNGE_NN_MULTILABEL_CLASSES * sizeof(float), DATAMUNGE_NN_FLOAT32}};
    arrays[3 * i + 2] = (datamunge_nn_NpyArray){datamunge_text_of(split->fields[2]), ids + offset,
        {label_shape[i], NULL, 1, 0, split->rows * sizeof(int32_t), DATAMUNGE_NN_INT32}};
    offset += split->rows;
  }
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_prepare_npz(root, "multilabel.npz", arrays, SPLIT_COUNT * 3);
  datamunge_free(data);
  return status;
}

datamunge_status datamunge_datasets_prepare_multilabel(const char* root) {
  if (!root) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected COCO128 source/cache directory");
  char* text = NULL;
  datamunge_status status = datamunge_datasets_prepare_text(root, "prepared_rows.tsv", &text);
  if (status == DATAMUNGE_IO_ERROR) return datamunge_error(status, "prepared row metadata missing");
  if (status != DATAMUNGE_OK) return status;
  SourceRow rows[ROW_COUNT];
  status = read_rows(text, rows);
  datamunge_free(text);
  char* images = NULL;
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_prepare_path(root, "coco128/images/train2017", &images);
  if (status == DATAMUNGE_OK) status = prepare_rows(root, images, rows);
  datamunge_free(images);
  if (status == DATAMUNGE_OK) puts("Validated80/24/24 unique source images and tensor OR-presence targets.");
  return status;
}
