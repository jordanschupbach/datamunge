/** @file flowers.c
 *  @brief Prepare the original officially split 64-pixel Flowers102 subset in C. */
#include "preparation_impl.h"
#include "support_impl.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/read_image.h>

/** @brief Shape, official identity and balance constants for the Flowers102 subset. */
enum {
  FLOWER_SIDE = 64,                   /**< Height and width of a prepared image. */
  FLOWER_CHANNELS = 3,                /**< Source and prepared channel count. */
  FLOWER_CLASSES = 6,                 /**< Classes selected by the report adapter. */
  ROWS_PER_CLASS = 8,                 /**< Required count in each split, per class. */
  FLOWER_ROWS = FLOWER_CLASSES * ROWS_PER_CLASS, /**< Required images per split. */
  FLOWER_SPLITS = 3,                  /**< Fit, validation and test splits. */
  MAX_FLOWER_ID = 8189,               /**< Largest valid official image ID. */
  FLOWER_PIXELS = FLOWER_SIDE * FLOWER_SIDE * FLOWER_CHANNELS /**< Samples per output image. */
};

/** @brief Aligned split rows, labels and their decoded pixel storage. */
typedef struct FlowerSplit {
  int32_t ids[FLOWER_ROWS];    /**< Official source image IDs. */
  int32_t labels[FLOWER_ROWS]; /**< Report-local class labels. */
  size_t count;                /**< Number of metadata rows. */
  size_t classes[FLOWER_CLASSES]; /**< Per-class counts for metadata validation. */
  float* rgb;                 /**< Packed row-major NHWC output. */
} FlowerSplit;

/** @brief Split tokens accepted from the original row metadata. */
static const char* const names[FLOWER_SPLITS] = {"fit", "validation", "test"};

/** @brief Archive names in the original split and field order. */
static const char* const keys[FLOWER_SPLITS][3] = {
    {"fit_rgb", "fit_labels", "fit_ids"},
    {"validation_rgb", "validation_labels", "validation_ids"},
    {"test_rgb", "test_labels", "test_ids"}};

/** @brief Validate split size, class balance and global image ID disjointness before decoding. */
static datamunge_status read_rows(char* text, FlowerSplit parts[FLOWER_SPLITS]) {
  bool seen[MAX_FLOWER_ID + 1] = {false};
  const char* token;
  while ((token = datamunge_datasets_prepare_token(&text)) != NULL) {
    size_t split = 0;
    while (split < FLOWER_SPLITS && strcmp(names[split], token) != 0) ++split;
    if (split == FLOWER_SPLITS)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown official split metadata");
    int32_t id, label;
    if (!datamunge_datasets_prepare_int32(&text, &id) || !datamunge_datasets_prepare_int32(&text, &label))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid row metadata stream");
    if (id < 1 || id > MAX_FLOWER_ID || label < 0 || label >= FLOWER_CLASSES)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid flower ID/label");
    FlowerSplit* part = &parts[split];
    if (part->count == FLOWER_ROWS)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "48 flowers per prepared split required");
    if (seen[id]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flower IDs must be disjoint");
    seen[id] = true;
    part->ids[part->count] = id;
    part->labels[part->count++] = label;
    ++part->classes[label];
  }
  for (size_t split = 0; split < FLOWER_SPLITS; ++split) {
    if (parts[split].count == 0) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
    if (parts[split].count != FLOWER_ROWS)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "48 flowers per prepared split required");
    for (size_t i = 0; i < FLOWER_CLASSES; ++i)
      if (parts[split].classes[i] != ROWS_PER_CLASS)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eight flowers per class required");
  }
  return DATAMUNGE_OK;
}

/** @brief Decode an official source image and normalize before the native bilinear resize. */
static datamunge_status load_flower(const char* root, int32_t id, float* output) {
  char leaf[32];
  datamunge_text_snprintf(leaf, sizeof leaf, "jpg/image_%05d.jpg", (int)id);
  char* path = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_path(root, leaf, &path));
  uint8_t* pixels = NULL;
  int width, height, channels;
  datamunge_status status = datamunge_image_read_image(path, &pixels, &width, &height, &channels);
  datamunge_free(path);
  if (status == DATAMUNGE_OK && channels != FLOWER_CHANNELS)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RGB flower source image required");
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_prepare_resize(pixels, width, height, channels, FLOWER_SIDE, true, output);
  datamunge_free(pixels);
  if (status != DATAMUNGE_OK) return status;
  for (size_t i = 0; i < FLOWER_PIXELS; ++i)
    if (!(output[i] >= 0.0f && output[i] <= 1.0f))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid flower tensors");
  return DATAMUNGE_OK;
}

/** @brief Materialize a validated split's original images in row order. */
static datamunge_status materialize_split(const char* root, FlowerSplit* part) {
  part->rgb = datamunge_alloc(FLOWER_ROWS * FLOWER_PIXELS * sizeof *part->rgb);
  if (!part->rgb) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate flower RGB samples");
  for (size_t i = 0; i < FLOWER_ROWS; ++i)
    DATAMUNGE_TRY(load_flower(root, part->ids[i], part->rgb + i * FLOWER_PIXELS));
  return DATAMUNGE_OK;
}

/** @brief Publish the nine checked arrays in the historical archive order. */
static datamunge_status save_flowers(const char* root, const FlowerSplit parts[FLOWER_SPLITS]) {
  datamunge_nn_NpyArray arrays[FLOWER_SPLITS * 3];
  const int64_t shape[] = {FLOWER_ROWS, FLOWER_SIDE, FLOWER_SIDE, FLOWER_CHANNELS};
  for (size_t i = 0; i < FLOWER_SPLITS; ++i) {
    arrays[3 * i] = (datamunge_nn_NpyArray){datamunge_text_of(keys[i][0]), parts[i].rgb,
        {shape, NULL, 4, 0, FLOWER_ROWS * FLOWER_PIXELS * sizeof(float), DATAMUNGE_NN_FLOAT32}};
    arrays[3 * i + 1] = (datamunge_nn_NpyArray){datamunge_text_of(keys[i][1]), parts[i].labels,
        {shape, NULL, 1, 0, sizeof parts[i].labels, DATAMUNGE_NN_INT32}};
    arrays[3 * i + 2] = (datamunge_nn_NpyArray){datamunge_text_of(keys[i][2]), parts[i].ids,
        {shape, NULL, 1, 0, sizeof parts[i].ids, DATAMUNGE_NN_INT32}};
  }
  return datamunge_datasets_prepare_npz(root, "flowers.npz", arrays, sizeof arrays / sizeof arrays[0]);
}

datamunge_status datamunge_datasets_prepare_flowers(const char* root) {
  if (!root) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected official Flowers102 cache directory");
  char* text = NULL;
  datamunge_status status = datamunge_datasets_prepare_text(root, "prepared_rows.tsv", &text);
  if (status == DATAMUNGE_IO_ERROR) return datamunge_error(status, "prepared row metadata missing");
  if (status != DATAMUNGE_OK) return status;
  FlowerSplit parts[FLOWER_SPLITS] = {0};
  status = read_rows(text, parts);
  datamunge_free(text);
  for (size_t i = 0; status == DATAMUNGE_OK && i < FLOWER_SPLITS; ++i)
    status = materialize_split(root, &parts[i]);
  if (status == DATAMUNGE_OK) status = save_flowers(root, parts);
  for (size_t i = 0; i < FLOWER_SPLITS; ++i) datamunge_free(parts[i].rgb);
  if (status == DATAMUNGE_OK)
    puts("Validated48/48/48 officially disjoint flower images after tensor resizing.");
  return status;
}
