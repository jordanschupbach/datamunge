/** @file signals.c
 *  @brief Prepare source-aligned Float32 time-series arrays in C. */
#include "preparation_impl.h"
#include "support_impl.h"

#include <datamunge/base/alloc.h>
#include <math.h>

/** @brief An owned group of rows, retaining original order within a split. */
typedef struct SignalRows {
  size_t count;   /**< Number of initialized rows. */
  size_t limit;   /**< Allocated capacity measured in rows. */
  float* values;  /**< Packed time-major floating-point samples. */
  int32_t* labels; /**< Class per row. */
  int32_t* ids;    /**< Source ID per row. */
} SignalRows;

/** @brief Known split names, in the historical NPZ member order. */
static const char* const splits[] = {"fit", "validation", "test"};

/** @brief Read the four configuration dimensions preceding the raw rows. */
static datamunge_status read_config(const char* root, int32_t config[4]) {
  char* text = NULL;
  const datamunge_status status = datamunge_datasets_prepare_text(root, "config.tsv", &text);
  if (status != DATAMUNGE_OK) {
    if (status == DATAMUNGE_IO_ERROR)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "signal configuration required");
    return status;
  }
  char* next = text;
  size_t i = 0;
  while (i < 4 && datamunge_datasets_prepare_int32(&next, &config[i])) ++i;
  datamunge_free(text);
  if (i != 4 || config[0] < 0 || config[1] < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "signal configuration required");
  return DATAMUNGE_OK;
}

/** @brief Reserve space for the next row across all three aligned buffers. */
static datamunge_status reserve_row(SignalRows* rows, size_t width) {
  if (rows->count < rows->limit) return DATAMUNGE_OK;
  const size_t max_rows = width ? SIZE_MAX / sizeof(float) / width : SIZE_MAX;
  const size_t label_max = SIZE_MAX / sizeof(int32_t);
  const size_t capacity = max_rows < label_max ? max_rows : label_max;
  if (rows->limit == capacity)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "signal row capacity exceeded");
  const size_t next = rows->limit >= capacity / 2 ? capacity : rows->limit ? rows->limit * 2 : 1;
  if (width) {
    float* values = datamunge_realloc(rows->values, next * width * sizeof *values);
    if (!values) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate signal data");
    rows->values = values;
  }
  int32_t* labels = datamunge_realloc(rows->labels, next * sizeof *labels);
  if (!labels) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate signal labels");
  rows->labels = labels;
  int32_t* ids = datamunge_realloc(rows->ids, next * sizeof *ids);
  if (!ids) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate signal IDs");
  rows->ids = ids;
  rows->limit = next;
  return DATAMUNGE_OK;
}

/** @brief Append one raw sample row without rounding through a double first. */
static datamunge_status append_row(SignalRows parts[3], size_t width, char* line) {
  const char* split = datamunge_datasets_prepare_token(&line);
  int32_t id, label;
  if (!split || !datamunge_datasets_prepare_int32(&line, &id) || !datamunge_datasets_prepare_int32(&line, &label))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "signal record metadata required");
  size_t i = 0;
  while (i < 3 && strcmp(split, splits[i]) != 0) ++i;
  SignalRows* rows = i < 3 ? &parts[i] : NULL;
  if (rows) DATAMUNGE_TRY(reserve_row(rows, width));
  for (size_t j = 0; j < width; ++j) {
    const char* token = datamunge_datasets_prepare_token(&line);
    if (!token) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "all unmodified source samples required");
    char* end = NULL;
    const float value = datamunge_text_strtof(token, &end);
    if (end == token || *end || !isfinite(value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "all unmodified source samples required");
    if (rows) rows->values[rows->count * width + j] = value;
  }
  if (rows) {
    rows->ids[rows->count] = id;
    rows->labels[rows->count] = label;
    ++rows->count;
  }
  return DATAMUNGE_OK;
}

/** @brief Print the cache basename with the quoting of std::filesystem::path output. */
static void print_quoted_basename(const char* root) {
  const char* basename = datamunge_datasets_path_basename(root);
  putchar('"');
  for (const char* next = basename; *next; ++next) {
    if (*next == '"' || *next == '\\') putchar('\\');
    putchar((unsigned char)*next);
  }
  putchar('"');
}

/** @brief Package prepared rows as config, signals, labels and source IDs. */
static datamunge_status save_signals(
    const char* root, const char* output, const int32_t config[4], size_t width, const SignalRows parts[3]) {
  int64_t config_shape[] = {4};
  int64_t shapes[3][3];
  datamunge_nn_NpyArray arrays[10] = {
      {datamunge_text_of("config"), config, {config_shape, NULL, 1, 0, 4 * sizeof(int32_t), DATAMUNGE_NN_INT32}}};
  char names[3][3][32];
  for (size_t i = 0; i < 3; ++i) {
    const SignalRows* rows = &parts[i];
    if (!rows->count) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
    if (rows->count > INT64_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "signal row capacity exceeded");
    shapes[i][0] = (int64_t)rows->count;
    shapes[i][1] = config[0];
    shapes[i][2] = config[1];
    datamunge_text_snprintf(names[i][0], sizeof names[i][0], "%s_signals", splits[i]);
    datamunge_text_snprintf(names[i][1], sizeof names[i][1], "%s_labels", splits[i]);
    datamunge_text_snprintf(names[i][2], sizeof names[i][2], "%s_source_ids", splits[i]);
    const size_t index = 1 + 3 * i;
    arrays[index] = (datamunge_nn_NpyArray){datamunge_text_of(names[i][0]), rows->values,
        {shapes[i], NULL, 3, 0, rows->count * width * sizeof(float), DATAMUNGE_NN_FLOAT32}};
    arrays[index + 1] = (datamunge_nn_NpyArray){datamunge_text_of(names[i][1]), rows->labels,
        {shapes[i], NULL, 1, 0, rows->count * sizeof(int32_t), DATAMUNGE_NN_INT32}};
    arrays[index + 2] = (datamunge_nn_NpyArray){datamunge_text_of(names[i][2]), rows->ids,
        {shapes[i], NULL, 1, 0, rows->count * sizeof(int32_t), DATAMUNGE_NN_INT32}};
    print_quoted_basename(root);
    printf(" %s:%zu original source rows\n", splits[i], rows->count);
  }
  return datamunge_datasets_prepare_npz(root, output, arrays, sizeof arrays / sizeof arrays[0]);
}

datamunge_status datamunge_datasets_prepare_signals(const char* root, const char* output) {
  if (!root || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected raw metadata root and output basename");
  int32_t config[4];
  DATAMUNGE_TRY(read_config(root, config));
  size_t width;
  DATAMUNGE_TRY(datamunge_nn_binary_product((size_t)config[0], (size_t)config[1], &width));
  char* text = NULL;
  datamunge_status status = datamunge_datasets_prepare_text(root, "raw_signals.tsv", &text);
  if (status == DATAMUNGE_IO_ERROR) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
  if (status != DATAMUNGE_OK) return status;
  SignalRows parts[3] = {{0}};
  char* next = text;
  char* line;
  while ((line = datamunge_datasets_prepare_line(&next)) != NULL) {
    status = append_row(parts, width, line);
    if (status != DATAMUNGE_OK) break;
  }
  if (status == DATAMUNGE_OK) status = save_signals(root, output, config, width, parts);
  for (size_t i = 0; i < 3; ++i) {
    datamunge_free(parts[i].values);
    datamunge_free(parts[i].labels);
    datamunge_free(parts[i].ids);
  }
  datamunge_free(text);
  return status;
}
