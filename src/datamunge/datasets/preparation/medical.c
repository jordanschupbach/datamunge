/** @file medical.c
 *  @brief Native selection and provenance for the pinned NoduleMNIST3D teaching subset. */
#include "preparation_impl.h"
#include "support_impl.h"

#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/parallel.h>
#include <inttypes.h>

/** @brief Source and output geometry of the original CT subset. */
enum {
  SOURCE_ROWS = 1633, /**< Total rows in the pinned original splits. */
  SIDE = 28,          /**< Length of each voxel axis. */
  CUBE = SIDE * SIDE * SIDE, /**< Elements in one source image. */
  MAX_ROWS = 64,      /**< Capacity of the largest prepared split. */
  SELECTED_ROWS = 144 /**< Total capacity across the three balanced subsets. */
};

/** @brief Decoded packed storage and the information needed to locate a row. */
typedef struct MedicalArray {
  uint8_t* data;             /**< Owned storage in the decoder's native dtype. */
  size_t bytes;              /**< Bytes allocated and decoded. */
  int64_t rows;              /**< Leading dimension, or zero for a scalar. */
  datamunge_nn_DType dtype;  /**< Element type, including widening performed by NPY ingress. */
} MedicalArray;

/** @brief Six retained source arrays plus a workspace for any extra archive members. */
typedef struct MedicalSource {
  MedicalArray images[3]; /**< Original training, validation and test images. */
  MedicalArray labels[3]; /**< Original training, validation and test labels. */
  uint8_t* scratch;       /**< Discarded member buffer reused during decoding. */
  size_t scratch_bytes;   /**< Capacity of the discarded member buffer. */
} MedicalSource;

/** @brief One selected row's Int32 comparison key and optional owned converted bytes. */
typedef struct SeenCube {
  uint64_t hash;        /**< Hash to short-circuit comparisons of distinct rows. */
  const uint8_t* data;  /**< Borrowed original row or the converted bytes. */
  uint8_t* owned;       /**< Converted bytes when the source dtype differs. */
} SeenCube;

/** @brief The accepted rows and geometry for one prepared split. */
typedef struct MedicalPart {
  uint8_t* cubes;           /**< Exact source voxels, with their decoded dtype. */
  int64_t shape[5];         /**< Output geometry, also used for one-dimensional metadata. */
  int32_t labels[MAX_ROWS]; /**< Class per selected row. */
  int32_t ids[MAX_ROWS];    /**< Global source row IDs. */
} MedicalPart;

/** @brief Input split names in traversal order. */
static const char* const input_names[] = {"train", "val", "test"};

/** @brief Output split names in historical archive member order. */
static const char* const output_names[][3] = {
    {"fit_voxels", "fit_labels", "fit_source_ids"},
    {"validation_voxels", "validation_labels", "validation_source_ids"},
    {"test_voxels", "test_labels", "test_source_ids"}
};

/** @brief Select the destination of one decoded member, retaining only the six input arrays. */
static datamunge_status medical_member(
    void* state, datamunge_text name, const int64_t* shape, size_t rank,
    datamunge_nn_DType dtype, size_t bytes, uint8_t** out) {
  MedicalSource* source = state;
  MedicalArray* array = NULL;
  for (size_t i = 0; i < 3; ++i) {
    const size_t prefix = strlen(input_names[i]);
    if (name.size != prefix + 7 || memcmp(name.data, input_names[i], prefix) != 0) continue;
    if (memcmp(name.data + prefix, "_images", 7) == 0) array = &source->images[i];
    else if (memcmp(name.data + prefix, "_labels", 7) == 0) array = &source->labels[i];
    if (array) break;
  }
  if (!array) {
    if (bytes > source->scratch_bytes || !source->scratch) {
      uint8_t* scratch = datamunge_realloc(source->scratch, bytes);
      if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate medical NPZ member workspace");
      source->scratch = scratch;
      source->scratch_bytes = bytes;
    }
    *out = source->scratch;
    return DATAMUNGE_OK;
  }
  uint8_t* data = datamunge_alloc(bytes);
  if (!data) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate original medical array");
  datamunge_free(array->data);
  *array = (MedicalArray){data, bytes, rank ? shape[0] : 0, dtype};
  *out = data;
  return DATAMUNGE_OK;
}

/** @brief Decode the pinned NPZ archive and release its compressed bytes immediately. */
static datamunge_status read_medical_source(const char* root, MedicalSource* source) {
  const char* leaf = "nodulemnist3d.npz";
  uint8_t* bytes = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(datamunge_datasets_prepare_bytes(root, leaf, &bytes, &size));
  char* path = NULL;
  datamunge_status status = datamunge_datasets_prepare_path(root, leaf, &path);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_decode_npz(bytes, size, datamunge_text_of(path), medical_member, source);
  datamunge_free(path);
  datamunge_free(bytes);
  datamunge_free(source->scratch);
  source->scratch = NULL;
  return status;
}

/** @brief Check the logical source row counts and compatible cube dimensions before selection. */
static datamunge_status source_rows(const MedicalSource* source, size_t rows[3]) {
  size_t total = 0;
  for (size_t i = 0; i < 3; ++i) {
    const MedicalArray* images = &source->images[i];
    const MedicalArray* labels = &source->labels[i];
    if (!images->data || !labels->data)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
    const size_t image_width = datamunge_nn_dtype_size(images->dtype);
    const size_t label_width = datamunge_nn_dtype_size(labels->dtype);
    if (!image_width || !label_width)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid medical source element type");
    rows[i] = labels->bytes / label_width;
    if (rows[i] > SOURCE_ROWS - total)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pinned official source split lengths required");
    total += rows[i];
    if (labels->bytes % label_width || images->rows != (int64_t)rows[i] ||
        images->bytes != rows[i] * CUBE * image_width)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "original CT cubes must match their labels and 28x28x28 shape");
  }
  if (total != SOURCE_ROWS)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pinned official source split lengths required");
  return DATAMUNGE_OK;
}

/** @brief Compare a candidate against accepted rows by full Int32 contents. */
static datamunge_status remember_cube(
    SeenCube seen[SELECTED_ROWS], size_t* count, const uint8_t* data, bool owns_copy, bool* unique) {
  const size_t bytes = CUBE * sizeof(int32_t);
  const uint64_t hash = datamunge_algorithms_fnv1a_64(datamunge_text_n((const char*)data, bytes));
  for (size_t i = 0; i < *count; ++i) {
    if (seen[i].hash == hash && memcmp(seen[i].data, data, bytes) == 0) {
      *unique = false;
      return DATAMUNGE_OK;
    }
  }
  uint8_t* owned = NULL;
  if (owns_copy) {
    owned = datamunge_alloc(bytes);
    if (!owned) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot retain medical cube comparison key");
    memcpy(owned, data, bytes);
  }
  seen[(*count)++] = (SeenCube){hash, owned ? owned : data, owned};
  *unique = true;
  return DATAMUNGE_OK;
}

/** @brief Choose the first distinct cubes of each class without changing voxel storage. */
static datamunge_status select_part(
    const MedicalSource* source, size_t split, size_t rows, size_t offset, SeenCube seen[SELECTED_ROWS],
    size_t* seen_count, MedicalPart* out, datamunge_text_buffer* metadata) {
  const MedicalArray* images = &source->images[split];
  const MedicalArray* labels = &source->labels[split];
  const size_t quota = split == 1 ? 8 : 32;
  const size_t row_bytes = CUBE * datamunge_nn_dtype_size(images->dtype);
  const int64_t label_shape[] = {(int64_t)rows};
  int32_t classes[SOURCE_ROWS];
  DATAMUNGE_TRY(datamunge_nn_host_cast(labels->data, (datamunge_nn_HostLayout){labels->bytes, NULL, 0},
                                       labels->dtype, classes, rows * sizeof *classes, DATAMUNGE_NN_INT32,
                                       label_shape, 1));
  out->cubes = datamunge_alloc(2 * quota * row_bytes);
  if (!out->cubes) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate prepared medical cubes");
  out->shape[0] = (int64_t)(2 * quota);
  out->shape[1] = out->shape[2] = out->shape[3] = SIDE;
  out->shape[4] = 1;
  const bool convert = images->dtype != DATAMUNGE_NN_INT32;
  int32_t* converted = convert ? datamunge_alloc(CUBE * sizeof *converted) : NULL;
  if (convert && !converted) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate medical cube workspace");
  const int64_t cube_shape[] = {CUBE};
  size_t picked[2] = {0, 0};
  size_t used = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t row = 0; row < rows && used < 2 * quota; ++row) {
    const int32_t label = classes[row];
    if (label < 0 || label > 1) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary original CT labels required");
      break;
    }
    if (picked[label] == quota) continue;
    const uint8_t* voxels = images->data + row * row_bytes;
    if (convert) {
      status = datamunge_nn_host_cast(voxels, (datamunge_nn_HostLayout){row_bytes, NULL, 0}, images->dtype,
                                      converted, CUBE * sizeof *converted, DATAMUNGE_NN_INT32, cube_shape, 1);
      if (status != DATAMUNGE_OK) break;
    }
    bool unique;
    status = remember_cube(seen, seen_count, convert ? (const uint8_t*)converted : voxels, convert, &unique);
    if (status != DATAMUNGE_OK) break;
    if (!unique) continue;
    memcpy(out->cubes + used * row_bytes, voxels, row_bytes);
    out->labels[used] = label;
    out->ids[used] = (int32_t)(offset + row);
    ++picked[label];
    ++used;
    datamunge_text_appendf(metadata, "%s\t%zu\t%zu\t%" PRId32 "\n",
                           input_names[split], row, offset + row, label);
    if (metadata->failed) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate medical row metadata");
      break;
    }
  }
  if (status == DATAMUNGE_OK && used != 2 * quota)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "insufficient unique original CT subset");
  datamunge_free(converted);
  return status;
}

/** @brief Write source row TSV into a private staging directory. */
static datamunge_status write_tsv(const char* path, const datamunge_text_buffer* text) {
  FILE* file = fopen(path, "wb");
  if (!file) return datamunge_error(DATAMUNGE_IO_ERROR, "cannot write medical row metadata");
  const bool wrote = fwrite(text->data, 1, text->size, file) == text->size;
  if (fclose(file) != 0 || !wrote)
    return datamunge_error(DATAMUNGE_IO_ERROR, "failed writing medical row metadata");
  return DATAMUNGE_OK;
}

/** @brief Reject an occupied non-file path before replacing either prepared output. */
static datamunge_status check_output(const char* path) {
  bool exists;
  bool regular;
  DATAMUNGE_TRY(datamunge_datasets_path_exists(path, &exists, NULL));
  if (!exists) return DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_datasets_is_regular(path, &regular, NULL));
  return regular ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_IO_ERROR, "cannot replace medical output: %s", path);
}

/** @brief Stage both outputs before replacing the cache entries. */
static datamunge_status publish_medical(
    const char* root, const datamunge_nn_NpyArray arrays[9], const datamunge_text_buffer* metadata) {
  datamunge_datasets_Staging* stage = NULL;
  char* directory = NULL;
  char* tsv = NULL;
  char* npz = NULL;
  char* final_tsv = NULL;
  char* final_npz = NULL;
  datamunge_status status = datamunge_datasets_download_stage(root, "", &stage, &directory, NULL);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_prepare_path(directory, "selected_rows.tsv", &tsv);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_prepare_path(directory, "medical_volume.npz", &npz);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_prepare_path(root, "selected_rows.tsv", &final_tsv);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_prepare_path(root, "medical_volume.npz", &final_npz);
  if (status == DATAMUNGE_OK) status = check_output(final_tsv);
  if (status == DATAMUNGE_OK) status = check_output(final_npz);
  if (status == DATAMUNGE_OK) status = write_tsv(tsv, metadata);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_prepare_npz(directory, "medical_volume.npz", arrays, 9);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_replace_file(tsv, final_tsv, NULL);
  if (status == DATAMUNGE_OK) status = datamunge_datasets_replace_file(npz, final_npz, NULL);
  datamunge_datasets_Staging_free(stage);
  datamunge_free(directory);
  datamunge_free(tsv);
  datamunge_free(npz);
  datamunge_free(final_tsv);
  datamunge_free(final_npz);
  return status;
}

/** @brief Select and publish all splits using a shared distinct-cube set. */
static datamunge_status prepare_parts(const char* root, const MedicalSource* source, const size_t rows[3]) {
  SeenCube seen[SELECTED_ROWS];
  size_t seen_count = 0;
  size_t offset = 0;
  MedicalPart parts[3] = {{0}};
  datamunge_text_buffer metadata = {0};
  datamunge_nn_NpyArray arrays[9];
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < 3; ++i) {
    MedicalPart* part = &parts[i];
    status = select_part(source, i, rows[i], offset, seen, &seen_count, part, &metadata);
    if (status != DATAMUNGE_OK) break;
    const size_t count = (size_t)part->shape[0];
    const datamunge_nn_DType dtype = source->images[i].dtype;
    arrays[3 * i] = (datamunge_nn_NpyArray){datamunge_text_of(output_names[i][0]), part->cubes,
        {part->shape, NULL, 5, 0, count * CUBE * datamunge_nn_dtype_size(dtype), dtype}};
    arrays[3 * i + 1] = (datamunge_nn_NpyArray){datamunge_text_of(output_names[i][1]), part->labels,
        {part->shape, NULL, 1, 0, count * sizeof(int32_t), DATAMUNGE_NN_INT32}};
    arrays[3 * i + 2] = (datamunge_nn_NpyArray){datamunge_text_of(output_names[i][2]), part->ids,
        {part->shape, NULL, 1, 0, count * sizeof(int32_t), DATAMUNGE_NN_INT32}};
    printf("%s:%zuoriginal cubes,source offset%zu\n", i == 0 ? "fit" : i == 1 ? "validation" : "test", count, offset);
    offset += rows[i];
  }
  if (status == DATAMUNGE_OK) status = publish_medical(root, arrays, &metadata);
  for (size_t i = 0; i < seen_count; ++i) datamunge_free(seen[i].owned);
  for (size_t i = 0; i < 3; ++i) datamunge_free(parts[i].cubes);
  datamunge_text_buffer_free(&metadata);
  return status;
}

datamunge_status datamunge_datasets_prepare_medical(const char* root) {
  if (!root) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected medical metadata root");
  DATAMUNGE_TRY(datamunge_nn_set_num_threads(2));
  MedicalSource source = {0};
  datamunge_status status = read_medical_source(root, &source);
  size_t rows[3];
  if (status == DATAMUNGE_OK) status = source_rows(&source, rows);
  if (status == DATAMUNGE_OK) status = prepare_parts(root, &source, rows);
  for (size_t i = 0; i < 3; ++i) {
    datamunge_free(source.images[i].data);
    datamunge_free(source.labels[i].data);
  }
  return status;
}
