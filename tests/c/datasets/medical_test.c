/** @file medical_test.c
 *  @brief Native balanced CT selection, provenance and failure-safe output. */
#include "preparation_check.h"
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

/** @brief Synthetic source with the total split length required by the official loader. */
enum {
  TRAIN_ROWS = 68,               /**< Extra candidates remain after satisfying quotas. */
  VAL_ROWS = 20,                 /**< Two duplicate candidates occur in this split. */
  TEST_ROWS = 1633 - TRAIN_ROWS - VAL_ROWS, /**< Completes the pinned total. */
  CUBE = 28 * 28 * 28            /**< Voxels in one input cube. */
};

/** @brief Bytes allocated by the test's native NPZ encoder callback. */
typedef struct FixtureBytes {
  uint8_t* bytes; /**< Encoded document. */
  size_t size;    /**< Document length. */
} FixtureBytes;

/** @brief Allocate the encoded fixture. */
static datamunge_status allocate_fixture(void* user, size_t size, uint8_t** out) {
  FixtureBytes* fixture = user;
  fixture->bytes = datamunge_alloc(size);
  fixture->size = size;
  *out = fixture->bytes;
  return *out ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "medical fixture allocation failed");
}

/** @brief Encode a cube's unique identity in the first few boolean voxels. */
static void identify_cube(uint8_t* data, size_t value) {
  for (size_t bit = 0; value; ++bit, value >>= 1) data[bit] = (uint8_t)(value & 1);
}

/** @brief Supply original-shaped source arrays in an order different from the output. */
static bool write_source(const char* root, bool invalid_label) {
  const int64_t shape[3][4] = {{TRAIN_ROWS, 28, 28, 28}, {VAL_ROWS, 28, 28, 28}, {TEST_ROWS, 28, 28, 28}};
  const char* const voxels[] = {"train_images", "val_images", "test_images"};
  const char* const names[] = {"train_labels", "val_labels", "test_labels"};
  uint8_t* images[3] = {0};
  int32_t labels[3][TEST_ROWS];
  datamunge_nn_NpyArray arrays[7];
  const int32_t unused = 42;
  arrays[0] = (datamunge_nn_NpyArray){datamunge_text_of("ignored_member"), &unused,
      {NULL, NULL, 0, 0, sizeof(int32_t), DATAMUNGE_NN_INT32}};
  size_t offset = 0;
  bool success = false;
  for (size_t i = 0; i < 3; ++i) {
    const size_t count = (size_t)shape[i][0];
    images[i] = datamunge_calloc(count, CUBE);
    if (!images[i]) goto done;
    for (size_t row = 0; row < count; ++row) {
      size_t identity = offset + row + 1;
      if (i == 1 && (row == 0 || row == 2)) identity = row + 1;
      if (i == 2 && row == 0) identity = 1;
      if (i == 2 && row == 1) identity = TRAIN_ROWS + 2;
      identify_cube(images[i] + CUBE * row, identity);
      labels[i][row] = (int32_t)(row % 2);
    }
    if (i == 0 && invalid_label) labels[i][0] = 2;
    arrays[6 - 2 * i] = (datamunge_nn_NpyArray){datamunge_text_of(voxels[i]), images[i],
        {shape[i], NULL, 4, 0, count * CUBE, DATAMUNGE_NN_BOOL}};
    arrays[5 - 2 * i] = (datamunge_nn_NpyArray){datamunge_text_of(names[i]), labels[i],
        {shape[i], NULL, 1, 0, count * sizeof(int32_t), DATAMUNGE_NN_INT32}};
    offset += count;
  }
  FixtureBytes fixture = {0};
  const datamunge_status status = datamunge_nn_encode_npz(arrays, 7, allocate_fixture, &fixture);
  success = status == DATAMUNGE_OK && preparation_write(root, "nodulemnist3d.npz", fixture.bytes, fixture.size);
  datamunge_free(fixture.bytes);
done:
  for (size_t i = 0; i < 3; ++i) datamunge_free(images[i]);
  return success;
}

int main(void) {
  char root[128], data_path[256], metadata_path[256];
  datamunge_datasets_Staging* stage = preparation_test_directory(root);
  if (!stage) return check_finish();
  CHECK(write_source(root, false));
  CHECK_OK(datamunge_datasets_prepare_medical(root));
  snprintf(data_path, sizeof data_path, "%s/medical_volume.npz", root);
  snprintf(metadata_path, sizeof metadata_path, "%s/selected_rows.tsv", root);
  PreparedArchive archive = {0};
  CHECK_OK(preparation_read(data_path, &archive));
  CHECK(archive.count == 9);
  if (archive.count == 9) {
    const PreparedMember* m = archive.members;
    CHECK_STR(m[0].name, "fit_voxels");
    CHECK(m[0].rank == 5 && m[0].shape[0] == 64 && m[0].shape[1] == 28 && m[0].shape[4] == 1);
    CHECK(m[0].dtype == DATAMUNGE_NN_BOOL && m[0].bytes[0] == 1 && m[0].bytes[1] == 0);
    CHECK_STR(m[3].name, "validation_voxels");
    CHECK(m[3].shape[0] == 16);
    CHECK_STR(m[5].name, "validation_source_ids");
    const int32_t* ids = (const int32_t*)m[5].bytes;
    CHECK(ids[0] == TRAIN_ROWS + 1 && ids[15] == TRAIN_ROWS + 18);
    CHECK_STR(m[8].name, "test_source_ids");
    ids = (const int32_t*)m[8].bytes;
    CHECK(ids[0] == TRAIN_ROWS + VAL_ROWS + 2 && ids[63] == TRAIN_ROWS + VAL_ROWS + 65);
    const int32_t* labels = (const int32_t*)m[7].bytes;
    for (size_t i = 0; i < 64; ++i) CHECK(labels[i] == (int32_t)(i % 2));
  }
  preparation_read_free(&archive);
  FILE* metadata = fopen(metadata_path, "rb");
  CHECK(metadata != NULL);
  if (metadata) {
    char line[80];
    CHECK(fgets(line, sizeof line, metadata) != NULL);
    CHECK_STR(line, "train\t0\t0\t0\n");
    size_t lines = 1;
    while (fgets(line, sizeof line, metadata)) ++lines;
    CHECK(lines == 144);
    CHECK_STR(line, "test\t65\t153\t1\n");
    fclose(metadata);
  }
  char prior_data[65], prior_metadata[65];
  CHECK_OK(datamunge_datasets_file_digest(data_path, datamunge_text_of("sha256"), prior_data));
  CHECK_OK(datamunge_datasets_file_digest(metadata_path, datamunge_text_of("sha256"), prior_metadata));
  CHECK(write_source(root, true));
  CHECK_STATUS(datamunge_datasets_prepare_medical(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "binary original CT labels required");
  preparation_unchanged(data_path, prior_data);
  preparation_unchanged(metadata_path, prior_metadata);
  CHECK(write_source(root, false));
  CHECK(preparation_write(root, "selected_rows.tsv", "previous metadata\n", 18));
  CHECK_OK(datamunge_datasets_file_digest(metadata_path, datamunge_text_of("sha256"), prior_metadata));
  CHECK(remove(data_path) == 0);
#ifdef _WIN32
  CHECK(_mkdir(data_path) == 0);
#else
  CHECK(mkdir(data_path, 0700) == 0);
#endif
  CHECK_STATUS(datamunge_datasets_prepare_medical(root), DATAMUNGE_IO_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "cannot replace medical output");
  preparation_unchanged(metadata_path, prior_metadata);
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
