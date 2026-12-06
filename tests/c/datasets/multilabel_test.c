/** @file multilabel_test.c
 *  @brief Native COCO archive layout, normalized pixels, category OR and failure atomicity. */
#include "preparation_check.h"

#include <datamunge/nn/multilabel_data.h>
#include <math.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

/** @brief Create one child directory under the test root. */
static bool create_directory(const char* root, const char* leaf) {
  char path[256];
  snprintf(path, sizeof path, "%s/%s", root, leaf);
#ifdef _WIN32
  return _mkdir(path) == 0;
#else
  return mkdir(path, 0700) == 0;
#endif
}

/** @brief Generate all fixed split sizes, optionally injecting one invalid source row. */
static bool write_rows(const char* root, int bad_category, bool duplicate) {
  datamunge_text_buffer rows = {0};
  const char* const split_names[] = {"fit", "validation", "test"};
  const int counts[] = {80, 24, 24};
  int id = 0;
  for (size_t split = 0; split < 3; ++split)
    for (int row = 0; row < counts[split]; ++row, ++id) {
      const int source = duplicate && id == 127 ? 0 : id;
      if (row == 0)
        datamunge_text_appendf(&rows, "%s %d 3 1 1 %d\n", split_names[split], source, bad_category);
      else
        datamunge_text_appendf(&rows, "%s %d 0\n", split_names[split], source);
    }
  const bool result = !rows.failed && preparation_write(root, "prepared_rows.tsv", rows.data, rows.size);
  datamunge_text_buffer_free(&rows);
  return result;
}

/** @brief Check observable RGB resizing, grayscale expansion, category OR and aligned source IDs. */
static void check_archive(const char* path) {
  PreparedArchive archive = {0};
  CHECK_OK(preparation_read(path, &archive));
  CHECK(archive.count == 9);
  if (archive.count == 9) {
    const PreparedMember* m = archive.members;
    CHECK_STR(m[0].name, "fit_rgb");
    CHECK(m[0].rank == 4 && m[0].shape[0] == 80 && m[0].shape[1] == 64 &&
          m[0].shape[2] == 64 && m[0].shape[3] == 3 && m[0].dtype == DATAMUNGE_NN_FLOAT32);
    const float* rgb = (const float*)m[0].bytes;
    CHECK(rgb[0] == 1.0f && rgb[1] == 64.0f / 255.0f && rgb[2] == 0.0f);
    CHECK_NEAR(rgb[16 * 3], 0.5, 1e-7);
    CHECK_NEAR(rgb[16 * 3 + 2], 0.5, 1e-7);
    const float* gray = rgb + DATAMUNGE_NN_MULTILABEL_PIXELS;
    CHECK(gray[0] == 192.0f / 255.0f && gray[0] == gray[1] && gray[0] == gray[2]);
    CHECK(gray[DATAMUNGE_NN_MULTILABEL_PIXELS - 1] == gray[0]);
    CHECK_STR(m[1].name, "fit_labels");
    CHECK(m[1].rank == 2 && m[1].shape[0] == 80 && m[1].shape[1] == 80);
    const float* bits = (const float*)m[1].bytes;
    CHECK(bits[0] == 0 && bits[1] == 1 && bits[2] == 1 && bits[3] == 0);
    CHECK(bits[80] == 0 && bits[81] == 0);
    CHECK_STR(m[2].name, "fit_ids");
    CHECK(((const int32_t*)m[2].bytes)[79] == 79);
    CHECK_STR(m[5].name, "validation_ids");
    CHECK(m[5].shape[0] == 24 && ((const int32_t*)m[5].bytes)[0] == 80);
    CHECK_STR(m[8].name, "test_ids");
    CHECK(m[8].shape[0] == 24 && ((const int32_t*)m[8].bytes)[23] == 127);
  }
  preparation_read_free(&archive);
}

/** @brief Open a prepared fixture using its native path spelling. */
static datamunge_status load_fixture(const char* path, datamunge_nn_MultilabelSplits* out) {
#ifdef _WIN32
  wchar_t native[256];
  if (mbstowcs(native, path, sizeof native / sizeof native[0]) >= sizeof native / sizeof native[0])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid test path");
#else
  const char* native = path;
#endif
  return datamunge_nn_multilabel_load(native, datamunge_text_of(path), out);
}

/** @brief Exercise the native file loader and gather, including owning output lifetime. */
static void check_load_and_gather(const char* path) {
  datamunge_nn_MultilabelSplits splits = {0};
  CHECK_OK(load_fixture(path, &splits));
  CHECK(splits.fit.rows == 80 && splits.validation.rows == 24 && splits.test.rows == 24);
  if (!splits.fit.rgb) return;
  CHECK(splits.fit.ids[79] == 79 && splits.validation.ids[0] == 80 && splits.test.ids[23] == 127);
  CHECK(splits.fit.rgb[0] == 1.0f && splits.fit.labels[1] == 1.0f);
  const size_t rows[] = {1, 0, 1};
  datamunge_nn_MultilabelData batch = {0};
  CHECK_OK(datamunge_nn_MultilabelData_rows(&splits.fit, rows, 3, &batch));
  CHECK(batch.rows == 3);
  CHECK_STATUS(datamunge_nn_MultilabelData_rows(&splits.fit, (size_t[]){80}, 1, &batch),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multilabel row out of bounds");
  datamunge_nn_MultilabelData empty = {0};
  CHECK_OK(datamunge_nn_MultilabelData_rows(&splits.fit, NULL, 0, &empty));
  CHECK(empty.rows == 0 && !empty.rgb && !empty.labels && !empty.ids);
  datamunge_nn_MultilabelSplits_free(&splits);
  if (batch.ids) {
    CHECK(batch.ids[0] == 1 && batch.ids[1] == 0 && batch.ids[2] == 1);
    CHECK(batch.rgb[0] == 192.0f / 255.0f && batch.rgb[DATAMUNGE_NN_MULTILABEL_PIXELS] == 1.0f);
    CHECK(batch.labels[1] == 0.0f && batch.labels[81] == 1.0f && batch.labels[161] == 0.0f);
  }
  datamunge_nn_MultilabelData_free(&batch);
  CHECK(!batch.rgb && !batch.labels && !batch.ids && !batch.rows);
}

/** @brief Own the encoded bytes of a modified NPZ fixture. */
typedef struct TestBytes {
  uint8_t* data; /**< Archive bytes. */
  size_t size; /**< Number of bytes. */
} TestBytes;

/** @brief Allocate the archive buffer supplied to the native encoder. */
static datamunge_status test_archive_buffer(void* user, size_t size, uint8_t** out) {
  TestBytes* bytes = user;
  bytes->data = datamunge_alloc(size);
  if (!bytes->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate test archive");
  bytes->size = size;
  *out = bytes->data;
  return DATAMUNGE_OK;
}

/** @brief Re-encode named fixture arrays with optional missing or repeated members. */
static void write_archive(
    const char* root, const char* leaf, const datamunge_nn_NpyArray* arrays, size_t count) {
  TestBytes archive = {0};
  CHECK_OK(datamunge_nn_encode_npz(arrays, count, test_archive_buffer, &archive));
  if (archive.data) CHECK(preparation_write(root, leaf, archive.data, archive.size));
  datamunge_free(archive.data);
}

/** @brief Reject malformed split values and missing members before publishing any result. */
static void check_bad_archive(const char* root, const char* path) {
  PreparedArchive fixture = {0};
  CHECK_OK(preparation_read(path, &fixture));
  if (fixture.count != 9) {
    preparation_read_free(&fixture);
    return;
  }
  datamunge_nn_NpyArray arrays[10];
  for (size_t i = 0; i < 9; ++i) {
    const PreparedMember* m = &fixture.members[i];
    size_t bytes = datamunge_nn_dtype_size(m->dtype);
    for (size_t axis = 0; axis < m->rank; ++axis) bytes *= (size_t)m->shape[axis];
    arrays[i] = (datamunge_nn_NpyArray){datamunge_text_of(m->name), m->bytes,
        {m->shape, NULL, m->rank, 0, bytes, m->dtype}};
  }
  char edit[256];
  snprintf(edit, sizeof edit, "%s/edited.npz", root);
  datamunge_nn_MultilabelSplits splits = {0};
  write_archive(root, "edited.npz", arrays, 8);
  CHECK_STATUS(load_fixture(edit, &splits), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "map::at");
  CHECK(!splits.fit.rgb && !splits.validation.rgb && !splits.test.rgb);
  int32_t* ids = (int32_t*)fixture.members[8].bytes;
  const int32_t original = ids[0];
  ids[0] = 0;
  write_archive(root, "edited.npz", arrays, 9);
  CHECK_STATUS(load_fixture(edit, &splits), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multilabel source IDs overlap");
  CHECK(!splits.fit.rgb && !splits.validation.rgb && !splits.test.rgb);
  ids[0] = original;
  float* rgb = (float*)fixture.members[0].bytes;
  rgb[0] = NAN;
  write_archive(root, "edited.npz", arrays, 9);
  CHECK_STATUS(load_fixture(edit, &splits), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid multilabel image tensors");
  float replacement[DATAMUNGE_NN_MULTILABEL_CLASSES] = {0};
  const int64_t scalar_shape[] = {1, DATAMUNGE_NN_MULTILABEL_CLASSES};
  arrays[9] = (datamunge_nn_NpyArray){datamunge_text_of("fit_labels"), replacement,
      {scalar_shape, NULL, 2, 0, sizeof replacement, DATAMUNGE_NN_FLOAT32}};
  rgb[0] = 1.0f;
  write_archive(root, "edited.npz", arrays, 10);
  CHECK_STATUS(load_fixture(edit, &splits), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid multilabel image tensors");
  arrays[9].name = datamunge_text_of("extra_metadata");
  write_archive(root, "edited.npz", arrays, 10);
  CHECK_OK(load_fixture(edit, &splits));
  datamunge_nn_MultilabelSplits_free(&splits);
  preparation_read_free(&fixture);
}

int main(void) {
  char root[128], path[256];
  datamunge_datasets_Staging* stage = preparation_test_directory(root);
  if (!stage) return check_finish();
  CHECK(create_directory(root, "coco128"));
  CHECK(create_directory(root, "coco128/images"));
  CHECK(create_directory(root, "coco128/images/train2017"));
  const unsigned char red_blue[] = "P6\n2 1\n255\n" "\xff\x40\x00" "\x00\x40\xff";
  const unsigned char gray[] = "P5\n1 1\n255\n" "\xc0";
  for (int id = 0; id < 128; ++id) {
    char name[80];
    snprintf(name, sizeof name, "coco128/images/train2017/%012d.jpg", id);
    CHECK(id == 0 ? preparation_write(root, name, red_blue, sizeof red_blue - 1)
                  : preparation_write(root, name, gray, sizeof gray - 1));
  }
  CHECK(write_rows(root, 2, false));
  CHECK_OK(datamunge_datasets_prepare_multilabel(root));
  snprintf(path, sizeof path, "%s/multilabel.npz", root);
  check_archive(path);
  check_load_and_gather(path);
  check_bad_archive(root, path);
  char before[65];
  CHECK_OK(datamunge_datasets_file_digest(path, datamunge_text_of("sha256"), before));
  CHECK(write_rows(root, 2, true));
  CHECK_STATUS(datamunge_datasets_prepare_multilabel(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multilabel source IDs overlap");
  preparation_unchanged(path, before);
  CHECK(write_rows(root, 80, false));
  CHECK_STATUS(datamunge_datasets_prepare_multilabel(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "COCO category outside0..79");
  preparation_unchanged(path, before);
  CHECK(write_rows(root, 1, false));
  CHECK_STATUS(datamunge_datasets_prepare_multilabel(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "expected split size and genuine multi-object images required");
  preparation_unchanged(path, before);
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
