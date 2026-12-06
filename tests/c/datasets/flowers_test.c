/** @file flowers_test.c
 *  @brief Native flower IDs, normalized RGB resize, split balance and publication. */
#include "preparation_check.h"
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

/** @brief Produce interleaved balanced split metadata with optional global duplicate. */
static bool write_rows(const char* root, bool duplicate) {
  const char* const split_names[] = {"fit", "validation", "test"};
  datamunge_text_buffer rows = {0};
  for (int row = 0; row < 48; ++row) {
    for (int split = 0; split < 3; ++split) {
      const int id = duplicate && split == 2 && row == 0 ? 1 : 1 + split * 48 + (row * 5) % 48;
      datamunge_text_appendf(&rows, "%s\t%d\t%d\n", split_names[split], id, row / 8);
    }
  }
  const bool wrote = !rows.failed && preparation_write(root, "prepared_rows.tsv", rows.data, rows.size);
  datamunge_text_buffer_free(&rows);
  return wrote;
}

int main(void) {
  char root[128], path[256];
  datamunge_datasets_Staging* stage = preparation_test_directory(root);
  if (!stage) return check_finish();
  snprintf(path, sizeof path, "%s/jpg", root);
#ifdef _WIN32
  CHECK(_mkdir(path) == 0);
#else
  CHECK(mkdir(path, 0700) == 0);
#endif
  const unsigned char image[] = "P6\n2 1\n255\n" "\xff\x40\x00" "\x00\x40\xff";
  for (int id = 1; id <= 144; ++id) {
    char name[32];
    snprintf(name, sizeof name, "jpg/image_%05d.jpg", id);
    CHECK(preparation_write(root, name, image, sizeof image - 1));
  }
  CHECK(write_rows(root, false));
  CHECK_OK(datamunge_datasets_prepare_flowers(root));
  snprintf(path, sizeof path, "%s/flowers.npz", root);
  PreparedArchive archive = {0};
  CHECK_OK(preparation_read(path, &archive));
  CHECK(archive.count == 9);
  if (archive.count == 9) {
    const PreparedMember* m = archive.members;
    CHECK_STR(m[0].name, "fit_rgb");
    CHECK(m[0].rank == 4 && m[0].shape[0] == 48 && m[0].shape[1] == 64 &&
          m[0].shape[2] == 64 && m[0].shape[3] == 3 && m[0].dtype == DATAMUNGE_NN_FLOAT32);
    const float* rgb = (const float*)m[0].bytes;
    CHECK(rgb[0] == 1.0f && rgb[1] == 64.0f / 255.0f && rgb[2] == 0.0f);
    CHECK_NEAR(rgb[16 * 3], 0.5, 1e-7);
    CHECK_NEAR(rgb[16 * 3 + 2], 0.5, 1e-7);
    CHECK(rgb[32 * 3] == 0.0f && rgb[32 * 3 + 2] == 1.0f);
    CHECK(((const int32_t*)m[1].bytes)[8] == 1 && ((const int32_t*)m[1].bytes)[47] == 5);
    CHECK(((const int32_t*)m[2].bytes)[0] == 1 && ((const int32_t*)m[2].bytes)[1] == 6);
    CHECK_STR(m[5].name, "validation_ids");
    CHECK(((const int32_t*)m[5].bytes)[1] == 54);
    CHECK_STR(m[8].name, "test_ids");
    CHECK(((const int32_t*)m[8].bytes)[1] == 102);
  }
  preparation_read_free(&archive);
  char before[65];
  CHECK_OK(datamunge_datasets_file_digest(path, datamunge_text_of("sha256"), before));
  CHECK(write_rows(root, true));
  CHECK_STATUS(datamunge_datasets_prepare_flowers(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "flower IDs must be disjoint");
  preparation_unchanged(path, before);
  CHECK(write_rows(root, false));
  const unsigned char gray[] = "P5\n1 1\n255\n" "\xff";
  CHECK(preparation_write(root, "jpg/image_00001.jpg", gray, sizeof gray - 1));
  CHECK_STATUS(datamunge_datasets_prepare_flowers(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RGB flower source image required");
  preparation_unchanged(path, before);
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
