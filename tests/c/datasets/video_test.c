/** @file video_test.c
 *  @brief Native video resize, stable split order and failure-safe output. */
#include "preparation_check.h"

int main(void) {
  char root[128], archive_path[256];
  datamunge_datasets_Staging* stage = preparation_test_directory(root);
  if (!stage) return check_finish();
  const unsigned char image[] = "P6\n2 1\n255\n" "\xff\x40\x00" "\x00\x40\xff";
  CHECK(preparation_write(root, "frame.ppm", image, sizeof image - 1));
  const char* const records[] = {"test 4 18 5 2", "fit 1 15 6 1", "fit 0 11 7 0"};
  datamunge_text_buffer rows = {0};
  for (size_t r = 0; r < 3; ++r) {
    datamunge_text_append(&rows, datamunge_text_of(records[r]));
    for (size_t i = 0; i < 16; ++i) datamunge_text_append(&rows, datamunge_text_of(" frame.ppm"));
    datamunge_text_append(&rows, datamunge_text_of("\n"));
  }
  CHECK(!rows.failed && preparation_write(root, "clip_rows.tsv", rows.data, rows.size));
  datamunge_text_buffer_free(&rows);
  CHECK_OK(datamunge_datasets_prepare_video(root));
  snprintf(archive_path, sizeof archive_path, "%s/action_video.npz", root);
  PreparedArchive archive = {0};
  CHECK_OK(preparation_read(archive_path, &archive));
  CHECK(archive.count == 10);
  if (archive.count == 10) {
    const PreparedMember* m = archive.members;
    CHECK_STR(m[0].name, "fit_label");
    CHECK(m[0].rank == 1 && m[0].shape[0] == 2 && m[0].dtype == DATAMUNGE_NN_INT32);
    CHECK(((const int32_t*)m[0].bytes)[0] == 1 && ((const int32_t*)m[0].bytes)[1] == 0);
    CHECK_STR(m[1].name, "fit_person");
    CHECK(((const int32_t*)m[1].bytes)[1] == 11);
    CHECK_STR(m[2].name, "fit_rgb");
    CHECK(m[2].rank == 5 && m[2].shape[0] == 2 && m[2].shape[1] == 16);
    CHECK(m[2].shape[2] == 32 && m[2].shape[3] == 32 && m[2].shape[4] == 3 && m[2].dtype == DATAMUNGE_NN_FLOAT32);
    const float* pixels = (const float*)m[2].bytes;
    CHECK(pixels[0] == 1.0f && pixels[1] == 64.0f / 255.0f && pixels[2] == 0.0f);
    CHECK_NEAR(pixels[16 * 3], 0.0, 1e-7);
    CHECK_NEAR(pixels[16 * 3 + 2], 1.0, 1e-7);
    CHECK_STR(m[3].name, "fit_segment");
    CHECK_STR(m[4].name, "fit_video_id");
    CHECK(((const int32_t*)m[4].bytes)[0] == 6);
    CHECK_STR(m[5].name, "test_label");
    CHECK(((const int32_t*)m[5].bytes)[0] == 4);
  }
  preparation_read_free(&archive);
  char before[65];
  CHECK_OK(datamunge_datasets_file_digest(archive_path, datamunge_text_of("sha256"), before));
  const char bad[] = "fit 1 2 3 4 frame.ppm\n";
  CHECK(preparation_write(root, "clip_rows.tsv", bad, sizeof bad - 1));
  CHECK_STATUS(datamunge_datasets_prepare_video(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sixteen source frames required");
  preparation_unchanged(archive_path, before);
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
