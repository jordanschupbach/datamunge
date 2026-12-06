/** @file signals_test.c
 *  @brief Native signal splits, Float32 rounding, and failure-safe output. */
#include "preparation_check.h"

int main(void) {
  char root[128], archive_path[256];
  datamunge_datasets_Staging* stage = preparation_test_directory(root);
  if (!stage) return check_finish();
  const char config[] = "2\t1\t2\t3\n";
  const char rows[] = "test\t70\t1\t3\t4\n"
                      "fit\t10\t0\t1.000000059604644775390625000001\t-0.0\n"
                      "validation\t50\t0\t8\t13\n"
                      "fit\t20\t1\t21\t34\n";
  CHECK(preparation_write(root, "config.tsv", config, sizeof config - 1));
  CHECK(preparation_write(root, "raw_signals.tsv", rows, sizeof rows - 1));
  CHECK_OK(datamunge_datasets_prepare_signals(root, "signals.npz"));
  snprintf(archive_path, sizeof archive_path, "%s/signals.npz", root);
  PreparedArchive archive = {0};
  CHECK_OK(preparation_read(archive_path, &archive));
  CHECK(archive.count == 10);
  if (archive.count == 10) {
    const PreparedMember* m = archive.members;
    CHECK_STR(m[0].name, "config");
    CHECK(m[0].rank == 1 && m[0].shape[0] == 4 && m[0].dtype == DATAMUNGE_NN_INT32);
    CHECK_STR(m[1].name, "fit_signals");
    CHECK(m[1].rank == 3 && m[1].shape[0] == 2 && m[1].shape[1] == 2 && m[1].shape[2] == 1);
    CHECK(m[1].dtype == DATAMUNGE_NN_FLOAT32);
    const float* fit = (const float*)m[1].bytes;
    CHECK(fit[0] == nextafterf(1.0f, 2.0f));
    CHECK(fit[1] == 0.0f && signbit(fit[1]));
    CHECK(fit[2] == 21.0f && fit[3] == 34.0f);
    CHECK_STR(m[2].name, "fit_labels");
    CHECK(((const int32_t*)m[2].bytes)[1] == 1);
    CHECK_STR(m[3].name, "fit_source_ids");
    CHECK(((const int32_t*)m[3].bytes)[0] == 10 && ((const int32_t*)m[3].bytes)[1] == 20);
    CHECK_STR(m[4].name, "validation_signals");
    CHECK_STR(m[7].name, "test_signals");
    CHECK(((const float*)m[7].bytes)[1] == 4.0f);
  }
  preparation_read_free(&archive);
  char before[65];
  CHECK_OK(datamunge_datasets_file_digest(archive_path, datamunge_text_of("sha256"), before));
  const char bad[] = "fit 0 0 1\n";
  CHECK(preparation_write(root, "raw_signals.tsv", bad, sizeof bad - 1));
  CHECK_STATUS(datamunge_datasets_prepare_signals(root, "signals.npz"), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "all unmodified source samples required");
  preparation_unchanged(archive_path, before);
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
