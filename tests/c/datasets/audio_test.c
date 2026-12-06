/** @file audio_test.c
 *  @brief Native WaveNet input windows, shifted targets and held-out prompt alignment. */
#include "preparation_check.h"
#include <datamunge/nn/audio.h>

/** @brief Owned encoder buffer for a synthetic WAV document. */
typedef struct WavBytes {
  uint8_t* data; /**< Encoded bytes. */
  size_t size;   /**< Document length. */
} WavBytes;

/** @brief Provide output storage to the test's native WAV encoder. */
static datamunge_status allocate_wav(void* user, size_t size, uint8_t** out) {
  WavBytes* wav = user;
  wav->data = datamunge_alloc(size);
  if (!wav->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate test WAV bytes");
  wav->size = size;
  *out = wav->data;
  return DATAMUNGE_OK;
}

/** @brief Write mono input with a length longer than the prepared window prefix. */
static bool write_wav(const char* root, const float* samples, size_t size, int32_t rate) {
  WavBytes bytes = {0};
  const datamunge_status status = datamunge_nn_encode_wav(samples, DATAMUNGE_NN_FLOAT32, (int64_t)size, 1,
      rate, DATAMUNGE_NN_WAV_FLOAT32, allocate_wav, &bytes);
  const bool wrote = status == DATAMUNGE_OK && preparation_write(root, "sample.wav", bytes.data, bytes.size);
  datamunge_free(bytes.data);
  return wrote;
}

int main(void) {
  char root[128], path[256];
  datamunge_datasets_Staging* stage = preparation_test_directory(root);
  if (!stage) return check_finish();
  const char rows[] = "test 72 7 sample.wav\nfit 40 5 sample.wav\nvalidation 50 6 sample.wav\n"
                      "test 70 7 sample.wav\ntest 71 7 sample.wav\ntest 74 8 sample.wav\n";
  CHECK(preparation_write(root, "source_files.tsv", rows, sizeof rows - 1));
  float samples[1040];
  for (size_t i = 0; i < 1040; ++i) samples[i] = ((float)((int)(i % 32) - 16)) / 16.0f;
  CHECK(write_wav(root, samples, 1040, 8000));
  CHECK_OK(datamunge_datasets_prepare_audio(root));
  snprintf(path, sizeof path, "%s/wavenet_stack.npz", root);
  PreparedArchive archive = {0};
  CHECK_OK(preparation_read(path, &archive));
  CHECK(archive.count == 17);
  if (archive.count == 17) {
    const PreparedMember* m = archive.members;
    CHECK_STR(m[0].name, "fit_input");
    CHECK(m[0].rank == 2 && m[0].shape[0] == 4 && m[0].shape[1] == 256 && m[0].dtype == DATAMUNGE_NN_INT32);
    CHECK_STR(m[1].name, "fit_target");
    CHECK_STR(m[4].name, "fit_start");
    CHECK(((const int32_t*)m[4].bytes)[3] == 768);
    const int32_t* source = (const int32_t*)m[2].bytes;
    const int32_t* speaker = (const int32_t*)m[3].bytes;
    CHECK(source[0] == 40 && source[3] == 40 && speaker[0] == 5 && speaker[3] == 5);
    int32_t codes[1025];
    CHECK_OK(datamunge_nn_mu_law_encode(samples, 1025, DATAMUNGE_NN_FLOAT32, 256, codes));
    CHECK(memcmp(m[0].bytes, codes, 1024 * sizeof *codes) == 0);
    CHECK(memcmp(m[1].bytes, codes + 1, 1024 * sizeof *codes) == 0);
    CHECK_STR(m[5].name, "validation_input");
    CHECK_STR(m[10].name, "test_input");
    CHECK(m[10].shape[0] == 16);
    const int32_t* test_ids = (const int32_t*)m[12].bytes;
    CHECK(test_ids[0] == 72 && test_ids[4] == 70 && test_ids[8] == 71 && test_ids[12] == 74);
    CHECK_STR(m[15].name, "prompts");
    CHECK(m[15].rank == 2 && m[15].shape[0] == 3 && m[15].shape[1] == 384);
    for (size_t row = 0; row < 3; ++row)
      CHECK(memcmp(m[15].bytes + row * 384 * sizeof *codes, codes, 384 * sizeof *codes) == 0);
    const int32_t* prompts = (const int32_t*)m[16].bytes;
    CHECK_STR(m[16].name, "prompt_source_ids");
    CHECK(prompts[0] == 72 && prompts[1] == 70 && prompts[2] == 71);
  }
  preparation_read_free(&archive);
  char before[65];
  CHECK_OK(datamunge_datasets_file_digest(path, datamunge_text_of("sha256"), before));
  CHECK(write_wav(root, samples, 1040, 16000));
  CHECK_STATUS(datamunge_datasets_prepare_audio(root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "original8kHz mono audio of at least1025samples required");
  preparation_unchanged(path, before);
  CHECK(write_wav(root, samples, 1024, 8000));
  CHECK_STATUS(datamunge_datasets_prepare_audio(root), DATAMUNGE_INVALID_ARGUMENT);
  preparation_unchanged(path, before);
  datamunge_datasets_Staging_free(stage);
  return check_finish();
}
