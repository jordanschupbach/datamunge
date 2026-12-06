/** @file audio_test.c
 *  @brief Packed audio windows and coefficients, WAV formats and bounded chunk parsing. */
#include <datamunge/nn/audio.h>

#include "../check.h"

/** @brief Fixed storage for callbacks, with length and decoded geometry. */
typedef struct Output {
  uint8_t bytes[256];
  size_t  nbytes;
  float   signal[64];
  int64_t frames, channels;
  int32_t rate;
} Output;

/** @brief Supply storage for a small encoded WAV. */
static datamunge_status bytes_buffer(void* userdata, size_t count, uint8_t** out) {
  Output* storage = userdata;
  if (count > sizeof storage->bytes)
    return DATAMUNGE_LENGTH_ERROR;
  storage->nbytes = count;
  *out            = storage->bytes;
  return DATAMUNGE_OK;
}

/** @brief Supply packed storage for the decoder's final shape. */
static datamunge_status
samples_buffer(void* userdata, int64_t frames, int64_t channels, int32_t rate, float** out) {
  Output* storage = userdata;
  if (channels > 64 || frames > 64 / channels)
    return DATAMUNGE_LENGTH_ERROR;
  storage->frames   = frames;
  storage->channels = channels;
  storage->rate     = rate;
  *out              = storage->signal;
  return DATAMUNGE_OK;
}

/** @brief Exercise both framing policies and their shared index geometry. */
static void test_framing(void) {
  int64_t frames, padded, length, indices[12];
  CHECK_OK(datamunge_nn_audio_frame_layout(5, 4, 2, true, &frames, &padded));
  CHECK(frames == 3 && padded == 8);
  CHECK_OK(datamunge_nn_audio_frame_layout(5, 4, 2, false, &frames, &padded));
  CHECK(frames == 1 && padded == 5);
  CHECK_OK(datamunge_nn_audio_frame_layout(0, 4, 2, true, &frames, &padded));
  CHECK(frames == 0 && padded == 0);
  CHECK_OK(datamunge_nn_audio_overlap_length(3, 4, 2, &length));
  CHECK(length == 8);
  CHECK_OK(datamunge_nn_audio_frame_indices(3, 4, 2, indices));
  CHECK(memcmp(indices, (int64_t[]){0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7}, sizeof indices) == 0);
  CHECK_STATUS(
      datamunge_nn_audio_frame_layout(INT64_MAX, 2, 1, false, &frames, &padded),
      DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_audio_overlap_length(2, 1, INT64_MAX, &length), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_nn_audio_frame_indices(3, 1, INT64_MAX, indices), DATAMUNGE_OVERFLOW);
}

/** @brief Validate independent reference values for the analysis and synthesis coefficients. */
static void test_coefficients(void) {
  double window[4], synth[4], weights[12], basis[9], code_scale, log_base, output_scale;
  CHECK_OK(datamunge_nn_audio_cosine_window(4, true, 0.5, 0.5, window));
  CHECK_NEAR(window[1], 0.5, 1e-15);
  CHECK_NEAR(window[2], 1, 1e-15);
  CHECK_NEAR(window[3], 0.5, 1e-15);
  CHECK_OK(datamunge_nn_inverse_stft_window(window, 4, 2, synth));
  CHECK_NEAR(synth[2], 1, 1e-15);
  CHECK_NEAR(synth[3], 1, 1e-15);
  CHECK_OK(datamunge_nn_inverse_stft_window(window, 4, INT64_MAX, synth));
  CHECK(isnan(synth[0]));
  CHECK_NEAR(synth[1], 2, 1e-15);
  CHECK_OK(datamunge_nn_audio_cosine_window(0, true, 0.54, 0.46, NULL));
  CHECK_OK(datamunge_nn_audio_cosine_window(1, false, 0.54, 0.46, window));
  CHECK(window[0] == 1.0);

  CHECK_NEAR(datamunge_nn_mel_to_hertz(datamunge_nn_hertz_to_mel(440)), 440, 1e-12);
  CHECK_OK(datamunge_nn_linear_to_mel_weights(3, 4, 8000, 0, 4000, weights));
  for (size_t i = 0; i < 3; ++i)
    CHECK(weights[i] == 0);
  CHECK(weights[4] > 0 && weights[8] > 0);
  CHECK_STATUS(
      datamunge_nn_linear_to_mel_weights(3, 4, 8000, 0, 4001, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_audio_dct_basis(3, 2, true, basis));
  double norms[3] = {0};
  for (size_t i = 0; i < 9; ++i)
    norms[i % 3] += basis[i] * basis[i];
  for (size_t i = 0; i < 3; ++i)
    CHECK_NEAR(norms[i], 1.0, 1e-15);
  CHECK_OK(datamunge_nn_audio_dct_basis(3, 3, false, basis));
  CHECK(basis[0] == 1 && basis[1] == 1 && basis[2] == 1);
  CHECK_NEAR(basis[3], sqrt(3), 1e-15);
  CHECK_OK(datamunge_nn_mu_law_decode_scales(256, &code_scale, &log_base, &output_scale));
  CHECK(code_scale == 2.0 / 255.0 && log_base == log1p(255.0) && output_scale == 1.0 / 255.0);
  int32_t codes[5];
  CHECK_OK(datamunge_nn_mu_law_encode(
      (float[]){-INFINITY, -0.5f, -0.0f, 0.5f, INFINITY}, 5, DATAMUNGE_NN_FLOAT32, 256, codes));
  CHECK(memcmp(codes, (int32_t[]){0, 16, 128, 239, 255}, sizeof codes) == 0);
  CHECK_STATUS(
      datamunge_nn_mu_law_encode((double[]){NAN}, 1, DATAMUNGE_NN_FLOAT64, 256, codes),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_mu_law_encode(NULL, 0, DATAMUNGE_NN_FLOAT64, INT64_MAX, NULL),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Check every encoder format, clipping and typed payloads. */
static void test_roundtrips(void) {
  Output      bytes = {0}, decoded = {0};
  const float signal[] = {-2, -0.5f, 0.25f, 1.5f};
  for (int format = DATAMUNGE_NN_WAV_PCM16; format <= DATAMUNGE_NN_WAV_FLOAT32; ++format) {
    CHECK_OK(datamunge_nn_encode_wav(
        signal,
        DATAMUNGE_NN_FLOAT32,
        2,
        2,
        22050,
        (datamunge_nn_WavFormat)format,
        bytes_buffer,
        &bytes));
    CHECK_OK(datamunge_nn_decode_wav(bytes.bytes, bytes.nbytes, -1, -1, samples_buffer, &decoded));
    CHECK(decoded.frames == 2 && decoded.channels == 2 && decoded.rate == 22050);
    CHECK(decoded.signal[0] == (format == DATAMUNGE_NN_WAV_FLOAT32 ? -2.0f : -1.0f));
    CHECK(decoded.signal[1] == -0.5f && decoded.signal[2] == 0.25f);
    CHECK(decoded.signal[3] > 0.99f);
    CHECK_OK(datamunge_nn_decode_wav(bytes.bytes, bytes.nbytes, 1, 3, samples_buffer, &decoded));
    CHECK(
        decoded.frames == 3 && decoded.channels == 1 && decoded.signal[1] == 0.25f &&
        decoded.signal[2] == 0.0f);
    CHECK_STATUS(
        datamunge_nn_decode_wav(bytes.bytes, bytes.nbytes, 3, -1, samples_buffer, &decoded),
        DATAMUNGE_RUNTIME_ERROR);
    CHECK_CONTAINS(datamunge_last_error(), "cannot expand 2 channels to 3");
  }

  const double tiny[] = {-0x1p-16, 0x1p-16, nextafterf(0x1p-16f, 0.0f)};
  CHECK_OK(datamunge_nn_encode_wav(
      tiny, DATAMUNGE_NN_FLOAT64, 3, 1, 8000, DATAMUNGE_NN_WAV_PCM16, bytes_buffer, &bytes));
  CHECK(bytes.nbytes == 50 && memcmp(bytes.bytes + 44, (uint8_t[]){255, 255, 1, 0, 0, 0}, 6) == 0);
  CHECK_OK(datamunge_nn_decode_wav(bytes.bytes, bytes.nbytes, 3, 1, samples_buffer, &decoded));
  CHECK(
      decoded.frames == 1 && decoded.channels == 3 && decoded.signal[0] == -0x1p-15f &&
      decoded.signal[1] == decoded.signal[0] && decoded.signal[2] == decoded.signal[0]);

  CHECK_STATUS(
      datamunge_nn_encode_wav(
          (float[]){NAN},
          DATAMUNGE_NN_FLOAT32,
          1,
          1,
          8000,
          DATAMUNGE_NN_WAV_PCM16,
          bytes_buffer,
          &bytes),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_encode_wav(
          signal,
          DATAMUNGE_NN_FLOAT32,
          INT64_MAX,
          1,
          8000,
          DATAMUNGE_NN_WAV_PCM16,
          bytes_buffer,
          &bytes),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_encode_wav(
          NULL, DATAMUNGE_NN_FLOAT32, 0, 32768, 8000, DATAMUNGE_NN_WAV_PCM16, bytes_buffer, &bytes),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_encode_wav(
      NULL, DATAMUNGE_NN_FLOAT32, 0, 1, 8000, DATAMUNGE_NN_WAV_PCM8, bytes_buffer, &bytes));
  CHECK_OK(datamunge_nn_decode_wav(bytes.bytes, bytes.nbytes, 2, 5, samples_buffer, &decoded));
  CHECK(decoded.frames == 5 && decoded.channels == 2 && decoded.signal[9] == 0.0f);

  const uint32_t signaling = UINT32_C(0x7fa12345);
  float sample;
  memcpy(&sample, &signaling, sizeof sample);
  CHECK_OK(datamunge_nn_encode_wav(
      &sample, DATAMUNGE_NN_FLOAT32, 1, 1, 8000, DATAMUNGE_NN_WAV_FLOAT32, bytes_buffer, &bytes));
  CHECK(memcmp(bytes.bytes + 44, (uint8_t[]){0x45, 0x23, 0xe1, 0x7f}, 4) == 0);

  const float pcm24_values[] = {-1.0f, -0x1p-23f, 0.0f, 0x1p-23f, 0.5f,
                                0x1.fffffcp-1f, -0.25f, 0.625f, -0.75f, 0.375f};
  CHECK_OK(datamunge_nn_encode_wav(
      pcm24_values, DATAMUNGE_NN_FLOAT32, 5, 2, 8000, DATAMUNGE_NN_WAV_PCM24, bytes_buffer, &bytes));
  CHECK_OK(datamunge_nn_decode_wav(bytes.bytes, bytes.nbytes, 2, 5, samples_buffer, &decoded));
  CHECK(memcmp(pcm24_values, decoded.signal, sizeof pcm24_values) == 0);
}

/** @brief Test extended Float64, a padded unknown chunk and an oversized streaming data
 * declaration. */
static void test_chunks(void) {
  const uint8_t wav[]   = {'R', 'I', 'F', 'F', 0,  0,   0, 0,   'W', 'A', 'V', 'E', 'J', 'U', 'N',
                           'K', 1,   0,   0,   0,  7,   0, 'f', 'm', 't', ' ', 40,  0,   0,   0,
                           254, 255, 1,   0,   64, 31,  0, 0,   0,   250, 0,   0,   8,   0,   64,
                           0,   22,  0,   64,  0,  0,   0, 0,   0,   3,   0,   0,   0,   0,   0,
                           16,  0,   128, 0,   0,  170, 0, 56,  155, 113, 'd', 'a', 't', 'a', 255,
                           255, 255, 255, 0,   0,  0,   0, 0,   0,   224, 191, 7,   8,   9};
  Output        decoded = {0};
  CHECK_OK(datamunge_nn_decode_wav(wav, sizeof wav, -1, -1, samples_buffer, &decoded));
  CHECK(
      decoded.frames == 1 && decoded.channels == 1 && decoded.rate == 8000 &&
      decoded.signal[0] == -0.5f);
  for (size_t cut = 0; cut < 78; ++cut) {
    const datamunge_status status =
        datamunge_nn_decode_wav(wav, cut, -1, -1, samples_buffer, &decoded);
    CHECK(status == DATAMUNGE_RUNTIME_ERROR);
  }
  uint8_t changed[sizeof wav];
  memcpy(changed, wav, sizeof wav);
  memset(changed + 16, 255, 4);
  CHECK_STATUS(
      datamunge_nn_decode_wav(changed, sizeof changed, -1, -1, samples_buffer, &decoded),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "chunk exceeds file size");
  CHECK_STATUS(
      datamunge_nn_decode_wav(wav, sizeof wav, INT64_MAX, INT64_MAX, samples_buffer, &decoded),
      DATAMUNGE_OVERFLOW);
}

int main(void) {
  test_framing();
  test_coefficients();
  test_roundtrips();
  test_chunks();
  return check_finish();
}
