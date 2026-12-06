/** @file audio.h
 *  @brief Host audio analysis kernels and RIFF/WAVE PCM and floating-point I/O.
 *  C++: audio.hpp composes these kernels and differentiable tensor operations.
 *
 *  @par References
 *  - IBM and Microsoft (1991), Multimedia Programming Interface and Data Specifications 1.0,
 *    https://www.robotplanet.dk/audio/wav_meta_data/riff_mci.pdf
 *  - TensorFlow signal-processing conventions, including HTK mel scale and type II and III DCT,
 *    https://www.tensorflow.org/api_docs/python/tf/signal */
#ifndef DATAMUNGE_NN_AUDIO_H
#define DATAMUNGE_NN_AUDIO_H

#include <datamunge/nn/binary.h>
#include <datamunge/nn/dtype.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Compute the number of frames and padded input extent.
 *  @param samples Nonnegative input length.
 *  @param length Positive number of samples per frame.
 *  @param step Positive distance between frame starts.
 *  @param pad_end Whether to include frames that start inside the input and extend past it.
 *  @param frames Receives the frame count.
 *  @param padded Receives the input length including any required end padding.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t frames, padded;
 *  datamunge_nn_audio_frame_layout(5, 4, 2, true, &frames, &padded); // 3, 8
 *  @endcode
 *  @see datamunge_nn_audio_frame_indices() */
DATAMUNGE_C_API datamunge_status datamunge_nn_audio_frame_layout(
    int64_t  samples,
    int64_t  length,
    int64_t  step,
    bool     pad_end,
    int64_t* frames,
    int64_t* padded);

/** @brief Compute the extent of frames superposed at a regular step.
 *  @param frames Nonnegative frame count.
 *  @param length Nonnegative frame length.
 *  @param step Positive distance between frame starts.
 *  @param out Receives the number of output samples, or zero for zero frames.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t samples;
 *  datamunge_nn_audio_overlap_length(3, 4, 2, &samples); // 8
 *  @endcode
 *  @see datamunge_nn_audio_frame_layout() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_audio_overlap_length(int64_t frames, int64_t length, int64_t step, int64_t* out);

/** @brief Write packed gather or overlap-add indices for a set of frames.
 *  @param frames Nonnegative frame count.
 *  @param length Nonnegative frame length.
 *  @param step Positive distance between frame starts.
 *  @param out Writable array of frames times length indices, possibly null when empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t indices[4];
 *  datamunge_nn_audio_frame_indices(2, 2, 1, indices); // {0, 1, 1, 2}
 *  @endcode
 *  @see datamunge_nn_audio_overlap_length() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_audio_frame_indices(int64_t frames, int64_t length, int64_t step, int64_t* out);

/** @brief Fill a Hann, Hamming or other two-term cosine window.
 *  The formula is a - b cos(2 pi i / N), where N is length for periodic windows
 *  and length - 1 otherwise. A one-sample window equals one.
 *  @param length Nonnegative number of samples.
 *  @param periodic Use a periodic window.
 *  @param a Constant term.
 *  @param b Coefficient subtracted times the cosine.
 *  @param out Writable array of length double values. May be null when length is zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double hann[4];
 *  datamunge_nn_audio_cosine_window(4, true, 0.5, 0.5, hann);
 *  @endcode
 *  @see datamunge_nn_inverse_stft_window() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_audio_cosine_window(int64_t length, bool periodic, double a, double b, double* out);

/** @brief Compute the synthesis window for overlap-add inverse STFT.
 *  A sample is divided by the sum of squares of forward samples with the same
 *  index modulo step. A zero denominator is evaluated with IEEE division.
 *  @param window Borrowed forward window, disjoint from out.
 *  @param length Positive window length.
 *  @param step Positive distance between frame starts.
 *  @param out Writable array of length doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  double forward[] = {1, 1}, inverse[2];
 *  datamunge_nn_inverse_stft_window(forward, 2, 1, inverse); // {0.5, 0.5}
 *  @endcode
 *  @see datamunge_nn_audio_cosine_window() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_inverse_stft_window(const double* window, int64_t length, int64_t step, double* out);

/** @brief Map a frequency in hertz to the HTK mel scale using 1127 log(1 + hertz/700).
 *  @param hertz Frequency in hertz.
 *  @return Mel value, with IEEE results outside the logarithm domain.
 *  @par Example
 *  @code{.c}
 *  double mel = datamunge_nn_hertz_to_mel(700);
 *  @endcode
 *  @see datamunge_nn_mel_to_hertz() */
DATAMUNGE_C_API double datamunge_nn_hertz_to_mel(double hertz);

/** @brief Invert the HTK mel frequency mapping.
 *  @param mel Frequency on the HTK mel scale.
 *  @return Frequency in hertz.
 *  @par Example
 *  @code{.c}
 *  double hertz = datamunge_nn_mel_to_hertz(0); // 0
 *  @endcode
 *  @see datamunge_nn_hertz_to_mel() */
DATAMUNGE_C_API double datamunge_nn_mel_to_hertz(double mel);

/** @brief Write row-major triangular mel filter weights with a zero DC row.
 *  @param mels Positive number of filters.
 *  @param bins Positive number of spectrogram bins from zero through Nyquist.
 *  @param sample_rate Positive number of samples per second.
 *  @param lower_hertz Nonnegative lower edge of the filter bank.
 *  @param upper_hertz Upper edge, above lower_hertz and at or below Nyquist.
 *  @param out Writable array of bins times mels doubles, or null to validate parameters only.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  double weights[12];
 *  datamunge_nn_linear_to_mel_weights(3, 4, 8000, 125, 3800, weights);
 *  @endcode
 *  @see datamunge_nn_hertz_to_mel() */
DATAMUNGE_C_API datamunge_status datamunge_nn_linear_to_mel_weights(
    int64_t mels,
    int64_t bins,
    double  sample_rate,
    double  lower_hertz,
    double  upper_hertz,
    double* out);

/** @brief Write the row-major basis for multiplying a row vector by a type II or III DCT.
 *  @param length Positive input and output length.
 *  @param type DCT type, 2 or 3.
 *  @param ortho Use an orthonormal basis.
 *  @param out Writable array of length squared doubles.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double basis[4];
 *  datamunge_nn_audio_dct_basis(2, 2, true, basis);
 *  @endcode */
DATAMUNGE_C_API datamunge_status
datamunge_nn_audio_dct_basis(int64_t length, int type, bool ortho, double* out);

/** @brief Calculate coefficients of the differentiable mu-law inverse.
 *  For each code, evaluate y = code * code_scale - 1 and
 *  sign(y) * expm1(abs(y) * log_base) * output_scale.
 *  @param channels Number of quantization levels, at least two.
 *  @param code_scale Receives 2 / (channels - 1).
 *  @param log_base Receives log(channels).
 *  @param output_scale Receives 1 / (channels - 1).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double code_scale, log_base, output_scale;
 *  datamunge_nn_mu_law_decode_scales(256, &code_scale, &log_base, &output_scale);
 *  @endcode
 *  @see datamunge_nn_mu_law_encode() */
DATAMUNGE_C_API datamunge_status datamunge_nn_mu_law_decode_scales(
    int64_t channels,
    double* code_scale,
    double* log_base,
    double* output_scale);

/** @brief Quantize packed samples to mu-law int32 codes, clamping signals to [-1,1].
 *  @param input Packed CPU samples, disjoint from output. Can be null when count is zero.
 *  @param count Number of samples.
 *  @param dtype Sample dtype.
 *  @param channels Quantization levels, from 2 through INT32_MAX + 1.
 *  @param out Writable array of count codes. On error it may contain a prefix of the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for bad buffers, dtype, levels or NaN, or
 * DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  float samples[] = {-1, 0, 1};
 *  int32_t codes[3];
 *  datamunge_nn_mu_law_encode(samples, 3, DATAMUNGE_NN_FLOAT32, 256, codes); // {0, 128, 255}
 *  @endcode
 *  @see datamunge_nn_mu_law_decode_scales() */
DATAMUNGE_C_API datamunge_status datamunge_nn_mu_law_encode(
    const void*        input,
    size_t             count,
    datamunge_nn_DType dtype,
    int64_t            channels,
    int32_t*           out);

/** @brief Sample formats accepted by the RIFF/WAVE encoder.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_WavFormat format = DATAMUNGE_NN_WAV_PCM16;
 *  @endcode
 *  @see datamunge_nn_encode_wav() */
typedef enum datamunge_nn_WavFormat {
  DATAMUNGE_NN_WAV_PCM16,  /**< Signed 16-bit little-endian PCM. */
  DATAMUNGE_NN_WAV_PCM24,  /**< Signed 24-bit little-endian PCM. */
  DATAMUNGE_NN_WAV_PCM32,  /**< Signed 32-bit little-endian PCM. */
  DATAMUNGE_NN_WAV_PCM8,   /**< Unsigned 8-bit PCM offset by 128. */
  DATAMUNGE_NN_WAV_FLOAT32 /**< IEEE binary32, little-endian. */
} datamunge_nn_WavFormat;

/** @brief Provide writable packed float storage for a WAV decoding result.
 *  @param userdata Caller state.
 *  @param frames Number of rows.
 *  @param channels Number of interleaved channels.
 *  @param sample_rate Sampling rate in hertz.
 *  @param out Receives the destination, which may be null for zero frames.
 *  @return DATAMUNGE_OK or a caller error. */
typedef datamunge_status (*datamunge_nn_WavBuffer)(
    void*   userdata,
    int64_t frames,
    int64_t channels,
    int32_t sample_rate,
    float** out);

/** @brief Decode RIFF/WAVE PCM 8/16/24/32 or IEEE float 32/64 to interleaved float32 samples.
 *  Accepts WAVE_FORMAT_EXTENSIBLE and truncated data chunks through the last complete frame.
 *  @param bytes Borrowed byte buffer, disjoint from the output.
 *  @param size Number of input bytes.
 *  @param desired_channels Positive count to keep the first channels or duplicate mono. Otherwise
 * keep all.
 *  @param desired_samples Positive count to crop or zero-pad the frames. Otherwise keep all.
 *  @param buffer Callback that supplies storage for the resolved dimensions.
 *  @param userdata State passed to buffer.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for invalid WAV data, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_INVALID_ARGUMENT or a callback error.
 *  @par Example
 *  @code{.c}
 *  // With a RIFF buffer and a datamunge_nn_WavBuffer allocate_audio:
 *  datamunge_nn_decode_wav(bytes, size, 1, -1, allocate_audio, context);
 *  @endcode
 *  @see datamunge_nn_encode_wav() */
DATAMUNGE_C_API datamunge_status datamunge_nn_decode_wav(
    const uint8_t*         bytes,
    size_t                 size,
    int64_t                desired_channels,
    int64_t                desired_samples,
    datamunge_nn_WavBuffer buffer,
    void*                  userdata);

/** @brief Encode packed CPU samples into a RIFF/WAVE buffer.
 *  Samples are converted to float32 first. PCM rounds to the nearest code
 *  with ties away from zero, saturates infinities and rejects NaN samples.
 *  On a PCM NaN, the byte buffer may contain a header and the encoded prefix.
 *  @param samples Packed frames with interleaved channels. May be null for zero frames.
 *  @param dtype Input sample dtype.
 *  @param frames Nonnegative number of input frames.
 *  @param channels Positive number of input channels.
 *  @param sample_rate Positive sampling rate in hertz.
 *  @param format Target sample format.
 *  @param buffer Callback providing disjoint writable storage for the encoded bytes.
 *  @param userdata State passed to buffer.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or a callback error.
 *  @par Example
 *  @code{.c}
 *  // With a datamunge_nn_BinaryBuffer allocate_bytes and its context:
 *  float signal[] = {-0.5f, 0.5f};
 *  datamunge_nn_encode_wav(signal, DATAMUNGE_NN_FLOAT32, 2, 1, 8000,
 *                          DATAMUNGE_NN_WAV_PCM16, allocate_bytes, context);
 *  @endcode
 *  @see datamunge_nn_decode_wav() */
DATAMUNGE_C_API datamunge_status datamunge_nn_encode_wav(
    const void*               samples,
    datamunge_nn_DType        dtype,
    int64_t                   frames,
    int64_t                   channels,
    int32_t                   sample_rate,
    datamunge_nn_WavFormat    format,
    datamunge_nn_BinaryBuffer buffer,
    void*                     userdata);

DATAMUNGE_C_END
#endif
