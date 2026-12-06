/** @file audio.c
 *  @brief Audio analysis coefficients, framing indices and RIFF/WAVE conversion. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/audio.h>
#include <inttypes.h>
#include <math.h>
#include <string.h>

#include "dtype_impl.h"

/* TinyCC uses the equivalent scalar conversion path. */
#if !defined(__TINYC__) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#define DATAMUNGE_AUDIO_SSE2 1
#endif

/** @brief Circle constant for the cosine window and DCT. */
static const double audio_pi = 3.14159265358979323846;

/** @brief Check a rectangular extent before indexing or allocating a packed buffer. */
static bool extent_fits(int64_t rows, int64_t columns, size_t width) {
  return columns == 0 ||
         (rows <= INT64_MAX / columns && (uint64_t)rows <= SIZE_MAX / width / (uint64_t)columns);
}

datamunge_status
datamunge_nn_audio_overlap_length(int64_t frames, int64_t length, int64_t step, int64_t* out) {
  if (frames < 0 || length < 0 || step < 1 || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "overlap_and_add: invalid extent");
  if (frames > 0 && frames - 1 > (INT64_MAX - length) / step)
    return datamunge_error(DATAMUNGE_OVERFLOW, "overlap_and_add: output extent overflow");
  *out = frames > 0 ? (frames - 1) * step + length : 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_audio_frame_layout(
    int64_t  samples,
    int64_t  length,
    int64_t  step,
    bool     pad_end,
    int64_t* frames,
    int64_t* padded) {
  if (length < 1 || step < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "frame: frame_length and frame_step must be >= 1");
  if (samples < 0 || !frames || !padded)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "frame: invalid extent");
  const int64_t count = pad_end            ? samples / step + (samples % step != 0)
                        : samples < length ? 0
                                           : 1 + (samples - length) / step;
  if (!extent_fits(count, length, sizeof(int64_t)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "frame: index extent overflow");
  int64_t required = samples;
  if (pad_end && count > 0) {
    const int64_t start = (count - 1) * step; /* The last start is inside the input. */
    if (length > INT64_MAX - start)
      return datamunge_error(DATAMUNGE_OVERFLOW, "frame: padding extent overflow");
    if (start + length > required)
      required = start + length;
  }
  *frames = count;
  *padded = required;
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_audio_frame_indices(int64_t frames, int64_t length, int64_t step, int64_t* out) {
  if (frames < 0 || length < 0 || step < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "frame: invalid index geometry");
  if (frames == 0 || length == 0)
    return DATAMUNGE_OK;
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "frame: missing index buffer");
  if (!extent_fits(frames, length, sizeof *out) || frames - 1 > (INT64_MAX - (length - 1)) / step)
    return datamunge_error(DATAMUNGE_OVERFLOW, "frame: index extent overflow");
  for (int64_t row = 0; row < frames; ++row) {
    const int64_t first = row * step;
    for (int64_t j = 0; j < length; ++j)
      out[row * length + j] = first + j;
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_audio_cosine_window(int64_t length, bool periodic, double a, double b, double* out) {
  if (length < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "window: length must be >= 0");
  if ((uint64_t)length > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "window: extent overflow");
  if (length == 0)
    return DATAMUNGE_OK;
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "window: missing output buffer");
  if (length == 1) {
    out[0] = 1.0;
  } else {
    const double denom = (double)(periodic ? length : length - 1);
    for (int64_t j = 0; j < length; ++j)
      out[j] = a - b * cos(2.0 * audio_pi * (double)j / denom);
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_inverse_stft_window(const double* window, int64_t length, int64_t step, double* out) {
  if (length < 1 || step < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse_stft_window: bad lengths");
  if (!window || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse_stft_window: missing window");
  if ((uint64_t)length > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "inverse_stft_window: extent overflow");
  const int64_t phases = step < length ? step : length;
  double*       powers = datamunge_calloc((size_t)phases, sizeof *powers);
  if (!powers)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "inverse_stft_window: workspace allocation");
  int64_t phase = 0;
  for (int64_t j = 0; j < length; ++j) {
    powers[phase] += window[j] * window[j];
    if (++phase == phases)
      phase = 0;
  }
  phase = 0;
  for (int64_t j = 0; j < length; ++j) {
    out[j] = window[j] / powers[phase];
    if (++phase == phases)
      phase = 0;
  }
  datamunge_free(powers);
  return DATAMUNGE_OK;
}

double datamunge_nn_hertz_to_mel(double hertz) {
  return 1127.0 * log1p(hertz / 700.0);
}
double datamunge_nn_mel_to_hertz(double mel) {
  return 700.0 * expm1(mel / 1127.0);
}

datamunge_status datamunge_nn_linear_to_mel_weights(
    int64_t mels,
    int64_t bins,
    double  sample_rate,
    double  lower_hertz,
    double  upper_hertz,
    double* out) {
  if (mels < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "linear_to_mel_weight_matrix: num_mel_bins must be positive");
  if (bins < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "linear_to_mel_weight_matrix: num_spectrogram_bins must be positive");
  if (!(sample_rate > 0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "linear_to_mel_weight_matrix: sample_rate must be positive");
  if (!(lower_hertz >= 0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "linear_to_mel_weight_matrix: lower_edge_hertz must be >= 0");
  if (!(lower_hertz < upper_hertz))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "linear_to_mel_weight_matrix: lower_edge_hertz must be < upper_edge_hertz");
  const double nyquist = sample_rate / 2.0;
  if (upper_hertz > nyquist)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "linear_to_mel_weight_matrix: upper_edge_hertz must not exceed the Nyquist frequency");
  if (mels > INT64_MAX - 2 || (uint64_t)(mels + 2) > SIZE_MAX / sizeof(double) ||
      !extent_fits(bins, mels, sizeof *out))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "linear_to_mel_weight_matrix: weight extent overflow");
  if (!out)
    return DATAMUNGE_OK;

  double* band = datamunge_alloc((size_t)(mels + 2) * sizeof *band);
  if (!band)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "linear_to_mel_weight_matrix: edge allocation");
  const double lo = datamunge_nn_hertz_to_mel(lower_hertz),
               hi = datamunge_nn_hertz_to_mel(upper_hertz);
  for (int64_t i = 0; i < mels + 2; ++i)
    band[i] = lo + (hi - lo) * (double)i / (double)(mels + 1);
  memset(out, 0, (size_t)mels * sizeof *out); /* DC is excluded. */
  for (int64_t bin = 1; bin < bins; ++bin) {
    const double hz  = nyquist * (double)bin / (double)(bins - 1);
    const double mel = datamunge_nn_hertz_to_mel(hz);
    for (int64_t m = 0; m < mels; ++m) {
      const double lower  = (mel - band[m]) / (band[m + 1] - band[m]);
      const double upper  = (band[m + 2] - mel) / (band[m + 2] - band[m + 1]);
      const double weight = upper < lower ? upper : lower;
      out[bin * mels + m] = weight > 0.0 ? weight : 0.0;
    }
  }
  datamunge_free(band);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_audio_dct_basis(int64_t n, int type, bool ortho, double* out) {
  if (type != 2 && type != 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dct: only types 2 and 3 are supported");
  if (n < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dct: empty last axis");
  if (!extent_fits(n, n, sizeof *out))
    return datamunge_error(DATAMUNGE_OVERFLOW, "dct: basis extent overflow");
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dct: missing basis buffer");

  const double denom = (double)(2 * n);
  if (type == 2) {
    const double dc    = ortho ? 0.5 / sqrt((double)n) : 1.0;
    const double scale = ortho ? 0.5 * sqrt(2.0 / (double)n) : 1.0;
    for (int64_t i = 0; i < n; ++i) {
      const double position = (double)(2 * i + 1);
      out[i * n]            = 2.0 * dc;
      for (int64_t k = 1; k < n; ++k)
        out[i * n + k] = (2.0 * cos(audio_pi * (double)k * position / denom)) * scale;
    }
  } else {
    const double dc    = ortho ? 1.0 / sqrt((double)n) : 1.0;
    const double scale = ortho ? sqrt(2.0 / (double)n) : 2.0;
    for (int64_t k = 0; k < n; ++k)
      out[k] = dc;
    for (int64_t i = 1; i < n; ++i) {
      const double frequency = audio_pi * (double)i;
      for (int64_t k = 0; k < n; ++k)
        out[i * n + k] = cos(frequency * (double)(2 * k + 1) / denom) * scale;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_mu_law_decode_scales(
    int64_t channels,
    double* code_scale,
    double* log_base,
    double* output_scale) {
  if (channels < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "mu_law_decode: quantization_channels must be >= 2");
  if (!code_scale || !log_base || !output_scale)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mu_law_decode: missing scales");
  const double mu = (double)(channels - 1);
  *code_scale     = 2.0 / mu;
  *log_base       = log1p(mu);
  *output_scale   = 1.0 / mu;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_mu_law_encode(
    const void*        input,
    size_t             count,
    datamunge_nn_DType dtype,
    int64_t            channels,
    int32_t*           out) {
  if (channels < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "mu_law_encode: quantization_channels must be >= 2");
  if (channels > (int64_t)INT32_MAX + 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "mu_law_encode: quantization_channels exceed int32 code range");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width || (count && (!input || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mu_law_encode: invalid dtype or buffers");
  if (count > SIZE_MAX / width || count > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "mu_law_encode: sample extent overflow");
  const double   mu = (double)(channels - 1), scale = 1.0 / log1p(mu);
  const uint8_t* samples = input;
  for (size_t i = 0; i < count; ++i) {
    const double x = datamunge_nn_dtype_read_f64_inline(samples + i * width, dtype);
    if (isnan(x))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mu_law_encode: NaN sample");
    const double value = x < -1.0 ? -1.0 : x > 1.0 ? 1.0 : x;
    const double y     = copysign(log1p(mu * fabs(value)) * scale, value);
    const double code  = floor((y + 1.0) * mu / 2.0 + 0.5);
    out[i]             = (int32_t)(code < 0.0 ? 0.0 : code > mu ? mu : code);
  }
  return DATAMUNGE_OK;
}

/** @brief Read an unsigned 16-bit little-endian RIFF field. */
static inline uint16_t get16(const uint8_t* p) {
  return (uint16_t)(p[0] | (uint16_t)p[1] << 8);
}

/** @brief Read an unsigned 32-bit little-endian RIFF field. */
static inline uint32_t get32(const uint8_t* p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/** @brief Map an unsigned bit pattern to a signed PCM32 code. */
static inline int32_t signed32(uint32_t x) {
  return x <= INT32_MAX ? (int32_t)x : -1 - (int32_t)(UINT32_MAX - x);
}

/** @brief Write a little-endian field of two, three or four bytes. */
static inline void put_le(uint8_t* out, uint32_t value, size_t width) {
  for (size_t i = 0; i < width; ++i)
    out[i] = (uint8_t)(value >> (8 * i));
}

/** @brief Parsed RIFF/WAVE audio payload and on-disk format. */
typedef struct WavSource {
  const uint8_t* data;
  int64_t        frames;
  int            channels;
  int32_t        rate;
  int            bits;
  bool           pcm;
} WavSource;

/** @brief Standard C++-compatible WAV parsing diagnostic. */
static datamunge_status wav_error(const char* message) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "WAV decode failed: %s", message);
}

/** @brief Validate chunk extents and parse a payload, allowing incomplete trailing frames. */
static datamunge_status wav_source(const uint8_t* bytes, size_t size, WavSource* out) {
  if (size < 12)
    return wav_error("data too short for a RIFF header");
  if (memcmp(bytes, "RIFF", 4) != 0 || memcmp(bytes + 8, "WAVE", 4) != 0)
    return wav_error("not a RIFF/WAVE file");

  int            format = -1, channels = 0, bits = 0;
  uint32_t       rate = 0, align = 0;
  const uint8_t* data      = NULL;
  size_t         data_size = 0;
  size_t         pos       = 12;
  while (size - pos >= 8) {
    const uint8_t* header = bytes + pos;
    const uint32_t chunk  = get32(header + 4);
    const uint8_t* body   = header + 8;
    pos += 8;
    const size_t available = size - pos;
    if (memcmp(header, "fmt ", 4) == 0) {
      if (chunk < 16 || chunk > available)
        return wav_error("bad fmt chunk");
      format   = get16(body);
      channels = get16(body + 2);
      rate     = get32(body + 4);
      align    = get16(body + 12);
      bits     = get16(body + 14);
      if (format == 0xFFFE) {
        if (chunk < 40)
          return wav_error("bad WAVE_FORMAT_EXTENSIBLE chunk");
        format = get16(body + 24);
      }
    } else if (memcmp(header, "data", 4) == 0) {
      data      = body;
      data_size = chunk < available ? chunk : available;
      break;
    }
    if (chunk > available)
      return wav_error("chunk exceeds file size");
    pos += chunk;
    if ((chunk & 1) && pos < size)
      ++pos;
  }
  if (format < 0)
    return wav_error("missing fmt chunk");
  if (!data)
    return wav_error("missing data chunk");
  if (channels < 1)
    return wav_error("no channels");
  if (rate == 0)
    return wav_error("zero sample rate");
  const bool pcm = format == 1;
  if (!(pcm && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) &&
      !(format == 3 && (bits == 32 || bits == 64)))
    return datamunge_error(
        DATAMUNGE_RUNTIME_ERROR,
        "WAV decode failed: unsupported format %d with %d bits",
        format,
        bits);
  if (align != (uint32_t)((bits / 8) * channels))
    return wav_error("inconsistent block alignment");
  *out = (WavSource){data, (int64_t)(data_size / align), channels, signed32(rate), bits, pcm};
  return DATAMUNGE_OK;
}

/** @brief Decode one unsigned PCM8 value to the common float32 range. */
static inline float pcm8(const uint8_t* p) {
  return (float)((int)p[0] - 128) / 128.0f;
}

/** @brief Decode one signed PCM16 value. */
static inline float pcm16(const uint8_t* p) {
  const int code = get16(p);
  return (float)(code < 32768 ? code : code - 65536) * (1.0f / 32768.0f);
}

/** @brief Decode one signed PCM24 value with explicit sign extension. */
static inline float pcm24(const uint8_t* p) {
  const uint32_t code = (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16;
  // The signed 24-bit code and its scaled value are both exact Float32 numbers.
  return (float)((int32_t)(code ^ UINT32_C(0x800000)) - INT32_C(0x800000)) * 0x1p-23f;
}

/** @brief Decode a contiguous PCM24 payload four samples at a time on SSE2. */
static void pcm24_packed(const uint8_t* data, int64_t count, float* out) {
  int64_t i = 0;
#if defined(DATAMUNGE_AUDIO_SSE2)
  const __m128 scale = _mm_set1_ps(0x1p-23f);
  const __m128i lane0 = _mm_set_epi32(0, 0, 0, -1);
  const __m128i lane1 = _mm_set_epi32(0, 0, -1, 0);
  const __m128i lane2 = _mm_set_epi32(0, -1, 0, 0);
  const __m128i lane3 = _mm_set_epi32(-1, 0, 0, 0);
  // The unaligned read only runs with 16 accessible bytes. The scalar tail handles the final samples.
  for (; count - i >= 6; i += 4) {
    const __m128i packed = _mm_loadu_si128((const __m128i*)(data + (size_t)i * 3));
    const __m128i a = _mm_and_si128(_mm_slli_epi32(packed, 8), lane0);
    const __m128i b = _mm_and_si128(_mm_slli_si128(packed, 2), lane1);
    const __m128i c = _mm_and_si128(_mm_slli_si128(packed, 3), lane2);
    const __m128i d = _mm_and_si128(_mm_slli_si128(packed, 4), lane3);
    const __m128i values = _mm_srai_epi32(_mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d)), 8);
    _mm_storeu_ps(out + i, _mm_mul_ps(_mm_cvtepi32_ps(values), scale));
  }
#endif
  for (; i < count; ++i)
    out[i] = pcm24(data + (size_t)i * 3);
}

/** @brief Decode one signed PCM32 value. */
static inline float pcm32(const uint8_t* p) {
  return (float)((double)signed32(get32(p)) / 2147483648.0);
}

/** @brief Load one float32 from its little-endian bit representation. */
static inline float wave_f32(const uint8_t* p) {
  const uint32_t bits = get32(p);
  float          value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

/** @brief Load one float64 sample and narrow it to float32. */
static inline float wave_f64(const uint8_t* p) {
  const uint64_t bits = (uint64_t)get32(p) | (uint64_t)get32(p + 4) << 32;
  double         value;
  memcpy(&value, &bits, sizeof value);
  return (float)value;
}

/** @brief Decode a contiguous payload, duplicate mono, or read a prefix of each multichannel frame.
 */
#define DECODE_WAVE(decode, width)                                                          \
  do {                                                                                      \
    if (channels == source.channels) {                                                      \
      const int64_t elements = rows * channels;                                             \
      for (int64_t i = 0; i < elements; ++i)                                                \
        output[i] = decode(source.data + (size_t)i * (width));                              \
    } else if (source.channels == 1) {                                                      \
      for (int64_t i = 0; i < rows; ++i) {                                                  \
        const float sample = decode(source.data + (size_t)i * (width));                     \
        for (int64_t c = 0; c < channels; ++c)                                              \
          output[i * channels + c] = sample;                                                \
      }                                                                                     \
    } else {                                                                                \
      for (int64_t i = 0; i < rows; ++i) {                                                  \
        const uint8_t* frame = source.data + (size_t)i * (size_t)source.channels * (width); \
        for (int64_t c = 0; c < channels; ++c)                                              \
          output[i * channels + c] = decode(frame + c * (width));                           \
      }                                                                                     \
    }                                                                                       \
  } while (0)

datamunge_status datamunge_nn_decode_wav(
    const uint8_t*         bytes,
    size_t                 size,
    int64_t                desired_channels,
    int64_t                desired_samples,
    datamunge_nn_WavBuffer buffer,
    void*                  userdata) {
  if ((size && !bytes) || !buffer)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "WAV decode failed: missing buffer");
  WavSource source = {0};
  DATAMUNGE_TRY(wav_source(bytes, size, &source));
  const int64_t channels = desired_channels > 0 ? desired_channels : source.channels;
  if (channels > source.channels && source.channels != 1)
    return datamunge_error(
        DATAMUNGE_RUNTIME_ERROR,
        "WAV decode failed: cannot expand %d channels to %" PRId64,
        source.channels,
        channels);
  const int64_t frames = desired_samples > 0 ? desired_samples : source.frames;
  if (!extent_fits(frames, channels, sizeof(float)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "WAV decode failed: sample extent overflow");
  float* output = NULL;
  DATAMUNGE_TRY(buffer(userdata, frames, channels, source.rate, &output));
  if (frames == 0)
    return DATAMUNGE_OK;
  if (!output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "WAV decode failed: missing output samples");
  const int64_t rows = frames < source.frames ? frames : source.frames;
  if (source.pcm) {
    switch (source.bits) {
      case 8:
        DECODE_WAVE(pcm8, 1);
        break;
      case 16:
        DECODE_WAVE(pcm16, 2);
        break;
      case 24:
        if (channels == source.channels)
          pcm24_packed(source.data, rows * channels, output);
        else
          DECODE_WAVE(pcm24, 3);
        break;
      default:
        DECODE_WAVE(pcm32, 4);
        break;
    }
  } else if (source.bits == 32) {
    DECODE_WAVE(wave_f32, 4);
  } else {
    DECODE_WAVE(wave_f64, 8);
  }
  if (rows < frames)
    memset(output + rows * channels, 0, (size_t)((frames - rows) * channels) * sizeof *output);
  return DATAMUNGE_OK;
}
#undef DECODE_WAVE

/** @brief Read exactly as the tensor's float materialization reads packed values. */
static inline float read_sample_f32(const uint8_t* input, datamunge_nn_DType dtype) {
  if (dtype == DATAMUNGE_NN_INT64) {
    int64_t value;
    memcpy(&value, input, sizeof value);
    return (float)value;
  }
  return (float)datamunge_nn_dtype_read_f64_inline(input, dtype);
}

/** @brief Quantize a sample with half ties away from zero and saturate infinities. */
static inline int64_t quantize_pcm(float sample, double scale) {
  if (sample <= -1.0f)
    return -(int64_t)scale;
  if (sample >= 1.0f)
    return (int64_t)scale - 1;
  const int64_t code = (int64_t)round((double)sample * scale);
  return code < (int64_t)scale ? code : (int64_t)scale - 1;
}

datamunge_status datamunge_nn_encode_wav(
    const void*               samples,
    datamunge_nn_DType        dtype,
    int64_t                   frames,
    int64_t                   channels,
    int32_t                   sample_rate,
    datamunge_nn_WavFormat    format,
    datamunge_nn_BinaryBuffer buffer,
    void*                     userdata) {
  if (sample_rate <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "encode_wav: sample_rate must be positive");
  if (channels < 1 || channels > UINT16_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "encode_wav: bad channel count");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (frames < 0 || !width || !buffer || (frames && !samples))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "encode_wav: invalid samples or output buffer");

  unsigned int bits = 16, tag = 1;
  switch (format) {
    case DATAMUNGE_NN_WAV_PCM8:
      bits = 8;
      break;
    case DATAMUNGE_NN_WAV_PCM24:
      bits = 24;
      break;
    case DATAMUNGE_NN_WAV_PCM32:
      bits = 32;
      break;
    case DATAMUNGE_NN_WAV_FLOAT32:
      bits = 32;
      tag  = 3;
      break;
    default:
      break;
  }
  const uint32_t bps = bits / 8, align = bps * (uint32_t)channels;
  if ((uint64_t)frames > (UINT32_MAX - UINT32_C(36)) / align)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "encode_wav: data too large for a WAV file");
  if (align > UINT16_MAX || (uint64_t)sample_rate * align > UINT32_MAX)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "encode_wav: block alignment or byte rate exceeds WAV limits");
  const uint32_t data_size = align * (uint32_t)frames;
  if ((uint64_t)data_size + 44 > SIZE_MAX || !extent_fits(frames, channels, width))
    return datamunge_error(DATAMUNGE_OVERFLOW, "encode_wav: byte extent overflow");

  uint8_t* bytes = NULL;
  DATAMUNGE_TRY(buffer(userdata, (size_t)data_size + 44, &bytes));
  if (!bytes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "encode_wav: missing byte buffer");
  memcpy(bytes, "RIFF", 4);
  put_le(bytes + 4, 36 + data_size, 4);
  memcpy(bytes + 8, "WAVEfmt ", 8);
  put_le(bytes + 16, 16, 4);
  put_le(bytes + 20, tag, 2);
  put_le(bytes + 22, (uint32_t)channels, 2);
  put_le(bytes + 24, (uint32_t)sample_rate, 4);
  put_le(bytes + 28, (uint32_t)sample_rate * align, 4);
  put_le(bytes + 32, align, 2);
  put_le(bytes + 34, bits, 2);
  memcpy(bytes + 36, "data", 4);
  put_le(bytes + 40, data_size, 4);

  const uint8_t* input  = samples;
  uint8_t*       output = bytes + 44;
  const size_t   count  = (size_t)(frames * channels);
  if (tag == 3) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t    pattern;
      if (dtype == DATAMUNGE_NN_FLOAT32) {
        memcpy(&pattern, input + i * width, sizeof pattern);
        // Match the tensor's float-to-double-to-float materialization of signaling NaNs.
        if ((pattern & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000))
          pattern |= UINT32_C(0x00400000);
      } else {
        const float value = read_sample_f32(input + i * width, dtype);
        memcpy(&pattern, &value, sizeof pattern);
      }
      put_le(output + i * 4, pattern, 4);
    }
  } else {
    const double scale = (double)(UINT64_C(1) << (bits - 1));
    for (size_t i = 0; i < count; ++i) {
      const float sample = read_sample_f32(input + i * width, dtype);
      if (isnan(sample))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "encode_wav: NaN PCM sample");
      const int64_t code = quantize_pcm(sample, scale);
      put_le(output + i * bps, (uint32_t)(bits == 8 ? code + 128 : code), bps);
    }
  }
  return DATAMUNGE_OK;
}
