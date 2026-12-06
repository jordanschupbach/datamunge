// Audio features with tf.signal semantics (framing, windows, STFT, mel,
// MFCC) composed from differentiable nn ops, plus WAV encode/decode.

#include "datamunge/nn/audio.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/audio.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string_view>

#include "detail.hpp"

namespace datamunge::nn {

using I64 = std::int64_t;

namespace {

using base::check;

/// @brief Borrow packed CPU values at their logical offset.
const uint8_t* packed_values(const Tensor& tensor) {
  const auto* data = tensor.impl()->storage->bytes.host_data();
  return data ? data + tensor.offset() * dtype_size(tensor.dtype()) : nullptr;
}

/// @brief Keep the CPU-only diagnostic of host materialization.
void require_host_samples(const Tensor& tensor) {
  if (tensor.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
}

Tensor default_window(const Tensor& window, I64 frame_length, DType dtype) {
  return window.defined() ? window : hann_window(frame_length, true, dtype);
}

Tensor cosine_window(I64 length, bool periodic, double a, double b, DType dtype) {
  if (length < 0) throw std::invalid_argument("window: length must be >= 0");
  Tensor w = empty({length}, DType::Float64);
  check(datamunge_nn_audio_cosine_window(length, periodic, a, b, w.data_ptr<double>()));
  return w.to(dtype);
}

}  // namespace

// ---- framing ------------------------------------------------------------------------------------

Tensor frame(const Tensor& signal, std::int64_t frame_length, std::int64_t frame_step, bool pad_end,
             double pad_value, std::int64_t axis) {
  if (frame_length < 1 || frame_step < 1) throw std::invalid_argument("frame: frame_length and frame_step must be >= 1");
  if (signal.dim() < 1) throw std::invalid_argument("frame: needs rank >= 1");
  const I64 a = detail::normalize_axis(axis, signal.dim(), "frame");
  const I64 n = signal.size(a);
  I64 frames, padded;
  check(datamunge_nn_audio_frame_layout(n, frame_length, frame_step, pad_end, &frames, &padded));
  Tensor x = signal;
  if (padded > n) {
    std::vector<std::pair<I64, I64>> p(static_cast<std::size_t>(signal.dim()), {0, 0});
    p[static_cast<std::size_t>(a)] = {0, padded - n};
    x = pad(signal, p, PadMode::Constant, pad_value);
  }
  Tensor indices = empty({frames, frame_length}, DType::Int64);
  check(datamunge_nn_audio_frame_indices(frames, frame_length, frame_step, indices.data_ptr<I64>()));
  return gather(x, indices, a);
}

Tensor overlap_and_add(const Tensor& frames, std::int64_t frame_step) {
  if (frames.dim() < 2) throw std::invalid_argument("overlap_and_add: needs [..., frames, frame_length]");
  if (frame_step < 1) throw std::invalid_argument("overlap_and_add: frame_step must be >= 1");
  const I64 f = frames.size(-2), l = frames.size(-1);
  I64 out;
  check(datamunge_nn_audio_overlap_length(f, l, frame_step, &out));
  const I64 count = shape_numel({f, l});
  Shape lead(frames.shape().begin(), frames.shape().end() - 2);
  Shape flat = lead, result = lead;
  flat.push_back(count);
  result.push_back(out);
  Tensor indices = empty({count}, DType::Int64);
  check(datamunge_nn_audio_frame_indices(f, l, frame_step, indices.data_ptr<I64>()));
  const Tensor base = zeros(result, to_floating(frames.dtype()));
  if (count == 0) return base;
  return index_add(base, static_cast<I64>(lead.size()), indices, reshape(frames, flat));
}

// ---- windows ------------------------------------------------------------------------------------

Tensor hann_window(std::int64_t length, bool periodic, DType dtype) {
  return cosine_window(length, periodic, 0.5, 0.5, dtype);
}

Tensor hamming_window(std::int64_t length, bool periodic, DType dtype) {
  return cosine_window(length, periodic, 0.54, 0.46, dtype);
}

// ---- STFT ---------------------------------------------------------------------------------------

ComplexTensor stft(const Tensor& signals, std::int64_t frame_length, std::int64_t frame_step,
                   std::int64_t fft_length, const Tensor& window, bool pad_end) {
  const Tensor x = is_floating(signals.dtype()) ? signals : cast(signals, DType::Float32);
  const I64    n = fft_length < 0 ? next_power_of_two(frame_length) : fft_length;
  if (n < frame_length) throw std::invalid_argument("stft: fft_length must be >= frame_length");
  const Tensor framed = frame(x, frame_length, frame_step, pad_end);
  const Tensor w      = default_window(window, frame_length, x.dtype());
  return rfft(framed * w.to(x.dtype()), n);
}

Tensor inverse_stft(const ComplexTensor& stfts, std::int64_t frame_length, std::int64_t frame_step,
                    std::int64_t fft_length, const Tensor& window) {
  if (stfts.dim() < 2) throw std::invalid_argument("inverse_stft: needs [..., frames, bins]");
  const I64 n      = fft_length < 0 ? next_power_of_two(frame_length) : fft_length;
  Tensor    frames = irfft(stfts, n);
  if (frame_length < n) {
    frames = slice_axis(frames, -1, 0, frame_length);
  } else if (frame_length > n) {
    std::vector<std::pair<I64, I64>> p(static_cast<std::size_t>(frames.dim()), {0, 0});
    p.back() = {0, frame_length - n};
    frames   = pad(frames, p);
  }
  const Tensor w = default_window(window, frame_length, frames.dtype());
  return overlap_and_add(frames * w.to(frames.dtype()), frame_step);
}

Tensor inverse_stft_window(std::int64_t frame_length, std::int64_t frame_step, const Tensor& forward_window) {
  if (frame_length < 1 || frame_step < 1) throw std::invalid_argument("inverse_stft_window: bad lengths");
  const Tensor              fw = default_window(forward_window, frame_length, DType::Float32);
  const std::vector<double> w  = fw.to_vector<double>();
  if (static_cast<I64>(w.size()) != frame_length) throw std::invalid_argument("inverse_stft_window: window length");
  Tensor out = empty({frame_length}, DType::Float64);
  check(datamunge_nn_inverse_stft_window(w.data(), frame_length, frame_step, out.data_ptr<double>()));
  return out.to(fw.dtype());
}

Tensor mu_law_encode(const Tensor& audio, std::int64_t quantization_channels) {
  if (quantization_channels < 2) throw std::invalid_argument("mu_law_encode: quantization_channels must be >= 2");
  require_host_samples(audio);
  NoGradGuard guard;
  const Tensor input = audio.contiguous();
  Tensor codes = empty(audio.shape(), DType::Int32);
  check(datamunge_nn_mu_law_encode(packed_values(input), static_cast<std::size_t>(input.numel()),
                                  static_cast<datamunge_nn_DType>(input.dtype()), quantization_channels,
                                  codes.data_ptr<std::int32_t>()));
  return codes;
}

Tensor mu_law_decode(const Tensor& codes, std::int64_t quantization_channels, DType dtype) {
  double code_scale, log_base, output_scale;
  check(datamunge_nn_mu_law_decode_scales(quantization_channels, &code_scale, &log_base, &output_scale));
  const DType out = is_floating(codes.dtype()) ? codes.dtype() : dtype;
  if (!is_floating(out)) throw std::invalid_argument("mu_law_decode: dtype must be floating point");
  const Tensor y = sub(mul(cast(codes, DType::Float64), code_scale), 1.0);
  const Tensor x = mul(mul(sign(y), expm1(mul(abs(y), log_base))), output_scale);
  return cast(x, out);
}

Tensor power_spectrogram(const ComplexTensor& stfts) { return complex_abs_squared(stfts); }
Tensor magnitude_spectrogram(const ComplexTensor& stfts) { return complex_abs(stfts); }

// ---- mel features ---------------------------------------------------------------------------------

double hertz_to_mel(double hertz) { return datamunge_nn_hertz_to_mel(hertz); }
double mel_to_hertz(double mel) { return datamunge_nn_mel_to_hertz(mel); }

Tensor linear_to_mel_weight_matrix(std::int64_t num_mel_bins, std::int64_t num_spectrogram_bins, double sample_rate,
                                   double lower_edge_hertz, double upper_edge_hertz, DType dtype) {
  check(datamunge_nn_linear_to_mel_weights(
      num_mel_bins, num_spectrogram_bins, sample_rate, lower_edge_hertz, upper_edge_hertz, nullptr));
  Tensor weights = empty({num_spectrogram_bins, num_mel_bins}, DType::Float64);
  check(datamunge_nn_linear_to_mel_weights(
      num_mel_bins, num_spectrogram_bins, sample_rate, lower_edge_hertz, upper_edge_hertz, weights.data_ptr<double>()));
  return weights.to(dtype);
}

Tensor mel_spectrogram(const Tensor& spectrogram, const Tensor& mel_weights) {
  detail::require_cpu(spectrogram,"mel_spectrogram");detail::require_cpu(mel_weights,"mel_spectrogram");
  if (spectrogram.dim() < 1 || mel_weights.dim() != 2 || spectrogram.size(-1) != mel_weights.size(0))
    throw std::invalid_argument("mel_spectrogram: need spectrogram [..., bins] and weights [bins, mels]");
  const I64 bins = mel_weights.size(0), mels = mel_weights.size(1);
  const I64 rows = spectrogram.numel() / std::max<I64>(bins, 1);
  Shape     out  = spectrogram.shape();
  out.back()     = mels;
  const Tensor w = mel_weights.to(to_floating(spectrogram.dtype()));
  if (rows == 0) return zeros(out, w.dtype());
  return reshape(matmul(reshape(spectrogram, {rows, bins}), w), out);
}

Tensor log_mel_spectrogram(const Tensor& spectrogram, const Tensor& mel_weights, double floor) {
  if (!(floor > 0) || !std::isfinite(floor)) throw std::invalid_argument("log_mel_spectrogram: floor must be positive");
  const Tensor mel = mel_spectrogram(spectrogram, mel_weights);
  return log(maximum(mel, scalar_like(floor, mel)));
}

Tensor dct(const Tensor& x_in, int type, bool ortho) {
  if (type != 2 && type != 3) throw std::invalid_argument("dct: only types 2 and 3 are supported");
  if (x_in.dim() < 1) throw std::invalid_argument("dct: needs rank >= 1");
  const Tensor x = is_floating(x_in.dtype()) ? x_in : cast(x_in, DType::Float32);
  const I64    n = x.size(-1);
  if (n < 1) throw std::invalid_argument("dct: empty last axis");
  Tensor basis = empty({n, n}, DType::Float64);
  check(datamunge_nn_audio_dct_basis(n, type, ortho, basis.data_ptr<double>()));
  return mel_spectrogram(x, basis.to(x.dtype()));
}

Tensor mfccs_from_log_mel_spectrograms(const Tensor& log_mel_spectrograms) {
  const I64 n = log_mel_spectrograms.size(-1);
  return dct(log_mel_spectrograms, 2, false) * (1.0 / std::sqrt(2.0 * double(n)));
}

// ---- WAV ----------------------------------------------------------------------------------------

namespace {

/// @brief Supply the native decoder with the final packed tensor storage.
datamunge_status wav_destination(void* user, I64 frames, I64 channels, std::int32_t rate, float** out) noexcept {
  return base::guard([&] {
    auto& result = *static_cast<Wav*>(user);
    result.samples = empty({frames, channels}, DType::Float32);
    result.sample_rate = rate;
    *out = result.samples.data_ptr<float>();
  });
}

/// @brief Supply storage in the caller's byte vector.
datamunge_status wav_bytes(void* user, std::size_t size, uint8_t** out) noexcept {
  return base::guard([&] {
    auto& bytes = *static_cast<std::vector<unsigned char>*>(user);
    bytes.resize(size);
    *out = bytes.data();
  });
}

/// @brief Decode borrowed bytes of either a file or a C++ byte vector.
Wav decode_bytes(const uint8_t* bytes, std::size_t size, I64 channels, I64 samples) {
  Wav result;
  check(datamunge_nn_decode_wav(bytes, size, channels, samples, wav_destination, &result));
  return result;
}

}  // namespace

Wav decode_wav(const std::vector<unsigned char>& bytes, std::int64_t desired_channels, std::int64_t desired_samples) {
  return decode_bytes(bytes.data(), bytes.size(), desired_channels, desired_samples);
}

Wav read_wav(const std::string& path, std::int64_t desired_channels, std::int64_t desired_samples) {
  const std::filesystem::path native(path);
  uint8_t* raw = nullptr;
  std::size_t size = 0;
  const auto status = datamunge_nn_binary_read_stream(native.c_str(), SIZE_MAX, &raw, &size);
  if (status == DATAMUNGE_IO_ERROR) {
    if (std::string_view(datamunge_last_error()) == "cannot open")
      throw std::runtime_error("read_wav: cannot open " + path);
    throw std::runtime_error("read_wav: read failed for " + path);
  }
  check(status);
  const base::CBuffer<uint8_t> bytes(raw);
  return decode_bytes(bytes.get(), size, desired_channels, desired_samples);
}

std::vector<unsigned char> encode_wav(const Tensor& samples, std::int32_t sample_rate, WavFormat format) {
  if (sample_rate <= 0) throw std::invalid_argument("encode_wav: sample_rate must be positive");
  if (samples.dim() != 1 && samples.dim() != 2) throw std::invalid_argument("encode_wav: samples must be [frames, channels]");
  const I64 channels = samples.dim() == 2 ? samples.size(1) : 1;
  if (channels < 1 || channels > UINT16_MAX) throw std::invalid_argument("encode_wav: bad channel count");
  require_host_samples(samples);
  NoGradGuard guard;
  const Tensor input = samples.contiguous();
  std::vector<unsigned char> bytes;
  check(datamunge_nn_encode_wav(packed_values(input), static_cast<datamunge_nn_DType>(input.dtype()),
                                input.size(0), channels, sample_rate, static_cast<datamunge_nn_WavFormat>(format),
                                wav_bytes, &bytes));
  return bytes;
}

void write_wav(const std::string& path, const Tensor& samples, std::int32_t sample_rate, WavFormat format) {
  const auto bytes = encode_wav(samples, sample_rate, format);
  const std::filesystem::path native(path);
  const auto status = datamunge_nn_binary_write(native.c_str(), bytes.data(), bytes.size());
  if (status == DATAMUNGE_IO_ERROR) {
    if (std::string_view(datamunge_last_error()) == "cannot write")
      throw std::runtime_error("write_wav: cannot open " + path);
    throw std::runtime_error("write_wav: write failed for " + path);
  }
  check(status);
}

}  // namespace datamunge::nn
