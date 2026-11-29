#pragma once
/// @file audio_plots.hpp
/// @brief Waveform, spectrogram and mel-spectrogram panels for audio clips with the model's
///        predictions, for any audio classifier or tagger (features are computed by the caller,
///        e.g. with nn::stft(), nn::power_spectrogram() and nn::log_mel_spectrogram()).

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {

/// @brief Power to decibels, 10 log10(p / max p), clipped below at −top_db.
/// @param power Frames × bins of non-negative power.
/// @param top_db Dynamic range kept (positive).
/// @return Same shape, values in [−top_db, 0].
/// @throws std::invalid_argument For an empty or ragged input, negative or non-finite power, or top_db ≤ 0.
/// @par Example
/// @code
/// const auto db = dm::graphics::power_to_db({{1, 0.1, 0}}, 80);
/// std::println("{} {} {}", db[0][0], db[0][1], db[0][2]); // 0 -10 -80
/// @endcode
/// @see plot_audio_panels()
[[nodiscard]] std::vector<std::vector<double>> power_to_db(const std::vector<std::vector<double>>& power, double top_db = 80);

/// @brief One clip with its features and the model's view of it.
struct AudioExample {
  std::vector<double> waveform;                            ///< Samples.
  std::vector<std::vector<double>> spectrogram;            ///< Frames × frequency bins of power (bin k at k · nyquist / (bins − 1)).
  std::vector<std::vector<double>> mel;                    ///< Frames × mel bands (already log-scaled, as the model sees them).
  std::string truth;                                       ///< True label.
  std::vector<std::pair<std::string, double>> predictions; ///< Top predictions with probabilities, best first.
};

/// @brief Options for plot_audio_panels().
struct AudioPanelsOptions {
  double sample_rate{16000};  ///< Samples per second.
  double frame_step{0.02};    ///< Seconds between spectrogram frames.
  double top_db{80};          ///< Dynamic range of the spectrogram panels.
  std::size_t max_bins{64};   ///< Frequency bins drawn; more are averaged (in power) in groups to keep the SVG small.
  std::string title;          ///< Layout title.
};

/// @brief Draws one column per clip: the waveform, the power spectrogram in dB (frequency in kHz)
///        and the mel spectrogram (band index), on shared time axes. Each column is titled
///        "truth: right (top predictions)" or "truth: wrong (…)" by the top prediction.
///
/// Waveform subtitle: "peak P, RMS R"; spectrogram subtitle: the dB range shown. Probabilities in the
/// titles have three decimals.
/// @param clips Clips (at most 4 columns read well).
/// @param options Rates and ranges.
/// @return A 3 × C layout (row-major: waveforms, spectrograms, mel spectrograms).
/// @throws std::invalid_argument For no clips, empty waveforms, fewer than 2 frames, bins or bands,
///         ragged features, or non-positive rates.
/// @par Example
/// @code
/// const auto l = dm::graphics::plot_audio_panels({{{0.5, -0.5}, {{1, 1}, {1, 0.1}}, {{0, 1}, {1, 0}}, "yes", {{"yes", 0.9}}}},
///                                                {.sample_rate = 2, .frame_step = 0.5});
/// std::println("{}", l.panel(0).title_text()); // yes: right (yes 0.900)
/// @endcode
/// @see power_to_db()
[[nodiscard]] RLayout plot_audio_panels(const std::vector<AudioExample>& clips, const AudioPanelsOptions& options = {});

} // namespace datamunge::graphics
