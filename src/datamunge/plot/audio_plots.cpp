/// @file audio_plots.cpp
/// @brief C++ input views and layout assembly for native audio panels.
#include <datamunge/plot/audio_plots.hpp>

#include <datamunge/plot/audio_plots.h>

#include "detail/builder.hpp"

#include <deque>
#include <stdexcept>

namespace datamunge::graphics {
/// @brief Adapts the feature rows and predictions of one C++ audio clip.
namespace {

/// @brief Owns the row and prediction descriptors borrowed by one native clip.
struct ClipViews {
  std::vector<datamunge_cvec_f64> spectrogram; ///< Borrowed power rows.
  std::vector<datamunge_cvec_f64> mel; ///< Borrowed log mel rows.
  std::vector<datamunge_text> prediction_labels; ///< Borrowed label views in ranked order.
  std::vector<double> prediction_probabilities; ///< Corresponding probabilities.

  /// @brief Takes views of the supplied clip's rows and predictions.
  explicit ClipViews(const AudioExample& clip) : spectrogram(detail::rows(clip.spectrogram)), mel(detail::rows(clip.mel)) {
    prediction_labels.reserve(clip.predictions.size());
    prediction_probabilities.reserve(clip.predictions.size());
    for (const auto& [name, probability] : clip.predictions) {
      prediction_labels.push_back(base::text(name));
      prediction_probabilities.push_back(probability);
    }
  }

  /// @brief Packs the native descriptors along with the clip's waveform and true label.
  datamunge_plot_AudioExample view(const AudioExample& clip) const {
    return {clip.waveform.data(), clip.waveform.size(),
            spectrogram.data(), spectrogram.size(), mel.data(), mel.size(), base::text(clip.truth),
            prediction_labels.data(), prediction_probabilities.data(), prediction_labels.size()};
  }
};

} // namespace

std::vector<std::vector<double>> power_to_db(const std::vector<std::vector<double>>& power, double top_db) {
  const auto rows = detail::rows(power);
  double* native = nullptr;
  base::check(datamunge_plot_power_to_db(rows.data(), rows.size(), top_db, &native));
  const base::CBuffer<double> owned(native);
  const std::size_t cols = rows.front().size;
  std::vector<std::vector<double>> out;
  out.reserve(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const double* start = native + i * cols;
    out.emplace_back(start, start + cols);
  }
  return out;
}

RLayout plot_audio_panels(const std::vector<AudioExample>& clips, const AudioPanelsOptions& options) {
  std::vector<ClipViews> views;
  std::vector<datamunge_plot_AudioExample> native;
  views.reserve(clips.size());
  native.reserve(clips.size());
  for (const auto& clip : clips) native.push_back(views.emplace_back(clip).view(clip));

  std::vector<RPlot> plots;
  if (clips.size() > plots.max_size() / 3) throw std::length_error("too many audio panels");
  plots.resize(3 * clips.size());
  std::deque<detail::Builder> builders;
  std::vector<datamunge_plot_PlotBuilder> panels;
  panels.reserve(plots.size());
  for (auto& plot : plots) panels.push_back(*builders.emplace_back(plot).c());
  const datamunge_plot_AudioPanelsOptions native_options{
      options.sample_rate, options.frame_step, options.top_db, options.max_bins};
  base::check(datamunge_plot_audio_panels(native.data(), native.size(), &native_options, panels.data()));
  auto layout = RLayout::create(3, clips.size());
  for (const auto& plot : plots) layout.add(plot);
  if (!options.title.empty()) layout.title(options.title);
  return layout;
}

} // namespace datamunge::graphics
