/// @file audio_plots.cpp
/// @brief Audio panels.

#include <datamunge/plot/audio_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

std::vector<std::vector<double>> power_to_db(const std::vector<std::vector<double>>& p, double top_db) {
  if (p.empty() || p[0].empty() || !(top_db > 0)) throw std::invalid_argument("power_to_db: need a nonempty matrix and top_db > 0");
  double peak = 0;
  for (const auto& row : p) {
    if (row.size() != p[0].size()) throw std::invalid_argument("power_to_db: ragged rows");
    for (double v : row) {
      if (!(v >= 0) || !std::isfinite(v)) throw std::invalid_argument("power_to_db: power must be finite and non-negative");
      peak = std::max(peak, v);
    }
  }
  std::vector<std::vector<double>> out(p.size(), std::vector<double>(p[0].size(), -top_db));
  if (peak <= 0) return out;
  for (std::size_t i = 0; i < p.size(); ++i)
    for (std::size_t j = 0; j < p[i].size(); ++j)
      if (p[i][j] > 0) out[i][j] = std::max(-top_db, 10 * std::log10(p[i][j] / peak));
  return out;
}

RLayout plot_audio_panels(const std::vector<AudioExample>& clips, const AudioPanelsOptions& o) {
  if (clips.empty() || !(o.sample_rate > 0) || !(o.frame_step > 0)) throw std::invalid_argument("plot_audio_panels: need clips and positive rates");
  const std::size_t C = clips.size();
  std::vector<RPlot> wave, spec, mels;
  // Shared colour range for the mel panels.
  double mlo = 1e300, mhi = -1e300;
  for (const auto& c : clips) {
    if (c.waveform.empty() || c.spectrogram.size() < 2 || c.spectrogram[0].size() < 2 || c.mel.size() < 2 || c.mel[0].size() < 2)
      throw std::invalid_argument("plot_audio_panels: need a waveform and at least 2 frames, bins and mel bands");
    for (const auto& r : c.mel)
      for (double v : r) {
        if (!std::isfinite(v)) throw std::invalid_argument("plot_audio_panels: mel values must be finite");
        mlo = std::min(mlo, v), mhi = std::max(mhi, v);
      }
  }
  if (!(mhi > mlo)) mhi = mlo + 1;
  // 32 colours sampled along magma-like anchors: smooth enough to read, and few enough that
  // RPlot::image merges runs of equal colour and keeps the SVG small.
  const auto anchors = ColorScale::sequential(0.0, 1.0, {{0, 0, 4}, {59, 15, 112}, {140, 41, 129}, {222, 73, 104}, {254, 159, 109}, {252, 253, 191}});
  std::vector<RGBA> magma;
  for (int k = 0; k < 32; ++k) magma.push_back(anchors(k / 31.0));
  for (const auto& c : clips) {
    const double dur = double(c.waveform.size()) / o.sample_rate;
    // Waveform, thinned to at most 4000 points (min/max per bucket keeps the envelope).
    std::vector<double> t, y;
    const std::size_t buckets = std::min<std::size_t>(2000, c.waveform.size());
    double peak = 0, ss = 0;
    for (double v : c.waveform) peak = std::max(peak, std::abs(v)), ss += v * v;
    for (std::size_t b = 0; b < buckets; ++b) {
      const std::size_t a = b * c.waveform.size() / buckets, e = std::max(a + 1, (b + 1) * c.waveform.size() / buckets);
      const auto [mn, mx] = std::minmax_element(c.waveform.begin() + std::ptrdiff_t(a), c.waveform.begin() + std::ptrdiff_t(e));
      t.push_back(double(a) / o.sample_rate), y.push_back(*mn);
      t.push_back(double(a) / o.sample_rate), y.push_back(*mx);
    }
    std::string head = c.truth;
    if (!c.predictions.empty()) {
      head += c.predictions.front().first == c.truth ? ": right (" : ": wrong (";
      for (std::size_t k = 0; k < c.predictions.size(); ++k)
        head += std::format("{}{} {:.3f}", k ? ", " : "", c.predictions[k].first, c.predictions[k].second);
      head += ")";
    }
    auto w = RPlot::create();
    w.lines(t, y, "", RGBA{37, 99, 235}, 0.8).x_limits(0, dur).y_limits(-1.15 * std::max(peak, 1e-12), 1.15 * std::max(peak, 1e-12))
        .title(head).subtitle(std::format("peak {}, RMS {}", format_value(peak, 3), format_value(std::sqrt(ss / double(c.waveform.size())), 3)))
        .x_label("time (s)").y_label("amplitude");
    wave.push_back(std::move(w));
    // Spectrogram in dB, frequency in kHz; bins averaged in groups of g (power) when there are more than max_bins.
    const std::size_t B0 = c.spectrogram[0].size(), g = std::max<std::size_t>(1, (B0 + std::max<std::size_t>(o.max_bins, 2) - 1) / std::max<std::size_t>(o.max_bins, 2));
    std::vector<std::vector<double>> pooled;
    std::vector<double> fk;
    for (std::size_t a = 0; a < B0; a += g) fk.push_back((double(a) + double(std::min(B0, a + g) - 1 - a) / 2) * o.sample_rate / 2 / double(B0 - 1) / 1000);
    for (const auto& row : c.spectrogram) {
      if (row.size() != B0) throw std::invalid_argument("plot_audio_panels: ragged spectrogram rows");
      std::vector<double> r;
      for (std::size_t a = 0; a < B0; a += g) {
        double sum = 0;
        for (std::size_t b = a; b < std::min(B0, a + g); ++b) sum += row[b];
        r.push_back(sum / double(std::min(B0, a + g) - a));
      }
      pooled.push_back(std::move(r));
    }
    const auto db = power_to_db(pooled, o.top_db);
    const std::size_t F = db.size();
    std::vector<double> ft(F), mb(c.mel[0].size());
    for (std::size_t i = 0; i < F; ++i) ft[i] = (double(i) + 0.5) * o.frame_step;
    for (std::size_t k = 0; k < mb.size(); ++k) mb[k] = double(k);
    auto s = RPlot::create();
    s.image(ft, fk, db, magma, -o.top_db, 0).x_limits(0, dur).title("spectrogram")
        .subtitle(std::format("power in dB, top {} dB shown", format_value(o.top_db, 3))).x_label("time (s)").y_label("frequency (kHz)");
    spec.push_back(std::move(s));
    for (const auto& r : c.mel)
      if (r.size() != mb.size()) throw std::invalid_argument("plot_audio_panels: ragged mel rows");
    std::vector<double> mt(c.mel.size());
    for (std::size_t i = 0; i < mt.size(); ++i) mt[i] = (double(i) + 0.5) * o.frame_step;
    auto m = RPlot::create();
    m.image(mt, mb, c.mel, magma, mlo, mhi).x_limits(0, dur).title("mel spectrogram (model input)")
        .subtitle(std::format("log mel, shared range {} to {}", format_value(mlo, 3), format_value(mhi, 3))).x_label("time (s)").y_label("mel band");
    mels.push_back(std::move(m));
  }
  auto layout = RLayout::create(3, C);
  for (auto& p : wave) layout.add(p);
  for (auto& p : spec) layout.add(p);
  for (auto& p : mels) layout.add(p);
  if (!o.title.empty()) layout.title(o.title);
  return layout;
}

} // namespace datamunge::graphics
