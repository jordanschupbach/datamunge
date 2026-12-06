/// @file generative_monitors.cpp
/// @brief C++ plot-layout and image-view adapters for native training monitors.
#include <datamunge/plot/generative_monitors.hpp>

#include <datamunge/plot/generative_monitors.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

#include <stdexcept>

namespace datamunge::graphics {

std::vector<double> moving_average(const std::vector<double>& values, std::size_t window) {
  std::vector<double> out(values.size());
  base::check(datamunge_plot_moving_average(datamunge_cvec_f64_of(values.data(), values.size()), window, out.data()));
  return out;
}

RLayout plot_gan_losses(const std::vector<double>& discriminator, const std::vector<double>& generator,
                        std::size_t window, const GanMetric& metric) {
  const datamunge_plot_GanMetric native{base::text(metric.name), metric.steps.data(), metric.steps.size(),
      metric.values.data(), metric.values.size()};
  const bool two = !metric.values.empty();
  auto loss_plot = RPlot::create(), metric_plot = RPlot::create();
  detail::Builder loss(loss_plot), scores(metric_plot);
  base::check(datamunge_plot_gan_losses(loss.c(), two ? scores.c() : nullptr, discriminator.data(), discriminator.size(),
      generator.data(), generator.size(), window, &native));
  auto layout = RLayout::create(1, two ? 2 : 1);
  layout.add(loss_plot);
  if (two) layout.add(metric_plot);
  return layout;
}

Diagram plot_samples_by_epoch(const std::vector<std::vector<std::vector<double>>>& samples, std::size_t height,
                              std::size_t width, const std::vector<std::string>& labels, const std::string& title) {
  if (samples.size() != labels.size())
    throw std::invalid_argument("plot_samples_by_epoch: need one label per row and nonempty rows");
  std::vector<std::vector<datamunge_plot_SheetImage>> images(samples.size());
  std::vector<datamunge_plot_EpochSamples> epochs;
  epochs.reserve(samples.size());
  for (std::size_t r = 0; r < samples.size(); ++r) {
    auto& row = images[r];
    row.reserve(samples[r].size());
    for (const auto& image : samples[r]) row.push_back({height, width, 1, image.data(), image.size(), {}});
    epochs.push_back({row.data(), row.size(), base::text(labels[r])});
  }
  datamunge_plot_Diagram* out = nullptr;
  base::check(datamunge_plot_samples_by_epoch(epochs.data(), epochs.size(), height, width, base::text(title), &out));
  return DiagramAccess::adopt(out);
}

} // namespace datamunge::graphics
