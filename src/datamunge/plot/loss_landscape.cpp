/// @file loss_landscape.cpp
/// @brief C++ callback adapters and layout assembly for native loss landscapes.
#include <datamunge/plot/loss_landscape.hpp>

#include <datamunge/plot/loss_landscape.h>

#include "detail/builder.hpp"

#include <algorithm>
#include <stdexcept>

namespace datamunge::graphics {
/// @brief Borrows model parameters and translates callback failures for the native sampler.
namespace {

/// @brief Borrowed native view of one numeric vector.
datamunge_cvec_f64 view(const std::vector<double>& values) {
  return datamunge_cvec_f64_of(values.data(), values.size());
}

/// @brief Callback workspace whose C++ vector object stays stable between evaluations.
struct LossContext {
  const LossAtParameters& loss; ///< User's callback.
  std::vector<double> parameters; ///< Buffer filled by the native sampler.
};

/// @brief Calls the user evaluator and preserves its exact exception through the C bridge.
datamunge_status evaluate(void* user, const double*, std::size_t, double* out) {
  const auto& context = *static_cast<const LossContext*>(user);
  return base::guard([&] { *out = context.loss(context.parameters); });
}

} // namespace

std::vector<double> filter_normalized_direction(const std::vector<double>& weights, const std::vector<ParameterGroup>& groups,
                                                std::uint64_t seed) {
  std::vector<datamunge_plot_ParameterGroup> native;
  native.reserve(groups.size());
  for (const auto& group : groups) native.push_back({group.size, group.perturb});
  std::vector<double> out(weights.size());
  base::check(datamunge_plot_filter_normalized_direction(view(weights), native.data(), native.size(), seed, out.data()));
  return out;
}

std::vector<double> loss_slice(const LossAtParameters& loss, const std::vector<double>& theta, const std::vector<double>& direction,
                               const std::vector<double>& alphas) {
  LossContext context{loss, std::vector<double>(theta.size())};
  std::vector<double> out(alphas.size());
  base::check(datamunge_plot_loss_slice(evaluate, &context, view(theta), view(direction), view(alphas),
      context.parameters.data(), out.data()));
  return out;
}

std::vector<std::vector<double>> loss_surface(const LossAtParameters& loss, const std::vector<double>& theta,
                                              const std::vector<double>& first, const std::vector<double>& second,
                                              const std::vector<double>& alphas, const std::vector<double>& betas) {
  LossContext context{loss, std::vector<double>(theta.size())};
  std::vector<double> flat;
  if (!betas.empty() && alphas.size() > flat.max_size() / betas.size()) throw std::length_error("loss_landscape: grid is too large");
  flat.resize(alphas.size() * betas.size());
  base::check(datamunge_plot_loss_surface(evaluate, &context, view(theta), view(first), view(second), view(alphas), view(betas),
      context.parameters.data(), flat.data()));
  if (betas.empty()) return std::vector<std::vector<double>>(alphas.size());
  std::vector<std::vector<double>> result;
  result.reserve(alphas.size());
  auto start = flat.begin();
  for (std::size_t i = 0; i < alphas.size(); ++i) {
    const auto end = start + static_cast<std::ptrdiff_t>(betas.size());
    result.emplace_back(start, end);
    start = end;
  }
  return result;
}

RLayout plot_loss_landscape(const std::vector<double>& alphas, const std::vector<LossCurve>& curves,
                            const std::vector<double>& grid_alphas, const std::vector<double>& grid_betas,
                            const std::vector<std::vector<double>>& surface, const LossLandscapeOptions& options) {
  std::vector<datamunge_plot_LossCurve> native;
  native.reserve(curves.size());
  for (const auto& curve : curves) native.push_back({base::text(curve.name), view(curve.losses)});
  const auto rows = detail::rows(surface);
  const datamunge_plot_LossLandscapeOptions spec{base::text(options.loss_label), options.log_scale, options.levels};
  auto left = RPlot::create(), right = RPlot::create();
  detail::Builder a(left), b(right);
  const auto status = datamunge_plot_loss_landscape(a.c(), b.c(), alphas.data(), alphas.size(), native.data(), native.size(),
      grid_alphas.data(), grid_alphas.size(), grid_betas.data(), grid_betas.size(), rows.data(), rows.size(), &spec);
  if (status == DATAMUNGE_OUT_OF_RANGE && !curves.empty()) {
    const auto zero = std::find(alphas.begin(), alphas.end(), 0.0);
    if (zero != alphas.end()) (void)curves[0].losses.at(static_cast<std::size_t>(zero - alphas.begin()));
  }
  base::check(status);
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).title(options.title);
  return layout;
}

} // namespace datamunge::graphics
