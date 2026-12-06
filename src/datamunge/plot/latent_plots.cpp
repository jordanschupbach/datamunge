/// @file latent_plots.cpp
/// @brief C++ adapters for native latent lattice and interpolation routines.
#include <datamunge/plot/latent_plots.hpp>
#include <datamunge/plot/latent_plots.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

#include <datamunge/base/alloc.h>
#include <memory>

namespace datamunge::graphics {
namespace {

/// @brief Borrows a C++ numeric vector for the duration of a native call.
datamunge_cvec_f64 view(const std::vector<double>& data) noexcept {
  return datamunge_cvec_f64_of(data.data(), data.size());
}

} // namespace

std::vector<std::vector<double>> interpolate_codes(const std::vector<double>& a, const std::vector<double>& b,
                                                  std::size_t steps, bool spherical) {
  datamunge_mat_f64 codes{};
  const auto status = datamunge_plot_interpolate_codes(view(a), view(b), steps, spherical, &codes);
  const std::unique_ptr<double, decltype(&datamunge_free)> owned(codes.data, datamunge_free);
  base::check(status);
  std::vector<std::vector<double>> result;
  result.reserve(codes.rows);
  for (std::size_t i = 0; i < codes.rows; ++i) {
    const auto* row = datamunge_mat_f64_at(codes, i, 0);
    result.emplace_back(row, row + codes.cols);
  }
  return result;
}

Diagram plot_latent_grid(const std::vector<std::vector<double>>& images, std::size_t height, std::size_t width,
                         const std::vector<double>& x, const std::vector<double>& y, const std::string& title,
                         const std::vector<std::string>& axis_labels, std::size_t levels) {
  const auto tiles = detail::rows(images);
  const detail::TextArray axes(axis_labels);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_plot_latent_grid(tiles.data(), tiles.size(), height, width, view(x), view(y),
      base::text(title), axes.data(), axes.size(), levels, &diagram));
  return DiagramAccess::adopt(diagram);
}

} // namespace datamunge::graphics
