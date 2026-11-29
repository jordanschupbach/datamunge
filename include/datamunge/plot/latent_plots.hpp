#pragma once
/// @file latent_plots.hpp
/// @brief Views of a generative model's latent space: decoded images laid out on a 2-D latent
///        lattice with coordinate axes, and interpolation paths between codes.

#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Evenly spaced codes from @p from to @p to inclusive (@p steps ≥ 2). Linear interpolation,
///        or spherical (slerp) which keeps the norm path of Gaussian codes more typical.
/// @param from Start code.
/// @param to End code (same dimension).
/// @param steps Number of codes including both ends.
/// @param spherical Use slerp on the angle between the codes (falls back to linear when they are parallel or either is zero).
/// @return steps codes.
/// @throws std::invalid_argument For empty or mismatched codes, steps < 2, or non-finite values.
/// @par Example
/// @code
/// const auto z = dm::graphics::interpolate_codes({0, 0}, {1, 2}, 3);
/// std::println("{} {}", z[1][0], z[1][1]); // 0.5 1
/// @endcode
/// @see plot_latent_grid(), image_sheet()
[[nodiscard]] std::vector<std::vector<double>> interpolate_codes(const std::vector<double>& from, const std::vector<double>& to, std::size_t steps,
                                                                 bool spherical = false);

/// @brief Draws decoded images on a latent lattice: tile (r, c) shows the image decoded at
///        (x[c], y[r]), with y increasing upwards, and the coordinates written along the bottom and
///        left edges so the grid reads like a plot.
/// @param images x.size()·y.size() grey images in [0, 1], row-major over the lattice with row 0 at y[0] (the bottom).
/// @param height Image rows.
/// @param width Image columns.
/// @param x Latent coordinate 1 of each column.
/// @param y Latent coordinate 2 of each row.
/// @param title Title (may be empty).
/// @param axis_labels Names of the two latent coordinates.
/// @param levels Grey steps (0 or 1: continuous); fewer steps keep the SVG small.
/// @return The diagram.
/// @throws std::invalid_argument For a size mismatch or non-finite values.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_latent_grid({{0, 1, 1, 0}, {1, 0, 0, 1}}, 2, 2, {-1, 1}, {0});
/// std::println("{}", d.to_svg().find(">−1<") != std::string::npos); // true
/// @endcode
/// @par References
/// - D. P. Kingma and M. Welling (2014). Auto-encoding variational Bayes. ICLR (Figure 4).
/// @see interpolate_codes()
[[nodiscard]] Diagram plot_latent_grid(const std::vector<std::vector<double>>& images, std::size_t height, std::size_t width,
                                       const std::vector<double>& x, const std::vector<double>& y, const std::string& title = "",
                                       const std::vector<std::string>& axis_labels = {"z1", "z2"}, std::size_t levels = 32);

} // namespace datamunge::graphics
