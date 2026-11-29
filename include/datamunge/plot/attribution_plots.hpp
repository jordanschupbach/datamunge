#pragma once
/// @file attribution_plots.hpp
/// @brief Attribution (saliency) maps from several methods drawn over their inputs on one shared
///        signed colour scale, for side-by-side comparison of explanation methods.

#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief One explanation method: one attribution map per input (height × width, row-major).
struct AttributionMethod {
  std::string name;                       ///< Row heading, e.g. "Integrated gradients".
  std::vector<std::vector<double>> maps;  ///< One map per input, same order as the inputs.
};

/// @brief Options for plot_attribution_overlays().
struct AttributionOverlayOptions {
  std::vector<std::string> input_labels;  ///< Captions for the input columns (empty: "0", "1", …).
  double quantile{0.99};                  ///< Each method's scale is this quantile of |a| over all its maps.
  std::string title;                      ///< Sheet title.
  std::size_t max_side{32};               ///< Larger images are average-pooled (see image_sheet()).
  std::string value_label{"attribution"}; ///< Name of the mapped quantity, used on the colour bar ("attribution / scale").
};

/// @brief Scale of one method: the @p quantile of |a| over all of its maps (linear interpolation
///        between order statistics); 1 if every value is zero.
/// @param method Method maps.
/// @param quantile In (0, 1].
/// @return The positive scale.
/// @throws std::invalid_argument If there are no values, a value is not finite, or quantile is outside (0, 1].
/// @par Example
/// @code
/// std::println("{}", dm::graphics::attribution_scale({"m", {{-4, 1, 2, 3}}}, 1.0)); // 4
/// @endcode
/// @see plot_attribution_overlays()
[[nodiscard]] double attribution_scale(const AttributionMethod& method, double quantile);

/// @brief Draws a first row of the grey inputs and then one row per method, each map blended over
///        its input: red for positive, blue for negative attribution, with opacity |a| / scale
///        (capped at 1), where each method's scale is attribution_scale() over all its maps. All
///        tiles therefore share one colour bar running from −1 to +1 in units of each method's scale,
///        drawn under the sheet. Row notes give each scale and the share of maps' |a| mass that
///        lies above the scale ("P% clipped").
/// @param inputs Grey images in [0, 1], each height × width.
/// @param height Image rows.
/// @param width Image columns.
/// @param methods Methods (at least one), each with one map per input.
/// @param options Labels, quantile and title.
/// @return The diagram.
/// @throws std::invalid_argument For mismatched sizes, non-finite values or an invalid quantile.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_attribution_overlays({{0, 1, 1, 0}}, 2, 2, {{"gradient", {{1, -1, 0, 0.5}}}}, {.quantile = 1.0});
/// std::println("{}", d.to_svg().find("scale 1") != std::string::npos); // true
/// @endcode
/// @par References
/// - J. Adebayo et al. (2018). Sanity checks for saliency maps. NeurIPS 31.
/// - M. Sundararajan, A. Taly and Q. Yan (2017). Axiomatic attribution for deep networks. ICML, 3319–3328.
/// @see attribution_scale(), image_sheet()
[[nodiscard]] Diagram plot_attribution_overlays(const std::vector<std::vector<double>>& inputs, std::size_t height, std::size_t width,
                                                const std::vector<AttributionMethod>& methods, const AttributionOverlayOptions& options = {});

} // namespace datamunge::graphics
