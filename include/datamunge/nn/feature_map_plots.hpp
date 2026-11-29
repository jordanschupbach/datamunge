#pragma once
/// @file feature_map_plots.hpp
/// @brief Convolution kernels and feature maps of chosen layers as labelled image sheets.

#include <datamunge/nn/tensor.hpp>
#include <datamunge/plot/image_sheet.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::nn {

/// @brief Draws every output filter of a 2-D convolution kernel as a tile labelled "f0", "f1", …
///        on one shared signed scale (zero is mid-grey for RGB kernels, white for single-channel
///        kernels).
///
/// A kernel with 3 input channels is drawn in colour, each channel mapped from −peak (0) to
/// +peak (255) where peak is the largest |weight|. A kernel with one input channel, or one
/// chosen input channel, is drawn blue (negative) to red (positive).
/// @param kernel [kh, kw, in, out] weights.
/// @param input_channel −1 to use all inputs (requires in = 1 or 3); otherwise the input channel to show.
/// @param columns Tiles per line.
/// @param title Sheet title.
/// @return The diagram; the row note gives the shared peak.
/// @throws std::invalid_argument For a kernel that is not rank 4, non-finite or all-zero weights, or an invalid input channel.
/// @par Example
/// @code
/// const auto d = dm::nn::plot_conv_filters(dm::nn::ones({3, 3, 1, 2}));
/// std::println("{}", d.to_svg().find(">f1<") != std::string::npos); // true
/// @endcode
/// @par References
/// - M. D. Zeiler and R. Fergus (2014). Visualizing and understanding convolutional networks. ECCV, 818–833.
/// @see plot_feature_maps(), graphics::image_sheet()
[[nodiscard]] graphics::Diagram plot_conv_filters(const Tensor& kernel, int input_channel = -1, std::size_t columns = 8,
                                                  const std::string& title = "Convolution filters");

/// @brief Channels of one layer's feature map chosen for display.
struct FeatureMapSelection {
  std::vector<std::size_t> channels;  ///< Displayed channels, strongest mean activation first.
  double peak{};                      ///< Largest value in the layer (the row's scale).
  std::size_t silent{};               ///< Channels that are zero everywhere.
};

/// @brief Picks the @p count channels of an [H, W, C] (or [1, H, W, C]) feature map with the largest
///        mean activation (ties: lower index first) and counts all-zero channels.
/// @param activation Feature map for one input.
/// @param count Channels to keep (at most C).
/// @return The selection.
/// @throws std::invalid_argument For a bad shape or non-finite values.
/// @par Example
/// @code
/// const auto s = dm::nn::select_feature_maps(dm::nn::from_vector(std::vector<double>{0, 1, 0, 3}, {1, 2, 2}), 1);
/// std::println("{} {} {}", s.channels[0], s.peak, s.silent); // 1 3 1
/// @endcode
/// @see plot_feature_maps()
[[nodiscard]] FeatureMapSelection select_feature_maps(const Tensor& activation, std::size_t count);

/// @brief Draws, for one input, the strongest channels of chosen layers: one row per layer,
///        tiles labelled "cN" by channel index, each row on its own scale from 0 (or −peak for
///        signed maps) to the layer's peak.
///
/// Every tile is drawn the same size, so deep low-resolution maps line up with early ones.
/// Each row note reads "peak P; S of C channels silent".
/// @param layers (name, activation [H, W, C] or [1, H, W, C]) pairs, in network order.
/// @param channels Channels shown per layer.
/// @param title Sheet title.
/// @return The diagram.
/// @throws std::invalid_argument If layers is empty or a map is malformed.
/// @par Example
/// @code
/// const auto d = dm::nn::plot_feature_maps({{"conv1", dm::nn::ones({4, 4, 3})}}, 2);
/// std::println("{}", d.to_svg().find("0 of 3 channels silent") != std::string::npos); // true
/// @endcode
/// @see select_feature_maps(), plot_conv_filters()
[[nodiscard]] graphics::Diagram plot_feature_maps(const std::vector<std::pair<std::string, Tensor>>& layers, std::size_t channels = 8,
                                                  const std::string& title = "Feature maps");

} // namespace datamunge::nn
