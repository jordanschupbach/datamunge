#pragma once
/// @file occlusion_plots.hpp
/// @brief Occlusion sensitivity drawn as an image sheet: the inputs, the score drop at every
///        patch position, and the per-pixel mean drop, on one signed scale.

#include <datamunge/nn/occlusion.hpp>
#include <datamunge/plot/image_sheet.hpp>

#include <string>
#include <vector>

namespace datamunge::nn {

/// @brief Draws an occlusion experiment as three rows of tiles, one column per input:
///        the input (grey), the drop in the target score at each patch position (a coarse grid with
///        one cell per patch anchor, so the sliding patch's effect is read directly), and the
///        coverage-averaged drop per pixel. Both drop rows share one blue–white–red scale of ±M,
///        where M is the largest |drop|; red means occluding there lowers the score.
///
/// Row notes: "±M; largest drop D (LABEL)" for the patch grid and "P% of pixels positive" for the
/// pixel means.
/// @param input The [N, H, W, C] batch passed to models::OcclusionSensitivity() (C = 1 or 3), drawn on its own range.
/// @param out Result of models::OcclusionSensitivity() for that batch.
/// @param input_labels Column captions (empty: "0", "1", …).
/// @param title Sheet title.
/// @return The diagram.
/// @throws std::invalid_argument If out is unpopulated, input does not match it, or the labels do not match the inputs.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// namespace m = n::models;
/// const auto x = n::ones({1, 4, 4, 1});
/// const auto out = m::OcclusionSensitivity(x, n::zeros(x.shape()), n::zeros({1}, n::DType::Int32), {2, 2, 2, 2}, 4,
///                                          [](const n::Tensor& p) { const auto s = n::sum(p, {1, 2, 3}); return n::stack({s, -s}, 1); });
/// std::println("{}", n::plot_occlusion(x, out).to_svg().find("±4; largest drop 4") != std::string::npos); // true
/// @endcode
/// @par References
/// - M. D. Zeiler and R. Fergus (2014). Visualizing and understanding convolutional networks. ECCV, 818–833.
/// @see models::OcclusionSensitivity(), graphics::image_sheet()
[[nodiscard]] graphics::Diagram plot_occlusion(const Tensor& input, const models::OcclusionOutput& out, const std::vector<std::string>& input_labels = {},
                                               const std::string& title = "Occlusion sensitivity");

} // namespace datamunge::nn
