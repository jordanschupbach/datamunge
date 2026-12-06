#pragma once
/// @file reconstruction_plots.hpp
/// @brief Inputs beside their reconstructions with the per-sample error, for any autoencoder,
///        denoiser or inpainting model.

#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief Which samples a reconstruction sheet shows.
enum class ReconstructionSelection {
  First,         ///< The first `count` samples.
  Worst,         ///< The `count` largest errors, worst first.
  Best,          ///< The `count` smallest errors, best first.
  BestAndWorst,  ///< The best ⌈count/2⌉ then the worst ⌊count/2⌋.
};

/// @brief Options for plot_reconstructions().
struct ReconstructionOptions {
  std::vector<std::string> labels;                        ///< One label per sample (empty: its index).
  std::size_t count{10};                                  ///< Samples shown.
  ReconstructionSelection select{ReconstructionSelection::First};
  std::string title;                                      ///< Sheet title.
  double low{0};                                          ///< Pixel value drawn black.
  double high{1};                                         ///< Pixel value drawn white.
};

/// @brief Mean squared error of each reconstruction against its input.
/// @param inputs N inputs of equal length.
/// @param outputs N reconstructions, same lengths.
/// @return N errors.
/// @throws std::invalid_argument For mismatched or empty sizes, or non-finite values.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::reconstruction_errors({{0, 1}}, {{0, 0}})[0]); // 0.5
/// @endcode
/// @see plot_reconstructions()
[[nodiscard]] std::vector<double> reconstruction_errors(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& outputs);

/// @brief Indices chosen by @p select from @p errors. Ascending ranks keep input order on
///        ties, and worst-first reverses that order.
/// @param errors Per-sample errors.
/// @param count Samples wanted (capped at the number of samples).
/// @param select Selection rule.
/// @return Chosen indices in display order.
/// @par Example
/// @code
/// const auto i = dm::graphics::select_reconstructions({3, 1, 2}, 2, dm::graphics::ReconstructionSelection::BestAndWorst);
/// std::println("{} {}", i[0], i[1]); // 1 0
/// @endcode
/// @see plot_reconstructions()
[[nodiscard]] std::vector<std::size_t> select_reconstructions(const std::vector<double>& errors, std::size_t count, ReconstructionSelection select);

/// @brief Draws three rows for the selected samples: the inputs, the reconstructions (each
///        captioned with its MSE) and the absolute difference on a heat scale shared by all
///        shown samples, captioned with the sample's error rank (1 = best).
///
/// Row notes: the input row gives "N samples; mean MSE m", the reconstruction row
/// "captions: MSE; ranks a–b of N", and the difference row the largest |difference| (its scale).
/// @param inputs N grey images, height × width each.
/// @param outputs N reconstructions.
/// @param height Image rows.
/// @param width Image columns.
/// @param options Labels, selection, count, title and grey range.
/// @return The diagram.
/// @throws std::invalid_argument As reconstruction_errors(), or if the images are not height × width or labels mismatch.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_reconstructions({{0, 1, 1, 0}}, {{0, 1, 0, 0}}, 2, 2);
/// std::println("{}", d.to_svg().find(">0.25<") != std::string::npos); // true
/// @endcode
/// @see reconstruction_errors(), image_sheet()
[[nodiscard]] Diagram plot_reconstructions(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& outputs,
                                           std::size_t height, std::size_t width, const ReconstructionOptions& options = {});

} // namespace datamunge::graphics
