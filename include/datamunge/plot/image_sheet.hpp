#pragma once
/// @file image_sheet.hpp
/// @brief Labelled image sheets: rows of small images (grey, RGB or signed) that share a colour
///        scale within a row, for filters, feature maps, saliency maps and reconstructions.

#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief One image of a sheet: row-major values, height × width × channels (1 or 3).
struct SheetImage {
  std::size_t height{};        ///< Rows.
  std::size_t width{};         ///< Columns.
  std::size_t channels{1};     ///< 1 (grey or signed) or 3 (RGB).
  std::vector<double> values;  ///< height·width·channels values, channel fastest.
  std::string label;           ///< Caption under the tile (may be empty).
};

/// @brief How a sheet row maps values to colour.
enum class SheetScale {
  Grey,     ///< low → black, high → white (RGB images: per channel).
  Signed,   ///< Blue–white–red, white at zero, ±max(|low|, |high|) at the ends.
  Heat,     ///< Sequential palette from low (light) to high (dark).
};

/// @brief One labelled row of a sheet; all its images share one colour scale.
struct SheetRow {
  std::string label;                 ///< Row heading on the left (e.g. a layer name).
  std::string note;                  ///< Small text under the heading (e.g. the scale used).
  std::vector<SheetImage> images;    ///< Tiles, left to right (wrapped after ImageSheetOptions::columns).
  double low{0};                     ///< Value at the low end of the scale.
  double high{1};                    ///< Value at the high end (must exceed low).
  SheetScale scale{SheetScale::Grey};///< Colour mapping.
};

/// @brief Options for image_sheet().
struct ImageSheetOptions {
  std::string title;           ///< Sheet title (empty for none).
  std::size_t columns{8};      ///< Tiles per line before wrapping within a row.
  double tile{1.0};            ///< Tile side in diagram units (every tile is drawn this size, whatever its resolution).
  std::size_t max_side{32};    ///< Larger images are average-pooled to at most this many cells per side (bounds SVG size).
  double label_width{2.6};     ///< Width reserved for row headings, in diagram units.
  std::size_t levels{32};      ///< Colour steps per scale (0 or 1: continuous); fewer steps merge more cells and shrink the SVG.
};

/// @brief Draws rows of images as an equal-aspect sheet. Each tile is scaled to the same side
///        whatever its pixel resolution, so maps from different layers line up; values are
///        clipped to the row's [low, high] and rounded to ImageSheetOptions::levels colour steps.
///        Neighbouring cells of identical colour in a pixel row are merged.
/// @param rows Rows (at least one image overall).
/// @param options Title, wrapping and tile size.
/// @return The diagram.
/// @throws std::invalid_argument For a malformed image (size mismatch, zero side, channels not 1 or 3), non-finite values, high ≤ low, or zero columns or max_side.
/// @par Example
/// @code
/// dm::graphics::SheetRow row{.label = "layer", .images = {{2, 2, 1, {0, 1, 1, 0}, "c0"}}};
/// std::println("{}", dm::graphics::image_sheet({row}).to_svg().find(">c0<") != std::string::npos); // true
/// @endcode
/// @see Diagram, nn::plot_feature_maps(), nn::plot_conv_filters()
[[nodiscard]] Diagram image_sheet(const std::vector<SheetRow>& rows, const ImageSheetOptions& options = {});

/// @brief Average-pools a single-image grid to at most @p max_side cells per side (blocks of
///        ceil(side / max_side) pixels; edge blocks average what they cover).
/// @param image Image to reduce.
/// @param max_side Largest side kept.
/// @return The reduced image (unchanged if already small enough).
/// @throws std::invalid_argument If max_side is zero or the image is malformed.
/// @par Example
/// @code
/// const auto r = dm::graphics::pool_image({4, 4, 1, std::vector<double>(16, 2.0)}, 2);
/// std::println("{} {} {}", r.height, r.width, r.values[0]); // 2 2 2
/// @endcode
/// @see image_sheet()
[[nodiscard]] SheetImage pool_image(const SheetImage& image, std::size_t max_side);

} // namespace datamunge::graphics
