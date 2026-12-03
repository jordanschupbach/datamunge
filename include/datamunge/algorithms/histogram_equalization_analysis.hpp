#pragma once
/// @file histogram_equalization_analysis.hpp
/// @brief Bounded original equalization fixture, exact16-bin summaries and native grayscale views.
#include <datamunge/algorithms/histogram_equalization.hpp>
#include <datamunge/algorithms/histogram_equalization_analysis.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/plot.hpp>
#include <string>
#include <cstdint>
namespace datamunge::algorithms {
/// @brief Generate the original low-contrast modular pattern with values96..159.
/// Value(i,j)=96+((7i+5j)mod64), computed with reduced indices to avoid overflow.
/// At64x64 each level appears64times. This is a deterministic synthetic fixture,
/// not a photograph or noise model. Geometry/caps precede all allocation.
/// @param rows Row count, default64, zero allowed.
/// @param columns Column count, default64, zero allowed; no-row output has no stored width.
/// @param options Complete row/pixel caps, default1m each; zero disables either.
/// @return Owned rectangular pattern in original row order.
/// @throws std::length_error On geometry/caps/container limits.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto x=dm::algorithms::equalization_pattern(2,2);
/// std::print("{} {}\n",x[0][0],x[1][1]); // 96 108
/// @endcode
/// @see histogram_equalize_trace()
inline EqualizationImage equalization_pattern(
    std::size_t         rows    = 64,
    std::size_t         columns = 64,
    EqualizationOptions options = {}) {
  (void)equalization_detail::dimensions(rows, columns, options);
  if (rows == 0) return {};
  EqualizationImage   out(rows, std::vector<int>(columns));
  std::vector<int*>   pointers;
  pointers.reserve(rows);
  for (auto& row : out)
    pointers.push_back(row.data());
  base::check(datamunge_algorithms_equalization_pattern(
      rows, columns, {options.max_rows, options.max_pixels}, pointers.data()));
  return out;
}
/// @brief Sum256 supplied level counts into16 exact contiguous16-level bins.
/// Bin0 covers0..15, bin15 covers240..255; no normalization or floating conversion.
/// Fixed work/storage, no allocation, retained references or shared state.
/// @param histogram Borrowed arbitrary size_t counts by level0..255.
/// @return Owned exact coarse counts, index0..15.
/// @throws std::length_error On any grouped count overflow.
/// @par Example
/// @code
/// const auto t=dm::algorithms::histogram_equalize_trace({{0,15,16,255}});
/// std::print("{}\n",dm::algorithms::equalization_hist16(t.histogram)[0]); // 2
/// @endcode
/// @see EqualizationTrace
inline std::array<std::size_t, 16> equalization_hist16(
    const std::array<std::size_t, 256>& histogram) {
  std::array<std::size_t, 16> out{};
  base::check(datamunge_algorithms_equalization_hist16(histogram.data(), out.data()));
  return out;
}
/// @brief Build a native grayscale grid view with a shared fixed0..255 palette scale.
/// Clamps pixel values for display and transposes row-major data to RPlot's
/// x-column/y-row convention. Original row0 appears at the top; axes are hidden.
/// Returns actual grid polygons. Data preparation and render storage are
/// O(rows+columns+pixels).
/// Image cells follow the plot panel geometry; callers choose layout dimensions.
/// No input references retained. Complete display cap precedes grid allocation.
/// @param image Borrowed rectangular image, both dimensions at least2.
/// @param title Owned display title, empty allowed.
/// @param max_pixels Complete display-cell cap, default16384; zero disables optional policy.
/// @return Owned native plot with one polygon series per pixel and fixed grayscale limits.
/// @throws std::invalid_argument On ragged shape or dimensions below2.
/// @throws std::length_error On geometry/display cap/container limits.
/// @throws std::bad_alloc On plot/grid allocation.
/// @par Example
/// @code
/// const auto p=dm::algorithms::equalization_image_plot({{0,255},{255,0}},"checker");
/// std::print("{}\n",p.series().size()); // 4
/// @endcode
/// @see graphics::RPlot::image(), equalization_pattern()
graphics::RPlot equalization_image_plot(
    const EqualizationImage& image,
    std::string              title,
    std::size_t              max_pixels = 16384);
} // namespace datamunge::algorithms
