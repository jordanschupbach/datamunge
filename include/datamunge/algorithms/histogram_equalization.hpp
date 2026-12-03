#pragma once
/// @file histogram_equalization.hpp
/// @brief Checked rectangular clamped-byte equalization with actual CDF/mapping/output histograms.
#include <datamunge/algorithms/histogram_equalization.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
namespace datamunge::algorithms {
/// @brief Owned row-major grayscale integer rows, with values clamped by equalization on read.
/// Rectangular shape is required, including all zero-width rows. Empty images are
/// allowed. Integers are not normalized floats or RGB channels; no storage/view borrowing.
/// @par Example
/// @code
/// const dm::algorithms::EqualizationImage x{{100,101},{102,103}};
/// std::print("{}\n",x.size()); // 2
/// @endcode
/// @see histogram_equalize()
using EqualizationImage = std::vector<std::vector<int>>;
/// @brief Complete rectangular row/pixel caps for the owned diagnostic entry point.
/// Each zero disables its policy; row objects and pixels are separate units.
/// Limits are not bytes/peak RAM and exclude fixed256-entry diagnostics/capacities.
/// Shapes and representability are checked before policy caps or output allocation.
/// @par Example
/// @code
/// const dm::algorithms::EqualizationOptions o;
/// std::print("{}\n",o.max_pixels); // 1000000
/// @endcode
/// @see histogram_equalize_trace()
struct EqualizationOptions {
  std::size_t max_rows{1000000};   ///< Complete row-object cap, default1m; zero disables.
  std::size_t max_pixels{1000000}; ///< Complete rows*columns cap, default1m; zero disables.
};
/// @brief Selected actual producing histogram/CDF/map/output visits, not elapsed time.
/// clamped_pixels counts distinct input locations outside0..255, once in the
/// histogram pass, not both clamp reads. Other fields exclude validation,
/// allocation and diagnostic storage/bookkeeping; counts are not total FLOPs.
/// @par Example
/// @code
/// const auto t=dm::algorithms::histogram_equalize_trace({{-1,256}});
/// std::print("{}\n",t.work.clamped_pixels); // 2
/// @endcode
/// @see EqualizationTrace
struct EqualizationWork {
  std::size_t histogram_pixels{0}; ///< Actual input positions counted into histogram.
  std::size_t clamped_pixels{0};   ///< Actual input locations outside0..255.
  std::size_t cdf_bins{0};         ///< Actual cumulative-count bins,256 even for empty input.
  std::size_t mapping_bins{0};     ///< Actual mapping entries computed,256.
  std::size_t output_pixels{0};    ///< Actual locations mapped and counted into output histogram.
};
/// @brief Owned output and actual fixed-size CDF/mapping tables from one producing execution.
/// No replay or per-pixel history. Integer counts are exact size_t values; the
/// map retains the legacy double formula and half-up conversion, not a rational
/// certificate. Constant/empty input uses the identity mapping; the output still
/// clamps any out-of-range input. All arrays and image rows copy independently.
/// @par Example
/// @code
/// const auto t=dm::algorithms::histogram_equalize_trace({{100,100,101,102}});
/// std::print("{} {}\n",t.cdf_min,t.mapping[101]); // 2 128
/// @endcode
/// @see histogram_equalize_trace(), EqualizationWork
struct EqualizationTrace {
  EqualizationImage image; ///< Actual owned mapped/clamped output, same rectangular shape.
  std::array<std::size_t, 256> histogram{}; ///< Actual input counts after clamping to0..255.
  std::array<std::size_t, 256> cdf{};       ///< Actual inclusive cumulative counts.
  std::array<int, 256> mapping{}; ///< Actual per-level lookup table, including unoccupied levels.
  std::array<std::size_t, 256>
                   output_histogram{};     ///< Counts read directly from actual mapped pixels.
  std::size_t      rows{0};                ///< Complete input/output row count.
  std::size_t      columns{0};             ///< Complete rectangular width,zero when no rows.
  std::size_t      pixels{0};              ///< Checked rows*columns.
  std::size_t      cdf_min{0};             ///< First nonzero CDF count,zero for no pixels.
  bool             identity_mapping{true}; ///< Empty or only one occupied clamped level.
  EqualizationWork work;                   ///< Selected actual producing visits.
};
/// @brief Private shape admission and shared actual histogram/mapping/output kernel.
namespace equalization_detail {
/// @brief Check complete dimensions and optional row/pixel policies without allocation.
/// @param rows Complete row count.
/// @param columns Complete rectangular column count.
/// @param options Optional full row/pixel limits.
/// @return Exact rows*columns.
/// @throws std::length_error On pixel overflow or complete row/pixel caps.
inline std::size_t dimensions(std::size_t rows, std::size_t columns, EqualizationOptions options) {
  std::size_t pixels = 0;
  base::check(datamunge_algorithms_equalization_dimensions(rows, columns, {options.max_rows, options.max_pixels}, &pixels));
  return pixels;
}
/// @brief Validate all row widths and checked geometry before caps or allocation.
/// @param image Borrowed integer rows.
/// @param options Complete row/pixel policies.
/// @return Complete safe pixel count.
/// @throws std::invalid_argument On any ragged row, including a nonempty row after an empty first.
/// @throws std::length_error On pixel overflow or complete row/pixel caps.
inline std::size_t geometry(const EqualizationImage& image, EqualizationOptions options) {
  std::vector<std::size_t> sizes;
  sizes.reserve(image.size());
  for (const auto& row : image)
    sizes.push_back(row.size());
  std::size_t pixels = 0;
  base::check(datamunge_algorithms_equalization_geometry(sizes.data(), sizes.size(), {options.max_rows, options.max_pixels},
                                                         &pixels));
  return pixels;
}
/// @brief Produce one shared equalization and actual fixed-size diagnostics without replay.
/// @param image Borrowed rectangular integer rows; validated here before caps/allocation.
/// @param options Complete row/pixel policies.
/// @return Owned mapped output, actual tables and selected work.
/// @throws std::invalid_argument On ragged input.
/// @throws std::length_error On geometry/policy/container size limits.
/// @throws std::bad_alloc On output allocation failure.
inline EqualizationTrace execute(const EqualizationImage& image, EqualizationOptions options) {
  std::vector<const int*>  pointers;
  std::vector<std::size_t> sizes;
  pointers.reserve(image.size());
  sizes.reserve(image.size());
  for (const auto& row : image) {
    pointers.push_back(row.data());
    sizes.push_back(row.size());
  }
  datamunge_algorithms_EqualizationTrace c{};
  base::check(datamunge_algorithms_histogram_equalize_trace(pointers.data(), sizes.data(), image.size(),
                                                            {options.max_rows, options.max_pixels}, &c));
  base::Handle<datamunge_algorithms_EqualizationTrace, datamunge_algorithms_EqualizationTrace_free> owned(&c);
  EqualizationTrace t;
  t.rows    = c.rows;
  t.columns = c.columns;
  t.pixels  = c.pixels;
  t.image.reserve(c.rows);
  for (std::size_t i = 0; i < c.rows; ++i)
    t.image.emplace_back(c.image ? c.image + i * c.columns : nullptr, c.image ? c.image + (i + 1) * c.columns : nullptr);
  for (std::size_t v = 0; v < 256; ++v) {
    t.histogram[v]        = c.histogram[v];
    t.cdf[v]              = c.cdf[v];
    t.mapping[v]          = c.mapping[v];
    t.output_histogram[v] = c.output_histogram[v];
  }
  t.cdf_min               = c.cdf_min;
  t.identity_mapping      = c.identity_mapping != 0;
  t.work.histogram_pixels = c.work.histogram_pixels;
  t.work.clamped_pixels   = c.work.clamped_pixels;
  t.work.cdf_bins         = c.work.cdf_bins;
  t.work.mapping_bins     = c.work.mapping_bins;
  t.work.output_pixels    = c.work.output_pixels;
  return t;
}
} // namespace equalization_detail
/// @brief Apply the preserved discrete CDF-min grayscale map after checking rectangular shape.
/// Values are clamped to0..255 before both histogram and mapping reads. For
/// nonconstant data, map(v)=clamp((cdf(v)-cdf_min)/(N-cdf_min)*255), converted
/// by int(value+.5). Arithmetic uses double as in the legacy implementation.
/// Constant images retain their clamped level, empty shapes retain their rows;
/// both use an identity lookup. In exact arithmetic nonconstant occupied endpoints map to0and255; double
/// conversions can lose count distinctions above2^53.
/// Discrete output need not be uniform and occupied levels can merge through
/// rounding; no claim to maximize contrast or reveal new information is made.
/// O(rows+N+256) work/O(rows+N) output plus fixed256-entry tables. No optional
/// policy caps; exact geometry checks precede allocation. No input mutation,
/// retained references or shared mutable state. Color/local/adaptive methods are
/// outside this fixed global grayscale transformation.
/// @param image Borrowed rectangular integer image; empty/zero-width rows allowed.
/// @return Owned mapped image, preserving shape.
/// @throws std::invalid_argument On ragged input before output allocation.
/// @throws std::length_error On geometry/container count limits.
/// @throws std::bad_alloc On output allocation failure.
/// @par Example
/// @code
/// const auto x=dm::algorithms::histogram_equalize({{100,100,101,102}});
/// std::print("{} {} {}\n",x[0][0],x[0][2],x[0][3]); // 0 128 255
/// @endcode
/// @par References
/// - OpenCV official tutorial, Histograms2: Histogram Equalization,
///   https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html .
///   This implementation preserves its own constant/clamping/rounding policy.
/// @see histogram_equalize_trace(), EqualizationTrace
inline EqualizationImage histogram_equalize(const EqualizationImage& image) {
  return equalization_detail::execute(image, {0, 0}).image;
}
/// @brief Capture actual counts, inclusive CDF, lookup mapping and output counts from one pass pair.
/// Same numerical/clamping/identity semantics as histogram_equalize(), with
/// complete row/pixel limits before output allocation. Diagnostics have fixed
///256-bin storage, so no unbounded history/capture cap is needed. Output remains
/// O(rows+N), with no replay or retained input references; copying is deep.
/// @param image Borrowed rectangular integer rows.
/// @param options Complete row/pixel caps, default1m each; zero disables either policy.
/// @return Owned actual diagnostics, mapped output and selected work.
/// @throws std::invalid_argument On ragged shape before caps/allocation.
/// @throws std::length_error On complete geometry/row/pixel/container limits.
/// @throws std::bad_alloc On output allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::histogram_equalize_trace({{7,7}}, {1,2});
/// std::print("{} {}\n",t.identity_mapping,t.image[0][0]); // true 7
/// @endcode
/// @see EqualizationTrace, histogram_equalize()
inline EqualizationTrace histogram_equalize_trace(
    const EqualizationImage& image,
    EqualizationOptions      options = {}) {
  return equalization_detail::execute(image, options);
}
} // namespace datamunge::algorithms
