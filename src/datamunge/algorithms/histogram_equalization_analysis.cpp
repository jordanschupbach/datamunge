/// @file histogram_equalization_analysis.cpp
/// @brief Grayscale image plot (wrapper over datamunge/algorithms/histogram_equalization_analysis.h).
#include <datamunge/algorithms/histogram_equalization_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
graphics::RPlot equalization_image_plot(const EqualizationImage& image, std::string title, std::size_t max_pixels) {
  std::vector<const int*> pointers;
  std::vector<std::size_t> sizes;
  pointers.reserve(image.size());
  sizes.reserve(image.size());
  for (const auto& row : image) {
    pointers.push_back(row.data());
    sizes.push_back(row.size());
  }
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_equalization_image_plot(b.c(), pointers.data(), sizes.data(), image.size(),
                                                             datamunge_text{title.data(), title.size()}, max_pixels));
  }
  return p;
}
} // namespace datamunge::algorithms
