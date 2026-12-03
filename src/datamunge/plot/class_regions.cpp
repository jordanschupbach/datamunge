/// @file class_regions.cpp
/// @brief graphics::add_class_regions(): a wrapper over the C class-region shading
///        (class_regions.h) with a trampoline that carries classifier exceptions across C.

#include <datamunge/plot/class_regions.hpp>

#include "detail/builder.hpp"

#include <cstddef>
#include <functional>

namespace datamunge::graphics {
namespace {

using Classifier = std::function<std::size_t(double, double)>;

/// @brief C row classifier calling the C++ one point by point; an exception is held for
///        base::check(), with the points before it counted in @p done.
datamunge_status classify_trampoline(void* user, const double* x, std::size_t n, double y, std::size_t* out_classes,
                                     std::size_t* done) noexcept {
  *done = 0;
  return base::guard([&] {
    const Classifier& classify = *static_cast<const Classifier*>(user);
    for (std::size_t i = 0; i < n; ++i) {
      out_classes[i] = classify(x[i], y);
      *done = i + 1;
    }
  });
}

} // namespace

void add_class_regions(RPlot& plot, const std::function<std::size_t(double, double)>& classify,
                       const std::array<double, 4>& box, std::size_t resolution, const std::vector<RGB>& fills) {
  detail::Builder b(plot);
  base::check(datamunge_plot_add_class_regions(b.c(), &classify_trampoline, const_cast<Classifier*>(&classify), box[0],
                                               box[1], box[2], box[3], resolution, detail::c(fills), fills.size()));
}

} // namespace datamunge::graphics
