/// @file fields.cpp
/// @brief C++ plot and callback adapters for native field geometries.
#include <datamunge/plot/fields.hpp>
#include <datamunge/plot/fields.h>

#include "detail/builder.hpp"

#include <datamunge/base/alloc.h>
#include <memory>

namespace datamunge::graphics {
namespace {

/// @brief Calls the C++ field and retains exceptions for base::check().
datamunge_plot_FieldVector evaluate(void* user, double x, double y, datamunge_status* error) noexcept {
  datamunge_plot_FieldVector vector{};
  const auto status = base::guard([&] {
    const auto value = (*static_cast<const VectorField2D*>(user))(x, y);
    vector = {value[0], value[1]};
  });
  if (status != DATAMUNGE_OK) *error = status;
  return vector;
}

/// @brief Borrows a packed vector of two-coordinate observations.
datamunge_cmat_f64 coordinate_view(const std::vector<std::array<double, 2>>& points) noexcept {
  static_assert(sizeof(std::array<double, 2>) == 2 * sizeof(double));
  return datamunge_cmat_f64_of(points.empty() ? nullptr : points.front().data(), points.size(), 2);
}

} // namespace

double add_vector_field(RPlot& plot, const VectorField2D& field, const std::array<double, 4>& box, std::size_t n,
                        RGBA color, double fill) {
  detail::Builder builder(plot);
  double scale;
  base::check(datamunge_plot_add_vector_field(builder.c(), &evaluate, const_cast<VectorField2D*>(&field),
      box.data(), n, detail::c(color), fill, &scale));
  return scale;
}

std::array<std::vector<double>, 2> streamline(const VectorField2D& field, std::array<double, 2> start,
                                              const std::array<double, 4>& box, double step, std::size_t max_steps) {
  datamunge_plot_Streamline path{};
  const auto status = datamunge_plot_streamline(&evaluate, const_cast<VectorField2D*>(&field),
      start.data(), box.data(), step, max_steps, &path);
  const std::unique_ptr<double, decltype(&datamunge_free)> owned(path.x, datamunge_free);
  base::check(status);
  return {{{path.x, path.x + path.count}, {path.y, path.y + path.count}}};
}

std::size_t add_streamlines(RPlot& plot, const VectorField2D& field, const std::array<double, 4>& box, std::size_t n,
                            RGBA color) {
  detail::Builder builder(plot);
  std::size_t count;
  base::check(datamunge_plot_add_streamlines(builder.c(), &evaluate, const_cast<VectorField2D*>(&field),
      box.data(), n, detail::c(color), &count));
  return count;
}

double biplot_scale(const std::vector<std::array<double, 2>>& scores, const std::vector<std::array<double, 2>>& loadings,
                    double share) {
  return datamunge_plot_biplot_scale(coordinate_view(scores), coordinate_view(loadings), share);
}

RPlot& add_biplot_arrows(RPlot& plot, const std::vector<std::array<double, 2>>& loadings,
                         const std::vector<std::string>& labels, double scale, RGBA color) {
  detail::Builder builder(plot);
  const detail::TextArray text(labels);
  base::check(datamunge_plot_add_biplot_arrows(builder.c(), coordinate_view(loadings),
      text.data(), text.size(), scale, detail::c(color)));
  return plot;
}

} // namespace datamunge::graphics
