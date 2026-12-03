/// @file som_plots.cpp
/// @brief SOM U-matrix, component planes and hit counts (wrapper over som_plots.h).

#include <datamunge/algorithms/som_plots.hpp>

#include <datamunge/algorithms/som_plots.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

namespace datamunge::algorithms {

namespace {
/// @brief Borrowed C view of a codebook (valid while @p s and @p rows live).
datamunge_algorithms_SOMCodebookView view(const SelfOrganizingMap& s, const std::vector<datamunge_cvec_f64>& rows) noexcept {
  return {s.rows, s.cols, s.dim, rows.data(), rows.size()};
}

/// @brief A grid of rows x cols values from a library-allocated row-major array (released here).
template <class T>
std::vector<std::vector<T>> grid(T* data, std::size_t rows, std::size_t cols) {
  base::CBuffer<T> owned(data);
  std::vector<std::vector<T>> out;
  out.reserve(rows);
  for (std::size_t r = 0; r < rows; ++r) out.emplace_back(data + r * cols, data + (r + 1) * cols);
  return out;
}
} // namespace

std::vector<std::vector<double>> som_u_matrix(const SelfOrganizingMap& s) {
  const auto rows = graphics::detail::rows(s.weights);
  const auto v = view(s, rows);
  double* u = nullptr;
  base::check(datamunge_algorithms_som_u_matrix(&v, &u));
  return grid(u, s.rows, s.cols);
}

std::vector<std::vector<std::size_t>> som_hit_counts(const SelfOrganizingMap& s, const std::vector<std::vector<double>>& data) {
  const auto rows = graphics::detail::rows(s.weights);
  const auto inputs = graphics::detail::rows(data);
  const auto v = view(s, rows);
  std::size_t* h = nullptr;
  base::check(datamunge_algorithms_som_hit_counts(&v, inputs.data(), inputs.size(), &h));
  return grid(h, s.rows, s.cols);
}

graphics::RPlot plot_som_u_matrix(const SelfOrganizingMap& s) {
  const auto rows = graphics::detail::rows(s.weights);
  const auto v = view(s, rows);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_algorithms_plot_som_u_matrix(b.c(), &v));
  return p;
}

graphics::RLayout plot_som_component_planes(const SelfOrganizingMap& s, const std::vector<std::string>& names, std::size_t columns) {
  const auto rows = graphics::detail::rows(s.weights);
  const auto v = view(s, rows);
  const graphics::detail::TextArray t(names);
  std::size_t layout_rows = 0, layout_cols = 0;
  base::check(datamunge_algorithms_som_component_grid(&v, t.size(), columns, &layout_rows, &layout_cols));
  auto layout = graphics::RLayout::create(layout_rows, layout_cols);
  for (std::size_t k = 0; k < s.dim; ++k) {
    auto p = graphics::RPlot::create();
    {
      graphics::detail::Builder b(p);
      base::check(datamunge_algorithms_plot_som_component_plane(b.c(), &v, t.data(), t.size(), k));
    }
    layout.add(p);
  }
  return layout;
}

graphics::RPlot plot_som_hits(const SelfOrganizingMap& s, const std::vector<std::vector<double>>& data, const std::vector<int>& labels) {
  const auto rows = graphics::detail::rows(s.weights);
  const auto inputs = graphics::detail::rows(data);
  const auto v = view(s, rows);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_algorithms_plot_som_hits(b.c(), &v, inputs.data(), inputs.size(), labels.data(), labels.size()));
  return p;
}

} // namespace datamunge::algorithms
