/// @file compositional_plots.cpp
/// @brief C++ adapters for the native compositional plot builders.

#include <datamunge/stats/compositional_plots.hpp>
#include <datamunge/stats/compositional_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

/// @brief View conversions for compositional plot builders.
namespace {

/// @brief Borrows a row-major C++ matrix.
/// @param matrix Matrix owning the observations or partition.
/// @return View valid while the source storage remains alive.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& matrix) {
  return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
}

} // namespace

graphics::RPlot plot_ternary(const linalg::DenseMatrix<double>& x, const std::array<std::string, 3>& parts,
                            const std::vector<std::string>& groups, double level) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const datamunge_text corners[] = {
      datamunge_text_n(parts[0].data(), parts[0].size()),
      datamunge_text_n(parts[1].data(), parts[1].size()),
      datamunge_text_n(parts[2].data(), parts[2].size())};
  const graphics::detail::TextArray labels(groups);
  base::check(datamunge_stats_plot_ternary(builder.c(), view(x), corners, labels.data(), labels.size(), level));
  return plot;
}

graphics::RPlot plot_clr_biplot(const linalg::DenseMatrix<double>& x, const std::vector<std::string>& parts,
                               const std::vector<std::string>& groups) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray names(parts), labels(groups);
  base::check(datamunge_stats_plot_clr_biplot(builder.c(), view(x), names.data(), names.size(),
                                            labels.data(), labels.size()));
  return plot;
}

graphics::RPlot plot_balance_dendrogram(const linalg::DenseMatrix<double>& x,
                                       const linalg::DenseMatrix<double>& partition,
                                       const std::vector<std::string>& parts,
                                       const std::vector<std::string>& groups) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray names(parts), labels(groups);
  base::check(datamunge_stats_plot_balance_dendrogram(builder.c(), view(x), view(partition), names.data(),
                                                    names.size(), labels.data(), labels.size()));
  return plot;
}

} // namespace datamunge::stats
