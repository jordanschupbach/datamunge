/// @file spectral_plots.cpp
/// @brief C++ adapters for native spectral diagnostics.

#include <datamunge/stats/spectral_plots.hpp>

#include <datamunge/stats/spectral_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

/// @brief View conversions for the native spectral diagnostics.
namespace {

/// @brief Borrows a row-major matrix for a native call.
datamunge_cmat_f64 matrix(const linalg::DenseMatrix<double>& values) {
  return datamunge_cmat_f64_of(values.data().data(), values.rows(), values.cols());
}

} // namespace

std::vector<double> normalized_laplacian_spectrum(const linalg::DenseMatrix<double>& affinity) {
  std::vector<double> values(affinity.rows());
  base::check(datamunge_stats_normalized_laplacian_spectrum(matrix(affinity),
      datamunge_vec_f64_of(values.data(), values.size())));
  return values;
}

std::size_t eigengap_index(const std::vector<double>& eigenvalues, std::size_t max_k) {
  std::size_t out{};
  base::check(datamunge_stats_eigengap_index(datamunge_cvec_f64_of(eigenvalues.data(), eigenvalues.size()), max_k, &out));
  return out;
}

graphics::RPlot plot_eigengap(const std::vector<double>& eigenvalues, std::size_t max_k) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_eigengap(builder.c(),
      datamunge_cvec_f64_of(eigenvalues.data(), eigenvalues.size()), max_k));
  return plot;
}

graphics::RPlot plot_affinity_matrix(const linalg::DenseMatrix<double>& affinity, const std::vector<std::size_t>& labels,
                                     const std::vector<std::string>& names) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray text(names);
  base::check(datamunge_stats_plot_affinity_matrix(builder.c(), matrix(affinity),
      datamunge_cvec_sz_of(labels.data(), labels.size()), text.data(), text.size()));
  return plot;
}

graphics::RPlot plot_spectral_embedding(const SpectralClusteringFit& fit, std::size_t column_x, std::size_t column_y,
                                        const std::vector<std::string>& names) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray text(names);
  base::check(datamunge_stats_plot_spectral_embedding(builder.c(), matrix(fit.embedding),
      datamunge_cvec_sz_of(fit.labels.data(), fit.labels.size()), column_x, column_y, text.data(), text.size()));
  return plot;
}

} // namespace datamunge::stats
