/// @file ica.cpp
/// @brief C++ wrapper over the C FastICA (datamunge/stats/ica.h); DataFrame schema checks,
///        result frames and summaries stay C++.
#include <datamunge/stats/ica.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/ica.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
namespace datamunge::stats {
/// @brief Private conversions to the C API.
namespace {
/// @brief Read-only C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}
/// @brief Writable C view of a row-major matrix.
datamunge_mat_f64 view(linalg::DenseMatrix<double>& m) {
  return datamunge_mat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}
/// @brief Copies a rows x cols row-major C array into a matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
  linalg::DenseMatrix<double> m(rows, cols);
  std::copy(data, data + rows * cols, m.data().begin());
  return m;
}
/// @brief Borrowed text view of a string.
datamunge_text text(const std::string& s) { return datamunge_text{s.data(), s.size()}; }
/// @brief Value and validity arrays of the selected numeric columns.
struct Columns {
  std::vector<const double*>       values; ///< One value array per feature.
  std::vector<const std::uint8_t*> valid;  ///< One validity mask per feature.
  /// @brief Borrows the columns @p names of @p data (already checked to be numeric).
  Columns(const dstruct::DataFrame& data, const std::vector<std::string>& names) {
    for (const auto& col : names) {
      const auto& c = data.get_column(col);
      values.push_back(c.values().data());
      valid.push_back(c.validity().data());
    }
  }
};
} // namespace

ICAFixedPointStep ica_fixed_point_step(
    const linalg::DenseMatrix<double>& z,
    const std::vector<double>&         w,
    const std::string&                 name,
    const linalg::DenseMatrix<double>& previous) {
  ICAFixedPointStep out{std::vector<double>(z.cols()), std::vector<double>(z.cols()), 0, 0};
  datamunge_stats_ICAFixedPointStep step{out.raw_update.data(), out.direction.data(), 0, 0};
  base::check(datamunge_stats_ica_fixed_point_step(cview(z), w.data(), w.size(), text(name), cview(previous), &step));
  out.update_norm     = step.update_norm;
  out.alignment_error = step.alignment_error;
  return out;
}
ICA::ICA(
    const dstruct::DataFrame&       data,
    const std::vector<std::string>& columns,
    ICAOptions                      options)
    : feature_columns_(columns), options_(std::move(options)) {
  fit(data);
}
void ICA::fit(const dstruct::DataFrame& data) {
  const datamunge_stats_ICAOptions o{options_.n_components, text(options_.contrast), options_.max_iter, options_.tol,
                                     options_.seed};
  base::check(datamunge_stats_ica_check(feature_columns_.size(), &o));
  auto names = feature_columns_;
  std::sort(names.begin(), names.end());
  if (std::adjacent_find(names.begin(), names.end()) != names.end())
    throw std::invalid_argument("ICA: duplicate feature columns");
  for (const auto& col : feature_columns_)
    if (!data.has_column(col) || data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("ICA: missing or non-numeric feature '" + col + "'");
  const Columns columns(data, feature_columns_);
  struct Guard {
    datamunge_stats_ICAResult r{};
    ~Guard() { datamunge_stats_ICAResult_free(&r); }
  } g;
  base::check(datamunge_stats_ica_fit(columns.values.data(), columns.valid.data(), feature_columns_.size(),
                                      data.nrows(), &o, &g.r));
  const auto&       r = g.r;
  const std::size_t n = r.observations, p = r.features, k = r.n_components, h = r.history_count;
  std::vector<double>              hc(h), hi(h), he(r.history_alignment, r.history_alignment + h),
      hn(r.history_update_norm, r.history_update_norm + h);
  std::vector<std::vector<double>> hw(k, std::vector<double>(h));
  for (std::size_t e = 0; e < h; ++e) {
    hc[e] = static_cast<double>(r.history_component[e]);
    hi[e] = static_cast<double>(r.history_iteration[e]);
    for (std::size_t j = 0; j < k; ++j)
      hw[j][e] = r.history_directions[e * k + j];
  }
  dstruct::DataFrame history;
  history.add_column("component", hc);
  history.add_column("iteration", hi);
  history.add_column("alignment_error", he);
  history.add_column("update_norm", hn);
  for (std::size_t j = 0; j < k; ++j)
    history.add_column("w" + std::to_string(j), hw[j]);
  kept_row_indices_.assign(r.kept_rows, r.kept_rows + n);
  observations_ = n;
  mean_.assign(r.mean, r.mean + p);
  centered_                   = matrix(r.centered, n, p);
  retained_variance_fraction_ = r.retained_variance_fraction;
  eigenvalues_.assign(r.eigenvalues, r.eigenvalues + p);
  rank_threshold_ = r.rank_threshold;
  whitening_      = matrix(r.whitening, p, k);
  whitened_       = matrix(r.whitened, n, k);
  initial_        = matrix(r.initial, k, k);
  iterations_.assign(r.iterations, r.iterations + k);
  alignment_errors_.assign(r.alignment_errors, r.alignment_errors + k);
  component_converged_.assign(r.component_converged, r.component_converged + k);
  converged_ = r.converged;
  history_   = std::move(history);
  sources_   = matrix(r.sources, n, k);
  rotation_  = matrix(r.rotation, k, k);
  source_kurtosis_.assign(r.kurtosis, r.kurtosis + k);
  unmixing_ = matrix(r.unmixing, k, p);
  mixing_   = matrix(r.mixing, p, k);
}
std::vector<double> ICA::component(std::size_t c) const {
  if (c >= n_components())
    throw std::out_of_range("ICA::component index out of range");
  return sources_.col(c);
}
linalg::DenseMatrix<double> ICA::transform(const dstruct::DataFrame& data) const {
  for (const auto& col : feature_columns_)
    if (!data.has_column(col) || data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("ICA::transform: missing/non-numeric feature '" + col + "'");
  linalg::DenseMatrix<double> out(data.nrows(), n_components());
  const Columns               columns(data, feature_columns_);
  base::check(datamunge_stats_ica_transform(columns.values.data(), columns.valid.data(), feature_columns_.size(),
                                            data.nrows(), mean_.data(), cview(unmixing_), view(out)));
  return out;
}
linalg::DenseMatrix<double> ICA::inverse_transform(
    const linalg::DenseMatrix<double>& scores) const {
  linalg::DenseMatrix<double> out(scores.cols() == n_components() ? scores.rows() : 0, mean_.size());
  base::check(datamunge_stats_ica_inverse_transform(cview(scores), mean_.data(), cview(mixing_), view(out)));
  return out;
}
dstruct::DataFrame ICA::convergence_history() const {
  return history_;
}
dstruct::DataFrame ICA::component_diagnostics() const {
  const std::size_t   k = n_components();
  std::vector<double> component, iterations, converged, mean(k), variance(k);
  base::check(datamunge_stats_ica_source_moments(cview(sources_), mean.data(), variance.data()));
  for (std::size_t c = 0; c < k; ++c) {
    component.push_back(c + 1);
    iterations.push_back(iterations_[c]);
    converged.push_back(component_converged_[c] ? 1 : 0);
  }
  dstruct::DataFrame out;
  out.add_column("component", component);
  out.add_column("iterations", iterations);
  out.add_column("converged", converged);
  out.add_column("alignment_error", alignment_errors_);
  out.add_column("mean", mean);
  out.add_column("population_variance", variance);
  out.add_column("excess_kurtosis", source_kurtosis_);
  return out;
}
dstruct::DataFrame ICA::diagnostics() const {
  const auto k = n_components(), p = feature_columns_.size();
  double     values[4];
  base::check(datamunge_stats_ica_diagnostics(cview(whitened_), cview(sources_), cview(rotation_), cview(centered_),
                                              cview(mixing_), values));
  dstruct::DataFrame out;
  out.add_column("observations", std::vector<double>{double(observations_)});
  out.add_column("features", std::vector<double>{double(p)});
  out.add_column("components", std::vector<double>{double(k)});
  out.add_column("converged", std::vector<double>{converged_ ? 1. : 0.});
  out.add_column("whitening_error", std::vector<double>{values[0]});
  out.add_column("source_covariance_error", std::vector<double>{values[1]});
  out.add_column("rotation_error", std::vector<double>{values[2]});
  out.add_column("reconstruction_rmse", std::vector<double>{values[3]});
  out.add_column("retained_variance_fraction", std::vector<double>{retained_variance_fraction_});
  out.add_column("rank_threshold", std::vector<double>{rank_threshold_});
  return out;
}
dstruct::DataFrame ica_benchmark(std::size_t n, std::uint64_t seed, const std::string& kind) {
  std::vector<double> t(n), s(n < 2 ? 0 : 3 * n), x(n < 2 ? 0 : 3 * n);
  std::size_t         k = 0;
  base::check(datamunge_stats_ica_benchmark(n, seed, text(kind), &k, t.data(), s.data(), x.data()));
  dstruct::DataFrame out;
  out.add_column("t", t);
  for (std::size_t c = 0; c < k; ++c)
    out.add_column("s" + std::to_string(c + 1), std::vector<double>(s.begin() + c * n, s.begin() + (c + 1) * n));
  for (std::size_t j = 0; j < k; ++j)
    out.add_column("x" + std::to_string(j + 1), std::vector<double>(x.begin() + j * n, x.begin() + (j + 1) * n));
  return out;
}
dstruct::DataFrame ica_source_matches(
    const linalg::DenseMatrix<double>& reference,
    const linalg::DenseMatrix<double>& recovered) {
  const std::size_t        k = reference.cols();
  std::vector<std::size_t> matched(k);
  std::vector<double>      correlation(k), offset(k), multiplier(k), source, component, absolute;
  base::check(datamunge_stats_ica_source_matches(cview(reference), cview(recovered), matched.data(),
                                                 correlation.data(), offset.data(), multiplier.data()));
  for (std::size_t a = 0; a < k; ++a) {
    source.push_back(a + 1);
    component.push_back(matched[a] + 1);
    absolute.push_back(std::abs(correlation[a]));
  }
  dstruct::DataFrame out;
  out.add_column("source", source);
  out.add_column("component", component);
  out.add_column("correlation", correlation);
  out.add_column("absolute_correlation", absolute);
  out.add_column("offset", offset);
  out.add_column("multiplier", multiplier);
  return out;
}
std::string ICA::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void ICA::print_summary() const {
  print_summary(std::cout);
}

void ICA::print_summary(std::ostream& os) const {
  os << "Independent Component Analysis (FastICA, " << options_.contrast << " contrast)\n";
  os << "Number of obs: " << observations_ << ", components: " << n_components() << "\n";
  os << "PCA-whitened to " << n_components() << " dimensions\n";
  os << (converged_ ? "All components converged\n" : "At least one component did NOT converge\n");
  os << std::fixed << std::setprecision(4);
  os << "\n"
     << std::left << std::setw(8) << "IC" << std::right << std::setw(12) << "iterations"
     << std::setw(18) << "excess kurtosis\n";
  for (std::size_t c = 0; c < n_components(); ++c)
    os << std::left << std::setw(8) << ("IC" + std::to_string(c + 1)) << std::right << std::setw(12)
       << iterations_[c] << std::setw(18) << source_kurtosis_[c] << "\n";
}

graphics::RPlot ICA::plot_sources(
    const std::vector<std::string>& group_labels,
    const std::size_t               component_x,
    const std::size_t               component_y) const {
  const graphics::detail::TextArray groups(group_labels);
  graphics::RPlot                   plot;
  graphics::detail::Builder         b(plot);
  base::check(datamunge_stats_ica_plot_sources(b.c(), cview(sources_), component_x, component_y, groups.data(),
                                               groups.size()));
  return plot;
}

} // namespace datamunge::stats
