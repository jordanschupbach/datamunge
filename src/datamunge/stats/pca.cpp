/// @file pca.cpp
/// @brief C++ wrapper over the C PCA (datamunge/stats/pca.h); DataFrame schema checks, result
///        frames and summaries stay C++.
#include <datamunge/stats/pca.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/pca.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Private conversions between DataFrame/DenseMatrix and the C API.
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

PCA::PCA(
    const dstruct::DataFrame&       data,
    const std::vector<std::string>& feature_columns,
    PCAOptions                      options)
    : feature_columns_(feature_columns), options_(options) {
  fit(data);
}

void PCA::fit(const dstruct::DataFrame& data) {
  if (feature_columns_.empty())
    throw std::invalid_argument("PCA: nonempty features required");
  std::set<std::string> seen;
  for (const auto& col : feature_columns_)
    if (!seen.insert(col).second || !data.has_column(col) ||
        data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("PCA: distinct existing numeric features required");
  const Columns columns(data, feature_columns_);
  const datamunge_stats_PCAOptions o{options_.center, options_.scale};
  struct Guard {
    datamunge_stats_PCAResult r{};
    ~Guard() { datamunge_stats_PCAResult_free(&r); }
  } g;
  base::check(datamunge_stats_pca_fit(columns.values.data(), columns.valid.data(), feature_columns_.size(),
                                      data.nrows(), &o, &g.r));
  const std::size_t n = g.r.observations, p = g.r.features;
  kept_row_indices_.assign(g.r.kept_rows, g.r.kept_rows + n);
  mean_.assign(g.r.means, g.r.means + p);
  scale_.assign(g.r.scales, g.r.scales + p);
  explained_variance_.assign(g.r.explained_variance, g.r.explained_variance + p);
  covariance_ = matrix(g.r.covariance, p, p);
  loadings_ = matrix(g.r.loadings, p, p);
  scores_ = matrix(g.r.scores, n, p);
  rank_ = g.r.rank;
  observations_ = n;
}

std::vector<double> PCA::explained_variance_ratio() const {
  std::vector<double> ratios(explained_variance_.size(), 0.0);
  datamunge_stats_pca_variance_ratio(explained_variance_.data(), explained_variance_.size(), ratios.data());
  return ratios;
}

std::vector<double> PCA::cumulative_explained_variance_ratio() const {
  std::vector<double> ratios(explained_variance_.size(), 0.0);
  datamunge_stats_pca_cumulative_variance_ratio(explained_variance_.data(), explained_variance_.size(), ratios.data());
  return ratios;
}

std::vector<double> PCA::component_loadings(const std::size_t component_index) const {
  if (component_index >= loadings_.cols())
    throw std::out_of_range("PCA::component_loadings index out of range");
  return loadings_.col(component_index);
}

std::vector<double> PCA::component_scores(const std::size_t component_index) const {
  if (component_index >= scores_.cols())
    throw std::out_of_range("PCA::component_scores index out of range");
  return scores_.col(component_index);
}

linalg::DenseMatrix<double> PCA::preprocess(const dstruct::DataFrame& data) const {
  for (const auto& col : feature_columns_)
    if (!data.has_column(col) || data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("PCA: numeric query features required");
  const Columns columns(data, feature_columns_);
  linalg::DenseMatrix<double> z(data.nrows(), feature_columns_.size());
  base::check(datamunge_stats_pca_preprocess(columns.values.data(), columns.valid.data(), feature_columns_.size(),
                                             data.nrows(), mean_.data(), scale_.data(), z.data().data()));
  return z;
}
linalg::DenseMatrix<double> PCA::project(const linalg::DenseMatrix<double>& z) const {
  linalg::DenseMatrix<double> out(z.rows(), num_components());
  base::check(datamunge_stats_pca_project(cview(z), cview(loadings_), view(out)));
  return out;
}
linalg::DenseMatrix<double> PCA::transform(const dstruct::DataFrame& newdata) const {
  return project(preprocess(newdata));
}
linalg::DenseMatrix<double> PCA::reconstruct(
    const dstruct::DataFrame& newdata,
    std::size_t               components) const {
  if (components > num_components())
    throw std::invalid_argument("PCA: invalid component prefix");
  const auto                  t = transform(newdata);
  linalg::DenseMatrix<double> out(t.rows(), num_components());
  base::check(datamunge_stats_pca_reconstruct(cview(t), cview(loadings_), mean_.data(), scale_.data(), components,
                                              view(out)));
  return out;
}
dstruct::DataFrame PCA::reconstruction_curve(const dstruct::DataFrame& newdata) const {
  const auto          z = preprocess(newdata);
  const std::size_t   count = num_components() + 1;
  std::vector<double> prefix(count), sse(count), rmse(count), original(count);
  base::check(datamunge_stats_pca_reconstruction_curve(cview(z), cview(loadings_), scale_.data(), sse.data(),
                                                       rmse.data(), original.data()));
  for (std::size_t k = 0; k < count; ++k)
    prefix[k] = static_cast<double>(k);
  dstruct::DataFrame out;
  out.add_column("components", prefix);
  out.add_column("preprocessed_sse", sse);
  out.add_column("preprocessed_rmse", rmse);
  out.add_column("original_rmse", original);
  return out;
}
dstruct::DataFrame PCA::spectrum() const {
  const auto share = explained_variance_ratio(), cumulative = cumulative_explained_variance_ratio();
  std::vector<double> component, tail(num_components());
  base::check(datamunge_stats_pca_tail_sse(explained_variance_.data(), num_components(), observations_, tail.data()));
  for (std::size_t c = 0; c < num_components(); ++c)
    component.push_back(c + 1);
  dstruct::DataFrame out;
  out.add_column("component", component);
  out.add_column("variance", explained_variance_);
  out.add_column("share", share);
  out.add_column("cumulative_share", cumulative);
  out.add_column("tail_sse", tail);
  return out;
}
dstruct::DataFrame PCA::loadings_frame() const {
  dstruct::DataFrame out;
  out.add_column("feature", feature_columns_);
  for (std::size_t c = 0; c < num_components(); ++c)
    out.add_column("PC" + std::to_string(c + 1), component_loadings(c));
  return out;
}

std::string PCA::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void PCA::print_summary() const {
  print_summary(std::cout);
}

void PCA::print_summary(std::ostream& os) const {
  os << "Principal Component Analysis\n";
  os << "Features: ";
  for (std::size_t j = 0; j < feature_columns_.size(); ++j)
    os << (j ? ", " : "") << feature_columns_[j];
  os << "\n";
  os << "Number of obs: " << observations_ << ", components: " << num_components() << "\n";
  os << (options_.center ? "Centered" : "Uncentered second moment")
     << (options_.scale ? ", scaled\n" : ", unscaled\n");

  const auto ratio      = explained_variance_ratio();
  const auto cumulative = cumulative_explained_variance_ratio();
  os << std::fixed << std::setprecision(4);
  os << "\n"
     << std::left << std::setw(12) << "Component" << std::setw(16) << "Std.Dev." << std::setw(20)
     << "Prop.Variance" << "Cum.Variance\n";
  for (std::size_t c = 0; c < num_components(); ++c) {
    os << std::left << std::setw(12) << ("PC" + std::to_string(c + 1)) << std::setw(16)
       << std::sqrt(explained_variance_[c]) << std::setw(20) << ratio[c] << cumulative[c] << "\n";
  }
}

graphics::RPlot PCA::plot_scores(const std::size_t component_x, const std::size_t component_y)
    const {
  graphics::RPlot plot;
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_pca_plot_scores(b.c(), cview(scores_), explained_variance_.data(), component_x,
                                              component_y, nullptr, 0));
  return plot;
}

graphics::RPlot PCA::plot_scores(
    const std::vector<std::string>& group_labels,
    const std::size_t               component_x,
    const std::size_t               component_y) const {
  const graphics::detail::TextArray labels(group_labels);
  graphics::RPlot plot;
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_pca_plot_scores(b.c(), cview(scores_), explained_variance_.data(), component_x,
                                              component_y, labels.data(), labels.size()));
  return plot;
}

graphics::RPlot PCA::plot_scree() const {
  graphics::RPlot plot;
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_pca_plot_scree(b.c(), explained_variance_.data(), explained_variance_.size()));
  return plot;
}

} // namespace datamunge::stats
