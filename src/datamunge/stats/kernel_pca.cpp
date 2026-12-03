/// @file kernel_pca.cpp
/// @brief C++ wrapper over the C kernel PCA (datamunge/stats/kernel_pca.h); DataFrame schema
///        checks, result frames and summaries stay C++.
#include <datamunge/stats/kernel_pca.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/kernel_pca.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
namespace datamunge::stats {
/// @brief Private conversions to the C API.
namespace {
/// @brief Missing query coordinates/norms.
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
/// @brief Read-only C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}
/// @brief Copies a rows x cols row-major C array into a matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
  linalg::DenseMatrix<double> m(rows, cols);
  std::copy(data, data + rows * cols, m.data().begin());
  return m;
}
/// @brief C view of the options (borrowing the kernel name).
datamunge_stats_KernelPCAOptions c_options(const KernelPCAOptions& o) {
  return {o.n_components, datamunge_text{o.kernel.data(), o.kernel.size()}, o.gamma, o.degree, o.coef0};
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
KernelPCA::KernelPCA(
    const dstruct::DataFrame&       data,
    const std::vector<std::string>& columns,
    KernelPCAOptions                options)
    : feature_columns_(columns), options_(std::move(options)) {
  fit(data);
}
void KernelPCA::fit(const dstruct::DataFrame& data) {
  const auto o = c_options(options_);
  datamunge_stats_KernelPCAKernel kind{};
  base::check(datamunge_stats_kernel_pca_check(feature_columns_.size(), &o, &kind));
  std::set<std::string> names;
  for (const auto& name : feature_columns_) {
    if (!names.insert(name).second || !data.has_column(name) ||
        data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("KernelPCA: distinct numeric feature columns required: " + name);
  }
  const Columns columns(data, feature_columns_);
  struct Guard {
    datamunge_stats_KernelPCAResult r{};
    ~Guard() { datamunge_stats_KernelPCAResult_free(&r); }
  } g;
  base::check(datamunge_stats_kernel_pca_fit(columns.values.data(), columns.valid.data(), feature_columns_.size(),
                                             data.nrows(), &o, &g.r));
  const auto& r = g.r;
  const std::size_t n = r.observations, p = r.features, k = r.n_components;
  observations_ = n;
  kept_row_indices_.assign(r.kept_rows, r.kept_rows + n);
  training_.assign(n, std::vector<double>(p));
  for (std::size_t i = 0; i < n; ++i)
    std::copy(r.training + i * p, r.training + (i + 1) * p, training_[i].begin());
  feature_mean_.assign(r.feature_mean, r.feature_mean + p);
  kernel_mean_.assign(r.kernel_mean, r.kernel_mean + n);
  kernel_grand_mean_ = r.kernel_grand_mean;
  kernel_ = matrix(r.kernel_matrix, n, n);
  centered_ = matrix(r.centered, n, n);
  all_eigenvalues_.assign(r.all_eigenvalues, r.all_eigenvalues + n);
  eigenvalues_.assign(r.eigenvalues, r.eigenvalues + k);
  dual_ = matrix(r.dual, n, k);
  embedding_ = matrix(r.embedding, n, k);
  tolerance_ = r.tolerance;
  rank_ = r.rank;
}
std::vector<double> KernelPCA::dimension(std::size_t index) const {
  if (index >= n_components())
    throw std::out_of_range("KernelPCA::dimension: component unavailable");
  return embedding_.col(index);
}
dstruct::DataFrame KernelPCA::spectrum() const {
  const std::size_t   n = observations_;
  std::vector<double> component, variance(n), share(n), cumulative(n), residual(n), retained, resolved;
  datamunge_stats_kernel_pca_spectrum(all_eigenvalues_.data(), n, rank_, variance.data(), share.data(),
                                      cumulative.data(), residual.data());
  for (std::size_t c = 0; c < n; ++c) {
    component.push_back(c + 1);
    retained.push_back(c < n_components());
    resolved.push_back(c < rank_);
  }
  dstruct::DataFrame out;
  out.add_column("component", component);
  out.add_column("eigenvalue", all_eigenvalues_);
  out.add_column("sample_variance", variance);
  out.add_column("positive_share", share);
  out.add_column("cumulative_share", cumulative);
  out.add_column("residual_energy", residual);
  out.add_column("retained", retained);
  out.add_column("resolved", resolved);
  return out;
}
dstruct::DataFrame KernelPCA::diagnostics() const {
  double values[5];
  base::check(datamunge_stats_kernel_pca_diagnostics(all_eigenvalues_.data(), rank_, eigenvalues_.data(),
                                                     centered_.data().data(), dual_.data().data(),
                                                     embedding_.data().data(), observations_, n_components(), values));
  dstruct::DataFrame out;
  out.add_column("n", std::vector<double>{double(observations_)});
  out.add_column("p", std::vector<double>{double(feature_columns_.size())});
  out.add_column("d", std::vector<double>{double(n_components())});
  out.add_column("rank", std::vector<double>{double(rank_)});
  out.add_column("trace", std::vector<double>{values[0]});
  out.add_column("retained_share", std::vector<double>{values[1]});
  out.add_column("mean_residual_energy", std::vector<double>{values[2]});
  out.add_column("max_centered_row_mean", std::vector<double>{values[3]});
  out.add_column("relative_eigen_residual", std::vector<double>{values[4]});
  return out;
}
void KernelPCA::validate_query(const dstruct::DataFrame& data) const {
  if (!data.nrows())
    return;
  for (const auto& name : feature_columns_)
    if (!data.has_column(name) || data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("KernelPCA::transform: required numeric column missing: " + name);
}
namespace {
/// @brief Owned projections of a block of query rows.
struct Projections {
  std::vector<double> scores;            ///< Row-major m-by-d coordinates, NaN for an invalid row.
  std::vector<double> norm_squared;      ///< Centred feature norms, NaN for an invalid row.
  std::vector<double> projected_squared; ///< Retained squared norms, NaN for an invalid row.
  std::vector<datamunge_stats_KernelPCARowStatus> status; ///< Row outcomes.
};
/// @brief Projects @p m rows of the borrowed columns through the C model.
Projections project(const datamunge_stats_KernelPCAModel& model, const double* const* values,
                    const std::uint8_t* const* valid, std::size_t m) {
  const std::size_t k = model.n_components;
  Projections       out{std::vector<double>(m * k, missing), std::vector<double>(m, missing),
                  std::vector<double>(m, missing), std::vector<datamunge_stats_KernelPCARowStatus>(m)};
  if (m)
    base::check(datamunge_stats_kernel_pca_project(&model, values, valid, m, out.scores.data(),
                                                   out.norm_squared.data(), out.projected_squared.data(),
                                                   out.status.data()));
  return out;
}
/// @brief Public name of a row outcome.
std::string status_name(datamunge_stats_KernelPCARowStatus s) {
  return s == DATAMUNGE_STATS_KERNEL_PCA_OK                  ? "ok"
         : s == DATAMUNGE_STATS_KERNEL_PCA_MISSING_PREDICTOR ? "missing_predictor"
                                                             : "nonfinite_predictor";
}
/// @brief C model view over a fit (with the training rows flattened into @p flat).
datamunge_stats_KernelPCAModel model_of(const KernelPCAOptions& o, std::size_t n, std::size_t p, std::size_t k,
                                        const std::vector<std::vector<double>>& training, std::vector<double>& flat,
                                        const std::vector<long double>& feature_mean,
                                        const std::vector<long double>& kernel_mean, long double grand,
                                        const linalg::DenseMatrix<double>& dual) {
  flat.clear();
  for (const auto& row : training)
    flat.insert(flat.end(), row.begin(), row.end());
  const auto kind = o.kernel == "linear" ? DATAMUNGE_STATS_KERNEL_PCA_LINEAR
                    : o.kernel == "rbf"  ? DATAMUNGE_STATS_KERNEL_PCA_RBF
                                         : DATAMUNGE_STATS_KERNEL_PCA_POLYNOMIAL;
  return {kind, o.gamma, o.degree, o.coef0, n, p, k, flat.data(), feature_mean.data(), kernel_mean.data(), grand,
          dual.data().data()};
}
} // namespace
long double KernelPCA::kernel_value(const std::vector<double>& a, const std::vector<double>& b) const {
  std::vector<double> flat;
  const auto model = model_of(options_, 0, a.size(), 0, {}, flat, feature_mean_, kernel_mean_, kernel_grand_mean_, dual_);
  long double out = 0;
  base::check(datamunge_stats_kernel_pca_kernel_value(&model, a.data(), b.data(), a.size(), &out));
  return out;
}
KernelPCA::Projection KernelPCA::project_row(const dstruct::DataFrame& data, std::size_t row) const {
  const Columns columns(data, feature_columns_);
  std::vector<const double*>       values;
  std::vector<const std::uint8_t*> valid;
  for (std::size_t j = 0; j < columns.values.size(); ++j) {
    values.push_back(columns.values[j] + row);
    valid.push_back(columns.valid[j] ? columns.valid[j] + row : nullptr);
  }
  std::vector<double> flat;
  const auto model = model_of(options_, observations_, feature_columns_.size(), n_components(), training_, flat,
                              feature_mean_, kernel_mean_, kernel_grand_mean_, dual_);
  auto p = project(model, values.data(), valid.data(), 1);
  return {std::move(p.scores), p.norm_squared[0], p.projected_squared[0], status_name(p.status[0])};
}
linalg::DenseMatrix<double> KernelPCA::transform(const dstruct::DataFrame& data) const {
  validate_query(data);
  if (!data.nrows())
    return linalg::DenseMatrix<double>(0, n_components());
  const Columns       columns(data, feature_columns_);
  std::vector<double> flat;
  const auto model = model_of(options_, observations_, feature_columns_.size(), n_components(), training_, flat,
                              feature_mean_, kernel_mean_, kernel_grand_mean_, dual_);
  const auto p = project(model, columns.values.data(), columns.valid.data(), data.nrows());
  return matrix(p.scores.data(), data.nrows(), n_components());
}
dstruct::DataFrame KernelPCA::projection_details(const dstruct::DataFrame& data) const {
  validate_query(data);
  Projections p;
  if (data.nrows()) {
    const Columns       columns(data, feature_columns_);
    std::vector<double> flat;
    const auto model = model_of(options_, observations_, feature_columns_.size(), n_components(), training_, flat,
                                feature_mean_, kernel_mean_, kernel_grand_mean_, dual_);
    p = project(model, columns.values.data(), columns.valid.data(), data.nrows());
  }
  std::vector<double>      row, residual;
  std::vector<std::string> status;
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    const bool ok = p.status[i] == DATAMUNGE_STATS_KERNEL_PCA_OK;
    row.push_back(i);
    residual.push_back(ok ? std::max(0., p.norm_squared[i] - p.projected_squared[i]) : missing);
    status.push_back(status_name(p.status[i]));
  }
  dstruct::DataFrame out;
  out.add_column("query_row", row);
  out.add_column("centered_norm_squared", p.norm_squared);
  out.add_column("projected_norm_squared", p.projected_squared);
  out.add_column("residual_energy", residual);
  out.add_column("status", status);
  return out;
}
std::string KernelPCA::summary() const {
  const auto         d = diagnostics();
  std::ostringstream os;
  os << "Kernel Principal Component Analysis\nKernel: " << options_.kernel
     << "\nNumber of obs: " << observations_ << ", components: " << n_components()
     << ", numerical rank: " << rank_ << "\n";
  os << std::setprecision(6)
     << "Retained feature-space energy: " << d.double_at("retained_share", 0)
     << "\nEigenvalues used (Gram scale):\n";
  for (std::size_t c = 0; c < n_components(); ++c)
    os << "  KPC" << c + 1 << ": " << eigenvalues_[c] << "\n";
  return os.str();
}
void KernelPCA::print_summary(std::ostream& os) const {
  os << summary();
}
void KernelPCA::print_summary() const {
  print_summary(std::cout);
}
graphics::RPlot KernelPCA::plot_embedding(std::size_t x, std::size_t y) const {
  graphics::RPlot plot;
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_kernel_pca_plot(b.c(), cview(embedding_), x, y, nullptr, 0));
  return plot;
}
graphics::RPlot KernelPCA::plot_embedding(
    const std::vector<std::string>& labels,
    std::size_t                     x,
    std::size_t                     y) const {
  const graphics::detail::TextArray groups(labels);
  graphics::RPlot plot;
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_kernel_pca_plot(b.c(), cview(embedding_), x, y, groups.data(), groups.size()));
  return plot;
}
} // namespace datamunge::stats
