/// @file factor_analysis.cpp
/// @brief C++ wrapper over the C factor analysis (datamunge/stats/factor_analysis.h); DataFrame
///        schema checks, result frames and summaries stay C++.
#include <datamunge/stats/factor_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/factor_analysis.h>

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
  linalg::DenseMatrix<double> m(rows, cols, 0.0);
  std::copy(data, data + rows * cols, m.data().begin());
  return m;
}
/// @brief Borrowed text view of a string.
datamunge_text text(const std::string& s) { return datamunge_text{s.data(), s.size()}; }
/// @brief Runs an oblique C rotation into an owned result.
template <class Rotate>
ObliqueRotation oblique(const linalg::DenseMatrix<double>& loadings, Rotate rotate) {
  const std::size_t p = loadings.rows(), k = loadings.cols();
  ObliqueRotation   out{linalg::DenseMatrix<double>(p, k), linalg::DenseMatrix<double>(p, k),
                      linalg::DenseMatrix<double>(k, k), false};
  base::check(rotate(cview(loadings), out.pattern.data().data(), out.structure.data().data(),
                     out.factor_correlation.data().data(), &out.converged));
  return out;
}
} // namespace

linalg::DenseMatrix<double> varimax_rotation(const linalg::DenseMatrix<double>& loadings, std::size_t max_iter,
                                             double tolerance) {
  linalg::DenseMatrix<double> rotated(loadings.rows(), loadings.cols());
  base::check(datamunge_stats_varimax_rotation(cview(loadings), max_iter, tolerance, view(rotated)));
  return rotated;
}

ObliqueRotation oblimin(const linalg::DenseMatrix<double>& loadings,
    double gamma, std::size_t max_iter, double tolerance) {
  return oblique(loadings, [&](auto l, double* pa, double* st, double* phi, bool* c) {
    return datamunge_stats_oblimin(l, gamma, max_iter, tolerance, pa, st, phi, c);
  });
}

ObliqueRotation promax(const linalg::DenseMatrix<double>& loadings,
    double power, std::size_t max_iter, double tolerance) {
  return oblique(loadings, [&](auto l, double* pa, double* st, double* phi, bool* c) {
    return datamunge_stats_promax(l, power, max_iter, tolerance, pa, st, phi, c);
  });
}

FactorAnalysis::FactorAnalysis(
    const dstruct::DataFrame&       data,
    const std::vector<std::string>& feature_columns,
    FactorAnalysisOptions           options)
    : feature_columns_(feature_columns), options_(options) {
  fit(data);
}

void FactorAnalysis::fit(const dstruct::DataFrame& data) {
  const datamunge_stats_FactorAnalysisOptions o{options_.n_factors, options_.standardize, text(options_.rotation),
                                                options_.max_iter, options_.tol};
  base::check(datamunge_stats_factor_analysis_check(feature_columns_.size(), &o));
  std::set<std::string> seen;
  for (const auto& col : feature_columns_) {
    if (!seen.insert(col).second)
      throw std::invalid_argument("FactorAnalysis: duplicate feature");
    if (!data.has_column(col))
      throw std::invalid_argument("FactorAnalysis: column '" + col + "' not found");
    if (data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("FactorAnalysis: column '" + col + "' must be numeric");
  }
  std::vector<const double*>       values;
  std::vector<const std::uint8_t*> valid;
  for (const auto& col : feature_columns_) {
    const auto& c = data.get_column(col);
    values.push_back(c.values().data());
    valid.push_back(c.validity().data());
  }
  struct Guard {
    datamunge_stats_FactorAnalysisResult r{};
    ~Guard() { datamunge_stats_FactorAnalysisResult_free(&r); }
  } g;
  base::check(datamunge_stats_factor_analysis_fit(values.data(), valid.data(), feature_columns_.size(), data.nrows(),
                                                  &o, &g.r));
  const auto&       r = g.r;
  const std::size_t n = r.observations, p = r.features, k = r.n_factors, h = r.iterations;
  std::vector<double>              history_iteration(h), history_heywood(h);
  std::vector<std::vector<double>> history_comm(p, std::vector<double>(h));
  for (std::size_t e = 0; e < h; ++e) {
    history_iteration[e] = static_cast<double>(e + 1);
    history_heywood[e]   = static_cast<double>(r.history_heywood[e]);
    for (std::size_t j = 0; j < p; ++j)
      history_comm[j][e] = r.history_communality[e * p + j];
  }
  dstruct::DataFrame history;
  history.add_column("iteration", history_iteration);
  history.add_column("max_change", std::vector<double>(r.history_change, r.history_change + h));
  history.add_column("offdiagonal_rms", std::vector<double>(r.history_rms, r.history_rms + h));
  history.add_column("heywood_variables", history_heywood);
  for (std::size_t j = 0; j < p; ++j)
    history.add_column("communality_" + std::to_string(j + 1), history_comm[j]);
  kept_row_indices_.assign(r.kept_rows, r.kept_rows + n);
  mean_.assign(r.mean, r.mean + p);
  scale_.assign(r.scale, r.scale + p);
  covariance_     = matrix(r.covariance, p, p);
  total_variance_ = r.total_variance;
  converged_      = r.converged;
  iterations_     = r.iterations;
  iteration_history_ = std::move(history);
  loadings_          = matrix(r.loadings, p, k);
  variance_explained_.assign(r.variance_explained, r.variance_explained + k);
  communalities_.assign(r.communalities, r.communalities + p);
  uniquenesses_.assign(r.uniquenesses, r.uniquenesses + p);
  scores_       = matrix(r.scores, n, k);
  observations_ = n;
}

std::vector<double> FactorAnalysis::factor_loadings(const std::size_t factor_index) const {
  if (factor_index >= loadings_.cols())
    throw std::out_of_range("FactorAnalysis::factor_loadings index out of range");
  return loadings_.col(factor_index);
}

std::vector<double> FactorAnalysis::factor_scores(const std::size_t factor_index) const {
  if (factor_index >= scores_.cols())
    throw std::out_of_range("FactorAnalysis::factor_scores index out of range");
  return scores_.col(factor_index);
}

std::vector<double> FactorAnalysis::proportion_variance() const {
  const double        total = total_variance_;
  std::vector<double> out(variance_explained_.size(), 0.0);
  if (total <= 0.0)
    return out;
  for (std::size_t c = 0; c < variance_explained_.size(); ++c)
    out[c] = variance_explained_[c] / total;
  return out;
}

std::string FactorAnalysis::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void FactorAnalysis::print_summary() const {
  print_summary(std::cout);
}

void FactorAnalysis::print_summary(std::ostream& os) const {
  os << "Factor Analysis (principal axis factoring";
  if (options_.rotation != "none")
    os << ", " << options_.rotation << " rotation";
  os << ")\n";
  os << "Number of obs: " << observations_ << ", factors: " << num_factors() << "\n";
  os << (options_.standardize ? "Fit on correlation matrix\n" : "Fit on covariance matrix\n");
  os << "Communalities " << (converged_ ? "converged" : "did NOT converge") << " in " << iterations_
     << " iterations\n";

  os << "Material Heywood variables: " << datamunge_stats_factor_analysis_heywood_count(cview(covariance_), cview(loadings_))
     << " (inspect raw uniqueness)\n";
  os << std::fixed << std::setprecision(4);
  const std::size_t k = num_factors();
  os << "\nLoadings:\n" << std::left << std::setw(16) << "";
  for (std::size_t c = 0; c < k; ++c)
    os << std::right << std::setw(10) << ("Factor" + std::to_string(c + 1));
  os << std::right << std::setw(12) << "Communality" << std::setw(11) << "Uniqueness\n";
  for (std::size_t j = 0; j < feature_columns_.size(); ++j) {
    os << std::left << std::setw(16) << feature_columns_[j];
    for (std::size_t c = 0; c < k; ++c)
      os << std::right << std::setw(10) << loadings_(j, c);
    os << std::right << std::setw(12) << communalities_[j] << std::setw(11) << uniquenesses_[j]
       << "\n";
  }

  const auto prop = proportion_variance();
  os << "\n" << std::left << std::setw(16) << "SS loadings";
  for (std::size_t c = 0; c < k; ++c)
    os << std::right << std::setw(10) << variance_explained_[c];
  os << "\n" << std::left << std::setw(16) << "Prop. variance";
  for (std::size_t c = 0; c < k; ++c)
    os << std::right << std::setw(10) << prop[c];
  os << "\n";
}

graphics::RPlot FactorAnalysis::plot_scores(
    const std::vector<std::string>& group_labels,
    const std::size_t               factor_x,
    const std::size_t               factor_y) const {
  const graphics::detail::TextArray groups(group_labels);
  graphics::RPlot                   plot;
  graphics::detail::Builder         b(plot);
  base::check(datamunge_stats_factor_analysis_plot_scores(b.c(), cview(scores_), factor_x, factor_y, groups.data(),
                                                          groups.size()));
  return plot;
}

graphics::RPlot FactorAnalysis::plot_loadings(
    const std::size_t factor_x,
    const std::size_t factor_y) const {
  const graphics::detail::TextArray names(feature_columns_);
  graphics::RPlot                   plot;
  graphics::detail::Builder         b(plot);
  base::check(datamunge_stats_factor_analysis_plot_loadings(b.c(), cview(loadings_), factor_x, factor_y, names.data(),
                                                            options_.standardize));
  return plot;
}

double covariance_residual_rms(
    const linalg::DenseMatrix<double>& observed,
    const linalg::DenseMatrix<double>& reproduced) {
  double out = 0;
  base::check(datamunge_stats_covariance_residual_rms(cview(observed), cview(reproduced), &out));
  return out;
}
dstruct::DataFrame factor_model_sample(
    const linalg::DenseMatrix<double>& loadings,
    const std::vector<double>&         uniqueness,
    std::size_t                        observations,
    std::uint64_t                      seed) {
  const std::size_t   p = loadings.rows();
  std::vector<double> values(p * observations);
  base::check(datamunge_stats_factor_model_sample(cview(loadings), uniqueness.data(), uniqueness.size(), observations,
                                                  seed, values.data()));
  dstruct::DataFrame out;
  for (std::size_t j = 0; j < p; ++j)
    out.add_column("v" + std::to_string(j + 1),
                   std::vector<double>(values.begin() + j * observations, values.begin() + (j + 1) * observations));
  return out;
}
linalg::DenseMatrix<double> FactorAnalysis::common_covariance() const {
  const auto                  p = loadings_.rows();
  linalg::DenseMatrix<double> out(p, p, 0.0);
  base::check(datamunge_stats_factor_analysis_covariance(cview(loadings_), nullptr, view(out)));
  return out;
}
linalg::DenseMatrix<double> FactorAnalysis::reproduced_covariance() const {
  const auto                  p = loadings_.rows();
  linalg::DenseMatrix<double> out(p, p, 0.0);
  base::check(datamunge_stats_factor_analysis_covariance(cview(loadings_), uniquenesses_.data(), view(out)));
  return out;
}
dstruct::DataFrame FactorAnalysis::loading_table() const {
  dstruct::DataFrame out;
  out.add_column("feature", feature_columns_);
  for (std::size_t c = 0; c < num_factors(); ++c)
    out.add_column("Factor" + std::to_string(c + 1), factor_loadings(c));
  return out;
}
dstruct::DataFrame FactorAnalysis::variance_table() const {
  const std::size_t   p = feature_columns_.size();
  std::vector<double> observed(p), raw(p), flag(p), fraction(p);
  base::check(datamunge_stats_factor_analysis_variance_table(cview(covariance_), communalities_.data(), raw.data(),
                                                             flag.data(), fraction.data()));
  for (std::size_t j = 0; j < p; ++j)
    observed[j] = covariance_(j, j);
  dstruct::DataFrame out;
  out.add_column("feature", feature_columns_);
  out.add_column("observed_variance", observed);
  out.add_column("communality", communalities_);
  out.add_column("raw_uniqueness", raw);
  out.add_column("uniqueness", uniquenesses_);
  out.add_column("heywood", flag);
  out.add_column("common_fraction", fraction);
  return out;
}
dstruct::DataFrame FactorAnalysis::covariance_pairs() const {
  const auto                  common = common_covariance(), fitted = reproduced_covariance();
  linalg::DenseMatrix<double> residuals(common.rows(), common.cols(), 0.0);
  base::check(datamunge_stats_factor_analysis_residual(cview(covariance_), cview(fitted), view(residuals)));
  std::vector<std::string> left, right;
  std::vector<double>      observed, c, f, residual;
  for (std::size_t i = 0; i < common.rows(); ++i)
    for (std::size_t j = i; j < common.cols(); ++j) {
      left.push_back(feature_columns_[i]);
      right.push_back(feature_columns_[j]);
      observed.push_back(covariance_(i, j));
      c.push_back(common(i, j));
      f.push_back(fitted(i, j));
      residual.push_back(residuals(i, j));
    }
  dstruct::DataFrame out;
  out.add_column("feature_i", left);
  out.add_column("feature_j", right);
  out.add_column("observed", observed);
  out.add_column("common", c);
  out.add_column("reproduced", f);
  out.add_column("residual", residual);
  return out;
}
dstruct::DataFrame FactorAnalysis::diagnostics() const {
  const auto p = feature_columns_.size(), k = num_factors();
  double     values[6];
  base::check(datamunge_stats_factor_analysis_diagnostics(cview(covariance_), cview(loadings_), communalities_.data(),
                                                          values));
  dstruct::DataFrame out;
  out.add_column("observations", std::vector<double>{double(observations_)});
  out.add_column("features", std::vector<double>{double(p)});
  out.add_column("factors", std::vector<double>{double(k)});
  out.add_column("iterations", std::vector<double>{double(iterations_)});
  out.add_column("converged", std::vector<double>{converged_ ? 1.0 : 0.0});
  out.add_column("degrees_freedom", std::vector<double>{values[0]});
  out.add_column("heywood_variables", std::vector<double>{values[1]});
  out.add_column("offdiagonal_rms", std::vector<double>{values[2]});
  out.add_column("max_diagonal_excess", std::vector<double>{values[3]});
  out.add_column("total_variance", std::vector<double>{total_variance_});
  out.add_column("common_variance", std::vector<double>{values[4]});
  out.add_column("kaiser_varimax", std::vector<double>{values[5]});
  return out;
}

} // namespace datamunge::stats
