/// @file heterogeneity.cpp
/// @brief Subgroup effects and the best linear projection of the CATE.

#include <datamunge/causal/heterogeneity.hpp>

#include <datamunge/random/distributions.hpp>

#include <cmath>
#include <map>
#include <stdexcept>

namespace datamunge::causal {

std::vector<double> aipw_pseudo_outcomes(const AipwResult& fit) {
  std::vector<double> out(fit.influence.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = fit.ate + fit.influence[i];
  return out;
}

std::vector<SubgroupEffect> subgroup_effects(const std::vector<double>& pseudo_outcome, const std::vector<std::string>& group,
                                             double confidence) {
  if (pseudo_outcome.size() != group.size()) throw std::invalid_argument("subgroup_effects: one group per unit");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("subgroup_effects: confidence must lie in (0, 1)");
  std::vector<SubgroupEffect> out;
  std::map<std::string, std::size_t> index;
  std::vector<double> sum, sq;
  for (std::size_t i = 0; i < group.size(); ++i) {
    auto [it, fresh] = index.try_emplace(group[i], out.size());
    if (fresh) out.push_back({group[i]}), sum.push_back(0), sq.push_back(0);
    const std::size_t k = it->second;
    out[k].size += 1, sum[k] += pseudo_outcome[i], sq[k] += pseudo_outcome[i] * pseudo_outcome[i];
  }
  const double z = random::normal_quantile(0.5 + confidence / 2);
  for (std::size_t k = 0; k < out.size(); ++k) {
    const double n = static_cast<double>(out[k].size);
    if (out[k].size < 2) throw std::invalid_argument("subgroup_effects: each subgroup needs at least two units");
    const double mean = sum[k] / n, var = std::max(0.0, (sq[k] - n * mean * mean) / (n - 1));
    out[k].estimate = mean;
    out[k].standard_error = std::sqrt(var / n);
    out[k].lower = mean - z * out[k].standard_error;
    out[k].upper = mean + z * out[k].standard_error;
  }
  return out;
}

LinearCate best_linear_projection(const std::vector<double>& pseudo_outcome, const linalg::DenseMatrix<double>& covariates,
                                  double confidence) {
  const std::size_t n = pseudo_outcome.size(), p = covariates.cols() + 1;
  if (covariates.rows() != n) throw std::invalid_argument("best_linear_projection: one covariate row per unit");
  if (n <= p) throw std::invalid_argument("best_linear_projection: need more units than coefficients");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("best_linear_projection: confidence must lie in (0, 1)");
  const auto x = [&](std::size_t i, std::size_t j) { return j == 0 ? 1.0 : covariates(i, j - 1); };
  // (X'X)^{-1} by Gauss-Jordan.
  std::vector<std::vector<double>> a(p, std::vector<double>(2 * p, 0.0));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t r = 0; r < p; ++r)
      for (std::size_t c = 0; c < p; ++c) a[r][c] += x(i, r) * x(i, c);
  for (std::size_t r = 0; r < p; ++r) a[r][p + r] = 1;
  for (std::size_t c = 0; c < p; ++c) {
    std::size_t piv = c;
    for (std::size_t r = c + 1; r < p; ++r)
      if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
    std::swap(a[c], a[piv]);
    if (std::abs(a[c][c]) < 1e-10 * static_cast<double>(n)) throw std::runtime_error("best_linear_projection: collinear covariates");
    const double d = a[c][c];
    for (double& v : a[c]) v /= d;
    for (std::size_t r = 0; r < p; ++r)
      if (r != c) {
        const double f = a[r][c];
        for (std::size_t j = 0; j < 2 * p; ++j) a[r][j] -= f * a[c][j];
      }
  }
  std::vector<std::vector<double>> inv(p, std::vector<double>(p));
  for (std::size_t r = 0; r < p; ++r)
    for (std::size_t c = 0; c < p; ++c) inv[r][c] = a[r][p + c];
  std::vector<double> xty(p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t r = 0; r < p; ++r) xty[r] += x(i, r) * pseudo_outcome[i];
  LinearCate out;
  out.coefficients.assign(p, 0.0);
  for (std::size_t r = 0; r < p; ++r)
    for (std::size_t c = 0; c < p; ++c) out.coefficients[r] += inv[r][c] * xty[c];
  // HC1 meat.
  std::vector<std::vector<double>> meat(p, std::vector<double>(p, 0.0));
  for (std::size_t i = 0; i < n; ++i) {
    double fit = 0;
    for (std::size_t r = 0; r < p; ++r) fit += x(i, r) * out.coefficients[r];
    const double e2 = (pseudo_outcome[i] - fit) * (pseudo_outcome[i] - fit);
    for (std::size_t r = 0; r < p; ++r)
      for (std::size_t c = 0; c < p; ++c) meat[r][c] += e2 * x(i, r) * x(i, c);
  }
  const double scale = static_cast<double>(n) / static_cast<double>(n - p);
  std::vector<std::vector<double>> v(p, std::vector<double>(p, 0.0));
  for (std::size_t r = 0; r < p; ++r)
    for (std::size_t c = 0; c < p; ++c) {
      double s = 0;
      for (std::size_t k = 0; k < p; ++k)
        for (std::size_t l = 0; l < p; ++l) s += inv[r][k] * meat[k][l] * inv[l][c];
      v[r][c] = scale * s;
    }
  for (std::size_t r = 0; r < p; ++r) out.standard_errors.push_back(std::sqrt(v[r][r]));
  const double z = random::normal_quantile(0.5 + confidence / 2);
  for (std::size_t i = 0; i < n; ++i) {
    double fit = 0, var = 0;
    for (std::size_t r = 0; r < p; ++r) {
      fit += x(i, r) * out.coefficients[r];
      for (std::size_t c = 0; c < p; ++c) var += x(i, r) * v[r][c] * x(i, c);
    }
    const double se = std::sqrt(std::max(0.0, var));
    out.cate.push_back(fit), out.cate_lower.push_back(fit - z * se), out.cate_upper.push_back(fit + z * se);
  }
  return out;
}

} // namespace datamunge::causal
