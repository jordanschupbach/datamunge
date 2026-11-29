/// @file null_reference.cpp
/// @brief Null references, exact rank distributions, tails and critical values.

#include <datamunge/stats/null_reference.hpp>

#include <datamunge/random/distributions.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace datamunge::stats {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

void positive(double v, const char* who) {
  if (!(v > 0) || !std::isfinite(v)) throw std::invalid_argument(std::string(who) + ": degrees of freedom must be positive");
}

/// Quantile of a continuous reference.
double quantile(const NullReference& r, double p) {
  switch (r.family) {
    case NullReference::Family::normal: return random::normal_quantile(p);
    case NullReference::Family::student_t: return random::student_t_quantile(p, r.df1);
    case NullReference::Family::chi_squared: return random::chi_squared_quantile(p, r.df1);
    case NullReference::Family::f: return random::f_quantile(p, r.df1, r.df2);
    case NullReference::Family::discrete: break;
  }
  throw std::logic_error("quantile: discrete reference");
}

} // namespace

NullReference NullReference::standard_normal() { return {}; }

NullReference NullReference::t(double df) {
  positive(df, "NullReference::t");
  NullReference r;
  r.family = Family::student_t, r.df1 = df;
  return r;
}

NullReference NullReference::chi_squared(double df) {
  positive(df, "NullReference::chi_squared");
  NullReference r;
  r.family = Family::chi_squared, r.df1 = df, r.symmetric = false;
  return r;
}

NullReference NullReference::f(double df1, double df2) {
  positive(df1, "NullReference::f"), positive(df2, "NullReference::f");
  NullReference r;
  r.family = Family::f, r.df1 = df1, r.df2 = df2, r.symmetric = false;
  return r;
}

NullReference NullReference::signed_rank(std::size_t n) {
  if (n == 0 || n > 1000) throw std::invalid_argument("NullReference::signed_rank: n must be 1 to 1000");
  const std::size_t top = n * (n + 1) / 2;
  std::vector<double> p(top + 1, 0.0);
  p[0] = 1;
  std::size_t reach = 0;
  // Each rank k enters the positive sum with probability 1/2.
  for (std::size_t k = 1; k <= n; ++k) {
    reach += k;
    for (std::size_t v = reach + 1; v-- > 0;) p[v] = 0.5 * (p[v] + (v >= k ? p[v - k] : 0.0));
  }
  NullReference r;
  r.family = Family::discrete;
  for (std::size_t v = 0; v <= top; ++v) r.support.push_back(static_cast<double>(v));
  r.mass = std::move(p);
  return r;
}

NullReference NullReference::rank_sum(std::size_t m, std::size_t n) {
  if (m == 0 || n == 0 || m * n > 250000) throw std::invalid_argument("NullReference::rank_sum: need 1 <= m, n and m n <= 250000");
  // P(U = u | i, j) = i/(i+j) P(u - j | i-1, j) + j/(i+j) P(u | i, j-1): the largest observation
  // belongs to the first sample (and exceeds all j of the second) with probability i/(i+j).
  std::vector<std::vector<double>> prev(n + 1), cur(n + 1);
  for (std::size_t j = 0; j <= n; ++j) prev[j] = {1.0};  // i = 0: U = 0
  for (std::size_t i = 1; i <= m; ++i) {
    cur[0] = {1.0};  // j = 0: U = 0
    for (std::size_t j = 1; j <= n; ++j) {
      std::vector<double> p(i * j + 1, 0.0);
      const double a = static_cast<double>(i) / static_cast<double>(i + j), b = 1 - a;
      for (std::size_t u = 0; u < prev[j].size(); ++u) p[u + j] += a * prev[j][u];
      for (std::size_t u = 0; u < cur[j - 1].size(); ++u) p[u] += b * cur[j - 1][u];
      cur[j] = std::move(p);
    }
    std::swap(prev, cur);
  }
  NullReference r;
  r.family = Family::discrete;
  r.mass = prev[n];
  for (std::size_t u = 0; u < r.mass.size(); ++u) r.support.push_back(static_cast<double>(u));
  return r;
}

double NullReference::cdf(double x) const {
  switch (family) {
    case Family::normal: return random::normal_cdf(x);
    case Family::student_t: return random::student_t_cdf(x, df1);
    case Family::chi_squared: return x <= 0 ? 0.0 : random::chi_squared_cdf(x, df1);
    case Family::f: return x <= 0 ? 0.0 : random::f_cdf(x, df1, df2);
    case Family::discrete: {
      double s = 0;
      for (std::size_t k = 0; k < support.size() && support[k] <= x + 1e-9; ++k) s += mass[k];
      return std::min(1.0, s);
    }
  }
  return kInf;
}

double NullReference::upper_tail(double x) const {
  switch (family) {
    case Family::chi_squared: return x <= 0 ? 1.0 : random::chi_squared_survival(x, df1);
    case Family::discrete: {
      double s = 0;
      for (std::size_t k = support.size(); k-- > 0 && support[k] >= x - 1e-9;) s += mass[k];
      return std::min(1.0, s);
    }
    default: return 1 - cdf(x);
  }
}

double NullReference::density(double x) const {
  switch (family) {
    case Family::normal: return random::normal_pdf(x);
    case Family::student_t: return random::student_t_pdf(x, df1);
    case Family::chi_squared: return x < 0 ? 0.0 : random::chi_squared_pdf(x, df1);
    case Family::f: return x < 0 ? 0.0 : random::f_pdf(x, df1, df2);
    case Family::discrete:
      for (std::size_t k = 0; k < support.size(); ++k)
        if (std::abs(support[k] - x) < 1e-9) return mass[k];
      return 0.0;
  }
  return 0.0;
}

double reference_p_value(const NullReference& reference, double statistic, Alternative alternative) {
  if (!std::isfinite(statistic)) throw std::invalid_argument("reference_p_value: statistic must be finite");
  const double lower = reference.cdf(statistic), upper = reference.upper_tail(statistic);
  switch (alternative) {
    case Alternative::Less: return lower;
    case Alternative::Greater: return upper;
    case Alternative::TwoSided: return reference.symmetric ? std::min(1.0, 2 * std::min(lower, upper)) : upper;
  }
  return upper;
}

std::pair<double, double> reference_critical_values(const NullReference& reference, double alpha, Alternative alternative) {
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("reference_critical_values: alpha must lie in (0, 1)");
  const bool two = alternative == Alternative::TwoSided && reference.symmetric;
  const bool use_lower = alternative == Alternative::Less || two;
  const bool use_upper = alternative == Alternative::Greater || two || (alternative == Alternative::TwoSided && !reference.symmetric);
  const double a = two ? alpha / 2 : alpha;
  double lo = -kInf, hi = kInf;
  if (reference.family == NullReference::Family::discrete) {
    // Largest lower point with P(T <= c) <= a; smallest upper point with P(T >= c) <= a.
    if (use_lower) {
      double s = 0;
      for (std::size_t k = 0; k < reference.support.size(); ++k) {
        s += reference.mass[k];
        if (s > a + 1e-12) break;
        lo = reference.support[k];
      }
    }
    if (use_upper) {
      double s = 0;
      for (std::size_t k = reference.support.size(); k-- > 0;) {
        s += reference.mass[k];
        if (s > a + 1e-12) break;
        hi = reference.support[k];
      }
    }
  } else {
    if (use_lower) lo = quantile(reference, a);
    if (use_upper) hi = quantile(reference, 1 - a);
  }
  return {lo, hi};
}

} // namespace datamunge::stats
