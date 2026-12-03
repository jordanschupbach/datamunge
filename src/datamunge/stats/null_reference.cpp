/// @file null_reference.cpp
/// @brief Null reference distributions (wrappers over the C API in null_reference.h).

#include <datamunge/stats/null_reference.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/null_reference.h>

namespace datamunge::stats {

namespace {

/// @brief Borrowing C view of a reference.
datamunge_stats_NullReference view(const NullReference& r) {
  return {static_cast<datamunge_stats_NullReferenceFamily>(r.family),
          r.df1,
          r.df2,
          r.support.data(),
          r.support.size(),
          r.mass.data(),
          r.mass.size(),
          r.symmetric ? 1 : 0};
}

/// @brief Copies a C reference (and releases arrays it owns when @p owned).
NullReference from_c(datamunge_stats_NullReference& c, bool owned) {
  NullReference r;
  r.family = static_cast<NullReference::Family>(c.family);
  r.df1 = c.df1;
  r.df2 = c.df2;
  r.support.assign(c.support, c.support + c.support_size);
  r.mass.assign(c.mass, c.mass + c.mass_size);
  r.symmetric = c.symmetric != 0;
  if (owned) datamunge_stats_NullReference_clear(&c);
  return r;
}

template <class F>
double query(const NullReference& r, double x, F f) {
  const auto c = view(r);
  double out = 0;
  base::check(f(&c, x, &out));
  return out;
}

} // namespace

NullReference NullReference::standard_normal() { return {}; }

NullReference NullReference::t(double df) {
  datamunge_stats_NullReference c{};
  base::check(datamunge_stats_null_reference_t(df, &c));
  return from_c(c, false);
}

NullReference NullReference::chi_squared(double df) {
  datamunge_stats_NullReference c{};
  base::check(datamunge_stats_null_reference_chi_squared(df, &c));
  return from_c(c, false);
}

NullReference NullReference::f(double df1, double df2) {
  datamunge_stats_NullReference c{};
  base::check(datamunge_stats_null_reference_f(df1, df2, &c));
  return from_c(c, false);
}

NullReference NullReference::signed_rank(std::size_t n) {
  datamunge_stats_NullReference c{};
  base::check(datamunge_stats_null_reference_signed_rank(n, &c));
  return from_c(c, true);
}

NullReference NullReference::rank_sum(std::size_t m, std::size_t n) {
  datamunge_stats_NullReference c{};
  base::check(datamunge_stats_null_reference_rank_sum(m, n, &c));
  return from_c(c, true);
}

double NullReference::cdf(double x) const { return query(*this, x, datamunge_stats_null_reference_cdf); }

double NullReference::upper_tail(double x) const { return query(*this, x, datamunge_stats_null_reference_upper_tail); }

double NullReference::density(double x) const { return query(*this, x, datamunge_stats_null_reference_density); }

double reference_p_value(const NullReference& reference, double statistic, Alternative alternative) {
  const auto c = view(reference);
  double out = 0;
  base::check(datamunge_stats_reference_p_value(&c, statistic, static_cast<datamunge_stats_Alternative>(alternative), &out));
  return out;
}

std::pair<double, double> reference_critical_values(const NullReference& reference, double alpha, Alternative alternative) {
  const auto c = view(reference);
  std::pair<double, double> out;
  base::check(datamunge_stats_reference_critical_values(&c, alpha, static_cast<datamunge_stats_Alternative>(alternative),
                                                        &out.first, &out.second));
  return out;
}

} // namespace datamunge::stats
