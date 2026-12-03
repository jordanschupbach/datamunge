/// @file online_statistics.cpp
/// @brief C++ wrappers over the C checked running moments (online_statistics.h).
#include <datamunge/algorithms/online_statistics.h>
#include <datamunge/algorithms/online_statistics.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Convert a C state.
OnlineVarianceState state_of(const datamunge_algorithms_OnlineVariance& s) {
  return {s.count, s.mean, s.m2};
}
/// @brief Convert a C update.
OnlineVarianceUpdate update_of(const datamunge_algorithms_OnlineVarianceUpdate& c) {
  OnlineVarianceUpdate u;
  u.before      = state_of(c.before);
  u.input       = c.input;
  u.delta       = c.delta;
  u.delta_after = c.delta_after;
  u.increment   = c.increment;
  u.after       = state_of(c.after);
  u.widened     = c.widened;
  return u;
}
} // namespace
void OnlineVariance::add(double x) {
  (void)add_observed(x);
}
OnlineVarianceUpdate OnlineVariance::add_observed(double x) {
  datamunge_algorithms_OnlineVariance       s{count_, mean_, m2_};
  datamunge_algorithms_OnlineVarianceUpdate u{};
  base::check(datamunge_algorithms_OnlineVariance_add(&s, x, &u));
  count_ = s.count;
  mean_  = s.mean;
  m2_    = s.m2;
  return update_of(u);
}
std::size_t OnlineVariance::count() const noexcept {
  return count_;
}
double OnlineVariance::mean() const noexcept {
  return mean_;
}
double OnlineVariance::variance() const noexcept {
  const datamunge_algorithms_OnlineVariance s{count_, mean_, m2_};
  return datamunge_algorithms_OnlineVariance_variance(&s);
}
double OnlineVariance::sample_variance() const noexcept {
  const datamunge_algorithms_OnlineVariance s{count_, mean_, m2_};
  return datamunge_algorithms_OnlineVariance_sample_variance(&s);
}
double OnlineVariance::sample_stddev() const noexcept {
  const datamunge_algorithms_OnlineVariance s{count_, mean_, m2_};
  return datamunge_algorithms_OnlineVariance_sample_stddev(&s);
}
double OnlineVariance::sum_of_squares() const noexcept {
  return m2_;
}
OnlineVarianceState OnlineVariance::state() const noexcept {
  return {count_, mean_, m2_};
}
void OnlineVariance::merge(const OnlineVariance& other) {
  (void)merge_observed(other);
}
OnlineVarianceMerge OnlineVariance::merge_observed(const OnlineVariance& other) {
  datamunge_algorithms_OnlineVariance       s{count_, mean_, m2_};
  const datamunge_algorithms_OnlineVariance o{other.count_, other.mean_, other.m2_};
  datamunge_algorithms_OnlineVarianceMerge  c{};
  base::check(datamunge_algorithms_OnlineVariance_merge(&s, &o, &c));
  count_ = s.count;
  mean_  = s.mean;
  m2_    = s.m2;
  OnlineVarianceMerge m;
  m.left       = state_of(c.left);
  m.right      = state_of(c.right);
  m.after      = state_of(c.after);
  m.delta      = c.delta;
  m.correction = c.correction;
  m.widened    = c.widened;
  return m;
}
void OnlineCovariance::add(double x, double y) {
  datamunge_algorithms_OnlineCovariance s{
      count_,
      mean_x_,
      mean_y_,
      c_,
      {vx_.count_, vx_.mean_, vx_.m2_},
      {vy_.count_, vy_.mean_, vy_.m2_}};
  base::check(datamunge_algorithms_OnlineCovariance_add(&s, x, y));
  count_     = s.count;
  mean_x_    = s.mean_x;
  mean_y_    = s.mean_y;
  c_         = s.c;
  vx_.count_ = s.vx.count;
  vx_.mean_  = s.vx.mean;
  vx_.m2_    = s.vx.m2;
  vy_.count_ = s.vy.count;
  vy_.mean_  = s.vy.mean;
  vy_.m2_    = s.vy.m2;
}
std::size_t OnlineCovariance::count() const noexcept {
  return count_;
}
double OnlineCovariance::mean_x() const noexcept {
  return mean_x_;
}
double OnlineCovariance::mean_y() const noexcept {
  return mean_y_;
}
double OnlineCovariance::covariance() const noexcept {
  return count_ ? c_ / static_cast<double>(count_) : 0;
}
double OnlineCovariance::sample_covariance() const noexcept {
  return count_ > 1 ? c_ / static_cast<double>(count_ - 1) : 0;
}
double OnlineCovariance::correlation() const noexcept {
  datamunge_algorithms_OnlineCovariance s{};
  s.c     = c_;
  s.vx.m2 = vx_.sum_of_squares();
  s.vy.m2 = vy_.sum_of_squares();
  return datamunge_algorithms_OnlineCovariance_correlation(&s);
}
OnlineVarianceTrace online_variance_trace(
    const std::vector<double>& values,
    std::size_t                max_records) {
  datamunge_algorithms_OnlineVarianceTrace c{};
  base::check(datamunge_algorithms_online_variance_trace(values.data(), values.size(), max_records, &c));
  struct Free {
    datamunge_algorithms_OnlineVarianceTrace* t;
    ~Free() { datamunge_algorithms_OnlineVarianceTrace_free(t); }
  } guard{&c};
  OnlineVarianceTrace t;
  t.initial          = state_of(c.initial);
  t.captured_records = c.captured_records;
  t.updates.reserve(c.updates_size);
  for (std::size_t i = 0; i < c.updates_size; ++i)
    t.updates.push_back(update_of(c.updates[i]));
  t.final = state_of(c.final_state);
  return t;
}
OnlineVarianceDemoData online_variance_demo_data() {
  OnlineVarianceDemoData d;
  d.base.resize(10000);
  d.x.resize(5000);
  d.y.resize(5000);
  base::check(datamunge_algorithms_online_variance_demo_data(d.base.data(), d.x.data(), d.y.data()));
  return d;
}
std::vector<VarianceOffsetRow> online_variance_offset_study(
    const std::vector<double>& base,
    const std::vector<int>&    exponents,
    std::size_t                max_values) {
  std::vector<datamunge_algorithms_VarianceOffsetRow> c(exponents.size());
  base::check(datamunge_algorithms_online_variance_offset_study(
      base.data(), base.size(), exponents.data(), exponents.size(), max_values, c.data()));
  std::vector<VarianceOffsetRow> rows;
  rows.reserve(c.size());
  for (const auto& s : c) {
    VarianceOffsetRow r;
    r.exponent                    = s.exponent;
    r.offset                      = s.offset;
    r.count                       = s.count;
    r.distinct_values             = s.distinct_values;
    r.two_pass                    = s.two_pass;
    r.naive                       = s.naive;
    r.welford                     = s.welford;
    r.wide_reference              = s.wide_reference;
    r.naive_relative_error        = s.naive_relative_error;
    r.welford_relative_error      = s.welford_relative_error;
    r.welford_wide_relative_error = s.welford_wide_relative_error;
    r.double_reference_spread     = s.double_reference_spread;
    r.wide_reference_spread       = s.wide_reference_spread;
    rows.push_back(r);
  }
  return rows;
}
} // namespace datamunge::algorithms
