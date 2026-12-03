/// @file noncentral_distributions.cpp
/// @brief Noncentral t, chi-square and F functions as wrappers over
///        random/noncentral_distributions.h.
#include <datamunge/random/noncentral_distributions.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/noncentral_distributions.h>

namespace datamunge::random {
namespace {

/// @brief Calls a C function writing a double; throws on a non-OK status.
template <typename F>
double checked(F&& call) {
  double value = 0;
  base::check(call(&value));
  return value;
}

} // namespace

double noncentral_t_cdf(double x, double df, double noncentrality, bool lower_tail) {
  return checked([&](double* out) { return datamunge_random_noncentral_t_cdf(x, df, noncentrality, lower_tail, out); });
}

double noncentral_t_quantile(double probability, double df, double noncentrality, bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_t_quantile(probability, df, noncentrality, lower_tail, out);
  });
}

double noncentral_t_noncentrality(double probability, double x, double df, bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_t_noncentrality(probability, x, df, lower_tail, out);
  });
}

double noncentral_chi_square_cdf(double x, double df, double noncentrality, bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_chi_square_cdf(x, df, noncentrality, lower_tail, out);
  });
}

double noncentral_chi_square_quantile(double probability, double df, double noncentrality, bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_chi_square_quantile(probability, df, noncentrality, lower_tail, out);
  });
}

double noncentral_chi_square_noncentrality(double probability, double x, double df, bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_chi_square_noncentrality(probability, x, df, lower_tail, out);
  });
}

double noncentral_f_cdf(double x, double numerator_df, double denominator_df, double noncentrality, bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_f_cdf(x, numerator_df, denominator_df, noncentrality, lower_tail, out);
  });
}

double noncentral_f_quantile(double probability, double numerator_df, double denominator_df, double noncentrality,
                             bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_f_quantile(probability, numerator_df, denominator_df, noncentrality,
                                                  lower_tail, out);
  });
}

double noncentral_f_noncentrality(double probability, double x, double numerator_df, double denominator_df,
                                  bool lower_tail) {
  return checked([&](double* out) {
    return datamunge_random_noncentral_f_noncentrality(probability, x, numerator_df, denominator_df, lower_tail, out);
  });
}

} // namespace datamunge::random
