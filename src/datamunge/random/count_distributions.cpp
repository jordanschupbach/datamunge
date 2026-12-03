/// @file count_distributions.cpp
/// @brief Negative binomial, beta-binomial and Dirichlet(-multinomial) functions as wrappers over
///        random/count_distributions.h and random/variates.h.
#include <datamunge/random/count_distributions.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/count_distributions.h>
#include <datamunge/random/simplex.hpp>
#include <datamunge/random/variates.h>

namespace datamunge::random {
namespace {

/// @brief Calls a C function writing a T; throws on a non-OK status.
template <typename T, typename F>
T checked(F&& call) {
  T value{};
  base::check(call(&value));
  return value;
}

} // namespace

double dirichlet_log_pdf(const std::vector<double>& point, const std::vector<double>& concentration) {
  return checked<double>([&](double* out) {
    return datamunge_random_dirichlet_log_pdf(point.data(), point.size(), concentration.data(), concentration.size(),
                                              out);
  });
}

double dirichlet_multinomial_log_pmf(const std::vector<std::size_t>& counts,
                                    const std::vector<double>& concentration) {
  return checked<double>([&](double* out) {
    return datamunge_random_dirichlet_multinomial_log_pmf(counts.data(), counts.size(), concentration.data(),
                                                          concentration.size(), out);
  });
}

double negative_binomial_pmf(std::size_t k, double mean, double precision) {
  return checked<double>([&](double* out) { return datamunge_random_negative_binomial_pmf(k, mean, precision, out); });
}

double negative_binomial_cdf(std::size_t k, double mean, double precision, bool lower_tail) {
  return checked<double>([&](double* out) {
    return datamunge_random_negative_binomial_cdf(k, mean, precision, lower_tail, out);
  });
}

std::size_t negative_binomial_quantile(double probability, double mean, double precision) {
  return checked<std::size_t>([&](std::size_t* out) {
    return datamunge_random_negative_binomial_quantile(probability, mean, precision, out);
  });
}

double beta_binomial_pmf(std::size_t k, std::size_t trials, double alpha, double beta) {
  return checked<double>([&](double* out) { return datamunge_random_beta_binomial_pmf(k, trials, alpha, beta, out); });
}

double beta_binomial_cdf(std::size_t k, std::size_t trials, double alpha, double beta, bool lower_tail) {
  return checked<double>([&](double* out) {
    return datamunge_random_beta_binomial_cdf(k, trials, alpha, beta, lower_tail, out);
  });
}

std::size_t beta_binomial_quantile(double probability, std::size_t trials, double alpha, double beta) {
  return checked<std::size_t>([&](std::size_t* out) {
    return datamunge_random_beta_binomial_quantile(probability, trials, alpha, beta, out);
  });
}

} // namespace datamunge::random
